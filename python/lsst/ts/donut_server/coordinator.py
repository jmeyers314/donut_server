"""The long-lived engine that runs the real wavefront pipeline.

Holds `_PREPARED_CACHE`, a small LRU of `PreparedEntry` bundles -- each one a
task plus its pointing's refcat shards, under one composite key (the `-c`/`-C`
override list, the physical_filter, and the refcat's htm7 shard-id set).
Bundled per entry, rather than the independent singleton globals this replaced,
because a second `/prepare` before any `/push` must not silently retarget a
`job_id` that is still waiting to be pushed: a `job_id`'s `prepared_key` names
the exact entry that was live when it was prepared, and `push` reactivates that
entry -- reloading it if it was since evicted -- rather than running whatever
the *most recent* prepare happened to load.

Calibs are cached separately, and in two halves: `_FILTER_CALIB_CACHE` for the
flats and intrinsic Zernikes, and `_DETECTOR_CALIB_CACHE` -- one slot -- for the
PTCs, linearizers and crosstalk, which depend on nothing in `/prepare` at all.
They are by far the most expensive thing prepare loads, so a pointing change
must not discard them and a filter change must discard only the half that the
filter selects. `_activate_entry` composes the two into the flat `CalibSet` view
its readers expect. The anti-hazard argument above is unaffected -- it never
required that calibs be *copied* per entry, only that a `job_id` resolve to the
exact config it was prepared against, which a lookup off its own prepare command
gives exactly.

The calibs are resolved from the input repo by `butler_inputs.py`, the way
`pipetask run` would resolve them. Each half is keyed on the dataset ids it
resolved to, so a recertification that changes which datasets a filter resolves
to invalidates the right half by itself.

The reference catalog comes from the same repo and search path, through
`refcat_store.py`, as whatever dataset type the task config's
`connections.refCat` names: the server's default is set in `build_task`, and a
request's own override wins, as it would in a pipeline YAML.

Per job, `run_job` hands one `ExposureF` per sensor to a hand-built in-memory
Butler and calls the real `DonutBlitzCornerTask.runQuantum()`. Where those
exposures came from is its caller's business: `run_push` rebuilds them out of
the shared block a producer streamed into.

The task does its own two-stage forking internally (cutout, then WF fit), sized
by `ExecutionResources(num_cores=...)`, and uses the same
populate-a-module-global-before-forking trick this service was prototyped
around -- so there are no worker pools here any more. What remains here is the
process and memory discipline that forking safely depends on.

This module is designed to run as a *separate* process, started by the
FastAPI front-end via `multiprocessing.get_context("spawn")` -- never fork,
since the front-end is async/threaded and fork-from-threaded-process is
unsafe. The coordinator itself stays single-threaded (enforced by the assert
in `coordinator_main`) so that the task's forks are safe.
"""
from __future__ import annotations

# Clamps BLAS/OpenMP on import, and must stay above every import that reaches
# numpy, since that is the only point at which the limits still bind and the
# task forks 8 workers. `isort: skip` is what keeps it here. `donutServer.py`
# clamps the service as a whole; this covers anything that imports the
# coordinator directly. Verified at startup by `assert_clamped`.
from lsst.ts.donut_server import clamp_threads  # isort: skip

import gc
import io
import logging
import multiprocessing as mp
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any, NamedTuple

import pyarrow.parquet

# Imported at module scope, never lazily inside a worker: every one of these
# must be fully resident before the first fork.
#
# `daq` brings in `client` and so `requests`, which this process has no use for
# -- but it is also where the DAQ assembly path and its warm-up live, and the
# alternative is a lazy import inside the command loop, which would put an
# import on the first exposure's critical path. Note `daq` imports
# `clamp_threads` as this module does, so whichever is imported first clamps
# and the other is a no-op.
from lsst.ts.donut_server import protocol
from lsst.ts.donut_server import exposure_codec
from lsst.ts.donut_server import daq
from lsst.ts.donut_server import replay
from lsst.ts.donut_server import logtail
from lsst.ts.donut_server import manifest
from lsst.ts.donut_server import refcat_store
from lsst.ts.donut_server import butler_inputs
# Re-exported: the command loop tags CalibTimeError for a 400, bring-up treats
# ConfigError as fatal, and both are raised from butler_inputs.
from lsst.ts.donut_server.butler_inputs import CalibTimeError, ConfigError, INSTRUMENT
from lsst.daf.butler import (
    DataCoordinate,
    DatasetRef,
    DatasetType,
    DimensionUniverse,
    Quantum,
    StorageClass,
)
from lsst.daf.butler.formatters.parquet import arrow_to_astropy, astropy_to_arrow
from lsst.daf.butler.logging import ButlerMDC, JsonLogFormatter
from lsst.pipe.base import QuantumContext
from lsst.pipe.base._quantumContext import ExecutionResources
from lsst.pipe.base.configOverrides import ConfigOverrides
from lsst.pipe.base.tests.in_memory_limited_butler import InMemoryLimitedButler
from lsst.ts.wep.blitz.donutBlitzCorner import (
    DonutBlitzCornerConfig,
    DonutBlitzCornerTask,
)
from lsst.ts.wep.blitz.donutBlitzPlot import DonutBlitzPlotConfig, DonutBlitzPlotTask

_log = logging.getLogger(__name__)

def _num_workers() -> int:
    """How many cores the task may fork over, per push.

    Deliberately *not* divided by the number of flights: 8 workers on this host's
    128 cores means even N=4 is nowhere near oversubscription, so partitioning the
    budget would halve per-job parallelism to avoid a problem two orders of
    magnitude away. Configurable so a small host can lower it. Resolved at import
    in the child, which inherits the front-end's environment.
    """
    try:
        n = int(os.environ.get("DONUT_SERVER_NUM_WORKERS", "8"))
    except ValueError:
        return 8
    return max(1, n)


NUM_WORKERS = _num_workers()


def stamp_dir() -> str:
    """Where the image-bearing result tables are written.

    Required, and resolved per call: an unset directory is a loud error rather
    than a silent empty result, and importing this module must need no data --
    test_result_serialization drives the parquet path with a synthetic table and
    no data at all.

    Unlike the data directories this one is an *output*, so the failure
    it guards against is different: the write happens after the push has already
    been answered, where a raise reaches nobody. _build_entry calls this so the
    error surfaces on /prepare instead.
    """
    d = os.environ.get("DONUT_SERVER_STAMP_DIR")
    if not d:
        raise RuntimeError(
            "DONUT_SERVER_STAMP_DIR is not set; point it at a writable directory "
            "for the per-job image tables (~17 MB each, unpruned -- see README)."
        )
    return d

# Per-donut postage stamps: ~21 MB of the result table (measured on the r_57
# exposure, 63 donuts -- stamp is 167x167 each, wf_img and model_img 83x83).
# Held out of the reply, not discarded: the remaining 59 columns, including all
# the Zernikes, are ~214 KB as parquet and are what the client waits for. The
# images are written to stamp_dir() after that reply -- see _DEFERRED.
IMAGE_COLUMNS = ("stamp", "wf_img", "model_img")

# Arbitrary; no real collection is involved.
RUN = "donut_server"

# The reusable shared block the front-end streams raw pixels into, opened once
# in coordinator_main and read in place -- raw pixels never cross the Pipe.
_SHM: Any = None
_SHM_VIEW: Any = None

# One job's finished result table, handed from run_job to coordinator_main so the
# work that does not gate the reply can happen after it. run_job sets this; the
# loop drains it once the reply is on the wire and clears it unconditionally.
#
# This holds the *table*, not serialized bytes, because the deferred work is not
# only serialization: DonutBlitzPlotTask reads the same catalog (its plot subtask
# is always constructed, and savePlots defaults to False precisely so plots can
# be generated later from the in-memory results), and it needs the columns, not a
# parquet blob. One retained handle serves both.
#
# The retention is ~21 MB. The ~900 MB of exposures are still freed inside run_job
# before it returns, which is what the ~30 s cadence actually requires.
_DEFERRED: dict[str, Any] = {}

# Immortal: nothing can invalidate a DimensionUniverse(), so it is built once and
# shared by every PreparedEntry rather than carried inside one.
_UNIVERSE: Any = None

# How many distinct (task, refcat) bundles to keep warm at once. Bounded rather
# than unbounded because a pointing's refcat shards are tens of MB, ~130 MB on
# the densest field the production bench saw (731k rows) -- sized to "a couple
# of configs in flight", not measured against a real workload yet.
PREPARED_CACHE_CAP = 3

# How many filters' calibs to keep warm. A filter change is rare, so two keeps
# the current and previous one resident. This bound is what caps the
# filter-dependent calib RSS: entries in _PREPARED_CACHE deliberately hold no
# reference to a CalibSet, so _FILTER_CALIB_CACHE is its sole owner and dropping
# one here really frees it.
CALIB_CACHE_CAP = 2


class PrepareKey(NamedTuple):
    """The composite cache key for one /prepare command.

    A NamedTuple rather than a bare tuple so the components are read by name:
    `_activate_entry` needs the filter out of the middle of the key, and a
    positional `key[1]` there is the kind of thing nothing type-checks and a
    later reordering silently breaks. Still a tuple, so it hashes and compares
    exactly as the plain tuple it replaced -- `_PREPARED_CACHE` and
    `_PREPARE_COMMANDS` need no change.
    """

    task: tuple
    physical_filter: str
    refcat: frozenset
    # Part of the key because it selects calibs: two prepares at different times
    # can resolve to different datasets, and sharing one entry between them would
    # be the silent wrong-config run this cache exists to prevent.
    calib_time: str


@dataclass
class PreparedEntry:
    """One fully-loaded (task, refcat) bundle, keyed by the composite key.

    Bundled together -- rather than as independently-keyed globals -- because a
    `job_id`'s `prepared_key` must name one thing that `push` can either find in
    the cache or rebuild whole; mixing today's cache-miss task with yesterday's
    cache-hit refcat would be exactly the silent wrong-config run this cache
    exists to prevent.

    Carries no calib: the filter is already `key.physical_filter`, so the calib
    is resolved through the two calib caches at activation time. That keeps an
    entry cheap and keeps `CALIB_CACHE_CAP` a real memory bound rather than a
    lower bound.
    """

    key: PrepareKey
    task: Any
    task_dump: str
    refcat_store: refcat_store.RefCatStore


# Insertion order is LRU order: touched entries are popped and re-inserted at
# the end (MRU), so the front is always the next eviction. dict/OrderedDict
# iteration order is why this needs no separate bookkeeping.
_PREPARED_CACHE: "OrderedDict[PrepareKey, PreparedEntry]" = OrderedDict()

# Calibs are cached apart from _PREPARED_CACHE because they depend only on the
# filter: sharing one composite key would make a slew that shifts the refcat
# shard set re-read every calib. They are then cached in two
# pieces, because "only the filter" overstates it for three of the five types --
# the PTCs, linearizers and crosstalk depend on nothing in /prepare at all, and
# folding them in made a filter change re-read bytes that had not changed --
# most of the rebuild time for a small minority of the bytes, since they are
# deserialization-bound rather than I/O-bound.
#
# So the filter-independent half gets a single slot: it is the small half by
# memory and is identical across filters, so a second slot would buy nothing a
# first does not. `(identity, DetectorCalibs)` -- the identity is the set of
# dataset ids this half resolved to, and the slot is replaced when it changes,
# which means a recertification. None until the first prepare builds it.
_DETECTOR_CALIB_CACHE: "tuple[Any, DetectorCalibs] | None" = None

# The filter-dependent half, on the same insertion-order-is-LRU idiom as
# _PREPARED_CACHE. Keyed on the dataset ids this half resolved to. This is the
# bulk of the calib memory, and so what CALIB_CACHE_CAP actually bounds.
_FILTER_CALIB_CACHE: "OrderedDict[Any, FilterCalibs]" = OrderedDict()

# The prepare command that built each still-known key, kept forever (never
# evicted alongside its PreparedEntry): a push-time cache miss must rebuild
# from the *exact* args that were live at prepare time, and a composite key's
# refcat component (a frozenset of shard ids) cannot be inverted back into the
# boresight that produced it. These dicts are tiny (a handful of floats and
# strings) next to a CalibSet, so keeping every key's command around costs
# nothing worth bounding.
_PREPARE_COMMANDS: dict[PrepareKey, dict] = {}

# The composite key of whichever PreparedEntry is currently active -- i.e. the
# one _CALIB_STORE/_REFCAT_STORE/_TASK* below describe right now. None before
# the first successful prepare.
_ACTIVE_KEY: PrepareKey | None = None

# Mirror the currently-active PreparedEntry's task/calib/refcat, so run_job and
# build_quantum_context need no change from the pre-cache design: they still
# just read _CALIB_STORE / _REFCAT_STORE / _TASK. Kept in sync by
# _activate_entry, the single place that switches which entry is "live".
_CALIB_STORE: dict[str, Any] = {}
_REFCAT_STORE = refcat_store.RefCatStore(butler_inputs.DEFAULT_REFCAT)
_TASK: Any = None
_TASK_DUMP: str = ""


class ConfigOverrideError(RuntimeError):
    """A supplied -c/-C override could not be applied.

    A distinct type so the front-end can answer 400 rather than 500 for operator
    error. Only `str(exc)` crosses the Pipe, so without this the alternative is
    sniffing AttributeError / FieldValidationError / SyntaxError text.
    """


class QuantumBundle(NamedTuple):
    """Everything runQuantum needs, plus the handles to read its outputs back."""

    butler_qc: Any
    input_refs: Any
    output_refs: Any
    butler: Any
    # One ref per OUTPUT_NAMES entry, keyed by connection name. A dict rather than
    # the former single `output_ref`, since the selection tables are read back the
    # same way `cornerResults` is -- and a caller that wants only the one asks for
    # it by name instead of relying on position.
    output_refs_by_name: dict
    timings: dict


def override_key(spec: list[dict] | None) -> tuple:
    """Hashable, order-sensitive identity of an override list.

    Order matters because `ConfigOverrides.applyTo` applies in insertion order and
    the last write wins, so the same entries in a different order are a different
    config. `name` is included because it is compiled into the code object and so
    changes tracebacks.

    Carries the override text in full rather than a hash: the front-end caps the
    total size, and a collision would silently serve a task built from a *different*
    config, which is the one failure here nobody could diagnose.

    None and [] both yield (), so "no overrides" has a single representation.
    """
    entries = []
    for entry in spec or ():
        if entry["kind"] == "value":
            entries.append(("value", entry["field"], entry["value"]))
        else:
            entries.append(("python", entry.get("name") or "<override>", entry["text"]))
    return tuple(entries)


def apply_overrides(config, spec: list[dict] | None) -> None:
    """Apply a -c/-C override list to `config`, in order, pipetask-style.

    This is `pipetask run`'s own mechanism: ConfigOverrides.addValueOverride is `-c`
    and addPythonOverride is `-C`, and a single applyTo() at the end preserves the
    relative order of the two kinds.

    A "value" entry's value stays a *string* all the way from the command line to
    here on purpose: applyTo only runs its expression parser on strings, and that
    parser is what gives `-c` its command-line semantics (bare words become strings,
    `[1,2]` becomes a list, `True` becomes a bool). Pre-parsing it to JSON types
    upstream would take the YAML branch instead and quietly change those semantics.

    A "python" entry is compiled with its client-side filename so a traceback names
    the operator's file rather than <string>. It is passed as a code object to
    addPythonOverride, which execs it -- deliberately never addFileOverride, which
    would resolve a path on *this* host.
    """
    overrides = ConfigOverrides()
    try:
        for index, entry in enumerate(spec or ()):
            if entry["kind"] == "value":
                overrides.addValueOverride(entry["field"], entry["value"])
            else:
                name = entry.get("name") or "<override>"
                overrides.addPythonOverride(compile(entry["text"], name, "exec"))
        overrides.applyTo(config)
    except Exception as exc:
        raise ConfigOverrideError(f"{type(exc).__name__}: {exc}") from exc


# What build_quantum_context knows how to wire. An override that perturbs the
# connection set past these is rejected at prepare rather than allowed to fail on
# the push path -- see _check_connections.
WIRED_INPUTS = frozenset(
    {"raws", "ptc", "linearizer", "crosstalk", "flat", "intrinsicZernikes", "refCat"}
)
# `detectorImages` and `selectionOverlays` are here because the focal-plane
# selection plot needs them, and the plot flights draw it from disk -- see
# PLOT_TABLES and plot_flight_main. They share `cornerResults`' (instrument, visit)
# data id, so wiring them is one more ref each.
WIRED_OUTPUTS = frozenset({"cornerResults", "detectorImages", "selectionOverlays"})

# The visit-dimensioned outputs build_quantum_context builds refs for, in the
# order the plot task's `run` takes them. `cornerResults` leads because it is the
# one a client waits for; the other two exist only for the selection plot and are
# written by the deferred step.
OUTPUT_NAMES = ("cornerResults", "detectorImages", "selectionOverlays")


def _check_connections(config) -> None:
    """Refuse a config whose connection set this coordinator cannot wire.

    build_quantum_context builds exactly one output ref, for `cornerResults`, and a
    payload for exactly the inputs above. A config that asks for more is not a
    coordinator bug but it *looks* like one: `-c doZernikesOutput=True` adds a
    second output, and buildDatasetRefs then raises a bare `KeyError: 'zernikes'`
    from inside the task -- on the push path, after ~900 MB of raws have already
    crossed the wire.

    Checked here, at prepare, where the error can still reach a client and name the
    actual cause. Runs before the task ctor because building the connections is the
    cheaper half.
    """
    conns = config.connections.ConnectionsClass(config=config)
    inputs = set(conns.inputs) | set(conns.prerequisiteInputs)
    outputs = set(conns.outputs)

    if extra_out := sorted(outputs - WIRED_OUTPUTS):
        raise ConfigOverrideError(
            f"this service cannot wire output connection(s) {extra_out}: it builds a "
            f"ref only for {sorted(WIRED_OUTPUTS)}, so the task would fail on push "
            f"with a KeyError. Supporting these needs per-detector output refs in "
            f"build_quantum_context."
        )
    if extra_in := sorted(inputs - WIRED_INPUTS):
        raise ConfigOverrideError(
            f"this service cannot supply input connection(s) {extra_in}: no dataset "
            f"payload is built for them, so the task would fail on push."
        )


def _check_timeouts(config) -> None:
    """Refuse a hangTimeout that would kill this process mid-job.

    The hang watchdog fires from a side thread inside the coordinator and, having no
    way to know which unit is late, can only `os._exit(1)` the whole process. A
    hangTimeout below the per-unit timeout therefore converts every ordinary slow
    job into a coordinator death -- and the front-end's restart path makes that
    unrecoverable without operator action: a push-provoked loss is replayed by
    _reprime (its skip-guard only covers prepare-provoked losses), and a successful
    hello resets the restart counter, so it never reaches DEGRADED. The result is an
    indefinite one-kill-per-push loop that looks healthy between pushes.

    Non-positive is deliberately *allowed*: ts_wep treats `timeout <= 0` as
    "watchdog disabled", which is a legitimate thing to ask for. Only a positive
    value that undercuts unitTimeout is rejected -- the invariant the field's own
    docstring states ("Raise it alongside unitTimeout, never below it").
    """
    hang = config.hangTimeout
    unit = config.unitTimeout
    if hang is not None and hang > 0 and unit is not None and hang <= unit:
        raise ConfigOverrideError(
            f"hangTimeout={hang} must exceed unitTimeout={unit} (or be <= 0 to "
            "disable the watchdog): the watchdog can only abort the whole "
            "coordinator process, so a hangTimeout under the per-unit timeout "
            "turns every slow job into a coordinator restart."
        )


def build_task(spec: list[dict] | None) -> tuple[Any, str]:
    """Build a task from a fresh config plus `spec`. Returns (task, config dump).

    Touches no global, which is the point: applyTo mutates in place and stops at the
    first failing override, so a rejected override list must not be able to leave a
    half-mutated config installed. On any raise the caller's previous good task is
    still the live one.

    No explicit config.validate() -- Task.__init__ already calls it.
    """
    config = DonutBlitzCornerConfig()
    # Before apply_overrides, not after: this is a change of *default*, so
    # `-c doSelectionOutput=False` still wins. The service needs these two tables
    # for the focal-plane selection plot, and upstream defaults them off because
    # persisting them to a real butler costs ~17 MB a visit. Here "persisting"
    # means a dict insert into the in-memory butler, and the task builds the
    # payload either way (see the field's own docstring), so the only real cost
    # is the deferred parquet -- which is what the plot flights read.
    config.doSelectionOutput = True
    # Also a change of default, for the same reason the selection one is: which
    # reference catalog the input repo should serve is this service's choice,
    # made the way a pipeline YAML makes it, and a request's `-c
    # connections.refCat=...` still wins. See butler_inputs.DEFAULT_REFCAT for
    # why not the task's own default.
    config.connections.refCat = butler_inputs.DEFAULT_REFCAT
    apply_overrides(config, spec)
    _check_connections(config)
    _check_timeouts(config)
    task = DonutBlitzCornerTask(config=config)
    return task, config.saveToString()


def _check_refcat_config(task: Any) -> None:
    """Check the reference catalog `task`'s config names is in the input repo.

    Whatever the task's own config names, so a request's override is read from
    the repo as well as wired into the quantum. The server's default passed
    this at startup, so a failure here is that override's, which is operator
    error and a 400.
    """
    try:
        butler_inputs.check_refcat(task.config.connections.refCat)
    except ConfigError as exc:
        raise ConfigOverrideError(f"connections.refCat: {exc}") from exc


def check_overrides(spec: list[dict] | None) -> None:
    """Raise ConfigOverrideError if a prepare carrying `spec` would reject it.

    The front-end's check of a server baseline before it swaps one in, so a bad
    file is refused at reload rather than failing every exposure after it. The
    two halves of `_build_entry` that can reject an override, without the
    refcat load or anything that touches the live entry: `build_task` alone
    would accept a `connections.refCat` that a real prepare refuses.
    """
    task, _ = build_task(spec)
    _check_refcat_config(task)


def require_task() -> tuple[Any, Any]:
    """(universe, task) for the push path. Never builds anything.

    Only prepare may change the task: task construction must happen before the
    task's own forks, and a push that silently built a default-config task would
    also be a push that silently ignored the operator's overrides.

    Normally unreachable -- run_job's filter cross-check fires first and says more.
    Reachable in principle after a restart whose re-prime failed, which leaves the
    coordinator READY but unprimed while the front-end still holds PREPARED jobs
    that /push accepts. An explicit error rather than an AttributeError on None.
    """
    if _TASK is None:
        raise RuntimeError(
            "no task configured: /prepare has not run on this coordinator since it "
            "started (or its last prepare failed)"
        )
    return _UNIVERSE, _TASK


def task_config_dump() -> str:
    """The live task's full config as loadable Python. Served by GET /config."""
    return _TASK_DUMP


def _prepare_key(command: dict) -> PrepareKey:
    """The composite cache key for one /prepare command.

    The refcat component is the *shard-id set*, not the raw boresight, so a
    dither within one pointing (same set) hits the cache -- matching
    RefCatStore's own reuse guard, which is keyed the same way.

    `physical_filter` and `calib_time` are subscripted, not `.get`: a caller that
    still sends the old `band` field, or no time at all, fails here loudly rather
    than keying the cache on None and only failing later, on a butler lookup for
    physical_filter None or on one that quietly excludes every calibration
    collection.
    """
    task_key = override_key(command.get("config_overrides"))
    refcat_key = frozenset(
        refcat_store.shard_ids_for_pointing(command["boresight_ra"], command["boresight_dec"])
    )
    return PrepareKey(
        task_key, command["physical_filter"], refcat_key, command["calib_time"]
    )


def _ensure_detector_calibs(
    ids: "CalibIds", refs: butler_inputs.CalibRefs
) -> tuple["DetectorCalibs", bool, float]:
    """Get-or-build the filter-independent calibs for `ids`, with whether they
    were reused and the seconds spent building.

    One slot, keyed on the dataset ids this half resolved to -- i.e. an LRU of
    size 1. A recertification changes the id set and replaces the slot; nothing
    else does, so in practice this loads once per process. The slot is the small
    half by memory and the one that is identical across filters, so a second
    slot would buy nothing a first does not.

    Assignment happens only after the load returns, so a failed load leaves the
    previous entry cached and the next prepare retries rather than serving a
    half-built set."""
    global _DETECTOR_CALIB_CACHE
    if _DETECTOR_CALIB_CACHE is not None and _DETECTOR_CALIB_CACHE[0] == ids.detector:
        return _DETECTOR_CALIB_CACHE[1], True, 0.0

    t0 = time.monotonic()
    detector = _build_detector_calibs(refs.detector)
    elapsed_s = time.monotonic() - t0
    if _DETECTOR_CALIB_CACHE is not None:
        _log.info("calib-cache: detector-half identity changed, replacing the slot")
    _DETECTOR_CALIB_CACHE = (ids.detector, detector)
    return detector, False, elapsed_s


def _ensure_filter_calibs(
    ids: "CalibIds", refs: butler_inputs.CalibRefs, physical_filter: str
) -> tuple["FilterCalibs", bool, float]:
    """Get-or-build the filter-dependent calibs for `ids`, with whether they
    were reused and the seconds spent building.

    Keyed on the dataset ids this half resolved to, not on the filter string.

    Evicts past CALIB_CACHE_CAP, oldest first. Insertion happens only after the
    load returns, so a failed load leaves the previous filters cached."""
    filtered = _FILTER_CALIB_CACHE.get(ids.filtered)
    if filtered is not None:
        _FILTER_CALIB_CACHE.move_to_end(ids.filtered)
        return filtered, True, 0.0

    t0 = time.monotonic()
    filtered = _build_filter_calibs(refs.filtered, physical_filter)
    elapsed_s = time.monotonic() - t0
    _FILTER_CALIB_CACHE[ids.filtered] = filtered
    while len(_FILTER_CALIB_CACHE) > CALIB_CACHE_CAP:
        evicted, _ = _FILTER_CALIB_CACHE.popitem(last=False)
        _log.info(
            "calib-cache: evicted filter-half %r (cap=%d, now holding %d)",
            evicted, CALIB_CACHE_CAP, len(_FILTER_CALIB_CACHE),
        )
    return filtered, False, elapsed_s


def _ensure_calib(command: dict) -> tuple["CalibSet", dict]:
    """Get-or-build both calib halves for one /prepare command and compose the
    CalibSet view over them, reporting the pair in a shared timing shape so a
    reused calib is described with its real counts rather than zeroed
    placeholders.

    Resolution runs on every call, before either cache is consulted, because it
    is what *produces* the cache keys: asking the butler which datasets this
    command means is the only way to know whether what is cached still answers
    it. It is deliberately cheap and reads no pixels, so a hit pays the question
    and not the answer.

    `elapsed_s` sums only what was actually built, and `reused` means *nothing*
    was: the per-half flags are what distinguish "a filter change reloaded the
    flats" from "a cold start reloaded everything".
    """
    physical_filter = command["physical_filter"]

    t0 = time.monotonic()
    refs = butler_inputs.resolve_calibs(physical_filter, command["calib_time"])
    ids = CalibIds.of(refs)
    resolve_s = time.monotonic() - t0

    detector, detector_reused, detector_s = _ensure_detector_calibs(ids, refs)
    filtered, filter_reused, filter_s = _ensure_filter_calibs(ids, refs, physical_filter)
    calib = CalibSet(detector=detector, filtered=filtered)
    return calib, {
        "reused": detector_reused and filter_reused,
        "detector_reused": detector_reused,
        "filter_reused": filter_reused,
        "elapsed_s": detector_s + filter_s,
        "resolve_s": resolve_s,
        "n_detectors": len(calib.detector_ids),
        "n_intrinsic_zernikes": len(calib.intrinsic_zernikes_by_name),
        "physical_filter": calib.physical_filter,
        "calib_time": command["calib_time"],
    }


def _activate_entry(entry: "PreparedEntry", command: dict) -> dict:
    """Make `entry` the one run_job/build_quantum_context see, and return the
    calib timings for it.

    The single place that touches the mirror globals, so every path that
    switches the live config -- a fresh prepare, a cache-hit prepare, or a
    push-time reload -- goes through here and cannot leave them half-updated.
    It is also the only caller of `_ensure_calib`, so one prepare resolves the
    calibs exactly once: resolution is a round trip to the registry, and doing
    it both here and in `ensure_prepared` would double every prepare's registry
    traffic to reach the same answer.

    `command` is the prepare command this activation is for -- the live one on a
    prepare, or the entry's original on a push-time reload. Which it is does not
    change the calibs: the key pins `physical_filter` and `calib_time`, and those
    are the only two fields the calibs depend on.
    """
    global _ACTIVE_KEY, _TASK, _TASK_DUMP, _REFCAT_STORE
    calib, calib_timing = _ensure_calib(command)
    _ACTIVE_KEY = entry.key
    _TASK = entry.task
    _TASK_DUMP = entry.task_dump
    _CALIB_STORE.clear()
    _CALIB_STORE["physical_filter"] = calib.physical_filter
    _CALIB_STORE["calib"] = calib
    _REFCAT_STORE = entry.refcat_store
    return calib_timing


def _evict_lru() -> None:
    """Drop cache entries beyond PREPARED_CACHE_CAP, oldest (least-recently
    touched) first. `_PREPARE_COMMANDS` is deliberately not pruned here -- see
    its own docstring."""
    while len(_PREPARED_CACHE) > PREPARED_CACHE_CAP:
        evicted_key, _ = _PREPARED_CACHE.popitem(last=False)
        _log.info(
            "prepared-cache: evicted %r (cap=%d, now holding %d)",
            evicted_key, PREPARED_CACHE_CAP, len(_PREPARED_CACHE),
        )


def _build_entry(key: "PrepareKey", command: dict) -> tuple["PreparedEntry", dict]:
    """Build a fresh PreparedEntry for `key` from `command`'s args.

    Used both for a cold /prepare and for a push-time reload of an evicted
    entry -- the two are the same operation, just triggered differently.
    """
    spec = command.get("config_overrides")

    t0 = time.monotonic()
    task, task_dump = build_task(spec)
    task_timing = {
        "reused": False,
        "elapsed_s": time.monotonic() - t0,
        "n_overrides": len(key.task),
    }

    # Pay the pyarrow init here, not on push.
    _warm_up_parquet()
    # The only place an unset DONUT_SERVER_STAMP_DIR can be reported to a client:
    # the write itself happens after the push reply, where a raise reaches nobody.
    os.makedirs(stamp_dir(), exist_ok=True)

    _check_refcat_config(task)
    store = refcat_store.RefCatStore(task.config.connections.refCat)
    refcat_timing = store.ensure(command["boresight_ra"], command["boresight_dec"])

    entry = PreparedEntry(key=key, task=task, task_dump=task_dump, refcat_store=store)
    return entry, {"task": task_timing, "refcat": refcat_timing}


def ensure_prepared(command: dict) -> dict:
    """Get-or-build the PreparedEntry for one /prepare command, activate it,
    and return its key plus prepare timings shaped like today's response.

    On a cache hit, `RefCatStore.ensure` is still called (against the possibly
    slightly-different boresight this call carries) so the response always
    reports the current pointing and stays cheap on the reused path -- same
    behaviour as the old singleton `_REFCAT_STORE.ensure` reuse guard.
    """
    global _UNIVERSE
    if _UNIVERSE is None:
        _UNIVERSE = DimensionUniverse()

    key = _prepare_key(command)
    entry = _PREPARED_CACHE.get(key)

    if entry is None:
        entry, timings = _build_entry(key, command)
        _PREPARED_CACHE[key] = entry
        _PREPARE_COMMANDS[key] = dict(command)
        _evict_lru()
    else:
        _PREPARED_CACHE.move_to_end(key)
        timings = {
            "task": {"reused": True, "elapsed_s": 0.0, "n_overrides": len(key.task)},
            "refcat": entry.refcat_store.ensure(command["boresight_ra"], command["boresight_dec"]),
        }

    timings["calib"] = _activate_entry(entry, command)
    return {"key": key, "timings": timings}


def ensure_prepared_for_push(key) -> "PreparedEntry":
    """The PreparedEntry for `key`, for the push path. Reloads it from its
    original prepare command if it was evicted since, rather than silently
    running whatever entry happens to be active -- the exact hazard this cache
    replaced. Moves the entry to MRU either way, so an active job's config is
    not evicted out from under a straggling push.

    `key` may arrive as a plain tuple -- the dispatcher rebuilds it from what
    crossed the Pipe -- so it is coerced back to a PrepareKey. It would hash and
    compare equal either way, but a rebuild on the evicted path reads the key by
    name, and a bare tuple would only fail there: the rarest path, and the one
    whose whole job is not to run under the wrong config.
    """
    key = PrepareKey(*key)
    # Looked up before the cache, and required either way: activation resolves
    # the calibs against the command this entry was prepared with, which is the
    # whole point on this path -- a push must not pick up a later prepare's
    # calibs any more than it picks up its task.
    command = _PREPARE_COMMANDS.get(key)
    if command is None:
        raise RuntimeError(
            f"no prepared config found for key {key!r}: it was never prepared on "
            "this coordinator (or the coordinator has restarted since)"
        )

    entry = _PREPARED_CACHE.get(key)
    if entry is not None:
        _PREPARED_CACHE.move_to_end(key)
        _activate_entry(entry, command)
        return entry

    _log.info("prepared-cache: reloading evicted entry for push, key=%r", key)
    entry, _ = _build_entry(key, command)
    _PREPARED_CACHE[key] = entry
    _evict_lru()
    _activate_entry(entry, command)
    return entry


def _warm_up_parquet() -> None:
    """First astropy_to_arrow() call costs ~400 ms of pyarrow init; the rest are
    ~23 ms. Pay it at prepare time, which is where raw-independent precompute
    belongs, rather than on the first push."""
    from astropy.table import Table

    astropy_to_arrow(Table({"a": [[0.0, 1.0]]}))


def to_parquet(table) -> bytes:
    """Serialize a result table the same way a real Butler would.

    Uses daf_butler's own ArrowAstropy conversion, so the bytes match what
    `butler.put` of a `donutBlitzCornerResults` dataset writes -- including the
    multidimensional Zernike columns and per-column units.
    """
    buf = io.BytesIO()
    pyarrow.parquet.write_table(astropy_to_arrow(table), buf)
    return buf.getvalue()


def write_stamp_table(job_id: str, table) -> str:
    """Write the image-bearing table to stamp_dir(), atomically. Returns the path.

    Via a temp file plus os.replace, so the visible path only ever names a
    complete file. The front-end serves it with no completion signal from this
    process, and nothing here can tell it a write was cut short: /admin/restart
    SIGKILLs this process, and by then the job is already DONE as far as the
    front-end and the client are concerned. Hence the rule that existence means
    completeness. An interrupted write leaves an inert .tmp instead.
    """
    # No makedirs here: _build_entry already created the directory, and a push
    # cannot reach this without a prepare having succeeded first.
    return _write_parquet(os.path.join(stamp_dir(), f"{job_id}.parquet"), table)


def _write_parquet(final: str, table) -> str:
    """Serialize `table` to `final` atomically. Returns the path.

    The tmp-plus-replace half of write_stamp_table, factored out because the
    selection tables are written on the same terms and the atomicity is the whole
    contract -- see write_stamp_table on why existence must mean completeness.
    """
    tmp = f"{final}.tmp"
    payload = to_parquet(table)
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    return final


# The deferred selection tables, as {connection name: filename suffix}. Separate
# files rather than one, because DonutBlitzPlotTask.run takes them as two
# independent optional arguments and either can legitimately be missing.
PLOT_TABLES = {
    "detectorImages": "detector_images",
    "selectionOverlays": "selection_overlays",
}


def plotting_enabled() -> bool:
    """Whether anything will ever read the deferred selection tables.

    These exist solely for the focal-plane plot, and `detectorImages` is the
    largest file this service writes -- 34.7 MB a job, measured, against 18.4 MB
    for the stamps. Writing it under `--num-plot-flights 0` would be ~4 GB/hour of
    pure waste, so the same variable the front-end sizes its pool from is read
    here to skip it.

    Read per call rather than at import for the same reason as the data
    directories: no import-time environment capture. Unparseable or absent means
    enabled, matching server.num_plot_flights' own default of 1.
    """
    try:
        return int(os.environ.get("DONUT_SERVER_NUM_PLOT_FLIGHTS", "1")) > 0
    except ValueError:
        return True


def selection_path(job_id: str, kind: str, directory: str | None = None) -> str:
    """Where one deferred selection table for `job_id` lives.

    `kind` is a PLOT_TABLES value. `directory` defaults to stamp_dir(); the plot
    flight passes it explicitly so a single resolve serves a whole job.
    """
    return os.path.join(directory or stamp_dir(), f"{job_id}.{kind}.parquet")


def job_log_path(job_id: str, directory: str | None = None) -> str:
    """Where `job_id`'s own log lives; see `job_log`."""
    return os.path.join(directory or stamp_dir(), f"{job_id}.log.json")


def plot_dir(job_id: str, directory: str | None = None) -> str:
    """Where `job_id`'s rendered PNGs live.

    One directory per job rather than a flat tree with composite filenames: a job
    has six files, and `rm -rf` of one job's plots should not need a glob. The
    front-end computes this same path from the environment -- see
    server._plot_path, and the rule there that the variable, not this function,
    is the shared contract.
    """
    return os.path.join(directory or stamp_dir(), "plots", job_id)


@dataclass
class DetectorCalibs:
    """The calibs dimensioned by (instrument, detector) alone, keyed by name.

    Nothing in /prepare selects these, so they are loaded once and kept -- see
    `_DETECTOR_CALIB_CACHE`. `build_quantum_context` puts exactly these three on
    `detector_did`, which is where the split line comes from.
    """

    detector_ids: list
    ptc_by_name: dict
    linearizer_by_name: dict
    crosstalk_by_name: dict


@dataclass
class FilterCalibs:
    """The calibs that also carry physical_filter, keyed by detector name.

    physical_filter rather than band because that is what actually selected the
    flats -- band is a 6-valued coarsening of it, so two filters sharing a band
    (an `r_57` -> `r_03` swap) would be indistinguishable. `build_quantum_context`
    reads both labels off the exposure's FilterLabel, so there is no band field
    here to keep consistent with anything.

    intrinsic_zernikes_by_name is partial: a detector with no such dataset
    simply has no entry (mirrors the real Butler connection's minimum=0).
    """

    physical_filter: str
    flat_by_name: dict
    intrinsic_zernikes_by_name: dict


class CalibSet(NamedTuple):
    """The two calib halves presented as the one flat object readers expect.

    A view, not a container: it owns nothing and copies nothing, so composing a
    fresh one per activation is free and `CALIB_CACHE_CAP` keeps bounding real
    calib RSS through `_FILTER_CALIB_CACHE` alone. The forwarding properties
    exist so `build_quantum_context` and `run_job` keep reading
    `calib.ptc_by_name` / `calib.flat_by_name` across the split.
    """

    detector: DetectorCalibs
    filtered: FilterCalibs

    @property
    def physical_filter(self) -> str:
        return self.filtered.physical_filter

    @property
    def detector_ids(self) -> list:
        return self.detector.detector_ids

    @property
    def ptc_by_name(self) -> dict:
        return self.detector.ptc_by_name

    @property
    def linearizer_by_name(self) -> dict:
        return self.detector.linearizer_by_name

    @property
    def crosstalk_by_name(self) -> dict:
        return self.detector.crosstalk_by_name

    @property
    def flat_by_name(self) -> dict:
        return self.filtered.flat_by_name

    @property
    def intrinsic_zernikes_by_name(self) -> dict:
        return self.filtered.intrinsic_zernikes_by_name


def _build_detector_calibs(refs: tuple[butler_inputs.CalibRef, ...]) -> DetectorCalibs:
    """Load the filter-independent calibs for already-resolved refs. Always
    builds -- `_ensure_detector_calibs` is where reuse is decided and where the
    load is timed, so this need not guard or time itself."""
    by_type = butler_inputs.get_calibs(refs)
    return DetectorCalibs(
        detector_ids=sorted(butler_inputs.CORNER_DETECTORS),
        ptc_by_name=by_type["ptc"],
        linearizer_by_name=by_type["linearizer"],
        crosstalk_by_name=by_type["crosstalk"],
    )


def _build_filter_calibs(
    refs: tuple[butler_inputs.CalibRef, ...], physical_filter: str
) -> FilterCalibs:
    """Load the filter-dependent calibs for already-resolved refs. Always builds,
    as `_build_detector_calibs` does."""
    by_type = butler_inputs.get_calibs(refs)
    return FilterCalibs(
        physical_filter=physical_filter,
        flat_by_name=by_type["flat"],
        intrinsic_zernikes_by_name=by_type.get("intrinsicZernikes", {}),
    )


class CalibIds(NamedTuple):
    """What identifies each calib half: the dataset ids it resolved to.

    This is the cache key for both halves, and it is the butler's answer rather
    than anything derived from the /prepare command: a recertification can
    change which datasets a given (filter, time) resolves to without the filter
    changing at all, so keying on the filter string would serve stale calibs
    indefinitely. Comparing identities *is* the staleness check, which is why
    nothing needs a separate is-stale call.
    """

    detector: frozenset
    filtered: frozenset

    @classmethod
    def of(cls, refs: butler_inputs.CalibRefs) -> "CalibIds":
        return cls(
            detector=frozenset(calib.ref.id for calib in refs.detector),
            filtered=frozenset(calib.ref.id for calib in refs.filtered),
        )


def reconstruct_exposures(layout: list) -> dict[str, Any]:
    """Rebuild one ExposureF per sensor, reading pixels in place out of the
    shared block. Keyed by detector name."""
    parts = {
        part.name: _SHM_VIEW[part.offset : part.offset + part.byte_count]
        for part in layout
    }
    try:
        return {
            sensor: exposure_codec.decode_exposure(img_blob, meta_blob)
            for sensor, (img_blob, meta_blob) in protocol.split_parts(parts).items()
        }
    finally:
        # Sub-views keep the block's buffer exported; release them so the block
        # can be closed cleanly at shutdown.
        for sub_view in parts.values():
            sub_view.release()


class ComponentReadingButler(InMemoryLimitedButler):
    """`InMemoryLimitedButler`, with the component reads its ``get`` drops.

    Upstream's ``get`` rebinds its ``ref`` argument to the *stored* composite
    ref before reading the component name off it, so every component read --
    a deferred handle's ``get(component="visitInfo")``, or a component ref --
    reaches the stored handle with no component and fails trying to coerce the
    whole ``ExposureF`` to the component's type.

    ts_wep's corner task reads two raw header components this way from
    DM-57486 on, through the deferred ``raws`` handles, and reads none before
    it.  This only intercepts a component read with no parameters, so for an
    older ts_wep it is never reached and behaves exactly as upstream; and it
    uses only public API -- the composite through the unmodified ``get``, then
    the component off that -- so it stays correct if pipe_base fixes the bug.

    It can go once pipe_base *is* fixed -- not when old ts_wep is dropped,
    since it is the new ts_wep that needs it.  A canary test flags the fix;
    see the TODO.md entry for that and the revert steps.
    """

    def get(
        self,
        ref: DatasetRef,
        /,
        *,
        parameters: dict[str, Any] | None = None,
        storageClass: StorageClass | str | None = None,
    ) -> Any:
        """Read ``ref``, extracting its component when it names one.

        Parameters
        ----------
        ref : `lsst.daf.butler.DatasetRef`
            The dataset, or a component of one, to read.
        parameters : `dict`, optional
            Read parameters.  A component read with parameters is left to
            upstream unchanged, since nothing here needs one.
        storageClass : `lsst.daf.butler.StorageClass` or `str`, optional
            Storage class to return the result as.

        Returns
        -------
        object
            The dataset or component, as a private copy.
        """
        if not ref.isComponent() or parameters:
            return super().get(ref, parameters=parameters, storageClass=storageClass)
        composite_ref = ref.makeCompositeRef()
        # Already a private copy: upstream copies on every get.
        composite = super().get(composite_ref)
        delegate = composite_ref.datasetType.storageClass.delegate()
        component = delegate.getComponent(composite, ref.datasetType.component())
        if storageClass is None:
            return component
        return_class = (
            self.storageClasses.getStorageClass(storageClass)
            if isinstance(storageClass, str)
            else storageClass
        )
        return return_class.coerce_type(component)


def build_quantum_context(
    exposures: dict[str, Any], calib: CalibSet, num_workers: int | None = None
) -> QuantumBundle:
    """Build the InMemoryLimitedButler / Quantum / in+out refs for one exposure.

    No Registry, SQLite or obs_lsst camera package is involved: the dimension
    universe, dataset types, data coordinates and quantum are all hand-built.
    The result is ready to hand straight to
    `DonutBlitzCornerTask.runQuantum()`.
    """
    universe, task = require_task()
    conns = task.config.connections.ConnectionsClass(config=task.config)
    input_names = list(conns.inputs) + list(conns.prerequisiteInputs)
    # Whichever of OUTPUT_NAMES this config actually declares. The connections
    # class `del`s detectorImages/selectionOverlays when doSelectionOutput is
    # False (donutBlitzCorner.py), so a `-c doSelectionOutput=False` run wires
    # cornerResults alone and simply produces no selection plot.
    out_names = [name for name in OUTPUT_NAMES if hasattr(conns, name)]

    dtypes = {}
    for name in input_names + out_names:
        conn = getattr(conns, name)
        dtypes[name] = DatasetType(
            conn.name,
            tuple(conn.dimensions),
            conn.storageClass,
            universe=universe,
            isCalibration=getattr(conn, "isCalibration", False),
        )

    missing = sorted(set(exposures) - set(calib.ptc_by_name))
    if missing:
        raise RuntimeError(f"no calibs loaded for detector(s): {missing}")

    visit_ids = {exp.getInfo().getVisitInfo().id for exp in exposures.values()}
    if len(visit_ids) != 1:
        raise RuntimeError(f"raws span multiple visits: {sorted(visit_ids)}")
    exposure_id = visit_ids.pop()

    sample = next(iter(exposures.values()))
    physical_filter = sample.getFilter().physicalLabel
    band = sample.getFilter().bandLabel
    metadata = sample.getMetadata()
    day_obs = int(metadata["DAYOBS"])
    group = str(metadata["GROUPID"])

    def data_id(name: str, **values):
        # Every key in the dataset type's dimensions must be supplied, implied
        # ones included -- `band` is implied by `physical_filter`, and omitting
        # it silently yields hasFull() == False, which later makes the task's
        # _exposure_group() blow up on dataId["group"].
        return DataCoordinate.standardize(values, dimensions=dtypes[name].dimensions)

    refs: dict[str, list] = {name: [] for name in input_names}
    payload: dict[Any, Any] = {}

    # Exact coverage check rather than an angular tolerance on the boresight: a
    # prepare/push pointing mismatch would otherwise degrade astrometry silently
    # instead of failing, the same failure mode the filter cross-check guards.
    uncovered = _REFCAT_STORE.uncovered(refcat_store.shard_ids_for_exposures(exposures))
    if uncovered:
        raise RuntimeError(
            f"refcat shards loaded at prepare do not cover these raws: missing "
            f"{refcat_store.LOAD_DIMENSION} shard(s) {sorted(uncovered)}. The "
            "boresight given to prepare does not match the raws."
        )

    for htm_index, catalog in _REFCAT_STORE.shards.items():
        ref = DatasetRef(
            dtypes["refCat"],
            refcat_store.htm_data_id(universe, htm_index),
            run=RUN,
        )
        refs["refCat"].append(ref)
        payload[ref] = catalog

    for det_name in sorted(exposures):
        exp = exposures[det_name]
        det_id = exp.getDetector().getId()
        exposure_did = data_id(
            "raws", instrument=INSTRUMENT, exposure=exposure_id, detector=det_id,
            day_obs=day_obs, group=group, physical_filter=physical_filter, band=band,
        )
        detector_did = data_id("ptc", instrument=INSTRUMENT, detector=det_id)
        filtered_did = data_id(
            "flat", instrument=INSTRUMENT, detector=det_id,
            physical_filter=physical_filter, band=band,
        )

        entries = [
            ("raws", exposure_did, exp),
            ("ptc", detector_did, calib.ptc_by_name[det_name]),
            ("linearizer", detector_did, calib.linearizer_by_name[det_name]),
            ("crosstalk", detector_did, calib.crosstalk_by_name[det_name]),
            ("flat", filtered_did, calib.flat_by_name[det_name]),
        ]
        # minimum=0 upstream: a detector with no intrinsicZernikes simply
        # contributes no ref.
        if det_name in calib.intrinsic_zernikes_by_name:
            entries.append(
                ("intrinsicZernikes", filtered_did, calib.intrinsic_zernikes_by_name[det_name])
            )

        for name, did, obj in entries:
            ref = DatasetRef(dtypes[name], did, run=RUN)
            refs[name].append(ref)
            payload[ref] = obj

    # All three visit-dimensioned outputs share one data id -- they are three
    # views of the same visit -- so it is standardized once against the first of
    # them and reused.
    visit_did = data_id(
        out_names[0], instrument=INSTRUMENT, visit=exposure_id, day_obs=day_obs,
        physical_filter=physical_filter, band=band,
    )
    out_refs = {
        name: DatasetRef(dtypes[name], visit_did, run=RUN) for name in out_names
    }

    # put() is a bare dict insert, so this is ~1 ms for the whole input set and
    # shares the CalibSet objects rather than copying them. The deep copy lands
    # on get() instead (copy=True is hardcoded in InMemoryLimitedButler.put),
    # which means a fork worker calling butlerQC.get() materializes its own
    # ~100 MB copy -- CoW buys nothing on that path.  ComponentReadingButler
    # rather than the upstream class: see its docstring.
    butler = ComponentReadingButler(universe, list(dtypes.values()))
    t0 = time.perf_counter()
    for ref, obj in payload.items():
        butler.put(obj, ref)
    put_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    quantum = Quantum(
        taskName=type(task).__name__,
        dataId=visit_did,
        # Every input/prerequisiteInput needs a key, present even when its list
        # is empty: omitting one makes buildDatasetRefs raise KeyError on its
        # dataset type name.
        inputs={dtypes[name]: refs[name] for name in input_names},
        outputs={dtypes[name]: [out_refs[name]] for name in out_names},
    )
    input_refs, output_refs = conns.buildDatasetRefs(quantum)
    refs_s = time.perf_counter() - t0

    butler_qc = QuantumContext(
        butler, quantum, resources=ExecutionResources(num_cores=num_workers or NUM_WORKERS)
    )

    timings = {
        "butler_put_s": put_s,
        "dataset_refs_s": refs_s,
        "quantum": {
            "visit": exposure_id,
            "exposure": exposure_id,
            "band": band,
            "physical_filter": physical_filter,
            "group": group,
            "n_raws": len(refs["raws"]),
            "n_refcat_shards": len(refs["refCat"]),
            "n_input_datasets": len(payload),
        },
    }
    return QuantumBundle(
        butler_qc=butler_qc,
        input_refs=input_refs,
        output_refs=output_refs,
        butler=butler,
        output_refs_by_name=out_refs,
        timings=timings,
    )


def _summarize(table) -> dict:
    """Small JSON-safe digest of the result table, for /status and /result."""
    det_names = [str(name) for name in table["det_name"]]
    per_detector: dict[str, int] = {}
    for name in det_names:
        per_detector[name] = per_detector.get(name, 0) + 1

    # Rows the task never grouped carry group_id "", which is not a group: it
    # would otherwise show up as one permanently-failed group and drag the
    # succeeded/total ratio to (n-1)/n on every job.
    groups: dict[Any, bool] = {}
    for group_id, success in zip(table["group_id"], table["group_fit_success"]):
        group_id = str(group_id)
        if not group_id.strip():
            continue
        groups[group_id] = bool(success)

    return {
        "n_rows": len(table),
        "n_detectors": len(per_detector),
        "rows_per_detector": dict(sorted(per_detector.items())),
        "n_groups": len(groups),
        "n_groups_succeeded": sum(groups.values()),
        "columns": list(table.colnames),
    }


def run_push(job_id: str, layout: list, num_workers: int | None = None) -> dict:
    """Rebuild the raws out of the shared block, then run the job.

    The `/push` half of the two ways pixels reach this process: a producer has
    already assembled them and streamed them into the shared block, so all that
    is left here is to rebuild one `ExposureF` per sensor around them.

    Reads straight out of the block, so there is no second copy of the ~308 MB
    payload to free afterwards -- the exposures themselves (~900 MB, since
    `ExposureF` allocates all three planes) are the only per-job bulk.
    """
    t0 = time.perf_counter()
    exposures = reconstruct_exposures(layout)
    decode_s = time.perf_counter() - t0

    result = run_job(job_id, exposures, num_workers)
    # Both reported by the caller rather than inside run_job, because the decode
    # is a cost of *this* path -- the ingest path has no decode step at all --
    # and because `coordinator_total_s` has always meant "everything this
    # process spent on the job", decode included. The dashboard charts the
    # phases against that total, so leaving decode out of it would make the
    # segments not sum to the whole.
    result["timings"]["decode_s"] = decode_s
    result["timings"]["coordinator_total_s"] += decode_s
    return result


def resolve_exposure(directory: str) -> dict:
    """Everything `/prepare` needs about an exposure, read from its headers.

    Header-only -- no pixel is opened -- and the reason a producer can be a thin
    notifier: `/prepare` wants a filter, a boresight and an epoch, and getting
    those out of a DAQ directory needs the stack. Measured at ~0.09 s here
    against ~3 s for a fresh process to import enough to do it itself.

    `boresight` and `calib_time` come off `resolve_exposure_dir`'s own
    header read, so this is the case `client.read_prepare_args` calls free: the
    fallback that opens a raw to find them cannot be reached from here.
    """
    source, imgtype = replay.resolve(
        directory, report=lambda line: _log.info("%s", line)
    )
    boresight_ra, boresight_dec = source.boresight or (None, None)
    return {
        "visit": source.visit,
        "physical_filter": source.physical_filter,
        "boresight_ra": boresight_ra,
        "boresight_dec": boresight_dec,
        "calib_time": source.calib_time,
        "imgtype": imgtype,
        "detectors": sorted(source.handles),
    }


def run_ingest(
    job_id: str,
    directory: str,
    num_workers: int | None = None,
    headers: dict | None = None,
) -> dict:
    """Read one exposure's DAQ files from disk, then run the job.

    The other way pixels reach this process, and the cheaper one: nothing is
    encoded, nothing crosses a socket, and the exposures handed to `run_job` are
    views onto the shared block the workers assembled into. Against the push
    path's producer-side encode plus `receive_s` plus `decode_s`, the whole of
    this is `ingest_s`.

    `run_job` is called *inside* the context manager because the exposures alias
    the block, which is unlinked on the way out -- so everything that reads a
    pixel has to happen first. `run_job` drops its own references before
    returning, and the table it hands to `_DEFERRED` holds no exposure.

    `headers` substitutes replay metadata, exactly as `resolve_exposure_dir`
    documents: detector identity still comes from the live file on disk, only
    the observation metadata is replaced. `None` means decide here, from the
    exposure's own `EMUIMAGE` cards -- the normal case, since the whole point
    of resolving here is that the producer does not have to.
    """
    t0 = time.perf_counter()
    if headers is None:
        # Logged, not discarded: these lines are the only place a replay
        # matched to the wrong original is visible, because every cross-check
        # downstream tests consistency rather than truth.
        headers = replay.substituted_headers(
            directory, report=lambda line: _log.info("job %s: %s", job_id, line)
        )
    source, imgtype = daq.resolve_exposure_dir(
        directory, override_headers=headers
    )
    resolve_s = time.perf_counter() - t0

    # Both halves run on the same number, resolved once here rather than each
    # applying its own default -- otherwise an unset `num_workers` means
    # NUM_WORKERS for the fit but one worker per sensor for the assembly, and
    # lowering DONUT_SERVER_NUM_WORKERS on a small host would not reach the
    # fork pool at all. Capped for the assembly because there are only ever
    # EXPECTED_SENSORS files to read, so more processes than that cannot help.
    workers = num_workers or NUM_WORKERS
    t0 = time.perf_counter()
    with daq.assembled_exposures(
        source, min(workers, daq.EXPECTED_SENSORS)
    ) as exposures:
        ingest_s = time.perf_counter() - t0
        result = run_job(job_id, exposures, workers)

    timings = result["timings"]
    timings["resolve_s"] = resolve_s
    timings["ingest_s"] = ingest_s
    # Same reasoning as run_push's: `coordinator_total_s` means everything this
    # process spent on the job, and the dashboard charts phases against it.
    timings["coordinator_total_s"] += resolve_s + ingest_s
    result["imgtype"] = imgtype
    result["visit"] = source.visit
    return result


def run_job(job_id: str, exposures: dict, num_workers: int | None = None) -> dict:
    """Build the butler around `exposures` and run the real task.

    `exposures` is `{detector_name: ExposureF}` -- keyed by name, because that is
    how `_CALIB_STORE`'s `*_by_name` dicts are indexed. Where they came from is
    deliberately not this function's business: `run_push` rebuilds them from the
    shared block a producer streamed into, and the ingest path assembles them
    from DAQ files on disk. Everything from the filter cross-check down is
    identical either way.
    """
    t_total = time.perf_counter()
    # The only delimiter between one job's log lines and the next's, since the
    # task's own logging knows nothing about jobs.
    _log.info("job %s: starting", job_id)

    # physicalLabel, not bandLabel: band is a 6-valued coarsening of the filter,
    # so comparing it only checks a projection of the key. Two filters sharing a
    # band would pass that check while paired with the wrong flat -- the exact
    # failure this guard exists to catch. This compares the literal string that
    # selected the flats.
    physical_filter = next(iter(exposures.values())).getFilter().physicalLabel
    prepared_filter = _CALIB_STORE.get("physical_filter")
    if prepared_filter != physical_filter:
        raise RuntimeError(
            f"raws are physical_filter {physical_filter!r} but prepare loaded "
            f"{prepared_filter!r} -- the flats would be wrong"
        )
    calib = _CALIB_STORE["calib"]

    bundle = build_quantum_context(exposures, calib, num_workers)
    _, task = require_task()
    # The quantum's data id, now that there is one, as `pipetask` labels it.
    # Set before runQuantum, so the fork workers inherit it.
    ButlerMDC.MDC("LABEL", f"{TASK_LABEL}:{bundle.output_refs_by_name['cornerResults'].dataId}")

    # The task forks its own cutout and WF-fit pools internally.
    #
    # There is deliberately no gc.freeze() here. It was standard practice in
    # this service's prototype, but measured against the real object graph it
    # changes neither CoW faults nor wall time (both within run-to-run noise):
    # freeze only stops the *collector* writing to gc headers, and these
    # short-lived numeric workers may never trigger a collection, while the
    # refcount writes that actually dirty pages are unaffected by it. It is also
    # actively dangerous -- frozen objects are permanently exempt from cyclic
    # collection, so a per-job freeze without a matching unfreeze stranded ~1,100
    # objects every job. Not worth keeping for no measured gain.
    t0 = time.perf_counter()
    task.runQuantum(bundle.butler_qc, bundle.input_refs, bundle.output_refs)
    run_quantum_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    full_table = bundle.butler.get(bundle.output_refs_by_name["cornerResults"])
    keep = [name for name in full_table.colnames if name not in IMAGE_COLUMNS]
    table = full_table[keep]
    parquet_bytes = to_parquet(table)
    serialize_s = time.perf_counter() - t0

    # The focal-plane selection plot's two inputs, read back the same way. Absent
    # when a `-c doSelectionOutput=False` run left those connections unwired, in
    # which case the plot flight draws the other two plots and skips this one --
    # which is exactly what DonutBlitzPlotTask.run does with them as None.
    #
    # Also skipped when no plot flight will ever read them. Gated *here* and not
    # only at the write, because the get() is what materializes ~35 MB and
    # _DEFERRED would then hold it for the whole inter-visit gap before
    # discarding it unwritten -- retaining exactly what the gate exists to avoid.
    selection = (
        {
            name: bundle.butler.get(ref)
            for name, ref in bundle.output_refs_by_name.items()
            if name != "cornerResults"
        }
        if plotting_enabled()
        else {}
    )

    # Summarize the slimmed table, so `columns` describes exactly what the
    # client receives.
    summary = _summarize(table)
    summary["deferred_columns"] = list(IMAGE_COLUMNS)
    summary["parquet_bytes"] = len(parquet_bytes)

    bundle_timings = bundle.timings
    quantum_info = bundle_timings.pop("quantum")

    # Hand the full table to coordinator_main, which picks it up *after* replying.
    # Anything done to it here would be on the critical path the client is blocked
    # on; everything it is needed for can wait ~20 s for the next exposure.
    _DEFERRED["job_id"] = job_id
    _DEFERRED["table"] = full_table
    _DEFERRED["selection"] = selection

    # Drop the local names, so that everything this job allocated is unreachable
    # the moment we return: the ~900 MB of exposures, and the butler holding
    # them. full_table is deliberately not among them -- dropping the local name
    # leaves _DEFERRED's ~21 MB reference, which is the point.
    #
    # The `gc.collect()` that used to follow is now in `_run_deferred`, i.e.
    # after the reply. It is cycle collection for memory nobody is waiting on,
    # and the client was blocked on every millisecond of it; at ~0.3 s that was
    # ~7% of a push. Making it unreachable is what matters here and is free.
    del bundle, full_table, table, exposures, selection

    return {
        "summary": summary,
        "quantum": quantum_info,
        "table_parquet": parquet_bytes,
        "timings": {
            **bundle_timings,
            "run_quantum_s": run_quantum_s,
            "serialize_s": serialize_s,
            "coordinator_total_s": time.perf_counter() - t_total,
        },
    }


def configure_logging() -> str:
    """Send the pipeline's log stream to a file, and return its path.

    Nothing else in this service configures logging, which is not a neutral
    default: with no handler anywhere, the stack's loggers fall back to
    `logging.lastResort` -- stderr, WARNING and above -- so every
    `self.log.info` the blitz task emits is discarded. That is the entire
    running commentary on a job (per-detector cutout timings, the WF dispatch
    line, the per-detector WCS refit summaries), and losing it leaves warnings
    and tracebacks as the only evidence a job ran at all.

    Three details here are load-bearing rather than cosmetic:

    - Level is set on the root logger, not on one named tree. The task's own
      `self.log` is named for the task (`donutBlitzCorner...`), while the
      helper modules use `logging.getLogger(__name__)` under `lsst.ts.wep.*`;
      the interesting lines span both namespaces.
    - `%(process)d` is in the format because the task forks 8 cutout and WF
      workers which inherit this handler across the fork and write to the same
      file. Without the pid, interleaved lines cannot be attributed.
    - The handler is attached before any fork, and `StreamHandler.emit`
      flushes after every record. Between records the handler's buffer is
      therefore empty, so a child forked between two records inherits nothing
      to flush twice, and each record reaches the append-mode fd as a single
      atomic write instead of interleaving mid-line with a sibling's.
    """
    path = logtail.log_path()
    handler = logging.FileHandler(path, mode="a")
    # UTC with the date and milliseconds, e.g. 2026-12-14T19:13:00.644Z, so a
    # line can be set against the camera's own clock. No datefmt: the
    # millisecond format is only applied when there is none.
    formatter = logging.Formatter(
        "%(asctime)s pid=%(process)-6d %(levelname)-7s %(name)s: %(message)s"
    )
    formatter.converter = time.gmtime
    formatter.default_time_format = "%Y-%m-%dT%H:%M:%S"
    formatter.default_msec_format = "%s.%03dZ"
    handler.setFormatter(formatter)
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    _install_mdc()
    return path


# The label `pipetask` would give this task, and so the dataset type its log
# would be stored as (`donutBlitzCorner_log`).
TASK_LABEL = DonutBlitzCornerTask._DefaultName

_MDC_INSTALLED = False


def _install_mdc() -> None:
    """Have every log record carry the butler's MDC, as `pipetask` does.

    Guarded because the installer is not idempotent: each call wraps whatever
    factory is current, so a second call would wrap the first.
    """
    global _MDC_INSTALLED
    if not _MDC_INSTALLED:
        ButlerMDC.add_mdc_log_record_factory()
        _MDC_INSTALLED = True


@contextmanager
def job_log(job_id: str) -> Iterator[None]:
    """Capture one job's log records to `job_log_path(job_id)`.

    The format is `pipetask`'s streaming one: a `JsonLogFormatter` record per
    line, which `lsst.daf.butler.ButlerLogRecords.from_file` reads, and which a
    butler could ingest as this task's `_log` dataset. With `pipetask`'s MDC
    too: `RUN`, and a `LABEL` that `run_job` extends with the visit once it is
    known. Each record's `asctime` is UTC to the microsecond.

    A file handler rather than an in-memory one, because most of a job's log
    comes from the task's fork workers, which a handler in this process never
    sees: a worker inherits this handler across the fork and appends to the
    same file, for the reasons `configure_logging` gives. `pipetask` streams
    for the same reason.

    Written as `.tmp` and renamed on the way out, so the final name only ever
    names a whole job's log. A coordinator killed mid-job leaves the `.tmp`,
    which is then the one record of what it was doing.

    A failure is logged here, with its traceback, because the command loop
    only reports it to the front-end: otherwise the one log that should
    explain a failed job would not mention it. A log that cannot be opened
    costs the job its log, never the job itself.
    """
    _install_mdc()
    final = job_log_path(job_id)
    tmp = final + ".tmp"
    root = logging.getLogger()
    try:
        handler = logging.FileHandler(tmp, mode="a")
    except OSError:
        _log.exception("job %s: cannot open its log at %s; running without", job_id, tmp)
        yield
        return
    handler.setFormatter(JsonLogFormatter())
    root.addHandler(handler)
    try:
        with ButlerMDC.set_mdc({"LABEL": TASK_LABEL, "RUN": RUN}):
            try:
                yield
            except Exception:
                _log.exception("job %s: failed", job_id)
                raise
    finally:
        root.removeHandler(handler)
        handler.close()
        try:
            os.replace(tmp, final)
        except OSError:
            _log.exception("job %s: could not finish its log at %s", job_id, final)


def _run_deferred() -> None:
    """Do the finished job's non-urgent work, then drop the table.

    Called by coordinator_main *after* the push reply is on the wire, so none of
    this is on the latency path the client sees. It does delay the next command,
    since the loop is serial and does not return to recv() until this finishes --
    at ~0.1 s against a ~30 s cadence that is noise, and there is deliberately no
    command timeout on the front-end to misread it as a hang.

    Every failure is logged and swallowed. Raising is not an option that leads
    anywhere useful: the client already holds a 200 for this job, and letting the
    exception escape would kill the coordinator over stamps that nobody is
    blocked on. An unset output directory is caught at prepare time instead,
    where it can still reach a client.
    """
    table = _DEFERRED.pop("table", None)
    job_id = _DEFERRED.pop("job_id", None)
    selection = _DEFERRED.pop("selection", None) or {}

    # First, before the writes below: the job's ~900 MB is unreachable but not
    # yet freed, and the writes materialize tens of MB of parquet. Collecting
    # first means they allocate against a reclaimed heap, so peak RSS stays what
    # it was when this ran inside `run_job` -- the point of the move was to get
    # it off the reply path, not to overlap it with the writes.
    #
    # Also runs on the failure path, where `table` is None: the exception that
    # got us there holds a traceback, and so the whole job's frames, in a cycle
    # only the collector breaks.
    _collect_last_job()

    if table is None:
        return
    try:
        t0 = time.perf_counter()
        path = write_stamp_table(job_id, table)
        _log.info(
            "job %s: wrote %s (%.1f MB) in %.3fs",
            job_id, path, os.path.getsize(path) / 1e6, time.perf_counter() - t0,
        )
    except Exception:
        # exc_info, because this is the only record that will ever exist of it.
        _log.exception("job %s: deferred image write failed", job_id)

    # A separate try, so a failed stamp write does not cost the selection tables
    # or vice versa: they feed different consumers (a client's --images against
    # the focal-plane plot) and neither is worth the other.
    #
    # `selection` is already empty when plotting is off -- run_job never fetches
    # the tables -- so this loop simply finds nothing rather than needing its own
    # gate. That is the difference between ~75 MB and ~29 MB a job.
    for name, kind in PLOT_TABLES.items():
        subtable = selection.get(name)
        if subtable is None:
            continue
        try:
            t0 = time.perf_counter()
            path = _write_parquet(selection_path(job_id, kind), subtable)
            _log.info(
                "job %s: wrote %s (%.1f MB) in %.3fs",
                job_id, path, os.path.getsize(path) / 1e6, time.perf_counter() - t0,
            )
        except Exception:
            _log.exception("job %s: deferred %s write failed", job_id, kind)

    # Explicit, so the ~38 MB goes now rather than on the next job's dict
    # assignment -- which would otherwise hold two jobs' tables at once.
    del table, selection
    _DEFERRED.clear()


def _collect_last_job() -> None:
    """Reclaim the finished job's cycles, off the latency path.

    `run_job` makes its ~900 MB of exposures unreachable before it returns, but
    unreachable is not the same as freed when the graph has cycles -- the butler,
    the quantum context and the exposures reference each other, so the collector
    is what actually hands the pages back. Running it here rather than inside
    `run_job` is worth ~0.3 s of a push, which the client was previously blocked
    on for memory it does not care about.

    Still explicit rather than left to the automatic collector: the pages should
    be gone well before the next exposure, and this is the one moment in the
    cycle when nothing is waiting. Measured at ~0.3 s against a ~30 s cadence.

    There is deliberately no gc.freeze() alongside it -- see the note in
    `run_job` for why that was tried and removed.
    """
    t0 = time.perf_counter()
    collected = gc.collect()
    _log.info(
        "collected %d objects in %.3fs (after the reply)",
        collected, time.perf_counter() - t0,
    )


# ------------------------------------------------------------------ plot flights

# The three figures DonutBlitzPlotTask.run returns, as {Struct attribute: our
# file stem}. The stems are the names the HTTP routes expose, so they are also
# the whitelist the front-end validates a requested name against -- see
# server.PLOT_NAMES, which must stay in step with this.
PLOT_FIGURES = {
    "donutDiagPlot": "donut",
    "wfDiagPlot": "wavefront",
    "selectionDiagPlot": "selection",
}

# Long edge of the thumbnail, in pixels. The full-res figures are 10-20 Mpx at
# the task's own dpi=200-300, which is 3.5-7.2 MB each (measured) -- far too much
# for three inline <img>s on a page an operator opens casually. 1200 is wide
# enough to read the layout and pick the plot you actually want.
#
# Note the thumbnails are not the cheap half: savefig re-rasterizes every artist
# at each dpi, so the six writes measured ~10 s against ~5 s to build the figures.
# Halving THUMB_PX would barely help; dropping thumbnails entirely is what would,
# at the cost of making the results page fetch ~18 MB to show three images.
THUMB_PX = 1200

# How long render_plots waits for the coordinator's deferred tables to appear.
#
# Not a guess at a filesystem: it closes a real race. The front-end enqueues a
# job the moment the push reply lands, and the coordinator writes these tables
# *after* that reply -- so a free plot flight can arrive first. The write itself
# is ~0.5 s for both tables, but it queues behind nothing and starts immediately,
# so anything beyond a couple of seconds means it failed rather than that it is
# slow. Generous regardless, because waiting costs only this flight's own time.
TABLE_WAIT_S = 30.0


def _await_table(path: str, timeout: float = TABLE_WAIT_S) -> bool:
    """Wait for `path` to exist. True if it appeared, False on timeout.

    Polled rather than watched: inotify would need a Linux-only dependency to
    save a handful of 50 ms sleeps on a path that is almost always already there.
    Existence is sufficient because every writer here is tmp-plus-replace, so a
    visible path is a complete file (see write_stamp_table).
    """
    deadline = time.monotonic() + timeout
    while True:
        if os.path.exists(path):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _figure_dpi_for_width(fig, px: int) -> float:
    """The dpi that renders `fig` `px` wide. Width, not height: all three plots
    are wider than they are tall, or square."""
    width_in = fig.get_size_inches()[0]
    return max(1.0, px / width_in)


def render_plots(job_id: str, directory: str | None = None) -> dict:
    """Draw `job_id`'s diagnostic figures from its deferred tables on disk.

    The whole point of the plot flights: ~17 s of matplotlib that must not happen
    anywhere near the push path. Reads the tables back rather than receiving them
    over a Pipe, because the coordinator has already written them for its own
    reasons and a backlog of job ids therefore costs no memory.

    A missing stamp table is an error -- the caller asked for a job whose results
    were never written, or were deleted. A missing *selection* table is not: it is
    what a `-c doSelectionOutput=False` run leaves behind, and `run` takes those
    two as optional precisely so the other two plots still draw.

    Returns a digest for the log and the reply: which figures were written, and
    what each cost.
    """
    directory = directory or stamp_dir()
    stamps = os.path.join(directory, f"{job_id}.parquet")
    t0 = time.perf_counter()
    if not _await_table(stamps):
        raise FileNotFoundError(
            f"no result table for job {job_id} at {stamps} after "
            f"{TABLE_WAIT_S:.0f}s; it was never written or has been deleted, and "
            "the plots cannot be drawn without it"
        )

    catalog = arrow_to_astropy(pyarrow.parquet.read_table(stamps))
    # Waited for too, but not required: both tables are written in the same
    # deferred step as the stamps, so by the time that one exists these either
    # exist or were never going to (a `-c doSelectionOutput=False` run). The wait
    # is therefore short -- it only has to cover the gap between the three
    # writes, not the gap since the push.
    optional = {}
    for name, kind in PLOT_TABLES.items():
        path = selection_path(job_id, kind, directory)
        found = _await_table(path, timeout=1.0)
        optional[name] = (
            arrow_to_astropy(pyarrow.parquet.read_table(path)) if found else None
        )
    read_s = time.perf_counter() - t0

    # A bare task, not the corner task's `plot` subtask: this process never builds
    # a DonutBlitzCornerTask, and the plot task's config carries nothing the
    # corner config would have set. Rebuilt per job rather than held, since it is
    # cheap next to 17 s of drawing and keeps this function stateless.
    task = DonutBlitzPlotTask(config=DonutBlitzPlotConfig())

    t0 = time.perf_counter()
    plots = task.run(
        catalog,
        detector_images=optional["detectorImages"],
        selection_overlays=optional["selectionOverlays"],
    )
    draw_s = time.perf_counter() - t0

    target = plot_dir(job_id, directory)
    os.makedirs(target, exist_ok=True)

    t0 = time.perf_counter()
    written = {}
    for attr, stem in PLOT_FIGURES.items():
        figure = getattr(plots, attr, None)
        # None where that plot had nothing to draw -- an ordinary outcome per
        # putPlots, not a failure. The manifest simply reports it absent.
        if figure is None:
            continue
        sizes = {}
        for suffix, dpi in (
            ("full", None),
            ("thumb", _figure_dpi_for_width(figure, THUMB_PX)),
        ):
            path = os.path.join(target, f"{stem}.{suffix}.png")
            tmp = f"{path}.tmp"
            # dpi=None means "the figure's own", which is the task's deliberate
            # 200 or 300 -- savefig's default would silently override it.
            figure.savefig(tmp, format="png", dpi=dpi or figure.get_dpi())
            os.replace(tmp, path)
            sizes[suffix] = os.path.getsize(path)
        written[stem] = sizes
    write_s = time.perf_counter() - t0

    _log.info(
        "job %s: drew %d plot(s) %s -- read %.3fs draw %.3fs write %.3fs",
        job_id, len(written), ",".join(sorted(written)), read_s, draw_s, write_s,
    )
    return {
        "job_id": job_id,
        "written": written,
        "skipped": sorted(set(PLOT_FIGURES.values()) - set(written)),
        "timings": {"read_s": read_s, "draw_s": draw_s, "write_s": write_s},
    }


def plot_flight_main(conn) -> None:
    """Serial command loop for a plot flight. Sibling of `coordinator_main`.

    Deliberately a separate process family rather than more work in the
    coordinator: drawing measured ~17 s, and `_run_deferred` runs inside the
    coordinator's serial loop, which does not return to `recv()` until it
    finishes -- so doing this there would delay the *next* visit's prepare by 17 s.

    Takes no shared-memory name: raw pixels never come here. The tables it needs
    are already on disk, which is also what lets the front-end's queue hold job
    ids instead of payloads.

    Unlike the coordinator this has no `prepare`, no calib or refcat caches, and
    no task to prime -- so there is no fatal-config handshake either. The hello is
    sent as soon as the imports are done, which is the only startup cost it has.
    """
    # Same reason as the coordinator: matplotlib does not fork, but a wedged plot
    # flight must still be reapable as a group, and server._signal_child tries
    # killpg first for every child it owns.
    try:
        os.setpgid(0, 0)
    except OSError:
        pass

    assert threading.active_count() == 1, "plot flight must be single-threaded at fork time"
    clamp_threads.assert_clamped("coordinator")

    conn.send({"ok": True, "event": "hello", "pid": os.getpid()})

    # After the hello, for the same reason as the coordinator: a startup failure
    # above belongs on the inherited stderr, not in a file nobody is tailing yet.
    log_path = configure_logging()
    _log.info("plot flight ready, pid %d, logging to %s", os.getpid(), log_path)

    while True:
        try:
            command = conn.recv()
        except EOFError:
            break

        cmd = command.get("cmd")
        if cmd == "shutdown":
            conn.send({"ok": True})
            break
        elif cmd == "plot":
            job_id = command.get("job_id")
            try:
                conn.send({"ok": True, "result": render_plots(job_id)})
            except Exception as exc:
                # Reported, never raised: a figure that cannot be drawn must not
                # cost the flight its process, since the next job is very likely
                # fine and the front-end has nothing better to do than respawn.
                _log.exception("job %s: plotting failed", job_id)
                conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        else:
            conn.send({"ok": False, "error": f"unknown cmd {cmd!r}"})


def _error_kind(exc: Exception) -> str | None:
    """Tag a failed command so the front-end can answer 400 for operator error
    and 500 for everything else; only str(exc) crosses the Pipe."""
    if isinstance(exc, ConfigOverrideError):
        return "config_override"
    if isinstance(exc, CalibTimeError):
        return "calib_time"
    return None


def coordinator_main(conn, shm_name: str) -> None:
    """Serial command loop: recv one command, dispatch, send response, repeat."""
    # Become our own process-group leader so the front-end can os.killpg() this
    # process *and* the task's fork workers. Reaping only the coordinator would
    # leave 8 orphans holding the shared block mapping and 8 cores.
    #
    # Side effect: this process no longer receives the terminal's SIGINT. Ctrl-C
    # still shuts it down, because uvicorn's handler runs lifespan shutdown ->
    # coord.aclose(); and front-end death still closes the last parent_conn copy,
    # so the recv() below raises EOFError and this process exits.
    try:
        os.setpgid(0, 0)
    except OSError:
        pass

    assert threading.active_count() == 1, "coordinator must be single-threaded at fork time"
    clamp_threads.assert_clamped("coordinator")

    global _SHM, _SHM_VIEW
    # track=False: the front-end created this block and is the only process that
    # should unlink it. Without it, this process's resource_tracker would unlink
    # the block when the process exits.
    _SHM = shared_memory.SharedMemory(name=shm_name, track=False)
    _SHM_VIEW = memoryview(_SHM.buf)

    # Before the hello, and reported over the Pipe rather than raised: a bad
    # repo is the one startup failure the parent must be able to *explain*,
    # since it is an operator typo and the operator is sitting at the terminal
    # that started the server. Everything above here fails by propagating,
    # whose traceback is the right surface for a bug; this is not a bug.
    #
    # Before the hello specifically, because the hello's contract is "fully
    # ready to serve": a bad repo caught here never reaches the state where both
    # flights are up and /health reports ready while every /prepare 500s, which
    # is how a mistyped -b used to present. And here rather than in
    # the front-end, because the check needs daf_butler and the front-end
    # imports no part of the stack; donutServer.py checks everything it can
    # without it.
    try:
        butler_inputs.check()
    except ConfigError as exc:
        conn.send({"ok": False, "event": "fatal", "error": str(exc)})
        # Explicit, rather than returning and letting the finally below run: the
        # shared block's owner is the front-end, and a clean exit here races the
        # parent's reap for no gain. The parent has the message already.
        conn.close()
        _SHM_VIEW.release()
        _SHM.close()
        os._exit(1)

    # Before the hello, so that "ready to serve" does not mean "ready except for
    # ~1 s of first-exposure warm-up". Costs this flight's bring-up ~1 s against
    # a HELLO_TIMEOUT_S of 120 s, and is per flight because each is its own
    # process -- which is the point: the camera load and the translator lookup
    # are per-process costs, and paying them here is what keeps them off every
    # exposure. Safe here specifically: neither starts a thread (verified), so
    # the single-thread and BLAS invariants the task's forks depend on still hold.
    daq.warm_up()

    # What this process loaded, for GET /manifest. Here rather than in the
    # front-end because spawn re-imports from disk: a flight respawned after a
    # `git pull` runs the new HEAD, and only it can say so. Never fatal -- the
    # manifest is information, and a git hiccup must not cost a flight -- and
    # time-bounded for the same reason, since the hello waits on it. Safe
    # before the task's forks for the same reason as the warm-up: subprocess
    # starts no thread on POSIX.
    try:
        env_manifest = manifest.capture(timeout=manifest.CAPTURE_TIMEOUT_S)
        manifest_error = None
    except Exception as exc:
        env_manifest, manifest_error = None, f"{type(exc).__name__}: {exc}"

    # Sent only once, and only after the BLAS assert, the shared block, the
    # calib config and the warm-up are all good -- so "hello" means fully ready
    # to serve, not merely spawned. Without it the parent cannot distinguish a
    # healthy child from one that is 15 s into importing afw + ts_wep, or one
    # that is about to fail the assert.
    conn.send({
        "ok": True, "event": "hello", "pid": os.getpid(),
        "manifest": env_manifest, "manifest_error": manifest_error,
    })

    # After the hello, deliberately. Everything above -- the single-thread
    # assert, the BLAS clamp check, opening the shared block -- fails by
    # propagating out of this function, and its traceback is only useful on the
    # stderr this process inherited from whoever started the server. Configuring
    # the file handler earlier would redirect those startup failures into a file
    # that nobody is tailing yet, since the path is only announced at startup.
    log_path = configure_logging()
    _log.info("coordinator ready, pid %d, logging to %s", os.getpid(), log_path)

    try:
        while True:
            try:
                command = conn.recv()
            except EOFError:
                break

            cmd = command.get("cmd")
            if cmd == "shutdown":
                conn.send({"ok": True})
                break
            elif cmd == "prepare":
                try:
                    prepared = ensure_prepared(command)
                    # config_dump sits beside `timings`, never inside it: the
                    # front-end stores timings on every JobRecord and returns them
                    # 50 rows at a time from /admin/jobs at 1 Hz, where ~77 KB a row
                    # would be catastrophic. Sent on the reused path too, so a
                    # re-prime that hit the guard still refreshes the cache.
                    #
                    # The front-end never inspects prepared_key -- it is opaque
                    # data to store on the JobRecord and echo back verbatim on
                    # push, since this Pipe is pickle (unlike the front-end's own
                    # HTTP boundary) it survives the round trip unchanged.
                    conn.send({
                        "ok": True,
                        "timings": prepared["timings"],
                        "config_dump": task_config_dump(),
                        "prepared_key": prepared["key"],
                    })
                except Exception as exc:
                    conn.send({"ok": False, "error": str(exc), "kind": _error_kind(exc)})
            elif cmd == "check_overrides":
                # Replies with no config dump: the front-end only needs a
                # verdict, and the ~77 KB dump would describe a task that is
                # thrown away here.
                try:
                    check_overrides(command.get("config_overrides"))
                    conn.send({"ok": True})
                except Exception as exc:
                    conn.send({"ok": False, "error": str(exc), "kind": _error_kind(exc)})
            elif cmd == "push":
                try:
                    with job_log(command["job_id"]):
                        prepared_key = command.get("prepared_key")
                        if prepared_key is not None:
                            # Reactivates the job's own entry -- reloading it
                            # first if it was evicted since prepare -- rather
                            # than running whatever entry a later prepare
                            # happened to leave active.
                            ensure_prepared_for_push(tuple(prepared_key))
                        result = run_push(
                            command["job_id"], command["layout"], command.get("num_workers")
                        )
                    conn.send({"ok": True, "result": result})
                except Exception as exc:
                    conn.send({"ok": False, "error": str(exc)})
                # After the reply, deliberately: the client is unblocked by the
                # send above, so everything here is spent against the ~20 s gap
                # before the next exposure rather than against the push. Also
                # runs on the failure path, where _DEFERRED is simply empty.
                _run_deferred()
            elif cmd == "resolve":
                # Header-only, reads no pixels, and the reason a producer can be
                # a thin notifier at all: /prepare needs a filter, a boresight
                # and an epoch, and reading those needs the stack. Measured at
                # ~0.09 s, against ~3 s for a fresh process to import enough to
                # do it itself.
                try:
                    conn.send({"ok": True, "result": resolve_exposure(
                        command["directory"]
                    )})
                except Exception as exc:
                    conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            elif cmd == "ingest":
                try:
                    with job_log(command["job_id"]):
                        prepared_key = command.get("prepared_key")
                        if prepared_key is not None:
                            # The same wrong-config guard the push path needs,
                            # and for the same reason: a second prepare must
                            # not be able to retarget the config this job runs
                            # against.
                            ensure_prepared_for_push(tuple(prepared_key))
                        result = run_ingest(
                            command["job_id"],
                            command["directory"],
                            command.get("num_workers"),
                        )
                    conn.send({"ok": True, "result": result})
                except Exception as exc:
                    conn.send({"ok": False, "error": str(exc)})
                # Not optional, and the same call the push arm makes: this is
                # what writes the stamp and selection tables the plot flight
                # reads, and what collects the job's ~900 MB.
                _run_deferred()
            else:
                conn.send({"ok": False, "error": f"unknown cmd {cmd!r}"})
    finally:
        _SHM_VIEW.release()
        _SHM_VIEW = None
        _SHM.close()
        _SHM = None


if __name__ == "__main__":
    # Standalone smoke test: drives the coordinator through prepare -> push
    # with real raws and no FastAPI involved, to validate fork/CoW mechanics and
    # the butler build in isolation.
    from lsst.ts.donut_server import client

    VISIT = 2026071300478  # the r_57 exposure
    source = client.resolve_from_files(client.raw_dir(), VISIT)
    physical_filter = source.physical_filter
    print(
        f"exposure -> visit={source.visit} physical_filter={physical_filter} "
        f"detectors={sorted(source.handles)}"
    )

    boresight_ra, boresight_dec, calib_time = client.read_prepare_args(source)
    print(
        f"boresight -> ra={boresight_ra:.4f} dec={boresight_dec:.4f} "
        f"calib_time={calib_time}"
    )

    t0 = time.monotonic()
    blob = protocol.pack_blob(client.build_raw_parts(source))
    print(f"encode -> {len(blob)} bytes ({time.monotonic() - t0:.3f}s)")

    # Stand in for the front-end: own the shared block, stream the blob in, and
    # hand the coordinator only the layout.
    shm = shared_memory.SharedMemory(create=True, size=len(blob))
    view = memoryview(shm.buf)
    view[: len(blob)] = blob
    layout = protocol.parse_layout(view[: len(blob)])

    spawn_ctx = mp.get_context("spawn")
    parent_conn, child_conn = mp.Pipe()
    proc = spawn_ctx.Process(target=coordinator_main, args=(child_conn, shm.name))
    proc.start()
    # The parent must drop its copy of the child end, or the socketpair can never
    # reach EOF and a recv() after the child dies would block forever instead of
    # raising. Same reason as in server.py's Coord.start().
    child_conn.close()

    # coordinator_main sends this once when it is ready to serve. Consume it here
    # or every response below is off by one.
    print("hello ->", parent_conn.recv())

    parent_conn.send({
        "cmd": "prepare",
        "physical_filter": physical_filter,
        "boresight_ra": boresight_ra,
        "boresight_dec": boresight_dec,
        "calib_time": calib_time,
        "config_overrides": [],
    })
    prepare_resp = parent_conn.recv()
    # The config dump is ~77 KB, so report its size rather than printing it.
    dump = prepare_resp.pop("config_dump", "")
    print("prepare ->", prepare_resp, f"config_dump={len(dump)} bytes")

    t0 = time.monotonic()
    parent_conn.send({"cmd": "push", "job_id": "smoke-1", "layout": layout})
    resp = parent_conn.recv()
    elapsed = time.monotonic() - t0

    print("push ok:", resp.get("ok"), f"elapsed: {elapsed:.3f}s")
    if resp.get("ok"):
        result = resp["result"]
        print("quantum:", result["quantum"])
        print("timings:", result["timings"])
        summary = dict(result["summary"])
        summary.pop("columns")
        print("summary:", summary)

        from lsst.daf.butler.formatters.parquet import arrow_to_astropy

        blitz = arrow_to_astropy(
            pyarrow.parquet.read_table(io.BytesIO(result["table_parquet"]))
        )
        print(f"table: {len(blitz)} rows x {len(blitz.colnames)} cols")
        print(blitz["det_name", "donut_id", "group_id", "group_fit_success"][:4])
        print("zk_deviation_ccs[0][:8]:", list(blitz["zk_deviation_ccs"][0][:8]))
    else:
        print("error:", resp.get("error"))

    # Deliberately checked after the shutdown round-trip, not after the push
    # reply: the image write happens between the push reply and the next recv, so
    # right after the reply is exactly when it is still in flight. The shutdown
    # reply is the first thing that cannot arrive until the write has finished --
    # which is also the property the whole design rests on, so seeing the file
    # missing above and present below is the point, not a quirk of the test.
    parent_conn.send({"cmd": "shutdown"})
    print("shutdown ->", parent_conn.recv())
    proc.join(timeout=5)

    stamps = os.path.join(stamp_dir(), "smoke-1.parquet")
    if os.path.exists(stamps):
        print(f"images: {stamps} ({os.path.getsize(stamps) / 1e6:.1f} MB)")
    else:
        print(f"images: MISSING at {stamps} -- check the log for the write error")

    view.release()
    shm.close()
    shm.unlink()
