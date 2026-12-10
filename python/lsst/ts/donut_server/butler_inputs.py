"""The input repo: where the calibs and the reference catalog come from.

One repo and one ordered search path, as `pipetask run -b <repo> -i
<collections>` sees them, and resolution offloaded to the butler so it matches
what that would have resolved for the same exposure. Everything here that
touches the repo opens a Butler and closes it again before returning; see
`open_butler` for why nothing butler-shaped may outlive a call.

Imported only by `coordinator.py` and `refcat_store.py` -- the FastAPI process
must import no LSST code. Importing it reads no environment and opens nothing,
so the data-free tests can import the coordinator without a repo.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, NamedTuple

from lsst.daf.butler import Butler, DatasetRef, MissingDatasetTypeError, Timespan

# The in-memory dataIds the coordinator builds use this too, so what is
# resolved here and what the task is handed cannot name different instruments.
# The blitz task never uses it functionally: its real visit id comes off the
# raw header.
INSTRUMENT = "LSSTCam"

# The eight corner wavefront sensors, id -> full_name. SW0 is extra-focal, SW1
# intra-focal. Verified against the `detector` dimension records in LSSTCam;
# scripts/export_blitz_repo.py has the same id list under the name
# CORNER_DETECTORS, but scripts/ is not on the package path so this is a
# deliberate second copy rather than an import.
CORNER_DETECTOR_NAMES = {
    191: "R00_SW0",
    192: "R00_SW1",
    195: "R04_SW0",
    196: "R04_SW1",
    199: "R40_SW0",
    200: "R40_SW1",
    203: "R44_SW0",
    204: "R44_SW1",
}
CORNER_DETECTORS = tuple(CORNER_DETECTOR_NAMES)

# Both calib halves' dataset types, in the order DonutBlitzCornerConnections
# declares them. intrinsicZernikes has minimum=0 on the connection, so a miss
# is normal; the rest are required.
DETECTOR_TYPES = ("ptc", "linearizer", "crosstalk")
FILTER_TYPES = ("flat", "intrinsicZernikes")
OPTIONAL_TYPES = frozenset({"intrinsicZernikes"})

# The level the reference catalog must be sharded at: the refCat connection's
# declared dimension. Nothing reshards, so a catalog at any other level is
# refused rather than handed to the loader.
REFCAT_LEVEL = 7
REFCAT_DIMENSION = f"htm{REFCAT_LEVEL}"

# The server's default `connections.refCat`, which coordinator.build_task sets
# as a change of default, the way a pipeline YAML would; a request's `-c` still
# wins. The Monster trimmed to the rows and columns the task reads (g brighter
# than 18, matching its magLimit), rather than the task's own default of
# `the_monster_20250219`, which a repo built by scripts/export_blitz_repo.py
# holds only for its visits' shards: that would pass every startup check and
# then fail at prepare on the first new field.
DEFAULT_REFCAT = "monster_20250219_aostrim_htm7"


class ConfigError(RuntimeError):
    """The input repo or search path cannot work, whatever the request.

    What `check` raises, before the coordinator's hello, and distinct from
    CalibTimeError because it is not about one request: a mistyped repo path or
    a collection chain that names nothing is wrong for every /prepare that will
    ever arrive, so there is no child a restart could produce that would behave
    differently. The front-end answers it by refusing to retry and taking the
    server down -- see Coord._bring_up. Met at a resolve instead, the same
    condition is just that request's failure.
    """


class CalibTimeError(RuntimeError):
    """The supplied `calib_time` could not be parsed.

    A distinct type so the front-end can answer 400 rather than 500, as for a
    bad config override: operator error deserves a 400, and the front-end sees
    only `str(exc)`. The front-end cannot validate this itself -- parsing needs
    astropy, which it deliberately does not import -- so shape validation there
    and parse validation here is the split, and this is how the second half
    reports.
    """


def input_butler() -> str:
    """The input repo, from the environment. Required."""
    d = os.environ.get("DONUT_SERVER_INPUT_BUTLER")
    if not d:
        raise ConfigError(
            "DONUT_SERVER_INPUT_BUTLER is not set; point it at a butler repo root "
            "or an alias (bin/donutServer.py -b/--input-butler; see README)."
        )
    return d


def input_collections() -> list[str]:
    """The input collections to resolve from, highest priority first.

    Comma-separated, defaulting to the same `LSSTCam/defaults` that
    client.py's --collections and scripts/export_blitz_repo.py use. Passed to
    the butler *unfiltered* -- see `resolve_calibs` on why the chain is not
    reduced to its CALIBRATION children.
    """
    raw = os.environ.get("DONUT_SERVER_INPUT_COLLECTIONS") or "LSSTCam/defaults"
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise ConfigError(
            f"DONUT_SERVER_INPUT_COLLECTIONS is set to {raw!r}, which names no "
            "collections; unset it for the default (LSSTCam/defaults)."
        )
    return names


@contextmanager
def open_butler() -> Iterator[Any]:
    """A read-only Butler on the input repo, closed when the block exits.

    Never cached, and never held past the call that needs it: the task forks
    eight cutout workers per push, and an inherited live registry connection is
    unsupported even where it appears to work -- for the PostgreSQL registry a
    production repo actually has, a libpq socket shared between parent and
    child corrupts both sides' protocol state, and sqlite (what a locally built
    repo gets) is no safer. Construction is a small fraction of the queries it
    enables, and every caller runs on /prepare or at startup, before any fork,
    so there is nothing to win by holding one.

    The close is explicit rather than the Butler's own `with`, whose `__exit__`
    logs a failed close and carries on.
    """
    repo = input_butler()
    try:
        butler = Butler.from_config(repo, writeable=False)
    except Exception as exc:
        # The stack's own message already names the path and explains the alias
        # fallback, so it is quoted rather than replaced.
        raise ConfigError(
            f"DONUT_SERVER_INPUT_BUTLER {repo!r} is not a usable butler repo: {exc}"
        ) from exc
    try:
        yield butler
    finally:
        # Drops the registry's connection, so nothing butler-shaped survives
        # into the fork path.
        butler.close()


def check() -> None:
    """Fail now if the input repo could never serve a request.

    Deliberately stops short of resolving a calib or reading a shard. Those
    need a physical_filter, a time and a pointing, which belong to an exposure
    and not to a server -- and a repo that is missing one filter's flat is
    still a repo worth starting against. What this catches is the class of
    error where no request could ever succeed: an unopenable repo (the mistyped
    path), a search path that flattens to nothing, and a default reference
    catalog that is not a usable one or that nothing in the search path holds.

    Raises only ConfigError.
    """
    with open_butler() as butler:
        collections = input_collections()
        try:
            # Raises its own message naming the repo when the chain is empty.
            flat = _flatten_collections(butler, collections)
        except ConfigError:
            raise
        except Exception as exc:
            raise ConfigError(
                f"DONUT_SERVER_INPUT_COLLECTIONS {collections!r} cannot be "
                f"resolved in {input_butler()!r}: {exc}"
            ) from exc

        _check_refcat_definition(butler, DEFAULT_REFCAT)
        # From the collection summaries, which is cheap (measured 0.05 s over
        # the 197 collections of USDF's LSSTCam/defaults) and reads no shard.
        holders = [
            info.name
            for info in butler.collections.query_info(
                flat, include_summary=True, summary_datasets=[DEFAULT_REFCAT]
            )
            if DEFAULT_REFCAT in (info.dataset_types or ())
        ]
        if not holders:
            raise ConfigError(
                f"no collection in DONUT_SERVER_INPUT_COLLECTIONS {collections!r} "
                f"holds the reference catalog {DEFAULT_REFCAT!r}; add the "
                "collection that does to -i (see README)."
            )
    _CHECKED_REFCATS.add((input_butler(), DEFAULT_REFCAT))


# (repo, dataset type) pairs check_refcat has accepted. A dataset type's
# definition is a repo-wide fact that cannot change under a running process,
# and asking costs a Butler, so this is asked once per name rather than per
# prepare. The tests clear it.
_CHECKED_REFCATS: set[tuple[str, str]] = set()


def check_refcat(dataset_type: str) -> None:
    """Refuse a reference catalog the loader cannot be handed: ConfigError.

    For a request's own `connections.refCat`, checked at its first prepare; the
    server's default was checked by `check`. Whether the search path holds the
    catalog is not asked here: for the default `check` asked it, and for any
    other name a miss is what `load_shards` reports.
    """
    key = (input_butler(), dataset_type)
    if key in _CHECKED_REFCATS:
        return
    with open_butler() as butler:
        _check_refcat_definition(butler, dataset_type)
    _CHECKED_REFCATS.add(key)


def _check_refcat_definition(butler: Any, dataset_type: str) -> None:
    """Registered, sharded at REFCAT_LEVEL alone, and an afw SimpleCatalog."""
    try:
        definition = butler.get_dataset_type(dataset_type)
    except MissingDatasetTypeError as exc:
        raise ConfigError(
            f"reference catalog {dataset_type!r} is not a dataset type in "
            f"{input_butler()!r}: {exc}"
        ) from exc
    dimensions = tuple(definition.dimensions.names)
    if dimensions != (REFCAT_DIMENSION,):
        raise ConfigError(
            f"reference catalog {dataset_type!r} has dimensions {dimensions}; it "
            f"must be sharded on {REFCAT_DIMENSION} alone, the refCat "
            "connection's dimension, since nothing here reshards."
        )
    if definition.storageClass_name != "SimpleCatalog":
        raise ConfigError(
            f"reference catalog {dataset_type!r} has storage class "
            f"{definition.storageClass_name!r}, not SimpleCatalog; this is not an "
            "afw reference catalog."
        )


def load_shards(dataset_type: str, shard_ids: Sequence[int]) -> Iterator[tuple[int, Any]]:
    """`(shard id, SimpleCatalog)` for each id, in order, one `get` at a time.

    Refs are resolved in **one** bulk query rather than a `find_dataset` per
    shard. That is not a micro-optimization: per-dataId resolution measured
    50 ms each in registry round trips, 5.6 s against 0.28 s for a 112-shard
    set, and a level-7 pointing is ~64 shards. Through the whole search path
    rather than one collection it costs no more: the registry skips the
    collections whose summaries lack the dataset type.

    Every id is resolved before the first `get`, so a catalog missing some of
    them fails having read nothing. A generator, so its Butler lives exactly as
    long as the loop that drains it, inside one /prepare and well before any
    fork -- and a caller that may stop early should close it, which closes the
    Butler too.
    """
    if not shard_ids:
        return
    collections = input_collections()
    with open_butler() as butler:
        # explain=False: an id the catalog does not hold is reported by the
        # miss below, which names the shards, rather than by the query raising
        # a diagnostic about an empty result.
        refs = {
            ref.dataId[REFCAT_DIMENSION]: ref
            for ref in butler.query_datasets(
                dataset_type,
                collections=collections,
                where=f"{REFCAT_DIMENSION} IN ({','.join(str(int(i)) for i in shard_ids)})",
                find_first=True,
                limit=None,
                explain=False,
            )
        }
        missing = [shard_id for shard_id in shard_ids if shard_id not in refs]
        if missing:
            # A whole-sky catalog cannot miss a shard the geometry asked for,
            # so this is a partial catalog or a search path that lacks it --
            # not a bad pointing.
            raise RuntimeError(
                f"collections {collections!r} hold no {dataset_type} for "
                f"{len(missing)} of {len(shard_ids)} {REFCAT_DIMENSION} shards "
                f"(e.g. {missing[:3]}): either the catalog is partial, as one "
                "exported by scripts/export_blitz_repo.py is, or its collection "
                "is not in the search path."
            )
        for shard_id in shard_ids:
            yield shard_id, butler.get(refs[shard_id])


class CalibRef(NamedTuple):
    """One resolved calib: its dataset type, its detector and its ref."""

    dataset_type: str
    detector: int
    ref: DatasetRef


class CalibRefs(NamedTuple):
    """Everything one exposure resolved to, in the coordinator's two halves:
    the types dimensioned by detector alone, and the ones that also carry the
    physical_filter."""

    detector: tuple[CalibRef, ...]
    filtered: tuple[CalibRef, ...]


def resolve_calibs(physical_filter: str, calib_time: str) -> CalibRefs:
    """Resolve every calib for one exposure to a DatasetRef, reading no pixels.

    The whole point is fidelity to the offline pipeline, so resolution is
    offloaded to the butler rather than reimplemented: the chained collection
    is flattened to its concrete children *in order* and passed whole, with the
    exposure's time as the timespan. Notably the chain is **not** filtered to
    its CALIBRATION children:

    - `AllDimensionsQuantumGraphBuilder` passes pipetask's `input_collections`
      unfiltered; there is no collection_types= anywhere on that path.
    - Rows from RUN/TAGGED collections get a synthetic unbounded validity range
      (`Timespan(None, None)`) which overlaps everything, so an uncertified
      dataset in a RUN satisfies any timespan.
    - Find-first ranks purely by position in the sequence, with no preference
      for CALIBRATION over RUN.

    So a producer run early in the chain legitimately shadows a certification
    later in it, and `LSSTCam/defaults` contains exactly such runs. That
    fallback looks like a bug and is not: it is what the pipeline would have
    used, which is the only answer this service is allowed to give. Filtering
    to CALIBRATION would make us resolve calibs the pipeline does not, and in
    LSSTCam it resolves *nothing* at times when only the producer runs answer.

    Two traps, both deliberate:

    - `timespan` is always a real instant, never None. For a calibration
      dataset type `timespan=None` *excludes* the CALIBRATION collections
      rather than relaxing the constraint, so the obvious "no constraint"
      shortcut silently searches the wrong half of the chain.
    - `CalibrationLookupError` (two overlapping validity ranges in one
      CALIBRATION collection) propagates. Picking one would invent a policy
      the pipeline declines to invent, and `crosstalk` in the local repo really
      does have two open-ended spans -- so this is reachable, not theoretical.

    Returned rather than loaded, so a caller whose cache already holds these
    exact datasets pays for the question and not the answer.
    """
    # Before the butler opens: a malformed time is the caller's error, and
    # reporting it should not cost a registry connection.
    timespan = _calib_timespan(calib_time)
    with open_butler() as butler:
        collections = _flatten_collections(butler, input_collections())
        return CalibRefs(
            detector=_find(butler, collections, timespan, DETECTOR_TYPES, None),
            filtered=_find(butler, collections, timespan, FILTER_TYPES, physical_filter),
        )


def _find(
    butler: Any,
    collections: list[str],
    timespan: Any,
    dataset_types: Iterable[str],
    physical_filter: str | None,
) -> tuple[CalibRef, ...]:
    """Every calib of `dataset_types` that resolves, one per detector.

    One find_dataset per (type, detector) rather than a bulk query: pipetask's
    own per-quantum path raises NotImplementedError for this task, because
    `detector` is not among its (instrument, visit) dimensions. A per-detector
    find_dataset bottoms out in the same SQL union and the same find-first
    window function, so it is equivalent where pipetask has no path at all.
    """
    found = []
    for dataset_type in dataset_types:
        for det_id in CORNER_DETECTORS:
            data_id: dict[str, Any] = {"instrument": INSTRUMENT, "detector": det_id}
            if physical_filter is not None:
                data_id["physical_filter"] = physical_filter
            ref = butler.find_dataset(
                dataset_type, data_id, collections=collections, timespan=timespan
            )
            if ref is None:
                if dataset_type in OPTIONAL_TYPES:
                    continue
                raise RuntimeError(
                    f"No {dataset_type} calib resolved for detector "
                    f"{CORNER_DETECTOR_NAMES[det_id]} ({det_id})"
                    + (
                        f", physical_filter {physical_filter!r}"
                        if physical_filter is not None
                        else ""
                    )
                    + f" at {timespan} in collections {collections!r}."
                )
            found.append(CalibRef(dataset_type, det_id, ref))
    return tuple(found)


def get_calibs(refs: Iterable[CalibRef]) -> dict[str, dict[str, Any]]:
    """`{dataset_type: {detector_name: calib}}` for already-resolved refs.

    Keyed by detector *name*, which is what build_quantum_context reads. The
    name comes from CORNER_DETECTOR_NAMES rather than the loaded object's
    `_detectorName`, so flats -- which are ExposureF and have no such attribute
    -- are keyed the same way as the ip_isr calibs.
    """
    out: dict[str, dict[str, Any]] = {}
    with open_butler() as butler:
        for calib in refs:
            name = CORNER_DETECTOR_NAMES[calib.detector]
            out.setdefault(calib.dataset_type, {})[name] = butler.get(calib.ref)
    return out


def _flatten_collections(butler: Any, collections: list[str]) -> list[str]:
    """`collections` expanded to its concrete children, order preserved.

    Order is load-bearing: find-first ranks by position in this sequence and
    nothing else, so flattening must not sort or de-order. Chains are excluded
    from the result (they are replaced by their children) but a non-chain is
    returned as itself, so a bare RUN works too.
    """
    flat = [
        info.name
        for info in butler.collections.query_info(
            collections, flatten_chains=True, include_chains=False
        )
    ]
    if not flat:
        # ConfigError rather than a bare RuntimeError: an empty chain is a
        # property of the repo and the collection names, not of the request,
        # so when check() hits it at startup it should be fatal rather than
        # retried.
        raise ConfigError(
            f"Collections {collections!r} resolved to nothing in "
            f"{input_butler()!r}; is the repo the one you meant?"
        )
    return flat


def _calib_timespan(calib_time: str) -> Any:
    """The /prepare `calib_time` string as a butler Timespan at that instant.

    Parsed here rather than in the front-end, which deliberately imports no
    astropy. TAI because that is what VisitInfo.date and the exposure records
    carry; a string with its own offset still parses correctly.

    An instant, not the visit's full timespan as pipetask passes. The two
    differ only when a validity boundary falls inside an exposure, where the
    range form raises CalibrationLookupError for an ambiguity an instant
    resolves cleanly -- and an instant is all a mid-exposure prepare could
    supply.
    """
    from astropy.time import Time

    try:
        when = Time(calib_time, scale="tai")
    except Exception as exc:
        raise CalibTimeError(
            f"calib_time {calib_time!r} is not a parseable time: {exc}"
        ) from exc
    # fromInstant rather than Timespan(when, when), which is empty and matches
    # nothing: a zero-width span excludes its own endpoints.
    return Timespan.fromInstant(when)
