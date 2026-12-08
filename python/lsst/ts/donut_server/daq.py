# This file is part of donut_server.
#
# Developed for the Vera C. Rubin Observatory Telescope and Site Systems.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Assemble a directory of DAQ-native LSSTCam corner-sensor files.

The camera writes *unassembled amplifier* images -- one FITS per corner sensor
with eight `Segment1x` HDUs -- so something has to assemble them into the
whole-CCD `ExposureF` the task expects. That is this module, in-process, with
`lsst.obs.lsst`.

A distinct path, not a stopgap for one. The alternatives are a producer that
ships assembled exposures (`client.resolve_from_files`) and a butler that has
already ingested them (`client.resolve_from_butler`); all three exist, and
this is the one the camera's data arrives in, which is why it is the one that
gets the fast machinery. The coordinator is the only caller: its `/submit` and
`/ingest` hand the task exposures directly, with no wire format anywhere in
the path. The camera's hook and `scripts/run_sequence.py` reach it by sending
a directory rather than pixels, so neither imports this module.

### Two halves

**Resolution** reads headers and no pixels. `resolve_exposure_dir` globs with
`sw_paths`, reads each primary header with `read_header`, names the sensor
with `detector_name` and translates it with `obs_info`, then checks that all
eight agree on filter, exposure id, image type, pointing and midpoint. It
returns a `client.RawSource` of `RawHandle`s -- a file, plus the header to
assemble it under.

**Assembly** reads pixels. `_assemble_image` does the pixels and
`_attach_metadata` does everything else, and both entry points are those two
composed:

- `load_raw`, one handle to one `ExposureF`. No service path calls it; it is
  the independent reference `tests/test_daq.py` checks the fast path against.
- `assembled_exposures`, a whole exposure at once. `_fan_out` forks a worker
  per sensor, each assembling through its `_Slot` of one shared block, and
  the parent then wraps those slots zero-copy and attaches the metadata
  itself. A context manager, because the exposures alias the block and it has
  to outlive them.

Importing `clamp_threads` first is what makes that fork safe. `warm_up` pays
the camera and translator costs at startup rather than on the first exposure.

### Layout it expects

One directory per exposure, as the replay tree is laid out:

    <dir>/MC_O_20260713_000050_R00_SW0.fits
         /MC_O_20260713_000050_R00_SW0.json          # not read
         /MC_O_20260713_000050_R00_SG0_guider.fits   # ignored

Only `_R??_SW?.fits` is read: SG* are guider sensors, not corner wavefront
sensors.

### Substituted metadata

Every header read goes through `read_header`, and `resolve_exposure_dir`
accepts an `override_headers` map that replaces the on-disk primary header per
detector. That one seam is what lets a BTS replay -- which reproduces the
pixels but not the metadata -- be processed against the metadata the pixels
were actually taken with.

Two rules make the substitution safe, and both are load-bearing:

- The map is keyed by **detector name**, and the name is read from the *live*
  file. Detector identity is a property of the pixels, so a substituted header
  is never what decides which detector we are looking at.
- `detector_num` likewise comes from the live header, because it indexes
  cameraGeom for the amp layout the pixels are in. Only the metadata that
  describes the *observation* -- pointing, filter, times -- is taken from the
  substitute.
"""

from __future__ import annotations

# Clamps BLAS/OpenMP on import, and must stay above everything below it, all
# of which reaches numpy, because loading numpy is the only point at which the
# limits still bind. `isort: skip` is what keeps it here. `donutServer.py`
# clamps the service as a whole; this covers any other importer. See
# `clamp_threads`.
from lsst.ts.donut_server import clamp_threads  # isort: skip

import contextlib
import glob
import logging
import multiprocessing as mp
import os
from collections.abc import Iterator
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any, NamedTuple

import numpy as np
from astro_metadata_translator import ObservationInfo, fix_header

import lsst.afw.cameraGeom as cameraGeom
import lsst.afw.cameraGeom.utils as cameraGeomUtils
import lsst.afw.image as afwImage
import lsst.geom as geom
from lsst.afw.fits import readMetadata
from lsst.daf.base import PropertyList
from lsst.obs.lsst import LsstCam
from lsst.obs.lsst.assembly import attachRawWcsFromBoresight, fixAmpGeometry, warn_once
from lsst.obs.lsst.translators import LsstCamTranslator
from lsst.ts.donut_server import client, exposure_codec, tmpfs

# The eight corner wavefront sensors, as DAQ filenames spell them. SW0 is
# extra-focal, SW1 intra-focal.
SW_PATTERN = "*_R??_SW?.fits"

EXPECTED_SENSORS = 8

# How long to wait for the eight workers before concluding one died without
# reporting. Deliberately generous against how long they actually take --
# this is the backstop for a worker that is *gone*, not a cadence control.
# See `_fan_out`.
FAN_OUT_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class RawHandle:
    """One sensor's file, plus the header to assemble it under.

    A `client.RawSource.handles` value.

    Attributes
    ----------
    path : str
        The DAQ-native file the pixels are read from.
    header : PropertyList
        The primary header to assemble under, which may be a substitute that
        is not on disk anywhere near `path`. Carried rather than re-read by
        `load_raw`.
    detector_num : int
        Which detector this is.
    """

    path: str
    header: PropertyList
    detector_num: int


def read_header(path: str) -> PropertyList:
    """The primary header, with `astro_metadata_translator`'s fixes applied.

    Parameters
    ----------
    path : str
        A DAQ-native corner-sensor file.

    Returns
    -------
    PropertyList
        HDU 0's header, fixed in place.
    """
    metadata = readMetadata(path, 0)
    fix_header(metadata, translator_class=LsstCamTranslator)
    return metadata


def obs_info(header: PropertyList, filename: str | None = None) -> ObservationInfo:
    """`ObservationInfo` for one sensor, from its primary header alone.

    Parameters
    ----------
    header : PropertyList
        A fixed primary header, live or substituted.
    filename : str, optional
        Reported in the translator's own error messages, which otherwise
        cannot say which sensor was being read.

    Returns
    -------
    ObservationInfo
        The translated view of `header`.

    Notes
    -----
    Deliberately header-only: this is what makes the /prepare half of the cycle
    free of pixel reads. Eight of these cost ~0.1 s total, against ~0.1 s per
    sensor to assemble.
    """
    return ObservationInfo(header, translator_class=LsstCamTranslator, filename=filename)


def read_obs_info(path: str) -> ObservationInfo:
    """`ObservationInfo` straight off a file, for callers with no substitute.

    Parameters
    ----------
    path : str
        A DAQ-native corner-sensor file.

    Returns
    -------
    ObservationInfo
        The translated view of that file's primary header.
    """
    return obs_info(read_header(path), filename=path)


def detector_name(header: PropertyList) -> str:
    """`R00_SW0`-style name, as the coordinator's calib dicts are keyed.

    Parameters
    ----------
    header : PropertyList
        A primary header carrying `RAFTBAY` and `CCDSLOT`.

    Returns
    -------
    str
        `<RAFTBAY>_<CCDSLOT>`.

    Raises
    ------
    RuntimeError
        If either card is absent.
    """
    try:
        raft, slot = header["RAFTBAY"], header["CCDSLOT"]
    except (KeyError, LookupError) as exc:
        raise RuntimeError(f"header has no {exc} card, so its detector cannot be identified") from exc
    return f"{raft}_{slot}"


_CAMERA = None


def _camera() -> cameraGeom.Camera:
    """`LsstCam.getCamera()`, cached across calls.

    Returns
    -------
    lsst.afw.cameraGeom.Camera
        The LSSTCam description.
    """
    global _CAMERA
    if _CAMERA is None:
        _CAMERA = LsstCam.getCamera()
    return _CAMERA


# A corner sensor to hang the warm-up stub on. Any detector would do.
_WARMUP_DETECTOR = 191

# Enough of an LSSTCam primary header for `ObservationInfo` to pick a
# translator and build a VisitInfo from.  See warm_up().
_WARMUP_CARDS = (
    ("INSTRUME", "LSSTCam"),
    ("RA", 0.0),
    ("DEC", 0.0),
    ("ROTPA", 0.0),
    ("DATE-BEG", "2026-01-01T00:00:00.000"),
    ("DATE-END", "2026-01-01T00:00:30.000"),
    ("RAFTBAY", "R00"),
    ("CCDSLOT", "SW0"),
    ("OBSTYPE", "science"),
    ("EXPTIME", 30.0),
)


def warm_up() -> None:
    """Pay the assembly path's one-time costs now, not on the first exposure.

    Called by the coordinator at startup.

    Notes
    -----
    Elides two costs:

    - `LsstCam.getCamera()`, ~0.5 s.
    - `attachRawWcsFromBoresight` discovering which translator class a header
      belongs to. ~0.5 s.

    Logging is suppressed for the nonsense synthetic header used here.
    """
    camera = _camera()

    header = PropertyList()
    for card, value in _WARMUP_CARDS:
        header.set(card, value)

    stub = afwImage.ExposureF(geom.Box2I(geom.Point2I(0, 0), geom.Extent2I(1, 1)))
    stub.setDetector(camera[_WARMUP_DETECTOR])
    stub.setMetadata(header)

    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        attachRawWcsFromBoresight(stub)
    finally:
        logging.disable(previous)


def _assemble_image(
    handle: RawHandle, out: np.ndarray | None = None
) -> tuple[np.ndarray, geom.Box2I, cameraGeom.Detector]:
    """Read one DAQ file's amp HDUs into a single untrimmed image array.

    Parameters
    ----------
    handle : RawHandle
        The sensor to read, and the header to assemble it under.
    out : numpy.ndarray, optional
        Destination to blit the amps into. A view onto shared memory in the
        fork workers, so the assembled image is never materialized in that
        process's heap at all. Allocated here when omitted.

    Returns
    -------
    array : numpy.ndarray
        The assembled, untrimmed image plane -- `out` itself when given.
    bbox : lsst.geom.Box2I
        The full untrimmed CCD bbox the array covers.
    detector : lsst.afw.cameraGeom.Detector
        Describes the *assembled* image.

    Raises
    ------
    RuntimeError
        If `out` is the wrong shape for this file, or if `fixAmpGeometry` has
        anything to say about the file's amp geometry.

    Notes
    -----
    What `readRawAmps` + `fixAmpsAndAssemble` do, minus the two thirds of the
    work that goes into the mask and variance planes which are unused in the
    wavefront estimation pipeline.

    Verified bit-identical to `fixAmpsAndAssemble` on test data.
    """
    detector = _camera()[handle.detector_num]

    # Kept for the geometry, and for what it notices: `fixAmpGeometry` patches
    # cameraGeom's overscan regions to match the on-disk bbox (recomputing the
    # amp offsets the blit below uses), and logs a warning if DATASEC then
    # disagrees. It had nothing to say about any of the 640 amps in a sample
    # of test images taken on the night of 2026-07-13, so anything it does say
    # is a layout change rather than routine noise -- hence the raise below,
    # which fails the job instead of assembling under geometry that no longer
    # describes the pixels. It costs nothing measurable either way. See
    # `lsst.obs.lsst.assembly`.
    surprises: list[str] = []
    with warn_once(handle.path) as logCmd:

        def record(msg: str, *args: Any) -> None:
            """Collect what `fixAmpGeometry` reports, and log it as usual."""
            surprises.append(msg % args if args else msg)
            logCmd(msg, *args)

        builder = detector.rebuild()
        builder.clear()
        readers = []
        for hdu, amp in enumerate(detector, start=1):
            reader = afwImage.ImageFitsReader(handle.path, hdu=hdu)
            readers.append(reader)
            fixed, _modified = fixAmpGeometry(
                amp,
                bbox=reader.readBBox(),
                metadata=reader.readMetadata(),
                logCmd=record,
            )
            builder.append(fixed)
        detector = builder.finish()

    if surprises:
        raise RuntimeError(f"{handle.path} disagrees with cameraGeom: {'; '.join(surprises)}")

    full = cameraGeomUtils.calcRawCcdBBox(detector)
    shape = (full.getHeight(), full.getWidth())
    if out is None:
        out = np.empty(shape, dtype=exposure_codec.IMG_DTYPE)
    elif out.shape != shape:
        raise RuntimeError(f"destination is {out.shape}, but {handle.path} assembles to {shape}")

    for reader, amp in zip(readers, detector):
        array = reader.read(dtype=np.dtype(np.int32), allowUnsafe=True).getArray()
        if amp.getRawFlipX():
            array = array[:, ::-1]
        if amp.getRawFlipY():
            array = array[::-1, :]

        target = amp.getRawBBox()
        target.shift(amp.getRawXYOffset())
        out[
            target.getMinY() - full.getMinY() : target.getMaxY() + 1 - full.getMinY(),
            target.getMinX() - full.getMinX() : target.getMaxX() + 1 - full.getMinX(),
        ] = array

    # Blit consumed the flips and offsets; move the amps to match the pixels.
    assembled = cameraGeom.makeUpdatedDetector(detector)

    return out, full, assembled


def _attach_metadata(exposure: afwImage.ExposureF, handle: RawHandle) -> None:
    """Put everything header-derived onto `exposure`, in place.

    Parameters
    ----------
    exposure : lsst.afw.image.ExposureF
        The assembled exposure. Its detector must already be set, since
        `attachRawWcsFromBoresight` reads it.
    handle : RawHandle
        The sensor, and the header every component here is derived from.

    Notes
    -----
    Sets the metadata, WCS, VisitInfo and id (the last three via
    `attachRawWcsFromBoresight`), and the FilterLabel. Both callers assemble
    their pixels differently and then come here, so this is the one place a
    raw's non-pixel content is decided.

    Substituted headers reach the WCS through this: the pointing that
    `handle.header` describes is the one the stars in these pixels were taken
    at, which is what the coordinator's refcat-coverage cross-check checks.
    """
    # Order matters: attachRawWcsFromBoresight re-reads the metadata off the
    # exposure to build the VisitInfo, so the header has to be on it first.
    exposure.setMetadata(handle.header)
    attachRawWcsFromBoresight(exposure)

    # The assembly helpers set VisitInfo, id and WCS but not the FilterLabel --
    # that is the formatter's job, and the coordinator cross-checks the raws'
    # filter against the one /prepare loaded calibs for, so an absent label
    # fails the job rather than silently pairing the wrong flat.
    physical = obs_info(handle.header, filename=handle.path).physical_filter
    exposure.setFilter(
        afwImage.FilterLabel(
            band=LsstCam.filterDefinitions.physical_to_band[physical],
            physical=physical,
        )
    )


def load_raw(handle: RawHandle) -> afwImage.ExposureF:
    """Assemble one DAQ-native amplifier file into an `ExposureF`.

    Parameters
    ----------
    handle : RawHandle
        The sensor to read, and the header to assemble it under.

    Returns
    -------
    lsst.afw.image.ExposureF
        A 4608x2048 float32 image with overscan present and ISR not yet run,
        the same shape the coordinator's `runQuantum` expects to be handed.

    Notes
    -----
    Reproduces what `LsstCamRawFormatter.readFull()` does for a whole-CCD
    read, minus the butler: read the per-amp HDUs, reconcile cameraGeom's
    overscan regions against the on-disk bboxes, assemble untrimmed, then
    attach the components that live in the header.

    That equivalence is the reason this exists. No service path currently
    calls it, but it is what lets `tests/test_daq.py` check the fast path
    against an independently-assembled reference, and it is the entry point
    for anything that wants one exposure as one object.
    """
    array, bbox, detector = _assemble_image(handle)

    exposure = afwImage.ExposureF(bbox)
    exposure.getImage().getArray()[:] = array
    exposure.setDetector(detector)
    _attach_metadata(exposure, handle)
    return exposure


class _Slot(NamedTuple):
    """Where one detector's pixels go in the shared block.

    Laid out from cameraGeom by the parent before any pixel is read, so
    nothing here can adapt to a file that disagrees. Nothing has to:
    `_assemble_image` refuses a file that assembles to a different shape, and
    numpy refuses a slot that runs past the block.

    Attributes
    ----------
    offset : int
        Where this detector's pixels start, in bytes from the block's start.
    shape : tuple of int
        `(height, width)` of the assembled image plane.
    """

    offset: int
    shape: tuple[int, int]


@dataclass
class _WorkerContext:
    """What a fork worker needs to assemble one detector.

    Attributes
    ----------
    shm_name : str
        The parent's block, by name. `_worker_open_block` opens it.
    handles : dict [int, RawHandle]
        Every detector's file and header, keyed by detector id.
    slots : dict [int, _Slot]
        Where each detector's pixels belong in the block.
    block : multiprocessing.shared_memory.SharedMemory or None
        This child's mapping of `shm_name`, cached after the first open. Never
        set in the parent.
    """

    shm_name: str
    handles: dict[int, RawHandle]
    slots: dict[int, _Slot]
    block: shared_memory.SharedMemory | None = None


# Set by `assembled_exposures` in the parent before forking, read by the
# children through the inherited address space rather than passed as task
# arguments -- not to save the bytes, of which there are a few hundred, but
# because a context arriving per task carries no open block, so
# `_worker_open_block` would re-open /dev/shm per detector instead of once per
# child.
#
# Which buys nothing at the default worker count, where each child assembles
# one detector; it earns its keep only when DONUT_SERVER_NUM_WORKERS is below
# EXPECTED_SENSORS and a child takes several. The pool and the block each last
# a single fan-out, so there is no reuse across exposures either way.
#
# None when no fan-out is in flight, which is both how a child tells it was not
# forked from one and what makes a second, re-entrant `assembled_exposures`
# refuse rather than overwrite the first one's slots.
_WORKER_CONTEXT: _WorkerContext | None = None


def _worker_context() -> _WorkerContext:
    """The context this child was forked with.

    Returns
    -------
    _WorkerContext
        What the parent set before forking.

    Raises
    ------
    RuntimeError
        If there is none, which means this is not a fork child of a fan-out.
    """
    if _WORKER_CONTEXT is None:
        raise RuntimeError("no worker context: this process was not forked from a fan-out")
    return _WORKER_CONTEXT


def _worker_open_block() -> shared_memory.SharedMemory:
    """This child's mapping of the parent's block, opened once and cached.

    Returns
    -------
    multiprocessing.shared_memory.SharedMemory
        This process's mapping of the block named in `_WORKER_CONTEXT`, cached
        there after the first call.

    Notes
    -----
    `track=False` because the parent created the block and is the only process
    that may unlink it -- without it this child's resource_tracker would unlink
    it on exit and the parent would be left holding a name that no longer
    resolves. Same reason, same flag, as the coordinator's own attach.

    Only callable in a fork child, since it is `_WORKER_CONTEXT` that says
    which block to open.
    """
    context = _worker_context()
    if context.block is None:
        context.block = shared_memory.SharedMemory(name=context.shm_name, track=False)
    return context.block


def _assemble_one(det_id: int) -> tuple[int, str | None]:
    """Write one detector's pixels into the shared block. Returns no pixels.

    Parameters
    ----------
    det_id : int
        Which detector to assemble. Indexes the handle and slot tables in
        `_WORKER_CONTEXT`.

    Returns
    -------
    det_id : int
        The detector this result is for, echoed back so the parent can match
        a result to a sensor.
    error : str or None
        None on success, else `"<ExceptionType>: <message>"`.

    Notes
    -----
    Runs in a fork worker. The assembled image -- 37.75 MB -- is written
    *through* a view onto the parent's block, so it is never materialized in
    this child's heap and nothing of it is pickled back. No metadata comes
    back either: the parent holds the same header, so there is nothing a child
    could tell it that it cannot work out for itself.

    Errors come back as a value rather than an exception so that one
    unreadable sensor names itself, instead of surfacing as a
    `multiprocessing` traceback with no detector in it.
    """
    try:
        context = _worker_context()
        handle = context.handles[det_id]
        slot = context.slots[det_id]

        block = _worker_open_block()
        target = np.ndarray(slot.shape, dtype=exposure_codec.IMG_DTYPE, buffer=block.buf, offset=slot.offset)
        _assemble_image(handle, out=target)

        return det_id, None
    except Exception as exc:  # noqa: BLE001 -- reported, not raised; see docstring
        return det_id, f"{type(exc).__name__}: {exc}"


def _image_shape(detector: cameraGeom.Detector) -> tuple[int, int]:
    """The `(height, width)` one assembled detector's image plane will have.

    Parameters
    ----------
    detector : lsst.afw.cameraGeom.Detector
        The detector as cameraGeom describes it, before assembly.

    Returns
    -------
    tuple of int
        `(height, width)` of the assembled, untrimmed image plane.

    Notes
    -----
    From cameraGeom alone, so the parent can lay the whole blob out before any
    pixel is read -- which is what lets the children write at final wire
    offsets. `calcRawCcdBBox` rather than `detector.getBBox()` because what is
    being sent is the *untrimmed* image, overscan included.

    A detector whose on-disk bboxes disagree with cameraGeom would make this
    wrong, so the worker re-checks its slot against the shape it actually
    assembled, and `_assemble_image` refuses any file `fixAmpGeometry` has
    anything to say about.
    """
    bbox = cameraGeomUtils.calcRawCcdBBox(detector)
    return bbox.getHeight(), bbox.getWidth()


class ExposureAssemblyError(RuntimeError):
    """One exposure could not be assembled, so the job it belongs to fails.

    Covers the work and the machinery it needs alike: a sensor whose file will
    not read, a fork worker that died without reporting, too little free
    /dev/shm to lay the pixels out. One type for all of them because the
    caller is the coordinator, which has no second way to get pixels and so
    does the same thing with each -- there is nothing to choose between.

    Named rather than bare so the tests covering those paths can assert on it.
    Nothing in the service branches on the type.
    """


def _fan_out(
    det_ids: list[int],
    n_workers: int | None,
    timeout: float | None = None,
) -> None:
    """Assemble `det_ids` into the shared block, one fork worker per detector.

    Parameters
    ----------
    det_ids : list of int
        The detectors to assemble, each with a handle and a slot in
        `_WORKER_CONTEXT`.
    n_workers : int or None
        How many workers to run, capped at one per detector. None means one
        each.
    timeout : float, optional
        Seconds to wait for all workers. `FAN_OUT_TIMEOUT_S` when omitted.

    Raises
    ------
    ExposureAssemblyError
        If any detector failed, naming every one that did, or if the workers
        did not all return within `timeout`. A pool that cannot be created at
        all propagates unwrapped: that is a broken process, not a bad exposure.

    Notes
    -----
    Returns nothing: the pixels are already in the block the parent set up, and
    the only thing to report back is failure.

    `fork`, not `spawn`: the whole point is that the children inherit the
    camera and the loaded stack. That is safe here and not in the front end
    because this process is single-threaded by the time it gets here -- which
    is what importing `clamp_threads` at the top of this module and
    `clamp_threads.assert_clamped` together guarantee.

    `timeout` is not belt-and-braces: `Pool.map` waits on a result queue, so a
    worker that dies *without returning* -- SIGKILL from the OOM killer, a
    segfault in cfitsio, a stray killpg -- leaves it blocked forever (verified:
    a SIGKILLed worker hangs `map` indefinitely). An exception in a worker is
    fine, and `_assemble_one` converts those to return values anyway; it is
    only death that strands the parent. The coordinator's command loop is
    serial, so a parent blocked here does not merely lose this exposure: it
    stalls every later command on that flight, with nothing to say why.
    """
    # Read at call time, not bound as a default, so the module global stays the
    # one place to change it (and tests can shorten it).
    if timeout is None:
        timeout = FAN_OUT_TIMEOUT_S

    workers = min(n_workers or len(det_ids), len(det_ids))
    ctx = mp.get_context("fork")
    pool = ctx.Pool(workers)
    try:
        results = pool.map_async(_assemble_one, det_ids).get(timeout=timeout)
    except mp.TimeoutError as exc:
        raise ExposureAssemblyError(
            f"a worker did not return within {timeout:g}s; assuming one died "
            "without reporting (OOM killer, segfault, or external kill)"
        ) from exc
    except Exception as exc:
        raise ExposureAssemblyError(f"fork pool failed: {exc}") from exc
    finally:
        # terminate() before join(), always: a bare join() waits for children
        # to finish on their own, which is exactly what the timeout above has
        # just established will not happen. This is what reaps the survivors,
        # and a child left running would hold a core in the coordinator for the
        # life of the process.
        pool.terminate()
        pool.join()

    failures = [f"detector {det_id}: {error}" for det_id, error in results if error is not None]
    if failures:
        raise ExposureAssemblyError("; ".join(failures))


@contextlib.contextmanager
def assembled_exposures(
    source: client.RawSource, n_workers: int | None = None
) -> Iterator[dict[str, afwImage.ExposureF]]:
    """`{detector_name: ExposureF}` for `source`, assembled in this process.

    Parameters
    ----------
    source : client.RawSource
        The exposure to assemble, as `resolve_exposure_dir` returns it. Only
        its `handles` are read.
    n_workers : int, optional
        How many fork workers to assemble with, capped at one per detector.
        One each when omitted.

    Yields
    ------
    dict
        One `lsst.afw.image.ExposureF` per corner sensor, keyed by
        `R00_SW0`-style detector name, each aliasing the shared block rather
        than owning its pixels.

    Raises
    ------
    ExposureAssemblyError
        If the pixels cannot be assembled, or there is too little free
        /dev/shm to lay them out.
    RuntimeError
        If this process is unsafe to fork from, or if another call is already
        in flight in it. Both are faults in the caller or the deployment
        rather than in this exposure.

    Notes
    -----
    How the coordinator gets pixels. The consumer is in this process, so there
    is no wire format, no pickled pixels and no decode step at all.

    Three things make it cheap, all measured:

    - Eight forked workers assemble straight into one shared block, one per
      corner sensor.
    - The exposures are **views onto that block**, not copies:
      `ExposureF(MaskedImageF(ImageF(array=..., deep=False)))` shares the
      pixels. (`ExposureF(bbox)` then `setImage` does *not* share -- that route
      copies.)
    - The children return nothing but a status. The metadata is assembled
      here instead, from the header this process already holds, with
      `makeUpdatedDetector` + `calcRawCcdBBox` giving the geometry without
      reading a pixel.

    A context manager because the exposures alias the block. The caller must
    be done with them when the `with` exits: nothing stops one that outlives
    it from reading unmapped memory, which segfaults rather than raising.

    There is no serial fallback. The caller is the coordinator, which has no
    second way to get pixels, so a failure here is a failed job --
    `ExposureAssemblyError` propagates and the command replies with it. A
    process that is unsafe to fork from raises `RuntimeError` instead, since
    that is a fault in the deployment rather than in this exposure.
    """
    global _WORKER_CONTEXT

    det_ids = sorted(source.handles)

    # One flight at a time, because the context the children read is a module
    # global: a second call would overwrite the first one's slot table between
    # its update and its fork, and the first exposure's pixels would land at
    # the second's offsets with nothing to say so.
    #
    # Catches a re-entrant caller, not a concurrent one -- `_camera`, the shape
    # pass and the block creation all sit between this check and the
    # assignment, so two threads could both get past it. The coordinator's
    # command loop is serial, so this is a guard against a future caller rather
    # than a live hazard; a threaded one would need a lock.
    if _WORKER_CONTEXT is not None:
        raise RuntimeError("assembled_exposures is already in flight in this process; it is not re-entrant")

    # Both before the fork, and in this order: the camera is what the children
    # need inherited, and the assert is only meaningful once everything that
    # might have started a thread pool has been imported.
    camera = _camera()
    clamp_threads.assert_clamped("lsst.ts.donut_server.daq")

    itemsize = np.dtype(exposure_codec.IMG_DTYPE).itemsize
    shapes = {det_id: _image_shape(camera[source.handles[det_id].detector_num]) for det_id in det_ids}

    # One slot per detector, back to back. No framing and no descriptors: this
    # block is never sent anywhere, so the offsets only have to agree between
    # the workers that write them and the wraps below that read them.
    offsets: dict[int, int] = {}
    sizes: dict[int, int] = {}
    cursor = 0
    for det_id in det_ids:
        sizes[det_id] = shapes[det_id][0] * shapes[det_id][1] * itemsize
        offsets[det_id] = cursor
        cursor += sizes[det_id]
    block_size = cursor

    free = tmpfs.shortfall(block_size)
    if free is not None:
        mb = 1024 * 1024
        raise ExposureAssemblyError(
            f"{tmpfs.SHM_MOUNT} has {free / mb:.0f} MB free but this exposure needs {block_size / mb:.0f} MB"
        )

    try:
        block = shared_memory.SharedMemory(create=True, size=block_size)
    except OSError as exc:
        raise ExposureAssemblyError(f"cannot create shared block: {exc}") from exc

    exposures: dict[str, afwImage.ExposureF] = {}
    try:
        _WORKER_CONTEXT = _WorkerContext(
            shm_name=block.name,
            handles=dict(source.handles),
            slots={det_id: _Slot(offsets[det_id], shapes[det_id]) for det_id in det_ids},
        )
        _fan_out(det_ids, n_workers)

        for det_id in det_ids:
            handle = source.handles[det_id]
            # Straight from cameraGeom, not from the amps the child assembled
            # under: the slot offsets above were committed before any pixel was
            # read, so this path cannot adapt to a file whose geometry differs.
            # It does not have to -- `_assemble_image` refuses such a file, so
            # a child would have failed before there was anything to wrap.
            detector = cameraGeom.makeUpdatedDetector(camera[handle.detector_num])
            bbox = cameraGeomUtils.calcRawCcdBBox(detector)

            array = np.ndarray(
                (bbox.getHeight(), bbox.getWidth()),
                dtype=exposure_codec.IMG_DTYPE,
                buffer=block.buf,
                offset=offsets[det_id],
            )
            image = afwImage.ImageF(array=array, deep=False)
            image.setXY0(bbox.getMin())
            exposure = afwImage.ExposureF(afwImage.MaskedImageF(image))

            # Mask and variance are left all-zero, as they are on a raw.
            exposure.setDetector(detector)
            _attach_metadata(exposure, handle)
            exposures[detector.getName()] = exposure

        yield exposures
    finally:
        _WORKER_CONTEXT = None
        # Drop our own references before unmapping. Nothing enforces the order
        # -- `close()` does not object to a live exposure -- and an exposure
        # left aliasing a closed block reads unmapped memory and segfaults.
        exposures.clear()
        block.close()
        try:
            block.unlink()
        except FileNotFoundError:
            pass


def sw_paths(directory: str) -> list[str]:
    """The corner-sensor files in one exposure directory, sorted.

    Parameters
    ----------
    directory : str
        One exposure's directory.

    Returns
    -------
    list of str
        Every file matching `SW_PATTERN`, joined onto `directory` as it was
        given.

    Raises
    ------
    RuntimeError
        If anything other than exactly `EXPECTED_SENSORS` paths are found.
    """
    paths = sorted(glob.glob(os.path.join(directory, SW_PATTERN)))
    if len(paths) != EXPECTED_SENSORS:
        raise RuntimeError(
            f"found {len(paths)} corner-sensor files in {directory!r}, expected {EXPECTED_SENSORS}"
        )
    return paths


def resolve_exposure_dir(
    directory: str, override_headers: dict[str, PropertyList] | None = None
) -> tuple[client.RawSource, str]:
    """Build a `RawSource` for one exposure directory, reading no pixels.

    Parameters
    ----------
    directory : str
        One exposure's directory. Must hold exactly `EXPECTED_SENSORS`
        corner-sensor files.
    override_headers : dict, optional
        Detector name -> primary header.  If present, overrides the headers
        from the files themselves. Useful for camera replay mode, which
        replays the original pixels but not the original headers.

    Returns
    -------
    source : client.RawSource
        Raw handles + meta for exposure.
    image_type : str
        The exposure's `IMGTYPE`, lowercased by the translator.

    Raises
    ------
    RuntimeError
        If the sensors disagree about anything that describes the exposure as
        a whole, if any of them cannot be identified, if there are not exactly
        `EXPECTED_SENSORS` of them, or if `override_headers` is incomplete.

    Notes
    -----
    Populate pointing and calib time from headers here to facilitate potential
    early returns later.
    """
    paths = sw_paths(directory)

    handles: dict[int, RawHandle] = {}
    filters: set[str] = set()
    exposure_ids: set[int] = set()
    image_types: set[str] = set()
    pointings: set[tuple[float, float] | None] = set()
    midpoints: set[str] = set()

    for path in paths:
        live = read_header(path)
        name = detector_name(live)
        # The live header still decides which detector this is, and so which
        # amp layout the pixels are in; only the observation metadata can be
        # substituted. See the module docstring.
        detector_num = obs_info(live, filename=path).detector_num
        if detector_num is None:
            raise RuntimeError(
                f"{os.path.basename(path)} has no detector number, so its "
                "pixels cannot be matched to an amp layout"
            )

        header = live
        if override_headers:
            if name not in override_headers:
                raise RuntimeError(
                    f"no substitute header for detector {name} "
                    f"({os.path.basename(path)}); have "
                    f"{sorted(override_headers)}"
                )
            header = override_headers[name]

        info = obs_info(header, filename=path)
        if info.exposure_id is None:
            raise RuntimeError(
                f"{os.path.basename(path)} has no exposure id, so its pixels "
                "cannot be matched to the rest of the exposure"
            )
        begin, end = info.datetime_begin, info.datetime_end
        if begin is None or end is None:
            raise RuntimeError(
                f"{os.path.basename(path)} has no DATE-BEG/DATE-END, so the "
                "midpoint /prepare resolves calibs against cannot be computed"
            )

        handles[detector_num] = RawHandle(path, header, detector_num)
        filters.add(str(info.physical_filter))
        exposure_ids.add(int(info.exposure_id))
        image_types.add(str(info.observation_type))
        radec = info.tracking_radec
        pointings.add(None if radec is None else (radec.ra.deg, radec.dec.deg))
        midpoints.add((begin + (end - begin) / 2).tai.isot)

    # Ensure all detector metadata are consistent.
    if len(filters) != 1:
        raise RuntimeError(f"{directory!r} spans physical_filters {filters}")
    if len(exposure_ids) != 1:
        raise RuntimeError(f"{directory!r} spans exposures {exposure_ids}")
    if len(image_types) != 1:
        raise RuntimeError(f"{directory!r} spans image types {image_types}")
    if len(pointings) != 1:
        raise RuntimeError(f"{directory!r} spans pointings {pointings}")
    if len(midpoints) != 1:
        raise RuntimeError(f"{directory!r} spans midpoints {midpoints}")
    if len(handles) != EXPECTED_SENSORS:
        raise RuntimeError(
            f"{directory!r} has {len(handles)} corner sensor(s), expected "
            f"{EXPECTED_SENSORS}: detectors {sorted(handles)}"
        )

    (physical_filter,) = filters
    (exposure_id,) = exposure_ids
    (image_type,) = image_types
    (boresight,) = pointings
    (calib_time,) = midpoints

    source = client.RawSource(
        visit=exposure_id,
        physical_filter=client._check_known_filter(exposure_id, physical_filter),
        handles=handles,
        load=load_raw,
        boresight=boresight,
        calib_time=calib_time,
    )
    return source, image_type
