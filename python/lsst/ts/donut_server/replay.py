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

"""Resolving one exposure directory, potentially with BTS replay metadata
substituted.

A BTS replay reproduces an original exposure's *pixels* but not its metadata:
the files carry whatever pointing, filter and epoch BTS was configured with,
which is not the sky those donuts were taken under.

The emulator leaves a breadcrumb naming what it replayed, however:

    "OBSID"    : "MC_O_20261022_000001",     # what BTS wrote
    "EMUIMAGE" : "MC_O_20250530_000395",     # what it replayed

The EMUIMAGE card should name a directory under DONUT_SERVER_REPLAY_DIR. It is
read from all 8 of the exposure's own sensors and cross-checked rather than
trusted from one.

**That marker (the presence of the EMUIMAGE card) is the switch, not the
environment variable.** The card is absent entirely on real camera files, so
its presence is a reliable statement that these pixels are a replay.

- marker present, `DONUT_SERVER_REPLAY_DIR` set -- substitute;
- marker present, variable unset -- hard error. These are replayed pixels and
  there is nowhere to read the original's headers from;
- marker absent -- no substitution, and the variable does not matter.

The shape of one call, with production's exit marked:

    resolve(directory)
    |-- substituted_headers(directory)
    |   |-- read_live_headers(daq.sw_paths(directory))  -> live map
    |   |-- read_emuimage_card(live)                    -> OBSID or None
    |   |       None ------------------> return None  <- production
    |   |-- os.environ[REPLAY_DIR_VAR]                  -> error if unset
    |   |-- replay_headers(replay_dir, exposure)        -> substitute map
    |   `-- substitution_report(live, substituted)      -> report(line)
    |       `-- _card(header, key)
    `-- daq.resolve_exposure_dir(override_headers=<map or None>)

Everything passed between these is the same shape: {detector name: primary
header}, keyed off each header's own `RAFTBAY`/`CCDSLOT` rather than off any
filename. Identity is never substituted, which helps keep the rewrite safe:

- the lookup key is read from the *live* file -- `daq.resolve_exposure_dir`
  takes the detector name off the header on disk and only then asks for a
  substitute -- so a substituted header never decides which detector we are
  looking at;
- `detector_num` likewise comes from the live header, because it indexes
  cameraGeom for the amp layout the pixels are in.
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Callable

from lsst.ts.donut_server import client, daq

# The emulator's record of which original exposure it replayed. Absent on real
# camera files, which is what makes its presence the switch for substitution.
EMUIMAGE_CARD = "EMUIMAGE"

REPLAY_DIR_VAR = "DONUT_SERVER_REPLAY_DIR"


def read_emuimage_card(headers: dict) -> str | None:
    """The replayed exposure's OBSID, or `None` if these are not replays.

    Read from all 8 sensors and cross-checked rather than trusted from one.

    Absent on *every* sensor is the real-camera answer -- the keyword is
    written only by the emulator -- and returns `None`, which is what gates
    substitution off.

    Parameters
    ----------
    headers : dict
        {detector name: primary header}, as `read_live_headers` returns it.

    Returns
    -------
    str or None
        The OBSID named by `EMUIMAGE`, or `None` if no sensor carries one.

    Raises
    ------
    RuntimeError
        If only some sensors carry a marker, or if they disagree.
    """
    missing = []
    # Which detectors carried each distinct value, so the errors below can
    # name them rather than only count them.
    values: defaultdict[str, list[str]] = defaultdict(list)
    for name in sorted(headers):
        try:
            raw = headers[name][EMUIMAGE_CARD]
        except KeyError:
            raw = None
        value = str(raw).strip() if raw is not None else ""
        if not value:
            missing.append(name)
        else:
            values[value].append(name)

    if not values:
        # Real camera data: no marker anywhere, so nothing to substitute.
        return None
    if missing:
        carried = sorted(det for dets in values.values() for det in dets)
        raise RuntimeError(
            f"{EMUIMAGE_CARD} is absent or blank on detector(s) {missing} but "
            f"present on {carried}, so the exposure being replayed cannot be "
            f"identified. One directory cannot be both a replay and real "
            f"camera data: either its files come from two different sources, "
            f"or the emulator did not write the marker on every sensor."
        )
    if len(values) != 1:
        detail = "; ".join(f"{value!r} on {sorted(dets)}" for value, dets in sorted(values.items()))
        raise RuntimeError(
            f"the 8 sensors disagree about {EMUIMAGE_CARD}, so this directory "
            f"holds more than one replayed exposure: {detail}"
        )

    (exposure,) = values
    return exposure


def replay_headers(replay_dir: str, exposure: str) -> dict[str, Any]:
    """{detector name: primary header} for one exposure in the replay tree.

    Parameters
    ----------
    replay_dir : str
        The tree of original exposures, as `DONUT_SERVER_REPLAY_DIR` names it.
    exposure : str
        OBSID of the original, as the `EMUIMAGE` card names it. Joined onto
        `replay_dir` as a directory name.

    Returns
    -------
    dict
        {detector name: primary header}, one entry per corner sensor.

    Raises
    ------
    RuntimeError
        If `exposure` names no directory under `replay_dir`, if two files
        claim the same detector, or if there are not `daq.EXPECTED_SENSORS`
        of them.

    Notes
    -----
    Keyed by detector name read from each replay header, which is how
    `daq.resolve_exposure_dir` matches a substitute to a live file -- never by
    filename, since the two trees need not name files the same way.
    """
    directory = os.path.join(replay_dir, exposure)
    if not os.path.isdir(directory):
        raise RuntimeError(
            f"the replay names exposure {exposure!r} but {directory!r} is not a "
            f"directory, so its original metadata cannot be read. Either "
            f"{REPLAY_DIR_VAR} points at the wrong tree, or that exposure is "
            f"not in it."
        )

    headers = {}
    for path in daq.sw_paths(directory):
        header = daq.read_header(path)
        name = daq.detector_name(header)
        if name in headers:
            raise RuntimeError(f"{directory!r} has two files for detector {name}")
        headers[name] = header
    if len(headers) != daq.EXPECTED_SENSORS:
        raise RuntimeError(
            f"replay exposure {directory!r} has {len(headers)} corner sensor(s), "
            f"expected {daq.EXPECTED_SENSORS}: {sorted(headers)}"
        )
    return headers


def read_live_headers(paths: list[str]) -> dict[str, Any]:
    """{detector name: primary header} for the exposure's own files.

    Parameters
    ----------
    paths : list of str
        The exposure's corner-sensor files, as `daq.sw_paths` returns them.

    Returns
    -------
    dict
        {detector name: primary header}, one entry per path.

    Raises
    ------
    RuntimeError
        If two files claim to be the same detector.

    Notes
    -----
    Keyed by the header's own `RAFTBAY`/`CCDSLOT` rather than by filename, the
    same way `replay_headers` keys the substitutes.
    """
    headers = {}
    for path in paths:
        header = daq.read_header(path)
        name = daq.detector_name(header)
        if name in headers:
            raise RuntimeError(f"two files claim to be detector {name}")
        headers[name] = header
    return headers


def _card(header: Any, key: str, default: str = "<absent>") -> Any:
    """One header card, for the live-vs-substituted report. Never raises.

    Parameters
    ----------
    header : PropertyList or dict
        Any mapping of cards.
    key : str
        The card to read.
    default : str, optional
        Returned for a card that is absent or `None`.

    Returns
    -------
    object
        The card's value, or `default`.

    Notes
    -----
    Broad in what it catches, unlike `read_emuimage_card`: this one only
    formats a report, so failing to render a line beats raising from the one
    piece of code whose job is to make a substitution reviewable.
    """
    try:
        value = header[key]
    except Exception:
        return default
    return default if value is None else value


def substitution_report(live: Any, substituted: Any) -> list[str]:
    """Live vs substituted values for the cards that change the answer.

    Parameters
    ----------
    live : PropertyList or dict
        One sensor's header as it is on disk.
    substituted : PropertyList or dict
        That same sensor's header from the replay tree.

    Returns
    -------
    list of str
        Report lines, in the order they should be emitted.

    Notes
    -----
    These are what a wrong substitution corrupts: the filter picks the flat,
    RA/DEC picks the refcat shards, and DATE-BEG picks the calibs.

    This report is not a nicety. A replay matched to the wrong exposure still
    produces a DONE job whose summary looks reasonable -- the cross-checks
    downstream test consistency rather than truth -- so these lines are the
    *only* place the substitution is visible for review. Returned rather than
    logged so each caller can put them where its own output goes: the
    coordinator logs them against the job, `scripts/replay_drill.py` prints
    them beside the answer it expects.

    `EMUIMAGE` is reported on its own line above the table, against the
    substituted OBSID, because it does not belong in a live-vs-substituted
    column: the *original* has no EMUIMAGE -- only replays do -- so pairing
    them would show every correct substitution as a change to `<absent>`. What
    is worth checking is that the marker and the exposure actually loaded
    agree.
    """
    marker = _card(live, EMUIMAGE_CARD)
    loaded = _card(substituted, "OBSID")
    agree = "" if str(marker) == str(loaded) else "   <- MISMATCH"

    lines = [f"replay: {EMUIMAGE_CARD} {marker} -> loaded {loaded}{agree}"]
    lines.append("replay metadata substitution (live -> substituted):")
    for key in ("OBSID", "FILTER", "RA", "DEC", "DATE-BEG"):
        before, after = _card(live, key), _card(substituted, key)
        flag = "" if before == after else "   *"
        lines.append(f"    {key:9s} {before!s:34s} -> {after!s}{flag}")
    return lines


def substituted_headers(directory: str, report: Callable[[str], None] | None = None) -> dict[str, Any] | None:
    """Substitute headers for `directory`, or None if it is not a replay.

    `None` means "no substitution" and is the real-camera path: these files
    carry no `EMUIMAGE`, so the headers on disk are the truth and
    `daq.resolve_exposure_dir` wants `headers=None`.

    `report` is called with the lines from `substitution_report`, so the caller
    decides where they land. Omitted means they are not emitted at all, which
    only a caller that has already reported them should do.

    Parameters
    ----------
    directory : str
        The exposure directory, holding one DAQ file per corner sensor.
    report : callable, optional
        Called once per line of human-readable report.

    Returns
    -------
    dict or None
        {detector name: primary header} to substitute, or `None` for real
        camera data.

    Raises
    ------
    RuntimeError
        If these are replays but `DONUT_SERVER_REPLAY_DIR` is unset or does
        not name a directory.

    Notes
    -----
    The live headers are read before the variable is consulted, because the
    marker decides and the variable only says where to look. Production
    therefore pays this read on every exposure to learn that it is not a
    replay. `daq.resolve_exposure_dir` re-reads the same primary headers
    immediately afterwards, so the fix is to share the map rather than to skip
    the read.
    """
    live = read_live_headers(daq.sw_paths(directory))
    exposure = read_emuimage_card(live)
    if exposure is None:
        return None

    replay_dir = os.environ.get(REPLAY_DIR_VAR)
    if not replay_dir:
        raise RuntimeError(
            f"{EMUIMAGE_CARD} names original exposure {exposure}, so these are "
            f"replayed pixels, but {REPLAY_DIR_VAR} is unset so the original's "
            f"headers cannot be read. Running anyway would fit these donuts "
            f"under whatever pointing, filter and epoch BTS wrote, which no "
            f"downstream check can detect."
        )
    if not os.path.isdir(replay_dir):
        raise RuntimeError(f"{REPLAY_DIR_VAR} is {replay_dir!r}, which is not a directory")
    if report is not None:
        report(f"replay: {EMUIMAGE_CARD} names original exposure {exposure}")

    headers = replay_headers(replay_dir, exposure)
    if report is not None:
        # Drawn off one sensor rather than all 8: `resolve_exposure_dir`
        # refuses a directory whose sensors disagree, so one sensor's cards
        # stand for the exposure's, and a report over all 8 would be eight
        # copies of one. Required of the replay tree; tolerated as absent on
        # the live side, where it costs the report a column and nothing else.
        REPORT_SENSOR = "R00_SW0"
        for line in substitution_report(live.get(REPORT_SENSOR, {}), headers[REPORT_SENSOR]):
            report(line)
    return headers


def resolve(directory: str, report: Callable[[str], None] | None = None) -> tuple[client.RawSource, str]:
    """`(RawSource, imgtype)` for `directory`, replay metadata substituted.

    Parameters
    ----------
    directory : str
        The exposure directory, holding one DAQ file per corner sensor.
    report : callable, optional
        Called once per line of human-readable report, as
        `substituted_headers` documents.

    Returns
    -------
    source : client.RawSource
        Raw handles + meta for the exposure, substituted if it is a replay.
    image_type : str
        The exposure's `IMGTYPE`, lowercased by the translator.

    Notes
    -----
    Reads no pixels: everything needed is in the primary headers, which is
    what keeps `/prepare` off the pixel path.
    """
    return daq.resolve_exposure_dir(
        directory,
        override_headers=substituted_headers(directory, report=report),
    )
