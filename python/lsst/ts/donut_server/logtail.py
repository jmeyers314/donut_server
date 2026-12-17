"""Bounded reads of the pipeline logs, for the dashboard and results pages.

Imported by both processes: the coordinator for `log_path` (it owns the writer),
the front-end for the read helpers. Stdlib only, and deliberately so -- importing
this at coordinator.py module scope must not pull in numpy, which would land
ahead of the env block that clamps OpenBLAS to one thread.

Every read here is capped. The log is opened in append mode and never rotated
(coordinator.py:608), and one job emits ~40 KB of pipeline commentary at a ~30 s
cadence, so the file a dashboard polls is unbounded in a way its responses must
not be.
"""
from __future__ import annotations

import collections
import json
import os
import re

DEFAULT_TAIL_BYTES = 64 * 1024
MIN_TAIL_BYTES = 4 * 1024
MAX_TAIL_BYTES = 1024 * 1024

# Cap on how much of a job's own JSON log is read. A real one is ~225 KB; a
# crash-looping job's has no bound.
JOB_LOG_MAX_BYTES = 4 * 1024 * 1024

# LSST tasks colourize their own message text and configure_logging does not
# strip it, so the file holds SGR sequences that render as literal "[1m[32m" in
# a <pre>.
_ANSI = re.compile(rb"\x1b\[[0-9;]*m")
# The same, for a job's JSON log, where the escape arrives encoded as \u001b and
# so can only be stripped after decoding.
_ANSI_TEXT = re.compile(r"\x1b\[[0-9;]*m")


def log_path() -> str:
    """Where the coordinator writes, and where the dashboard reads.

    `or` rather than a dict default, so an explicitly empty DONUT_SERVER_LOG
    still falls back rather than resolving to a bare "donut_server.log".

    The fallback is the cwd, not this file's directory: the module now lives
    four levels deep inside the package, which is no place to write a log. Both
    launchers set DONUT_SERVER_LOG explicitly, so this only fires for direct
    imports and coordinator's own smoke test.
    """
    return os.environ.get("DONUT_SERVER_LOG") or os.path.join(
        os.getcwd(), "donut_server.log"
    )


def _clean(data: bytes) -> str:
    """Strip SGR escapes, then decode tolerantly.

    errors="replace" is required, not defensive: a byte-range read can split a
    multi-byte sequence at either end of the window.
    """
    return _ANSI.sub(b"", data).decode("utf-8", errors="replace")


def _read_tail(n_bytes: int) -> tuple[str, int, int, bytes]:
    """Read the last `n_bytes` of the log. Returns (path, size, start, data).

    fstat is taken from the open fd rather than the path, so size and content
    come from the same inode even if the file is replaced mid-read.
    """
    path = log_path()
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        start = max(0, size - n_bytes)
        f.seek(start)
        return path, size, start, f.read(n_bytes)


def tail(n_bytes: int = DEFAULT_TAIL_BYTES) -> dict:
    """The last `n_bytes` of the log, clipped to whole lines."""
    n_bytes = max(MIN_TAIL_BYTES, min(MAX_TAIL_BYTES, n_bytes))
    try:
        path, size, start, data = _read_tail(n_bytes)
    except FileNotFoundError:
        # The coordinator only configures logging after its hello, so there is a
        # ~15 s window on a fresh checkout where this is the normal answer.
        return {"path": log_path(), "exists": False}

    if start > 0:
        # Otherwise the first line is a mid-line fragment.
        nl = data.find(b"\n")
        data = data[nl + 1 :] if nl >= 0 else b""

    return {
        "path": path,
        "exists": True,
        "size": size,
        "start": start,
        "returned_bytes": len(data),
        "truncated": start > 0,
        "text": _clean(data),
    }


def _render_record(record: dict) -> str:
    """One JSON record as a line of the shared log, so a job reads the same in both.

    configure_logging's format, with the record's own asctime -- UTC to the
    microsecond -- where the shared log has milliseconds.
    """
    line = (
        f"{record.get('asctime', '')} pid={record.get('process', ''):<6} "
        f"{record.get('levelname', ''):<7} {record.get('name', '')}: "
        f"{record.get('message', '')}"
    )
    if record.get("exc_info"):
        line += "\n" + record["exc_info"].rstrip("\n")
    return line


def read_job_log(path: str) -> dict:
    """One job's own log, the file `coordinator.job_log` writes, rendered as text.

    Falls back to the `.tmp`, which is either a job still running or the one
    record of a coordinator killed mid-job -- the case an operator most needs a
    log for. A file over the cap is read from its end rather than its start,
    since the end is where a failed job's traceback is.
    """
    for candidate, partial in ((path, False), (path + ".tmp", True)):
        try:
            with open(candidate, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                start = max(0, size - JOB_LOG_MAX_BYTES)
                f.seek(start)
                data = f.read(JOB_LOG_MAX_BYTES)
            break
        except FileNotFoundError:
            continue
    else:
        return {"path": path, "found": False}

    lines = data.split(b"\n")
    if start > 0:
        # Otherwise the first line is the tail of a record.
        lines = lines[1:]
    rendered = []
    levels: collections.Counter = collections.Counter()
    for raw in lines:
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except ValueError:
            # Only ever at an edge: the cut above, or the record a running job is
            # writing as this reads.
            continue
        levels[record.get("levelname")] += 1
        rendered.append(_render_record(record))

    return {
        "path": candidate,
        "found": True,
        "partial": partial,
        "size": size,
        "truncated": start > 0,
        "records": len(rendered),
        "levels": dict(levels),
        "text": _ANSI_TEXT.sub("", "\n".join(rendered)),
    }
