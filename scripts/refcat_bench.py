#!/usr/bin/env python
"""Time the refcat backends against each other over one exposure sequence.

Runs `run_sequence.py --record` over the same exposures once per server
configuration, with a fresh server for every run. The restart is the
experiment's control as well as its switch: the backend is fixed for a
coordinator's life, and starting one is also what empties the shard and prepare
caches, so every run begins from the same in-process state and differs only in
where its refcat comes from.

What a restart does *not* empty is the OS page cache, and nothing here touches
it. That is the operator's to do, by hand, and it only needs doing once, before
the bench: no two configurations read the same files -- the `files` tree and
each collection are separate copies of the refcat -- so after one eviction
every configuration's first rep reads cold and every later rep warm, whatever
order they ran in. Without one, rep 1 is only as cold as those files happen to
be.

`--reps` repeats the whole matrix, reversing the configuration order on every
other rep, so drift in the machine's load shows up as disagreement between
reps rather than as a difference between backends.

    scripts/refcat_bench.py --root replay --out bench/20261210 --reps 3
    scripts/refcat_bench_summary.py bench/20261210

A configuration is `files`, the `<htmid>.fits` tree under
`DONUT_SERVER_REFCAT_DIR`, or `LABEL=COLLECTION`. The default is the four in
question: `files` and the htm5/htm6/htm7 cuts of the same refcat.

The server is given `--num-flights 1`, so one cache sees the whole sequence and
routing is not a variable, and `--num-plot-flights 0`, so nothing else competes
for the CPU while a prepare is timed. Arguments after `--` go to every
`donutServer.py` after those, so they win: `-- -b LSSTCam` for butler calibs,
`-- -j 2` to bench two flights.

Per run, under `--out`:

    r1-htm7.jsonl          the run_sequence.py --record
    r1-htm7.sequence.log   its terminal output
    r1-htm7.server.log     donutServer.py's terminal output
    r1-htm7.pipeline.log   DONUT_SERVER_LOG
    r1-htm7.stamps/        DONUT_SERVER_STAMP_DIR, deleted after the run
                           unless --keep-stamps

The `r<rep>-<label>` names are what `refcat_bench_summary.py` reads.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from typing import NamedTuple

import requests

from lsst.ts.donut_server import endpoint

# run_sequence's own discovery, so the plan printed up front names exactly the
# exposures every run will submit. It is a sibling script rather than a module
# of the package, hence the path.
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS_DIR)
import run_sequence  # noqa: E402

RUN_SEQUENCE = os.path.join(SCRIPTS_DIR, "run_sequence.py")

# What scons copies to bin/, rewriting only the shebang and only on macOS.
LAUNCHER_SRC = os.path.join(os.path.dirname(SCRIPTS_DIR), "bin.src", "donutServer.py")

DEFAULT_CONFIGS = (
    "files",
    "htm5=u/jmeyers3/refcats/monster_20250219_aostrim_htm5",
    "htm6=u/jmeyers3/refcats/monster_20250219_aostrim_htm6",
    "htm7=u/jmeyers3/refcats/monster_20250219_aostrim_htm7",
)

# Labels end up in filenames.
_LABEL_RE = re.compile(r"[A-Za-z0-9_.-]+")

# Long enough for a coordinator's stack import and calib check on a slow disk.
# A startup that has failed outright is caught sooner, by the server exiting.
STARTUP_TIMEOUT_S = 600.0

# uvicorn's graceful shutdown runs the lifespan teardown, which gives each
# child a few seconds and then reaps it; this only has to outlast that.
SHUTDOWN_TIMEOUT_S = 120.0

# How long the rest of the process group gets to follow the launcher out on
# its own -- multiprocessing's resource tracker exits just after its last
# client -- before what remains is treated as a straggler.
GROUP_EXIT_S = 10.0

POLL_S = 1.0


class Config(NamedTuple):
    """A server configuration: a label, and a collection or None for files."""

    label: str
    collection: str | None


def parse_config(text: str) -> Config:
    """`files`, or `LABEL=COLLECTION`."""
    if text == "files":
        return Config("files", None)
    label, sep, collection = text.partition("=")
    if not sep or not label or not collection:
        raise argparse.ArgumentTypeError(
            f"{text!r} is neither 'files' nor LABEL=COLLECTION"
        )
    if not _LABEL_RE.fullmatch(label):
        raise argparse.ArgumentTypeError(
            f"label {label!r} must match {_LABEL_RE.pattern}: it names files"
        )
    return Config(label, collection)


def plan(configs: list[Config], reps: int) -> list[tuple[int, Config]]:
    """Every run, in order: `(rep, config)`."""
    runs = []
    for rep in range(1, reps + 1):
        for config in configs if rep % 2 else configs[::-1]:
            runs.append((rep, config))
    return runs


def launcher_is_stale(launcher: str) -> bool:
    """Whether the `donutServer.py` on PATH differs from this checkout's.

    Compared below the shebang. A stale build is not cosmetic here: one older
    than `--refcat-collection` fails every butler run, and one older than its
    `clamp_threads` import forks the task's workers with live BLAS pools, which
    is a different timing experiment from the one being reported.
    """
    if not os.path.exists(LAUNCHER_SRC):
        return False

    def body(path: str) -> str:
        with open(path) as f:
            return f.read().split("\n", 1)[-1]

    return body(launcher) != body(LAUNCHER_SRC)


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def server_env(config: Config, pipeline_log: str, stamps: str) -> dict:
    """The environment one run's server starts in.

    For `files`, every refcat variable that could select or configure the
    butler backend is removed: an exported collection would quietly turn the
    files run into a butler one, and an exported repo without it is a launcher
    error.
    """
    env = dict(os.environ)
    if config.collection is None:
        for var in (
            "DONUT_SERVER_REFCAT_BACKEND",
            "DONUT_SERVER_REFCAT_COLLECTION",
            "DONUT_SERVER_REFCAT_REPO",
        ):
            env.pop(var, None)
    env["DONUT_SERVER_LOG"] = pipeline_log
    env["DONUT_SERVER_STAMP_DIR"] = stamps
    return env


def server_cmd(
    launcher: str, config: Config, port: int, refcat_repo: str | None, extra: list[str]
) -> list[str]:
    cmd = [launcher, "--port", str(port), "--num-flights", "1", "--num-plot-flights", "0"]
    if config.collection is not None:
        cmd += ["--refcat-collection", config.collection]
        if refcat_repo:
            cmd += ["--refcat-repo", refcat_repo]
    return cmd + extra


def wait_ready(proc: subprocess.Popen, port: int, log_path: str, timeout: float) -> None:
    """Block until every flight of the server just started is READY.

    The front end's pid is checked against the one started, so a server that
    failed to bind while something else held the port cannot be mistaken for
    ready -- that would bench the wrong configuration and say nothing.
    """
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"server exited with {proc.returncode} before it was ready; see {log_path}"
            )
        try:
            resp = requests.get(url, timeout=5)
            body = resp.json()
        except (requests.RequestException, ValueError):
            body = None
        if body is not None:
            pid = (body.get("front_end") or {}).get("pid")
            if pid is not None and pid != proc.pid:
                raise RuntimeError(
                    f"port {port} is answered by pid {pid}, not the server just "
                    f"started ({proc.pid})"
                )
            for flight in body.get("flights") or []:
                if flight.get("fatal_reason"):
                    raise RuntimeError(
                        f"flight {flight.get('index')}: {flight['fatal_reason']}"
                    )
            if resp.status_code == 200 and body.get("n_ready") == body.get("n_flights"):
                return
        time.sleep(POLL_S)
    raise RuntimeError(f"server not ready after {timeout:.0f}s; see {log_path}")


def stop_server(proc: subprocess.Popen) -> None:
    """SIGTERM, which uvicorn turns into a graceful shutdown, then the group.

    The coordinators are spawned into the launcher's process group, which is
    its own session's, so whatever of it is left once the launcher has gone is
    a straggler: one that survived would hold its memory into the next run.
    """
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=SHUTDOWN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            print(f"  server did not exit within {SHUTDOWN_TIMEOUT_S:.0f}s; killing it")
    deadline = time.monotonic() + GROUP_EXIT_S
    while True:
        expired = time.monotonic() >= deadline
        try:
            # Signal 0 asks only whether anything in the group is left.
            os.killpg(proc.pid, signal.SIGKILL if expired else 0)
        except ProcessLookupError:
            break
        if expired:
            print(
                "  warning: killed what was left of the server's process group; "
                "check /dev/shm for shared blocks it did not unlink"
            )
            break
        time.sleep(0.2)
    proc.wait()


def describe(line: dict, n: int) -> str:
    """One record line, as the one terminal line worth watching."""
    head = f"  [{line['index']:>{len(str(n))}}/{n}] {line['name']}  {line['state']}"
    if line["state"] == "SKIPPED":
        return head
    if line["state"] != "DONE":
        return f"{head}  {line.get('error', '')}"
    refcat = (line.get("prepare_timings") or {}).get("refcat") or {}
    source = f"{refcat.get('backend')}/{refcat.get('source_level')}"
    if refcat.get("n_shards_loaded"):
        cache = (
            f"refcat {refcat['elapsed_s']:6.3f}s  loaded "
            f"{refcat['n_shards_loaded']}/{refcat['n_source_shards']}  "
            f"rows {refcat['n_rows'] / 1e3:.0f}k"
        )
    else:
        cache = f"refcat {refcat.get('elapsed_s', 0.0):6.3f}s  (cached)"
    rss = (line.get("coordinator") or {}).get("rss_bytes")
    tail = f"  rss {rss / 1e9:.2f} GB" if rss else ""
    return f"{head}  {source}  {cache}  submit {line['submit_s']:.2f}s{tail}"


def follow(proc: subprocess.Popen, record: str, n: int) -> None:
    """Echo each record line as run_sequence writes it, until it exits."""
    offset, pending = 0, ""
    while True:
        finished = proc.poll() is not None
        if os.path.exists(record):
            with open(record) as f:
                f.seek(offset)
                pending += f.read()
                offset = f.tell()
            *lines, pending = pending.split("\n")
            for text in lines:
                if text:
                    print(describe(json.loads(text), n), flush=True)
        if finished:
            return
        time.sleep(POLL_S)


def run_one(args, launcher: str, extra: list[str], config: Config, name: str, n: int) -> str:
    """One run: start a server, run the sequence against it, stop it.

    Returns "ok" or why not. Never raises for a failed run, so one bad
    configuration does not end the matrix.
    """
    path = os.path.join(args.out, name)
    record, stamps = f"{path}.jsonl", f"{path}.stamps"
    server_log, sequence_log = f"{path}.server.log", f"{path}.sequence.log"

    with open(server_log, "w") as log:
        proc = subprocess.Popen(
            server_cmd(launcher, config, args.port, args.refcat_repo, extra),
            env=server_env(config, f"{path}.pipeline.log", stamps),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        t0 = time.monotonic()
        wait_ready(proc, args.port, server_log, args.startup_timeout)
        print(f"  server ready ({time.monotonic() - t0:.1f}s, pid {proc.pid})")

        with open(sequence_log, "w") as log:
            seq = subprocess.Popen(
                [
                    sys.executable, RUN_SEQUENCE,
                    "--root", args.root,
                    "--glob", args.glob,
                    "--delay", str(args.delay),
                    "--host", f"http://127.0.0.1:{args.port}",
                    "--record", record,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                follow(seq, record, n)
            finally:
                if seq.poll() is None:
                    seq.terminate()
                    seq.wait()
        if seq.returncode:
            return f"run_sequence.py exited {seq.returncode}; see {sequence_log}"
        return "ok"
    except RuntimeError as exc:
        return str(exc)
    finally:
        stop_server(proc)
        if not args.keep_stamps:
            shutil.rmtree(stamps, ignore_errors=True)


def main() -> None:
    # Split by hand rather than with argparse.REMAINDER, which would also
    # swallow this script's own flags if they came after the first positional.
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root",
        default="replay",
        help="directory holding one subdirectory per exposure (default: replay)",
    )
    parser.add_argument(
        "-g",
        "--glob",
        default="MC_O_*",
        help="shell pattern matched against exposure directory basenames, as "
        "run_sequence.py takes it (default: MC_O_*)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="directory for every run's record and logs; must be new or empty",
    )
    parser.add_argument(
        "--config",
        dest="configs",
        action="append",
        type=parse_config,
        metavar="files|LABEL=COLLECTION",
        help="a server configuration to bench. Repeatable; the default is "
        "files and the htm5/htm6/htm7 monster_20250219_aostrim collections",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=2,
        help="times to run the whole matrix, the order reversed on every other "
        "rep (default: 2)",
    )
    parser.add_argument(
        "--refcat-repo",
        help="passed to the server for collection configurations only; by "
        "default the server's own DONUT_SERVER_REFCAT_REPO or "
        "DONUT_SERVER_INPUT_BUTLER",
    )
    parser.add_argument("--port", type=int, default=endpoint.DEFAULT_PORT)
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="run_sequence.py's cadence period, in seconds (default: 0, back to back)",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=STARTUP_TIMEOUT_S,
        help=f"seconds to wait for a server to be ready (default: {STARTUP_TIMEOUT_S:.0f})",
    )
    parser.add_argument(
        "--keep-stamps",
        action="store_true",
        help="keep each run's image tables instead of deleting them; they are "
        "tens of MB an exposure, for every exposure of every run",
    )
    args = parser.parse_args(argv)
    # Absolute, because the server and run_sequence.py are handed paths under
    # it and neither should have to share this process's idea of the cwd.
    args.out = os.path.abspath(args.out)

    configs = args.configs or [parse_config(text) for text in DEFAULT_CONFIGS]
    labels = [config.label for config in configs]
    if len(set(labels)) != len(labels):
        parser.error(f"--config labels must be distinct: {labels}")
    if args.reps < 1:
        parser.error("--reps must be >= 1")

    launcher = shutil.which("donutServer.py")
    if launcher is None:
        parser.error("donutServer.py is not on PATH; `setup -kr .` and build with scons")
    if launcher_is_stale(launcher):
        parser.error(f"{launcher} is older than {LAUNCHER_SRC}; rebuild it with `scons shebang`")
    if port_in_use(args.port):
        parser.error(
            f"something is already listening on port {args.port}; stop it or pass --port"
        )
    if os.path.isdir(args.out) and os.listdir(args.out):
        parser.error(f"--out {args.out!r} is not empty")
    try:
        directories = run_sequence.discover_dirs(args.root, args.glob)
    except RuntimeError as exc:
        parser.error(str(exc))
    if not directories:
        parser.error(f"--glob {args.glob!r} matched no directories in {args.root!r}")
    os.makedirs(args.out, exist_ok=True)

    runs = plan(configs, args.reps)
    n = len(directories)
    print(f"{n} exposure(s) in {args.root!r}, {len(runs)} run(s) -> {args.out}")
    for config in configs:
        print(f"  {config.label}: {config.collection or 'the <htmid>.fits tree'}")

    statuses: list[tuple[str, str]] = []
    for index, (rep, config) in enumerate(runs, start=1):
        name = f"r{rep}-{config.label}"
        print(f"\n### [{index}/{len(runs)}] {name}", flush=True)
        status = run_one(args, launcher, extra, config, name, n)
        if status != "ok":
            print(f"  FAILED: {status}")
        statuses.append((name, status))

    failed = [(name, status) for name, status in statuses if status != "ok"]
    print(f"\n{len(runs) - len(failed)}/{len(runs)} run(s) completed")
    for name, status in failed:
        print(f"  {name}: {status}")
    print(f"\n  {os.path.join(SCRIPTS_DIR, 'refcat_bench_summary.py')} {args.out}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
