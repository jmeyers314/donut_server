#!/usr/bin/env python
"""Start the donut_server FastAPI app.

Environment setup is the caller's business: source loadLSST.zsh, `setup
lsst_distrib`, `setup -kr ~/src/ts_wep`, `setup -kr .`, and point the three
DONUT_SERVER_*_DIR variables at your data. See README.md.

There is no DYLD_LIBRARY_PATH remap here, unlike the run_server.sh this
replaces. macOS SIP strips DYLD_* from children of system-volume binaries, and
`#!/usr/bin/env python` was one -- but scons rewrites that shebang to the
absolute conda interpreter, which is not SIP-protected, so DYLD_LIBRARY_PATH
survives into this process and the remap is dead code. Running this file
straight out of bin.src/ rather than the built bin/ will fail to import afw for
exactly that reason.
"""
import argparse
import os
import secrets

# Stdlib-only, so neither breaches this process's rule about keeping the stack
# out: see the note on uvicorn.run below.
#
# `clamp_threads` holds BLAS/OpenMP at one thread by being imported, so the
# task's 8 fork workers don't each fork with a live thread pool. Here is early
# enough, and measured: neither uvicorn nor fastapi imports numpy, so nothing
# has bound a thread pool by the time the coordinator is imported -- which
# verifies it at startup regardless.
from lsst.ts.donut_server import clamp_threads  # noqa: F401  # isort: skip
from lsst.ts.donut_server import endpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=endpoint.DEFAULT_PORT)
    # Both default to None and are written into the environment below, because that
    # is the only transport that reaches where they are read: uvicorn.run() imports
    # the app by string in this process, and the coordinator children inherit the
    # environment from it. The flags exist for discoverability through --help.
    # Short forms follow `pipetask run`: -j is the process count
    # (--processes there), -n the cores one quantum may use
    # (--cores-per-quantum).
    parser.add_argument(
        "-j",
        "--num-flights",
        type=int,
        help="coordinator processes to run, each able to compute one job at a time "
        "(default 2; DONUT_SERVER_NUM_FLIGHTS)",
    )
    parser.add_argument(
        "-n",
        "--num-workers",
        type=int,
        help="cores the task may fork over per push, not divided between flights "
        "(default 8; DONUT_SERVER_NUM_WORKERS)",
    )
    parser.add_argument(
        "--num-plot-flights",
        type=int,
        help="processes drawing diagnostic plots, off the Zernike path; 0 disables "
        "plotting entirely (default 1; DONUT_SERVER_NUM_PLOT_FLIGHTS)",
    )
    # Giving a repo is what selects the butler calib backend -- there is no
    # --calib-backend flag, because the repo is the only thing that backend needs
    # that the files one cannot use. Short forms match donutClient.py's -b/-i,
    # which in turn match `pipetask run`.
    parser.add_argument(
        "-b",
        "--butler-repo",
        help="butler repo root or alias to resolve calibs from, valid for the "
        "exposure's time; without this they are read from the flat FITS tree "
        "under DONUT_SERVER_CALIB_DIR (DONUT_SERVER_BUTLER_REPO)",
    )
    parser.add_argument(
        "-i",
        "--butler-collections",
        help="comma-separated collections to resolve calibs from, highest priority "
        "first; only meaningful with --butler-repo "
        "(default LSSTCam/defaults; DONUT_SERVER_BUTLER_COLLECTIONS)",
    )
    # Naming a collection is what selects the butler refcat backend, for the same
    # reason --butler-repo selects the calib one. There is deliberately no level
    # flag: the shard level is a property of the collection's dataset type and is
    # read off it, so htm5/htm6/htm7 differ by this one argument.
    parser.add_argument(
        "--refcat-collection",
        help="comma-separated collections to read reference catalog shards from; "
        "without this they are read from the <htmid>.fits tree under "
        "DONUT_SERVER_REFCAT_DIR (DONUT_SERVER_REFCAT_COLLECTION)",
    )
    parser.add_argument(
        "--refcat-repo",
        help="butler repo root or alias holding the reference catalog, when it is "
        "not the one calibs come from; only meaningful with --refcat-collection "
        "(default --butler-repo; DONUT_SERVER_REFCAT_REPO)",
    )
    # Default-on, with a flag to get the raw log back. One open dashboard is
    # ~2.5 access lines a second, which buries the one line a push emits -- and
    # the lines it hides are the ones that carry no information: a successful
    # GET on a route whose whole job is to be polled.
    parser.add_argument(
        "--access-log-polls",
        action="store_true",
        help="log the dashboard's successful polls too (/health, /admin/jobs, "
        "/admin/log, /admin/plots, /admin/exposures); they are dropped by "
        "default so compute activity is visible. Errors on those routes are "
        "always logged",
    )
    args = parser.parse_args()

    # These flags *are* a way of setting the environment variables, which is the
    # only transport that reaches where they are read -- so a flag assigns,
    # overriding whatever was exported. Each defaults to None, and None means
    # "not given", leaving an exported value in place. Precedence is therefore
    # flag > exported > default, the usual way round.
    for flag, var in (
        (args.num_flights, "DONUT_SERVER_NUM_FLIGHTS"),
        (args.num_workers, "DONUT_SERVER_NUM_WORKERS"),
        (args.num_plot_flights, "DONUT_SERVER_NUM_PLOT_FLIGHTS"),
        (args.butler_repo, "DONUT_SERVER_BUTLER_REPO"),
        (args.butler_collections, "DONUT_SERVER_BUTLER_COLLECTIONS"),
        (args.refcat_collection, "DONUT_SERVER_REFCAT_COLLECTION"),
        (args.refcat_repo, "DONUT_SERVER_REFCAT_REPO"),
    ):
        if flag is not None:
            os.environ[var] = str(flag)

    # A repo implies the butler backend; no repo implies the files one. The
    # coordinator still reads DONUT_SERVER_CALIB_BACKEND -- it is the backend's
    # own contract and what the tests set -- so this derives it rather than
    # replacing it.
    #
    # Naming a repo on the command line is as explicit as it gets, so it wins
    # over an exported backend; a repo that arrived in the environment only
    # defaults it, leaving an exported DONUT_SERVER_CALIB_BACKEND=files able to
    # pin the files backend while a repo stays exported for another run.
    if args.butler_repo is not None:
        os.environ["DONUT_SERVER_CALIB_BACKEND"] = "butler"
    elif os.environ.get("DONUT_SERVER_BUTLER_REPO"):
        os.environ.setdefault("DONUT_SERVER_CALIB_BACKEND", "butler")

    # Collections without a repo would otherwise be silently ignored: they only
    # ever reach the butler backend, so this is someone expecting calibs to come
    # from a repo they have not named.
    if os.environ.get("DONUT_SERVER_BUTLER_COLLECTIONS") and not os.environ.get(
        "DONUT_SERVER_BUTLER_REPO"
    ):
        parser.error(
            f"{'--butler-collections' if args.butler_collections else 'DONUT_SERVER_BUTLER_COLLECTIONS'}"
            " needs a repo; pass --butler-repo (or export DONUT_SERVER_BUTLER_REPO). "
            "Without one, calibs come from DONUT_SERVER_CALIB_DIR and no "
            "collection is consulted"
        )

    # An exported backend with no repo to resolve from. Caught here because
    # otherwise it comes up looking healthy: nothing on the startup path resolves
    # a calib, so both flights spawn, /health reports ready, and every /prepare
    # then fails with a 500.
    #
    # That the repo *resolves* is deliberately not checked: that needs
    # Butler.from_config, and keeping the stack out of this process is
    # load-bearing (uvicorn.run imports the app in-process below). The
    # coordinator validates it at the first resolve.
    if os.environ.get("DONUT_SERVER_CALIB_BACKEND") == "butler" and not os.environ.get(
        "DONUT_SERVER_BUTLER_REPO"
    ):
        parser.error(
            "DONUT_SERVER_CALIB_BACKEND=butler needs a repo; pass --butler-repo "
            "(or export DONUT_SERVER_BUTLER_REPO)"
        )

    # A collection implies the butler refcat backend, exactly as a repo implies
    # the butler calib one, and with the same precedence: naming it on the command
    # line wins over an exported backend, while a collection that merely arrived
    # in the environment only defaults it.
    if args.refcat_collection is not None:
        os.environ["DONUT_SERVER_REFCAT_BACKEND"] = "butler"
    elif os.environ.get("DONUT_SERVER_REFCAT_COLLECTION"):
        os.environ.setdefault("DONUT_SERVER_REFCAT_BACKEND", "butler")

    # The two things this process can check about a butler refcat without
    # importing the stack: that there is a collection to read, and a repo to read
    # it from. Whether the collection exists, what dataset type it holds and what
    # HTM level that is sharded at are the coordinator's to resolve -- see
    # check_refcat_config, which is where a wrong answer becomes fatal.
    if os.environ.get("DONUT_SERVER_REFCAT_BACKEND") == "butler":
        if not os.environ.get("DONUT_SERVER_REFCAT_COLLECTION"):
            parser.error(
                "DONUT_SERVER_REFCAT_BACKEND=butler needs a collection; pass "
                "--refcat-collection (or export DONUT_SERVER_REFCAT_COLLECTION)"
            )
        if not (
            os.environ.get("DONUT_SERVER_REFCAT_REPO")
            or os.environ.get("DONUT_SERVER_BUTLER_REPO")
        ):
            parser.error(
                "--refcat-collection needs a repo; pass --refcat-repo, or "
                "--butler-repo to read the refcat from the same repo as the calibs "
                "(or export DONUT_SERVER_REFCAT_REPO / DONUT_SERVER_BUTLER_REPO)"
            )
    elif os.environ.get("DONUT_SERVER_REFCAT_REPO"):
        # A repo with no collection would otherwise be silently ignored: it reaches
        # the butler refcat backend alone, so this is someone expecting shards out
        # of a repo and getting them off disk.
        parser.error(
            f"{'--refcat-repo' if args.refcat_repo else 'DONUT_SERVER_REFCAT_REPO'}"
            " needs a collection; pass --refcat-collection (or export "
            "DONUT_SERVER_REFCAT_COLLECTION). Without one, reference catalog "
            "shards come from DONUT_SERVER_REFCAT_DIR and no repo is opened"
        )

    # Owned here so the path can be announced; logtail falls back to the same
    # cwd default when this is unset (e.g. coordinator's own smoke test).
    log = os.environ.setdefault(
        "DONUT_SERVER_LOG", os.path.join(os.getcwd(), "donut_server.log")
    )
    print(f"Pipeline logs (INFO and above) -> {log}")
    print(f"  tail -f {log}")

    # Announced because "how many lanes is this running" is the first thing to
    # check when throughput looks wrong.
    print(
        f"Flights: {os.environ.get('DONUT_SERVER_NUM_FLIGHTS', '2')}"
        f"  workers/push: {os.environ.get('DONUT_SERVER_NUM_WORKERS', '8')}"
        f"  plot flights: {os.environ.get('DONUT_SERVER_NUM_PLOT_FLIGHTS', '1')}"
    )

    # Which calibs are in use, for the same reason -- and since the backend is
    # now inferred from whether a repo was given, the line has to name the source
    # it chose, not just the choice. Read back out of the environment so it
    # reports what the coordinator will actually see, including values that came
    # from the shell rather than a flag.
    backend = os.environ.get("DONUT_SERVER_CALIB_BACKEND", "files")
    if backend == "butler":
        collections = os.environ.get("DONUT_SERVER_BUTLER_COLLECTIONS", "LSSTCam/defaults")
        print(f"Calibs: butler  repo={os.environ.get('DONUT_SERVER_BUTLER_REPO', '<unset>')}")
        print(f"  collections={collections}")
    elif backend == "files":
        # Not resolved through coordinator.calib_dir(), which raises when unset:
        # importing it would pull the stack into this process. An unset dir is
        # the coordinator's error to report, so just say it is unset.
        print(
            f"Calibs: files  dir="
            f"{os.environ.get('DONUT_SERVER_CALIB_DIR', '<unset>')}"
        )
    else:
        # Reported rather than folded into the files branch, which would print a
        # calib dir this server is never going to read. Not rejected here: the
        # valid set belongs to coordinator.calib_backend(), which raises naming
        # it -- but only at the first /prepare, so say so now.
        print(f"Calibs: {backend!r} is not a known backend; /prepare will fail")

    # And where the reference catalog comes from, which is now a choice too. The
    # level is deliberately absent: it is read off the collection's dataset type
    # by the coordinator, and resolving it here would mean importing the stack.
    refcat = os.environ.get("DONUT_SERVER_REFCAT_BACKEND", "files")
    if refcat == "butler":
        repo = os.environ.get("DONUT_SERVER_REFCAT_REPO") or os.environ.get(
            "DONUT_SERVER_BUTLER_REPO", "<unset>"
        )
        print(f"Refcat: butler  repo={repo}")
        print(f"  collections={os.environ.get('DONUT_SERVER_REFCAT_COLLECTION', '<unset>')}")
    elif refcat == "files":
        print(f"Refcat: files  dir={os.environ.get('DONUT_SERVER_REFCAT_DIR', '<unset>')}")
    else:
        print(f"Refcat: {refcat!r} is not a known backend; /prepare will fail")

    # Still generated even though the dashboard no longer asks for one: the token is
    # what protects /prepare and /push from the network. Callers on this host are
    # exempt, so it is only needed by a producer running somewhere else.
    if not os.environ.get("DONUT_SERVER_TOKEN"):
        token = secrets.token_hex(16)
        os.environ["DONUT_SERVER_TOKEN"] = token
        print("DONUT_SERVER_TOKEN not set; generated one for this run:")
        print(f"  {token}")
        print("Only remote clients need it; on this host nothing does:")
        print(f"  donutClient.py --host http://{args.host}:{args.port} --token {token} --visit <visit>")

    import uvicorn

    if not args.access_log_polls:
        # Imports the app's module in this process, which uvicorn.run is about to
        # do anyway by string. The filter is attached to the "uvicorn.access"
        # logger, which survives uvicorn's own dictConfig, so installing it here
        # rather than after run() -- where there is no "after" -- works.
        from lsst.ts.donut_server import server as _server

        _server.quiet_dashboard_polls()
        print("Dashboard polls are not in the access log (--access-log-polls shows them)")

    # By import string rather than by object: uvicorn resolves it after its own
    # setup, and this is the form that supports --reload if it is ever wanted.
    uvicorn.run("lsst.ts.donut_server.server:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
