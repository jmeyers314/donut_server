"""Coordinator liveness, restart and error-surface tests.

Deliberately imports no part of the LSST stack, at module scope or anywhere else:
Coord is driven against `tests/fake_coordinator`, injected through Coord's ctor
seams, so this module runs anywhere and needs no calibs.

pytest_asyncio is not installed, so every test is a sync function that drives one
async body through asyncio.run().
"""
from __future__ import annotations

import asyncio
import os
import signal
import time
from contextlib import asynccontextmanager
from multiprocessing import shared_memory
from multiprocessing.connection import wait as mp_wait

import pytest
from fastapi.testclient import TestClient

import fake_coordinator
from lsst.ts.donut_server import protocol
from lsst.ts.donut_server import server
from lsst.ts.donut_server import tmpfs
from lsst.ts.donut_server.server import (
    Coord,
    CoordinatorLost,
    CoordinatorUnavailable,
    CoordState,
)

# Small enough that a test never touches the 513 MB production block.
TEST_SHM_SIZE = 4096

# /prepare requires it. Never parsed here -- the front-end validates its shape
# only, and the fake coordinator does not resolve calibs at all -- so any
# plausible ISO-8601 string serves.
CALIB_TIME = "2026-07-14T05:42:02.206"

# The fake only needs to be spawned, not to import afw + ts_wep, so bring-up is
# well under a second; these bounds are loose enough for a loaded machine.
READY_TIMEOUT_S = 30.0
DETECT_TIMEOUT_S = 5.0


def make_coord(script=(), **kwargs):
    kwargs.setdefault("backoff", (0.0, 0.0, 0.0))
    return Coord(
        target=fake_coordinator.main,
        target_args=(list(script),),
        shm_size=TEST_SHM_SIZE,
        **kwargs,
    )


@asynccontextmanager
async def started(coord):
    await coord.start()
    try:
        yield coord
    finally:
        await coord.aclose()


async def wait_for(predicate, timeout=READY_TIMEOUT_S, what="condition"):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out after {timeout}s waiting for {what}")
        await asyncio.sleep(0.02)


async def wait_ready(coord, timeout=READY_TIMEOUT_S):
    await wait_for(lambda: coord.state is CoordState.READY, timeout, "READY")


async def wait_generation(coord, generation, timeout=READY_TIMEOUT_S):
    await wait_for(
        lambda: coord.generation >= generation and coord.state is CoordState.READY,
        timeout,
        f"generation {generation}",
    )


# --------------------------------------------------------------- 1. the seam


def test_fake_child_is_spawnable_and_says_hello():
    """Validates the seam itself before anything depends on it: the fake is
    importable in a spawned child and completes the hello handshake."""

    async def body():
        async with started(make_coord()) as coord:
            await wait_ready(coord)
            assert coord.generation == 1
            assert coord.spawns == 1
            assert coord.child_pid is not None
            resp = await coord.send_command({"cmd": "ping", "echo": "hi"})
            assert resp["ok"] is True
            assert resp["echo"] == "hi"

    asyncio.run(body())


# ------------------------------------------- 2. the parent closes the child end


def test_a_lone_dead_child_does_let_the_pipe_reach_eof():
    """Baseline for the test below: with no descendants holding a copy of the
    child end, EOF *is* reachable and a plain recv() would raise."""

    async def body():
        async with started(make_coord()) as coord:
            await wait_ready(coord)
            conn = coord._conn
            os.kill(coord.child_pid, signal.SIGKILL)
            assert conn.poll(DETECT_TIMEOUT_S) is True, "pipe never became readable"
            with pytest.raises(EOFError):
                conn.recv()

    asyncio.run(body())


def test_a_forked_grandchild_makes_both_fd_wakeup_sources_useless():
    """The measured reason _await_reply must poll proc.is_alive().

    The coordinator's fork workers inherit copies of both the pipe fd and the spawn
    sentinel's write end. So once the coordinator dies with a worker still up,
    neither fd-based source reports it: the sentinel stays unreadable, and the pipe
    never reaches EOF either -- even though the parent correctly closed its own copy
    of the child end. A plain recv() blocks indefinitely right here. waitpid(WNOHANG)
    is the only source that tells the truth, which is what makes the poll loop the
    actual fix for the wedge.
    """

    async def body():
        async with started(make_coord(["fork_holder"])) as coord:
            await wait_ready(coord)
            conn, proc = coord._conn, coord._proc
            # Provoke the crash directly rather than through send_command, so this
            # test observes the raw fds instead of the detection built on them.
            conn.send({"cmd": "ping"})
            await wait_for(lambda: not proc.is_alive(), 10.0, "the child to exit")

            assert mp_wait([proc.sentinel], timeout=1.0) == [], "sentinel was readable"
            assert conn.poll(1.0) is False, "pipe reached EOF"

    asyncio.run(body())


# ------------------------------------------------------ 3-4. prompt detection


def test_dead_child_is_detected_not_hung():
    """The regression test for the permanent-deadlock bug: a command whose child
    dies must raise promptly rather than block forever under _lock."""

    async def body():
        async with started(make_coord(["crash"])) as coord:
            await wait_ready(coord)
            t0 = time.monotonic()
            with pytest.raises(CoordinatorLost):
                await asyncio.wait_for(
                    coord.send_command({"cmd": "ping"}), timeout=DETECT_TIMEOUT_S * 2
                )
            assert time.monotonic() - t0 < DETECT_TIMEOUT_S
            assert coord.last_loss is not None
            assert coord.last_loss["provoked_by"] == "ping"

    asyncio.run(body())


def test_detection_is_prompt_when_a_grandchild_holds_the_sentinel():
    """Fails if detection relies on the spawn sentinel alone.

    popen_fork closes only the fds it creates, so a forked grandchild inherits a
    copy of the sentinel's write end and holds it unreadable. This is the
    crash-during-runQuantum shape, i.e. the likeliest real crash.
    """

    async def body():
        async with started(make_coord(["fork_holder"])) as coord:
            await wait_ready(coord)
            t0 = time.monotonic()
            with pytest.raises(CoordinatorLost):
                await asyncio.wait_for(
                    coord.send_command({"cmd": "ping"}), timeout=DETECT_TIMEOUT_S * 2
                )
            assert time.monotonic() - t0 < DETECT_TIMEOUT_S

    asyncio.run(body())


def test_truncated_reply_is_a_loss_not_a_hang():
    """half_reply announces 1 KB and sends 16 bytes: the EOFError/OSError branch."""

    async def body():
        async with started(make_coord(["half_reply"])) as coord:
            await wait_ready(coord)
            with pytest.raises(CoordinatorLost):
                await asyncio.wait_for(
                    coord.send_command({"cmd": "ping"}), timeout=DETECT_TIMEOUT_S * 2
                )

    asyncio.run(body())


# ----------------------------------------------------------- 5-8. restart ladder


def test_restart_produces_a_working_child():
    async def body():
        async with started(make_coord(["crash"])) as coord:
            await wait_ready(coord)
            with pytest.raises(CoordinatorLost):
                await coord.send_command({"cmd": "ping"})
            await wait_generation(coord, 2)
            assert coord.spawns == 2
            assert coord.state is CoordState.READY
            resp = await coord.send_command({"cmd": "ping"})
            assert resp["ok"] is True

    asyncio.run(body())


def test_concurrent_losses_cause_exactly_one_restart():
    async def body():
        async with started(make_coord(["crash"])) as coord:
            await wait_ready(coord)
            results = await asyncio.gather(
                *(coord.send_command({"cmd": "ping"}) for _ in range(3)),
                return_exceptions=True,
            )
            lost = [r for r in results if isinstance(r, CoordinatorLost)]
            unavailable = [r for r in results if isinstance(r, CoordinatorUnavailable)]
            assert len(lost) == 1, results
            # The other two arrive mid-restart and are told to come back, rather
            # than being retried against a child that is not there yet.
            assert len(unavailable) == 2, results
            await wait_generation(coord, 2)
            assert coord.spawns == 2

    asyncio.run(body())


def test_bounded_attempts_end_in_degraded():
    async def body():
        coord = Coord(
            target=fake_coordinator.exit_before_hello,
            target_args=([],),
            shm_size=TEST_SHM_SIZE,
            max_restart_attempts=2,
            backoff=(0.0, 0.0),
        )
        async with started(coord):
            await wait_for(
                lambda: coord.state is CoordState.DEGRADED, READY_TIMEOUT_S, "DEGRADED"
            )
            assert coord.spawns == 2
            assert coord.degraded_reason
            with pytest.raises(CoordinatorUnavailable):
                await coord.send_command({"cmd": "ping"})
            # Terminal: no further spawns without POST /admin/restart.
            assert coord.spawns == 2

    asyncio.run(body())


def test_a_fatal_config_error_is_not_retried():
    """A misconfigured service must fail fast, not look like a crash loop.

    The distinction that matters: `exit_before_hello` above spawns
    max_restart_attempts times before DEGRADED, because a child that merely died
    might not die again. A child that *reported* a config error will reach the
    same conclusion every time -- it re-reads the same environment -- so one
    spawn is the whole budget, and the operator is told rather than left to read
    a restart count.
    """

    async def body():
        fatal: list = []
        coord = Coord(
            target=fake_coordinator.fatal_before_hello,
            target_args=([],),
            shm_size=TEST_SHM_SIZE,
            max_restart_attempts=3,
            backoff=(0.0, 0.0, 0.0),
            on_fatal=fatal.append,
        )
        async with started(coord):
            # Waits for the on_fatal callback, not for DEGRADED: the state flips
            # first and the callback fires after an awaited reap, so a waiter
            # that stops at DEGRADED can read `fatal` while it is still empty.
            # The callback is the strictly later signal, so it implies both.
            await wait_for(lambda: fatal, READY_TIMEOUT_S, "the on_fatal callback")
            assert coord.state is CoordState.DEGRADED
            # One spawn, not three: the retry ladder was skipped entirely.
            assert coord.spawns == 1
            assert fatal == [fake_coordinator.FATAL_REASON]
            # Reported as a misconfiguration, not as "gave up after N attempts".
            assert coord.fatal_reason == fake_coordinator.FATAL_REASON
            # Still answers requests rather than hanging on _ready_event, so a
            # producer mid-flight gets a 503 instead of STARTUP_WAIT_S of silence.
            with pytest.raises(CoordinatorUnavailable):
                await coord.send_command({"cmd": "ping"})
            assert coord.spawns == 1

    asyncio.run(body())


def test_fatal_config_error_takes_the_server_down():
    """The default on_fatal signals the process; the pool wires it to every flight.

    Asserted through the handler rather than by letting it run: the production
    handler SIGTERMs this process, which under pytest would kill the test run.
    """
    assert server._fatal_config_handler is not None

    async def body():
        fatal: list = []
        pool = server.FlightPool(
            2,
            target=fake_coordinator.fatal_before_hello,
            target_args=([],),
            shm_size=TEST_SHM_SIZE,
            max_restart_attempts=1,
            backoff=(0.0,),
            on_fatal=fatal.append,
        )
        await pool.start()
        try:
            # One report per flight, waited for directly rather than via each
            # flight's DEGRADED: see the sibling test on why the state flip
            # lands before the callback.
            await wait_for(
                lambda: len(fatal) == len(pool.flights),
                READY_TIMEOUT_S,
                "every flight's on_fatal callback",
            )
            assert all(c.state is CoordState.DEGRADED for c in pool.flights)
            # Both flights report: the handler, not the caller, is what
            # de-duplicates -- see _FATAL_REPORTED.
            assert fatal == [fake_coordinator.FATAL_REASON] * 2
        finally:
            await pool.aclose()

    asyncio.run(body())


def test_fatal_report_is_deduplicated():
    """N flights find the same bad repo; the operator sees one banner and one signal."""
    server._FATAL_REPORTED.clear()
    signalled = []
    try:
        orig = server.os.kill
        server.os.kill = lambda pid, sig: signalled.append((pid, sig))
        server._fatal_config_handler("bad repo")
        server._fatal_config_handler("bad repo")
        assert signalled == [(os.getpid(), signal.SIGTERM)]
    finally:
        server.os.kill = orig
        server._FATAL_REPORTED.clear()


def test_a_successful_hello_resets_the_failure_counter():
    """So that unrelated crashes hours apart never accumulate into DEGRADED."""

    async def body():
        async with started(make_coord(["crash"])) as coord:
            await wait_ready(coord)
            assert coord.restart_attempts == 0
            with pytest.raises(CoordinatorLost):
                await coord.send_command({"cmd": "ping"})
            await wait_generation(coord, 2)
            assert coord.restart_attempts == 0

    asyncio.run(body())


# ------------------------------------------------------------- 9. re-priming


def test_last_prepare_is_replayed_after_a_restart():
    async def body():
        # Command 1 is the prepare (fine); command 2 crashes the child.
        async with started(make_coord([None, "crash"])) as coord:
            await wait_ready(coord)
            resp = await coord.send_command({"cmd": "prepare", "physical_filter": "r_57"})
            assert resp["seen"] == 1
            assert coord.primed_args == {"cmd": "prepare", "physical_filter": "r_57"}

            with pytest.raises(CoordinatorLost):
                await coord.send_command({"cmd": "ping"})
            await wait_generation(coord, 2)

            # The replacement child has already handled the replayed prepare, so
            # this command is its second -- no /prepare from the producer.
            resp = await coord.send_command({"cmd": "ping"})
            assert resp["seen"] == 2
            assert coord.primed_args == {"cmd": "prepare", "physical_filter": "r_57"}

    asyncio.run(body())


def test_config_overrides_are_replayed_verbatim_and_refresh_the_snapshot():
    """The whole reason overrides ride on /prepare rather than their own endpoint.

    Two things must hold after a restart. The override list -- including the full -C
    body, which no echo ever carries -- has to be replayed, or the replacement child
    would silently run defaults while /health still claimed it was primed. And the
    cached config snapshot has to advance to the new generation, which is the part
    that was structurally easy to get wrong: _reprime talks to the child through
    _exchange directly, bypassing send_command, so caching done only there would
    never run on this path.
    """
    prepare = {
        "cmd": "prepare",
        "physical_filter": "r_57",
        "config_overrides": [
            {"kind": "value", "field": "maxFitScatter", "value": "2.0"},
            {"kind": "python", "name": "/home/op/tweaks.py", "text": "config.savePlots = True\n"},
        ],
    }

    async def body():
        # Command 1 is the prepare (fine); command 2 crashes the child.
        async with started(make_coord([None, "crash"])) as coord:
            await wait_ready(coord)
            await coord.send_command(dict(prepare))
            first = coord.config_snapshot
            assert first is not None and first.generation == 1

            with pytest.raises(CoordinatorLost):
                await coord.send_command({"cmd": "ping"})
            await wait_generation(coord, 2)

            # Replayed verbatim: the -C body survives the round trip intact.
            assert coord.primed_args == prepare
            # ...and the snapshot now describes the *new* child, so /config does not
            # report stale for a coordinator that is in fact correctly primed.
            assert coord.config_snapshot.generation == 2
            assert coord.config_snapshot.dump != first.dump  # fake keys it on pid
            # The digest is retained for /health, still without the body.
            assert coord.config_snapshot.overrides[1]["name"] == "/home/op/tweaks.py"
            assert "text" not in coord.config_snapshot.overrides[1]

    asyncio.run(body())


def test_prepare_is_not_replayed_when_a_prepare_provoked_the_crash():
    """Anti-crash-loop: replaying the command that killed the last child would
    very likely kill this one too."""

    async def body():
        # Command 1 (a prepare) succeeds and is cached; command 2 (also a
        # prepare) crashes the child.
        async with started(make_coord([None, "crash"])) as coord:
            await wait_ready(coord)
            await coord.send_command({"cmd": "prepare", "physical_filter": "r_57"})
            with pytest.raises(CoordinatorLost):
                await coord.send_command({"cmd": "prepare", "physical_filter": "g_6"})
            await wait_generation(coord, 2)

            resp = await coord.send_command({"cmd": "ping"})
            assert resp["seen"] == 1, "prepare was replayed despite provoking the crash"

    asyncio.run(body())


# ---------------------------------------------------------------- 10. fd hygiene


def test_no_fd_leak_across_restarts():
    """Pins proc.close() and both Connection.close()s."""

    def fd_count():
        return len(os.listdir("/dev/fd"))

    async def body():
        async with started(make_coord()) as coord:
            await wait_ready(coord)
            baseline = fd_count()
            for _ in range(5):
                generation = coord.generation
                coord.request_restart("fd leak probe")
                await wait_generation(coord, generation + 1)
            assert coord.spawns == 6
            assert abs(fd_count() - baseline) <= 2

    asyncio.run(body())


# --------------------------------------------------- 11-12. wedged but alive


def test_aclose_is_prompt_with_a_hanging_child():
    async def body():
        coord = make_coord(["hang"])
        await coord.start()
        await wait_ready(coord)
        name = coord.shm.name
        stuck = asyncio.create_task(coord.send_command({"cmd": "ping"}))
        await asyncio.sleep(0.5)
        assert coord.in_flight == 1

        t0 = time.monotonic()
        await coord.aclose()
        assert time.monotonic() - t0 < 10.0

        with pytest.raises(CoordinatorLost):
            await stuck
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)

    asyncio.run(body())


def test_admin_restart_recovers_a_hanging_child():
    async def body():
        async with started(make_coord(["hang"])) as coord:
            await wait_ready(coord)
            wedged_pid = coord.child_pid
            stuck = asyncio.create_task(coord.send_command({"cmd": "ping"}))
            await asyncio.sleep(0.5)

            # is_alive() cannot see a wedged-but-alive child, by design; this is
            # the operator's handle for it.
            assert coord.is_alive() is True
            assert coord.request_restart("wedged") == wedged_pid

            with pytest.raises(CoordinatorLost):
                await stuck
            await wait_generation(coord, 2)
            resp = await coord.send_command({"cmd": "ping"})
            assert resp["ok"] is True

    asyncio.run(body())


def test_admin_restart_is_the_way_out_of_degraded():
    async def body():
        coord = Coord(
            target=fake_coordinator.exit_before_hello,
            target_args=([],),
            shm_size=TEST_SHM_SIZE,
            max_restart_attempts=1,
            backoff=(0.0,),
        )
        async with started(coord):
            await wait_for(
                lambda: coord.state is CoordState.DEGRADED, READY_TIMEOUT_S, "DEGRADED"
            )
            # A restart can only help if the target is fixed, which for the fake
            # means swapping it -- the point here is that DEGRADED is escapable.
            coord._target = fake_coordinator.main
            coord.request_restart("operator")
            await wait_generation(coord, 1)
            assert coord.state is CoordState.READY

    asyncio.run(body())


# ------------------------------------------------------------- 13. endpoints

TOKEN = "test-token"


def make_pool(*coords):
    """A FlightPool wrapping already-built Coords, bypassing its own construction.

    The endpoint tests below each want a specific misbehaving child, which is
    expressed through Coord's ctor seams -- so the pool is assembled around the
    Coords rather than asked to build them.
    """
    pool = server.FlightPool.__new__(server.FlightPool)
    pool.flights = list(coords)
    for i, coord in enumerate(coords):
        coord.index = i
        coord._on_restart = pool._loss_handler(i)
    pool._by_job = {}
    pool._last_used = [0.0] * len(coords)
    pool._queued = [0] * len(coords)
    return pool


def make_client(monkeypatch, *coords):
    monkeypatch.setenv("DONUT_SERVER_TOKEN", TOKEN)
    # lifespan reads the module global, so this must be patched before entering.
    monkeypatch.setattr(server, "pool", make_pool(*coords))
    monkeypatch.setattr(server, "JOBS", {})
    return TestClient(server.app)


def auth():
    return {"Authorization": f"Bearer {TOKEN}"}


def poll_until(predicate, timeout=READY_TIMEOUT_S, what="condition"):
    """Sync spin, for tests driving the app through TestClient: its event loop runs
    on another thread, so sleeping here does not block bring-up."""
    deadline = time.monotonic() + timeout
    while True:
        result = predicate()
        if result:
            return result
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.05)


def test_health_is_reachable_without_a_token(monkeypatch):
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        # /health legitimately 503s while the child is still starting, so wait for
        # the ready verdict rather than racing bring-up.
        poll_until(lambda: coord.state is CoordState.READY, what="READY")
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ready", "ready": True}
        assert resp.headers["cache-control"] == "no-store"

        detail = client.get("/health", headers=auth()).json()
        assert detail["n_flights"] == 1
        assert detail["n_ready"] == 1
        (flight,) = detail["flights"]
        assert flight["generation"] == 1
        assert flight["alive"] is True
        assert flight["primed"] is False


def test_health_503s_when_degraded_and_reports_the_exitcode(monkeypatch):
    coord = Coord(
        target=fake_coordinator.exit_before_hello,
        target_args=([],),
        shm_size=TEST_SHM_SIZE,
        max_restart_attempts=1,
        backoff=(0.0,),
    )
    with make_client(monkeypatch, coord) as client:
        poll_until(lambda: coord.state is CoordState.DEGRADED, what="DEGRADED")

        resp = client.get("/health", headers=auth())
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["ready"] is False
        (flight,) = body["flights"]
        assert flight["degraded_reason"]
        # exitcode is the highest-value field in last_loss: 3 here because
        # exit_before_hello calls os._exit(3).
        assert flight["last_loss"]["exitcode"] == 3


def test_prepare_503s_with_a_reason_when_the_coordinator_is_degraded(monkeypatch):
    coord = Coord(
        target=fake_coordinator.exit_before_hello,
        target_args=([],),
        shm_size=TEST_SHM_SIZE,
        max_restart_attempts=1,
        backoff=(0.0,),
    )
    with make_client(monkeypatch, coord) as client:
        poll_until(lambda: coord.state is CoordState.DEGRADED, what="DEGRADED")

        resp = client.post(
            "/prepare",
            json={
                "physical_filter": "r_57",
                "boresight_ra": 1.0,
                "boresight_dec": 2.0,
                "calib_time": CALIB_TIME,
            },
            headers=auth(),
        )
        assert resp.status_code == 503
        assert resp.json()["reason"] == "coordinator_degraded"
        assert resp.headers["retry-after"] == "3600"


def test_push_503s_and_marks_the_job_errored(monkeypatch):
    # Command 1 is the prepare; command 2 (the push) crashes the child.
    coord = make_coord([None, "crash"])
    with make_client(monkeypatch, coord) as client:
        job_id = client.post(
            "/prepare",
            json={
                "physical_filter": "r_57",
                "boresight_ra": 1.0,
                "boresight_dec": 2.0,
                "calib_time": CALIB_TIME,
            },
            headers=auth(),
        ).json()["job_id"]

        blob = protocol.pack_blob({"R00_SW0:img": b"pixels", "R00_SW0:meta": b"meta"})
        resp = client.post(f"/push/{job_id}", content=blob, headers=auth())
        assert resp.status_code == 503
        assert resp.json()["reason"] == "coordinator_lost"
        assert resp.headers["retry-after"] == "30"

        # /status and /result must agree with what the client just saw, rather
        # than long-polling a job that can never finish.
        assert client.get(f"/status/{job_id}", headers=auth()).json()["state"] == "ERROR"
        result = client.get(f"/result/{job_id}", headers=auth()).json()
        assert result["ready"] is True
        assert result["state"] == "ERROR"


def test_health_503s_while_starting(monkeypatch):
    """A child partway through its imports is alive but cannot answer anything, so
    /health must not call it ready. is_alive() alone would."""
    coord = Coord(
        target=fake_coordinator.hang_before_hello,
        target_args=([],),
        shm_size=TEST_SHM_SIZE,
    )
    with make_client(monkeypatch, coord) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        assert resp.json() == {"status": "starting", "ready": False}
        assert coord.is_alive() is True


# ------------------------------------------------------------- 14. the pool

def prepare(client, physical_filter="r_57"):
    return client.post(
        "/prepare",
        json={
            "physical_filter": physical_filter,
            "boresight_ra": 1.0,
            "boresight_dec": 2.0,
            "calib_time": CALIB_TIME,
        },
        headers=auth(),
    )


def push_blob():
    return protocol.pack_blob({"R00_SW0:img": b"pixels", "R00_SW0:meta": b"meta"})


def test_each_flight_gets_its_own_child():
    """The whole basis of the pool: N Coords are N processes with N shared blocks,
    not N views onto one. Distinct pids is the cheapest proof."""

    async def body():
        pool = server.FlightPool(
            2,
            target=fake_coordinator.main,
            target_args=([],),
            shm_size=TEST_SHM_SIZE,
            backoff=(0.0, 0.0, 0.0),
        )
        await pool.start()
        try:
            for coord in pool.flights:
                await wait_ready(coord)
            pids = {c.child_pid for c in pool.flights}
            blocks = {c.shm.name for c in pool.flights}
            assert len(pids) == 2
            assert len(blocks) == 2
            assert [c.index for c in pool.flights] == [0, 1]
        finally:
            await pool.aclose()

    asyncio.run(body())


def test_a_loss_on_one_flight_does_not_error_another_flights_job(monkeypatch):
    """The correctness fix the pool needs most. A single-coordinator server could
    safely fail every non-terminal job on a loss; with two lanes that would kill a
    healthy job on the other one, for no reason its producer could diagnose."""
    # Flight 0's second command (its push) crashes the child; flight 1 is healthy.
    with make_client(monkeypatch, make_coord([None, "crash"]), make_coord()) as client:
        for coord in server.pool.flights:
            poll_until(lambda c=coord: c.state is CoordState.READY, what="READY")

        # One job per flight. Distinct physical filters, so the second prepare cannot take
        # select()'s already-primed branch back onto flight 0; LRU then sends it to
        # flight 1, which is asserted rather than assumed.
        a = prepare(client, "r_57").json()
        b = prepare(client, "g_6").json()
        assert (a["flight"], b["flight"]) == (0, 1)

        # Strand b mid-flight by hand: driving a real concurrent push through
        # TestClient would need two threads, and what is under test here is the
        # filtering in _fail_jobs, not the concurrency.
        server.JOBS[b["job_id"]].state = server.JobState.COMPUTING

        resp = client.post(f"/push/{a['job_id']}", content=push_blob(), headers=auth())
        assert resp.status_code == 503
        assert resp.json()["flight"] == 0

        assert server.JOBS[a["job_id"]].state is server.JobState.ERROR
        assert server.JOBS[b["job_id"]].state is server.JobState.COMPUTING


def test_a_repeated_prepare_stays_on_the_flight_that_is_already_primed(monkeypatch):
    """Case 1 of select(): reusing a primed flight is free, and warming the second
    lane with an identical config would only evict something useful from it."""
    with make_client(monkeypatch, make_coord(), make_coord()) as client:
        for coord in server.pool.flights:
            poll_until(lambda c=coord: c.state is CoordState.READY, what="READY")

        first = prepare(client, "r").json()["flight"]
        # A different config goes to the other lane; the original then comes back to
        # the lane still holding it, rather than to the now-LRU one.
        other = prepare(client, "g").json()["flight"]
        again = prepare(client, "r").json()["flight"]

        assert other != first
        assert again == first


def test_a_push_for_an_unrouted_job_falls_back_rather_than_404ing(monkeypatch):
    """The orphaned-push case: the job record exists but the routing entry does
    not. Any flight can serve it -- the push carries prepared_key, which the
    coordinator uses to reload that job's config -- so this must not be an error."""
    with make_client(monkeypatch, make_coord()) as client:
        job_id = prepare(client).json()["job_id"]
        server.pool._by_job.clear()

        resp = client.post(f"/push/{job_id}", content=push_blob(), headers=auth())

        # The fake has no real pipeline, so the interesting assertion is that this
        # reached a flight at all rather than 404ing on the missing route.
        assert resp.status_code != 404
        assert server.pool._by_job[job_id] == 0


def test_health_is_partial_when_one_flight_is_down(monkeypatch):
    """200 with a warning, not 503: a pool with one healthy lane serves every
    request correctly, and a supervisor must not kill it for running slower."""
    broken = Coord(
        target=fake_coordinator.exit_before_hello,
        target_args=([],),
        shm_size=TEST_SHM_SIZE,
        max_restart_attempts=1,
        backoff=(0.0,),
    )
    with make_client(monkeypatch, make_coord(), broken) as client:
        poll_until(lambda: server.pool.flights[0].state is CoordState.READY, what="READY")
        poll_until(lambda: broken.state is CoordState.DEGRADED, what="DEGRADED")

        resp = client.get("/health", headers=auth())
        body = resp.json()

        assert resp.status_code == 200
        assert body["status"] == "partial"
        assert body["ready"] is True
        assert (body["n_flights"], body["n_ready"]) == (2, 1)
        assert body["flights"][1]["status"] == "degraded"

        # And a prepare still succeeds, on the lane that is up.
        assert prepare(client).json()["flight"] == 0


def test_a_flight_counts_the_exposures_it_completed_and_keeps_the_count(monkeypatch):
    """The dashboard's per-lane throughput number, and the two things it must get
    right: only a *completed* push counts, and a restart does not reset it.

    Surviving the restart is the deliberate part. The counter is about what the
    service has served since the front-end came up -- a number an operator reads
    to see whether a lane is pulling its weight -- and one that zeroed on every
    respawn would answer a different question while looking like that one.
    """
    # Commands are prepare, push, prepare, push -- and the fourth crashes the child.
    with make_client(monkeypatch, make_coord([None, None, None, "crash"])) as client:
        coord = server.pool.flights[0]
        poll_until(lambda: coord.state is CoordState.READY, what="READY")
        assert coord.exposures == 0

        job = prepare(client).json()["job_id"]
        # A prepare on its own is not an exposure served: it may never be pushed.
        assert coord.exposures == 0

        assert client.post(f"/push/{job}", content=push_blob(), headers=auth()).status_code == 200
        assert coord.exposures == 1
        assert client.get("/health", headers=auth()).json()["flights"][0]["exposures"] == 1

        # A push that loses the coordinator is not an exposure either, and the one
        # already counted survives the restart that follows.
        failed = prepare(client).json()["job_id"]
        assert client.post(f"/push/{failed}", content=push_blob(), headers=auth()).status_code == 503
        poll_until(lambda: coord.generation >= 2, what="generation 2")
        assert coord.exposures == 1


def test_restart_targets_one_flight_and_validates_the_index(monkeypatch):
    with make_client(monkeypatch, make_coord(), make_coord()) as client:
        for coord in server.pool.flights:
            poll_until(lambda c=coord: c.state is CoordState.READY, what="READY")
        untouched = server.pool.flights[1].child_pid

        body = client.post("/admin/restart?flight=0", headers=auth()).json()
        assert [f["index"] for f in body["flights"]] == [0]

        poll_until(lambda: server.pool.flights[0].generation >= 2, what="generation 2")
        # The other lane keeps its child, and its warm caches with it.
        assert server.pool.flights[1].child_pid == untouched
        assert server.pool.flights[1].generation == 1

        assert client.post("/admin/restart?flight=9", headers=auth()).status_code == 400

        # Bare still means every flight, which is what it meant with one.
        body = client.post("/admin/restart", headers=auth()).json()
        assert [f["index"] for f in body["flights"]] == [0, 1]


def test_two_flights_compute_concurrently():
    """The claim the whole change exists to make. Two 1 s commands issued together
    must finish in ~1 s, not ~2: with a single coordinator the second queues behind
    the first on the one _lock, and this is the only test that can tell the
    difference between the two designs."""

    async def body():
        pool = server.FlightPool(
            2,
            target=fake_coordinator.main,
            target_args=(["slow:1.0"],),
            shm_size=TEST_SHM_SIZE,
            backoff=(0.0, 0.0, 0.0),
        )
        await pool.start()
        try:
            for coord in pool.flights:
                await wait_ready(coord)
            t0 = time.monotonic()
            await asyncio.gather(
                *(c.send_command({"cmd": "ping"}) for c in pool.flights)
            )
            elapsed = time.monotonic() - t0
            assert 1.0 <= elapsed < 1.8, elapsed
        finally:
            await pool.aclose()

    asyncio.run(body())


def test_one_flight_reproduces_single_coordinator_serialization():
    """The safety net for the whole change: N=1 must behave exactly as before, which
    for the pool's purposes means one lane, one lock, and no concurrency."""

    async def body():
        pool = server.FlightPool(
            1,
            target=fake_coordinator.main,
            target_args=(["slow:0.5", "slow:0.5"],),
            shm_size=TEST_SHM_SIZE,
            backoff=(0.0, 0.0, 0.0),
        )
        await pool.start()
        try:
            (coord,) = pool.flights
            await wait_ready(coord)
            t0 = time.monotonic()
            await asyncio.gather(
                coord.send_command({"cmd": "ping"}),
                coord.send_command({"cmd": "ping"}),
            )
            # Serialized behind the one _lock, as it always was.
            assert time.monotonic() - t0 >= 1.0
            # And every prepare and push necessarily routes to the same lane.
            assert pool.select({"cmd": "prepare"}).index == 0
            assert pool.for_push("never-prepared").index == 0
        finally:
            await pool.aclose()

    asyncio.run(body())


def test_num_flights_comes_from_the_environment(monkeypatch):
    """The transport from `donutServer.py --num-flights` is the env var, because
    uvicorn imports this module in-process."""
    monkeypatch.delenv("DONUT_SERVER_NUM_FLIGHTS", raising=False)
    assert server.num_flights() == 2
    monkeypatch.setenv("DONUT_SERVER_NUM_FLIGHTS", "4")
    assert server.num_flights() == 4
    # Neither a typo nor a nonsense value may leave the service with no lanes.
    monkeypatch.setenv("DONUT_SERVER_NUM_FLIGHTS", "0")
    assert server.num_flights() == 1
    monkeypatch.setenv("DONUT_SERVER_NUM_FLIGHTS", "two")
    assert server.num_flights() == 2


# ----------------------------------------------------------- shm capacity check


def test_shm_capacity_is_checked_against_the_whole_pool(monkeypatch):
    """A 64 MB /dev/shm must refuse to start, naming both numbers.

    Faked rather than measured: the real mount is ample on a dev box, and absent
    entirely on macOS, so the branch that matters would never run.

    The sum is what is checked, not the per-flight size: an ftruncate'd block is
    sparse and does not reduce f_bavail, so a per-flight check would pass N times
    over the same free space and still SIGBUS on the first push.
    """
    monkeypatch.setattr(tmpfs, "shm_free_bytes", lambda *a, **k: 64 * 1024 * 1024)

    with pytest.raises(server.ShmTooSmall) as excinfo:
        server.check_shm_capacity(2, 513 * 1024 * 1024)
    message = str(excinfo.value)
    assert "64 MB" in message and "1026 MB" in message
    assert "2 flights" in message

    # Ample for one flight, short for three: the shortfall is a property of the
    # pool size, so the same mount must decide differently.
    monkeypatch.setattr(tmpfs, "shm_free_bytes", lambda *a, **k: 600 * 1024 * 1024)
    server.check_shm_capacity(1, 513 * 1024 * 1024)
    with pytest.raises(server.ShmTooSmall):
        server.check_shm_capacity(3, 513 * 1024 * 1024)


def test_shm_capacity_check_is_skipped_when_there_is_no_mount_to_measure(monkeypatch):
    """macOS has no /dev/shm and kernel-backed POSIX shm with no mount to
    statvfs. Unmeasurable must mean "proceed", not "refuse": the alternative
    would make the server unstartable on a supported dev platform.

    That `shm_free_bytes` itself answers None for such a mount is
    tests/test_tmpfs.py's; what matters here is that startup survives it."""
    monkeypatch.setattr(tmpfs, "shm_free_bytes", lambda *a, **k: None)
    server.check_shm_capacity(8, 513 * 1024 * 1024)


def test_a_pool_whose_blocks_do_not_fit_refuses_to_start(monkeypatch):
    """The check is wired into startup, not merely available.

    Asserted through FlightPool.start() because that is the seam that has to call
    it -- and it must raise *before* any child is spawned, since the whole point
    is to replace a SIGBUS that happens much later.
    """
    monkeypatch.setattr(tmpfs, "shm_free_bytes", lambda *a, **k: 1024)
    pool = server.FlightPool(
        2,
        target=fake_coordinator.main,
        target_args=([],),
        shm_size=TEST_SHM_SIZE,
    )

    async def body():
        with pytest.raises(server.ShmTooSmall):
            await pool.start()

    asyncio.run(body())
    assert all(c.shm is None for c in pool.flights)
    assert all(c._spawns == 0 for c in pool.flights)


# ------------------------------------------------------- 15. the ingest path

def test_ingest_routes_to_the_preparing_flight_and_completes(monkeypatch):
    """`/ingest`'s plumbing, with no stack and no files.

    The fake coordinator answers any command it does not special-case, so this
    exercises everything the front end owns -- routing to the flight that
    prepared the job, the PREPARED -> COMPUTING -> DONE transitions, and the
    reply becoming a JobRecord -- without needing real DAQ files or afw.
    """
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        job_id = prepare(client).json()["job_id"]
        resp = client.post(
            f"/ingest/{job_id}",
            json={"directory": "/tmp/some/exposure"},
            headers=auth(),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["state"] == server.JobState.DONE
        assert body["flight"] == coord.index
        assert server.JOBS[job_id].state == server.JobState.DONE


def test_ingest_requires_an_absolute_directory(monkeypatch):
    """A relative path would resolve against the *server's* cwd, which is not
    the caller's -- so it would silently mean a different directory."""
    with make_client(monkeypatch, make_coord()) as client:
        job_id = prepare(client).json()["job_id"]
        resp = client.post(
            f"/ingest/{job_id}", json={"directory": "exposure"}, headers=auth()
        )
        assert resp.status_code == 400
        assert "absolute" in resp.json()["detail"]
        # The job is still PREPARED: a rejected request must not consume it.
        assert server.JOBS[job_id].state == server.JobState.PREPARED


def test_ingest_rejects_a_job_that_was_never_prepared(monkeypatch):
    with make_client(monkeypatch, make_coord()) as client:
        resp = client.post(
            "/ingest/nosuchjob", json={"directory": "/tmp/x"}, headers=auth()
        )
        assert resp.status_code == 404


def test_ingest_503s_and_marks_the_job_errored(monkeypatch):
    """Same contract as the push path: the record must agree with what the
    caller saw rather than being stranded in COMPUTING."""
    # Command 1 is the prepare; command 2 (the ingest) crashes the child.
    coord = make_coord([None, "crash"])
    with make_client(monkeypatch, coord) as client:
        job_id = prepare(client).json()["job_id"]
        resp = client.post(
            f"/ingest/{job_id}", json={"directory": "/tmp/x"}, headers=auth()
        )
        assert resp.status_code == 503
        assert resp.json()["reason"] == "coordinator_lost"
        assert server.JOBS[job_id].state == server.JobState.ERROR


def test_submit_resolves_prepares_and_ingests_in_one_call(monkeypatch):
    """What the thin notifier calls: one request covering all three steps.

    The fake coordinator answers `resolve` generically, so this cannot check
    what the resolve *found* -- that needs real headers and lives in
    tests/test_daq.py. What it does check is the wiring: that /submit reaches
    the coordinator three times and comes back with a DONE job.
    """
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        # The fake's generic reply has no exposure fields, so stub the resolve
        # step's answer into it: this test is about the sequence, not the read.
        import lsst.ts.donut_server.server as srv

        real_send = srv.Coord.send_command

        async def send(self, command):
            if command.get("cmd") == "resolve":
                return {
                    "ok": True,
                    "result": {
                        "visit": 2026071300150,
                        "physical_filter": "r_57",
                        "boresight_ra": 1.0,
                        "boresight_dec": 2.0,
                        "calib_time": CALIB_TIME,
                        "imgtype": "acq",
                        "detectors": [191],
                    },
                }
            return await real_send(self, command)

        monkeypatch.setattr(srv.Coord, "send_command", send)

        resp = client.post(
            "/submit", json={"directory": "/tmp/some/exposure"}, headers=auth()
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["state"] == server.JobState.DONE
        assert body["exposure"]["physical_filter"] == "r_57"
        assert body["exposure"]["visit"] == 2026071300150


def test_submit_reports_a_bad_directory_as_a_client_error(monkeypatch):
    """A directory the server cannot read is the caller's to fix, so 400 --
    a 500 would tell a producer's retry logic to come back later."""
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        import lsst.ts.donut_server.server as srv

        async def send(self, command):
            return {"ok": False, "error": "no *_R??_SW?.fits files in '/tmp/nope'"}

        monkeypatch.setattr(srv.Coord, "send_command", send)

        resp = client.post(
            "/submit", json={"directory": "/tmp/nope"}, headers=auth()
        )
        assert resp.status_code == 400
        assert "SW?.fits" in resp.json()["detail"]


def test_submit_requires_an_absolute_directory(monkeypatch):
    with make_client(monkeypatch, make_coord()) as client:
        resp = client.post("/submit", json={"directory": "rel"}, headers=auth())
        assert resp.status_code == 400
        assert "absolute" in resp.json()["detail"]


@pytest.fixture(autouse=True)
def _forget_submitted_visits():
    """`/submit`'s once-only guard is process-global, so one test's visit would
    make the next one 409. Cleared per test rather than per call, so a test that
    *wants* the guard to fire can submit twice itself."""
    server.SUBMITTED.clear()
    yield
    server.SUBMITTED.clear()


def _resolved(**overrides):
    """A `resolve` reply, as the coordinator would return one."""
    found = {
        "visit": 2026071300150,
        "physical_filter": "r_57",
        "boresight_ra": 1.0,
        "boresight_dec": 2.0,
        "calib_time": CALIB_TIME,
        "imgtype": "acq",
        "detectors": [191],
    }
    found.update(overrides)
    return found


def _stub_resolve(monkeypatch, **overrides):
    """Make the fake coordinator answer `resolve` with real-looking fields."""
    import lsst.ts.donut_server.server as srv

    real_send = srv.Coord.send_command
    found = _resolved(**overrides)

    async def send(self, command):
        if command.get("cmd") == "resolve":
            return {"ok": True, "result": found}
        return await real_send(self, command)

    monkeypatch.setattr(srv.Coord, "send_command", send)
    return found


def test_submit_skips_calibration_frames(monkeypatch):
    """A DARK would burn a whole flight to reach an empty donut catalog.

    Server-side because the image type comes out of the header read, which a
    thin notifier does not do -- it sends a path.
    """
    with make_client(monkeypatch, make_coord()) as client:
        _stub_resolve(monkeypatch, imgtype="dark")
        resp = client.post(
            "/submit", json={"directory": "/tmp/x"}, headers=auth()
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["state"] == "SKIPPED"
        assert "DARK" in body["reason"]
        # No job at all, which is the point: nothing was prepared.
        assert "job_id" not in body


def test_any_imgtype_forces_a_calibration_frame_through(monkeypatch):
    with make_client(monkeypatch, make_coord()) as client:
        _stub_resolve(monkeypatch, imgtype="dark")
        resp = client.post(
            "/submit",
            json={"directory": "/tmp/x", "any_imgtype": True},
            headers=auth(),
        )
        assert resp.json()["state"] == server.JobState.DONE


def test_an_unexpected_imgtype_is_flagged_but_runs(monkeypatch):
    """Processed, since it may well be fittable -- but the caller is told, so a
    surprising Zernike set is attributable."""
    with make_client(monkeypatch, make_coord()) as client:
        _stub_resolve(monkeypatch, imgtype="spam")
        resp = client.post(
            "/submit", json={"directory": "/tmp/x"}, headers=auth()
        )
        body = resp.json()
        assert body["state"] == server.JobState.DONE
        assert "SPAM" in body["note"]


def test_submit_refuses_a_visit_it_already_ran(monkeypatch):
    """The camera's hook can fire twice for one exposure. Keyed on the visit,
    not the directory: under replay the directory name is BTS's, so the same
    pixels under two names must still be caught."""
    with make_client(monkeypatch, make_coord()) as client:
        _stub_resolve(monkeypatch)
        first = client.post(
            "/submit", json={"directory": "/tmp/x"}, headers=auth()
        )
        assert first.status_code == 200

        again = client.post(
            "/submit", json={"directory": "/tmp/other-name"}, headers=auth()
        )
        assert again.status_code == 409
        assert "already submitted" in again.json()["detail"]
        assert first.json()["job_id"] in again.json()["detail"]


def test_resubmit_overrides_the_once_only_guard(monkeypatch):
    """Needed for testing: the same pixels have to be runnable again."""
    with make_client(monkeypatch, make_coord()) as client:
        _stub_resolve(monkeypatch)
        first = client.post(
            "/submit", json={"directory": "/tmp/x"}, headers=auth()
        )
        again = client.post(
            "/submit",
            json={"directory": "/tmp/x", "resubmit": True},
            headers=auth(),
        )
        assert again.status_code == 200
        assert again.json()["job_id"] != first.json()["job_id"]


def test_submit_dry_run_resolves_without_spending_a_flight(monkeypatch):
    """The check to run first on a new deployment: it proves the server can see
    and read the directory, without preparing or fitting anything."""
    with make_client(monkeypatch, make_coord()) as client:
        found = _stub_resolve(monkeypatch)
        resp = client.post(
            "/submit", json={"directory": "/tmp/x", "dry_run": True}, headers=auth()
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["state"] == "DRY_RUN"
        assert body["exposure"]["calib_time"] == found["calib_time"]
        assert "job_id" not in body
        # And it is not recorded, so a real submit afterwards is not refused.
        assert server.SUBMITTED == {}


# ------------------------------------------------------ 16. the server baseline

BASELINE_A = "config.maxFitScatter = 2.0\n"
BASELINE_B = "config.maxFitScatter = 3.0\nconfig.donutSelector.magMax = 16.0\n"
REQUEST_OVERRIDE = {"kind": "value", "field": "maxFitScatter", "value": "5.0"}
RELOAD = "/admin/baseline/reload"


def _repoint(link, target):
    """`ln -sfn`, but atomic: the way to switch a running server's config."""
    tmp = link.with_name(".current.tmp")
    os.symlink(target, tmp)
    os.replace(tmp, link)


def _baseline_link(monkeypatch, tmp_path, **files):
    """Write `files`, point current.py at the first, and name it in the env."""
    for name, text in files.items():
        (tmp_path / name).write_bytes(text if isinstance(text, bytes) else text.encode())
    link = tmp_path / "current.py"
    _repoint(link, next(iter(files)))
    monkeypatch.setenv(server.BASELINE_ENV, str(link))
    return link


def _entry(path, text):
    """The override entry a baseline file becomes."""
    return {"kind": "python", "name": os.path.realpath(path), "text": text}


def _stub_check(monkeypatch, reject, kind="config_override"):
    """Have `check_overrides` refuse any list carrying the file named `reject`.

    Keyed on the file rather than on call order, so the startup check of the
    baseline the test started with passes whenever it happens to run.
    """
    real_send = server.Coord.send_command

    async def send(self, command):
        if command.get("cmd") == "check_overrides":
            names = [e.get("name") or "" for e in command["config_overrides"]]
            if any(name.endswith(reject) for name in names):
                return {"ok": False, "error": "No field 'nopeNotAField'", "kind": kind}
        return await real_send(self, command)

    monkeypatch.setattr(server.Coord, "send_command", send)


@pytest.fixture
def fatal(monkeypatch):
    """What the startup check would have stopped the server for. Replaces the
    production handler, which SIGTERMs this process."""
    reasons: list = []
    monkeypatch.setattr(server, "_fatal_config_handler", reasons.append)
    return reasons


def _prepare_with(client, overrides):
    return client.post(
        "/prepare",
        json={
            "physical_filter": "r_57",
            "boresight_ra": 1.0,
            "boresight_dec": 2.0,
            "calib_time": CALIB_TIME,
            "config_overrides": overrides,
        },
        headers=auth(),
    )


def _baseline(client):
    return client.get("/health", headers=auth()).json()["baseline"]


def test_prepare_puts_the_baseline_ahead_of_the_request(monkeypatch, tmp_path, fatal):
    """Stacking: the baseline first, so the request's own entries win wherever
    both set a field, and the baseline's other fields still apply."""
    _baseline_link(monkeypatch, tmp_path, **{"a.py": BASELINE_A})
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        resp = _prepare_with(client, [REQUEST_OVERRIDE])
        assert resp.status_code == 200
        assert coord.primed_args["config_overrides"] == [
            _entry(tmp_path / "a.py", BASELINE_A),
            REQUEST_OVERRIDE,
        ]
        # The reply echoes the effective list, so a producer's own log shows the
        # baseline it ran on.
        echoed = resp.json()["config_overrides"]
        assert [e["kind"] for e in echoed] == ["python", "value"]
        assert echoed[0]["name"] == os.path.realpath(tmp_path / "a.py")
    assert fatal == []


def test_submit_applies_the_baseline_exactly_once(monkeypatch, tmp_path, fatal):
    """/submit calls prepare() itself, so a merge anywhere else would apply the
    baseline twice."""
    _baseline_link(monkeypatch, tmp_path, **{"a.py": BASELINE_A})
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        _stub_resolve(monkeypatch)
        resp = client.post(
            "/submit",
            json={"directory": "/tmp/x", "config_overrides": [REQUEST_OVERRIDE]},
            headers=auth(),
        )
        assert resp.status_code == 200
        assert coord.primed_args["config_overrides"] == [
            _entry(tmp_path / "a.py", BASELINE_A),
            REQUEST_OVERRIDE,
        ]


def test_an_empty_baseline_is_no_baseline(monkeypatch, tmp_path, fatal):
    """So pointing the link at an empty file is how to get back to defaults,
    with the same cache keys as a server started without a baseline."""
    _baseline_link(monkeypatch, tmp_path, **{"empty.py": "\n  \n"})
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        assert _prepare_with(client, []).status_code == 200
        assert coord.primed_args["config_overrides"] == []
        assert _baseline(client)["overrides"] == []


def test_reload_follows_the_link(monkeypatch, tmp_path, fatal):
    link = _baseline_link(
        monkeypatch, tmp_path, **{"a.py": BASELINE_A, "b.py": BASELINE_B}
    )
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        assert _baseline(client)["resolved"] == os.path.realpath(tmp_path / "a.py")
        assert _baseline(client)["on_disk_changed"] is False

        # Repointed but not yet reloaded: what the next reload would read is no
        # longer what is installed, and prepares still get the old one.
        _repoint(link, "b.py")
        assert _baseline(client)["on_disk_changed"] is True

        resp = client.post(RELOAD, headers=auth())
        assert resp.status_code == 200
        assert resp.json()["changed"] is True
        assert resp.json()["baseline"]["resolved"] == os.path.realpath(tmp_path / "b.py")
        assert _baseline(client)["on_disk_changed"] is False

        assert _prepare_with(client, []).status_code == 200
        assert coord.primed_args["config_overrides"] == [
            _entry(tmp_path / "b.py", BASELINE_B)
        ]

        # An edit in place is noticed too, not only a repoint.
        (tmp_path / "b.py").write_text(BASELINE_B + "config.maxFitScatter = 4.0\n")
        assert _baseline(client)["on_disk_changed"] is True


def test_a_reload_with_nothing_new_reports_unchanged(monkeypatch, tmp_path, fatal):
    _baseline_link(monkeypatch, tmp_path, **{"a.py": BASELINE_A})
    with make_client(monkeypatch, make_coord()) as client:
        resp = client.post(RELOAD, headers=auth())
        assert resp.status_code == 200
        assert resp.json()["changed"] is False


@pytest.mark.parametrize("kind, status", [("config_override", 400), (None, 500)])
def test_a_rejected_reload_keeps_the_previous_baseline(
    monkeypatch, tmp_path, fatal, kind, status
):
    """One bad save must not take out every exposure after it."""
    link = _baseline_link(
        monkeypatch,
        tmp_path,
        **{"a.py": BASELINE_A, "bad.py": "config.nopeNotAField = 1\n"},
    )
    _stub_check(monkeypatch, reject="bad.py", kind=kind)
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        _repoint(link, "bad.py")
        resp = client.post(RELOAD, headers=auth())
        assert resp.status_code == status
        assert "nopeNotAField" in resp.json()["detail"]

        assert _baseline(client)["resolved"] == os.path.realpath(tmp_path / "a.py")
        assert _baseline(client)["on_disk_changed"] is True
        assert _prepare_with(client, []).status_code == 200
        assert coord.primed_args["config_overrides"] == [
            _entry(tmp_path / "a.py", BASELINE_A)
        ]
    assert fatal == []


def test_a_reload_of_a_dangling_link_keeps_the_previous_baseline(
    monkeypatch, tmp_path, fatal
):
    link = _baseline_link(monkeypatch, tmp_path, **{"a.py": BASELINE_A})
    with make_client(monkeypatch, make_coord()) as client:
        _repoint(link, "missing.py")
        assert _baseline(client)["on_disk_changed"] is True

        resp = client.post(RELOAD, headers=auth())
        assert resp.status_code == 409
        assert "cannot read" in resp.json()["detail"]
        assert _baseline(client)["resolved"] == os.path.realpath(tmp_path / "a.py")


def test_reload_without_a_baseline_configured_is_a_409(monkeypatch):
    with make_client(monkeypatch, make_coord()) as client:
        resp = client.post(RELOAD, headers=auth())
        assert resp.status_code == 409
        assert server.BASELINE_ENV in resp.json()["detail"]
        assert _baseline(client) is None


def test_a_baseline_a_coordinator_rejects_stops_the_server(monkeypatch, tmp_path, fatal):
    """Checked once a flight is up, so a bad file fails the startup rather than
    every exposure after it."""
    _baseline_link(monkeypatch, tmp_path, **{"a.py": BASELINE_A})
    _stub_check(monkeypatch, reject="a.py")
    with make_client(monkeypatch, make_coord()):
        poll_until(lambda: fatal, what="the startup check's verdict")
    assert server.BASELINE_ENV in fatal[0]
    assert os.path.realpath(tmp_path / "a.py") in fatal[0]
    assert "nopeNotAField" in fatal[0]


@pytest.mark.parametrize(
    "contents",
    [None, "#" * (server.MAX_OVERRIDE_TEXT_BYTES + 1), b"\xff\xfe not utf-8\n"],
    ids=["dangling", "oversize", "not-utf8"],
)
def test_an_unloadable_baseline_aborts_startup(monkeypatch, tmp_path, contents):
    """Before any flight is spawned, so there is nothing to reap."""
    if contents is None:
        link = tmp_path / "current.py"
        _repoint(link, "missing.py")
        monkeypatch.setenv(server.BASELINE_ENV, str(link))
    else:
        _baseline_link(monkeypatch, tmp_path, **{"a.py": contents})

    with pytest.raises(server.BaselineUnreadable, match=server.BASELINE_ENV):
        server._load_baseline_at_startup()


# --------------------------------------------------------- the manifest


def test_manifest_reports_what_the_flight_loaded_and_then_its_config(monkeypatch):
    """The hello's manifest is served as is; the config joins it after a prepare.

    Before any exposure the server cannot know its resolved config, and the
    combined record says so with a null rather than omitting the key.
    """
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        poll_until(lambda: coord.state is CoordState.READY, what="READY")
        body = client.get("/manifest", headers=auth()).json()
        assert body["problems"] == []
        combined = body["manifest"]
        assert combined["products"]["ts_wep"]["git"]["head"] == "a" * 40
        assert combined["source"] == {"kind": "server", "flights": [0], "generations": [1]}
        assert combined["config"] is None

        assert prepare(client).status_code == 200
        body = client.get("/manifest", headers=auth()).json()
        config = body["manifest"]["config"]
        assert len(config["dump_sha256"]) == 64
        assert config["dump_sha256"] == coord.config_snapshot.sha256


def test_manifest_is_null_when_flights_loaded_different_code(monkeypatch):
    """Two flights on two HEADs are not one deployment, so there is no record
    to save -- only the per-flight entries and a problem naming the product."""
    a = make_coord()
    b = Coord(
        target=fake_coordinator.main_other_code,
        target_args=([],),
        shm_size=TEST_SHM_SIZE,
        backoff=(0.0, 0.0, 0.0),
    )
    with make_client(monkeypatch, a, b) as client:
        poll_until(
            lambda: a.state is CoordState.READY and b.state is CoordState.READY,
            what="both READY",
        )
        body = client.get("/manifest", headers=auth()).json()
        assert body["manifest"] is None
        (problem,) = body["problems"]
        assert "flight 1 differs from flight 0" in problem and "ts_wep" in problem
        heads = [f["manifest"]["products"]["ts_wep"]["git"]["head"] for f in body["flights"]]
        assert heads == ["a" * 40, "b" * 40]


def test_manifest_needs_auth_off_loopback(monkeypatch):
    coord = make_coord()
    with make_client(monkeypatch, coord) as client:
        # TestClient's peer is "testclient", not a loopback address.
        assert client.get("/manifest").status_code == 401
