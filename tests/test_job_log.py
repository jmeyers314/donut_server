"""Tests for the per-job log, `coordinator.job_log`.

What is worth pinning is the part a stand-in could get wrong silently: that a
forked worker's records land in the job's file, since most of a real job's log
comes from the task's fork workers, and that the file is the butler's own
format, readable by `ButlerLogRecords.from_file`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from lsst.daf.butler.logging import ButlerLogRecords
from lsst.ts.donut_server import coordinator

# Named like the task's own loggers, and given its own level so the test does
# not depend on the root logger's, which configure_logging sets only in a real
# coordinator.
_task_log = logging.getLogger("lsst.donutBlitzCorner.test")
_task_log.setLevel(logging.INFO)


@pytest.fixture
def stamp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DONUT_SERVER_STAMP_DIR", str(tmp_path))
    return tmp_path


def _read(stamp_dir: Path, job_id: str) -> ButlerLogRecords:
    return ButlerLogRecords.from_file(str(stamp_dir / f"{job_id}.log.json"))


def test_a_forked_workers_records_land_in_the_jobs_log(stamp_dir: Path) -> None:
    with coordinator.job_log("job-1"):
        _task_log.info("from the coordinator")
        pid = os.fork()
        if pid == 0:
            _task_log.info("from a worker")
            os._exit(0)
        os.waitpid(pid, 0)

    records = _read(stamp_dir, "job-1")
    assert [r.message for r in records] == ["from the coordinator", "from a worker"]
    assert records[0].process != records[1].process
    for r in records:
        assert r.MDC["LABEL"] == coordinator.TASK_LABEL
        assert r.MDC["RUN"] == coordinator.RUN
        assert r.asctime.tzinfo is not None
    assert not (stamp_dir / "job-1.log.json.tmp").exists()


def test_the_log_holds_only_its_own_job(stamp_dir: Path) -> None:
    _task_log.info("before")
    with coordinator.job_log("job-1"):
        _task_log.info("during")
    _task_log.info("after")
    assert [r.message for r in _read(stamp_dir, "job-1")] == ["during"]
    assert not any(
        isinstance(h, logging.FileHandler) and h.baseFilename.startswith(str(stamp_dir))
        for h in logging.getLogger().handlers
    )


def test_a_label_set_during_the_job_is_carried_and_then_dropped(stamp_dir: Path) -> None:
    """What run_job does once it knows the visit."""
    with coordinator.job_log("job-1"):
        coordinator.ButlerMDC.MDC("LABEL", f"{coordinator.TASK_LABEL}:{{visit: 1}}")
        _task_log.info("labeled")
    (record,) = _read(stamp_dir, "job-1")
    assert record.MDC["LABEL"] == f"{coordinator.TASK_LABEL}:{{visit: 1}}"
    assert "LABEL" not in coordinator.ButlerMDC._MDC


def test_a_failed_job_logs_its_traceback_and_still_finishes_its_log(stamp_dir: Path) -> None:
    with pytest.raises(RuntimeError, match="boom"):
        with coordinator.job_log("job-1"):
            _task_log.info("working")
            raise RuntimeError("boom")
    records = _read(stamp_dir, "job-1")
    assert records[-1].levelname == "ERROR"
    assert "job job-1: failed" in records[-1].message
    assert "RuntimeError: boom" in records[-1].exc_info


def test_an_unwritable_log_costs_the_log_not_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DONUT_SERVER_STAMP_DIR", str(tmp_path / "missing"))
    ran = False
    with coordinator.job_log("job-1"):
        ran = True
    assert ran
    assert not (tmp_path / "missing").exists()
