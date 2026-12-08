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

"""Tests for the /dev/shm capacity probe.

The probe is a few lines of policy, and the policy is the part worth
asserting directly: an unmeasurable mount means "proceed", not "refuse",
since refusing there would make the service unstartable on any platform
where POSIX shared memory is kernel-backed rather than mounted.
"""

from __future__ import annotations

import pytest

from lsst.ts.donut_server import tmpfs

MB = 1024 * 1024


def test_an_absent_mount_is_unmeasurable_rather_than_empty() -> None:
    """macOS has no /dev/shm at all: POSIX shared memory there is
    kernel-backed with no mount to statvfs. None has to mean "cannot tell",
    because a 0 would make the service unstartable on a supported dev
    platform."""
    assert tmpfs.shm_free_bytes("/nonexistent/for/this/test") is None


def test_the_real_mount_measures_something_when_it_exists() -> None:
    """Guards against a probe that returns None for every input, which would
    pass every other test here while silently disabling the check in
    production."""
    free = tmpfs.shm_free_bytes()
    if free is None:
        pytest.skip(f"no {tmpfs.SHM_MOUNT} on this platform")
    assert free > 0


def test_room_enough_is_no_shortfall(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tmpfs, "shm_free_bytes", lambda *a, **k: 600 * MB)
    assert tmpfs.shortfall(513 * MB) is None


def test_exactly_enough_is_no_shortfall(monkeypatch: pytest.MonkeyPatch) -> None:
    """The comparison is >=, not >: a block that fits exactly fits."""
    monkeypatch.setattr(tmpfs, "shm_free_bytes", lambda *a, **k: 513 * MB)
    assert tmpfs.shortfall(513 * MB) is None


def test_a_measured_shortfall_reports_the_free_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Returns the measurement rather than a bool, so that a caller's own
    error can name how much room there actually is."""
    monkeypatch.setattr(tmpfs, "shm_free_bytes", lambda *a, **k: 64 * MB)
    assert tmpfs.shortfall(513 * MB) == 64 * MB


def test_an_unmeasurable_mount_is_no_shortfall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The branch this module exists to get right: unmeasurable means proceed,
    not refuse. Indistinguishable from "room enough" by design -- neither is
    grounds to stop."""
    monkeypatch.setattr(tmpfs, "shm_free_bytes", lambda *a, **k: None)
    assert tmpfs.shortfall(513 * MB) is None
