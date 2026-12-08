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

"""How much room `/dev/shm` has, for whoever is about to write a block there.

Imported by both processes and by the producers: the front-end before it
creates a flight's shared block, `daq` before it creates one of its own. Stdlib
only, and deliberately so -- `server.py` must not import any part of the LSST
stack, and `daq` must not pull numpy in ahead of the env block that clamps
OpenBLAS to one thread.
"""

from __future__ import annotations

import os

# Where a tmpfs-backed shm_open puts its blocks, when there is one. Checked for
# existence rather than assumed: this is the Linux layout, and on macOS --
# a supported dev platform -- POSIX shared memory is kernel-backed with no
# mount to interrogate at all, so the capacity check is skipped there.
# The path is not configurable: CPython prefixes the block name with "/" and
# hands it to shm_open, which resolves it under this mount wherever it exists.
SHM_MOUNT = "/dev/shm"


def shm_free_bytes(mount: str = SHM_MOUNT) -> int | None:
    """Measure the space left for shared blocks.

    Parameters
    ----------
    mount : str, optional
        The mount to interrogate. Defaults to `SHM_MOUNT`, which is where
        CPython's `shm_open` puts its blocks.

    Returns
    -------
    int or None
        Bytes available, or None if there is nothing to measure.

    Notes
    -----
    None covers both "no such mount" (macOS, where POSIX shared memory is
    kernel-backed) and a statvfs that fails for any reason: in neither case
    do we know the capacity, and a guess would either refuse a working
    server or promise capacity that is not there.
    """
    try:
        st = os.statvfs(mount)
    except OSError:
        return None
    # f_bavail, not f_bfree: the latter counts root-only reserve a server
    # running as an ordinary user cannot have. For tmpfs they are equal, but
    # this is also the correct read if SHM_MOUNT is ever something else.
    return st.f_bavail * st.f_frsize


def shortfall(needed: int, mount: str = SHM_MOUNT) -> int | None:
    """Ask whether a block of `needed` bytes can be backed by real pages.

    Parameters
    ----------
    needed : int
        Size of the block the caller is about to create and write.
    mount : str, optional
        The mount the block will land on. Defaults to `SHM_MOUNT`.

    Returns
    -------
    int or None
        Free bytes on `mount` when it cannot back `needed`, else None.
        None means "go ahead", whether because there is room enough or
        because the capacity cannot be measured at all: only a measured
        shortfall is grounds to refuse.

    Notes
    -----
    A floor, not a reservation: nothing stops another process taking the
    space between here and the write. It catches the standing
    misconfiguration -- a 64 MB container default against a 513 MB block --
    rather than the race.

    Returns the free bytes rather than a bool, and raises nothing, so that
    each caller can say what a shortfall means to it with its own exception
    type.
    """
    free = shm_free_bytes(mount)
    if free is None or free >= needed:
        return None
    return free
