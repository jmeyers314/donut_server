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

"""Keep BLAS/OpenMP single-threaded, so this service can fork safely.

Importing this module is what clamps. The pools are sized from the environment
when the libraries load, which is the first numpy import in the process, and
there is no later moment at which setting the variables does anything at all
-- so import this above anything that reaches numpy, pinned with
`# isort: skip` so that it cannot be sorted below one.

Both halves of the service fork -- `daq.assembled_exposures` once per sensor,
and the task's own workers under the coordinator -- and forking a process with
live OpenMP threads is undefined behaviour. This numpy links OpenBLAS built
with USE_OPENMP, so the pools have to be held at one thread rather than merely
asked for one thread's worth of work.

`assert_clamped` is the backstop, since an import that lands too late does
nothing and says nothing.

Deliberately not `lsst.utils.threads`: importing it loads numpy, by which
point it is too late to clamp anything, and its `disable_implicit_threading`
lowers the reported thread count without reaping threads already spawned --
measured 128 live OS tasks reporting as one. That would satisfy
`assert_clamped` on a process that is still unsafe to fork.
"""

from __future__ import annotations

import os

# The pools the libraries this service actually loads will size from the
# environment. `lsst.utils.threads` sets fourteen; the extra nine are for
# libraries nothing here imports -- neither numexpr nor pyarrow is reached on
# the fork path, and `NUMEXPR_NUM_THREADS` alone holds numexpr to one thread.
VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# `setdefault`, so a value already in the environment wins: that is what lets
# `bin.src/donutServer.py` clamp the whole service by importing this early,
# while each module that forks still imports it for its own importers.
for _var in VARS:
    os.environ.setdefault(_var, "1")


def assert_clamped(who: str) -> None:
    """Check that the clamp bound, before forking on the strength of it.

    Parameters
    ----------
    who : str
        The module that needs the clamp, named in the error so the fix is
        obvious from the message alone.

    Raises
    ------
    RuntimeError
        If any native thread pool reports more than one thread, which makes
        this process unsafe to fork from.

    Notes
    -----
    `threadpoolctl` rather than `threading.active_count()` or
    `ctypes.CDLL(None)`: the threads are native OpenMP ones, which the
    Python-level count cannot see, and on Linux the loader opens
    libopenblas/libomp RTLD_LOCAL, so their symbols are unreachable through a
    global handle even while the libraries are loaded. threadpoolctl resolves
    each library's own path and dlopen()s it directly.
    """
    import threadpoolctl

    hot = {
        info["prefix"]: info["num_threads"]
        for info in threadpoolctl.threadpool_info()
        if info["num_threads"] != 1
    }
    if hot:
        raise RuntimeError(
            f"thread pools not clamped: {hot}. Something imported numpy before "
            f"{who}, so the thread-limit env vars never bound, and forking "
            "with live OpenMP threads is undefined behaviour. Export them "
            "before starting the process (see bin.src/donutServer.py)."
        )
