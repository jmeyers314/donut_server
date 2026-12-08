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

"""Where the service listens, and the default every client dials.

One definition, because the port otherwise appears in four argparse defaults
across three processes plus the docs, and a drift between any two of them is a
connection refused with no hint as to which side is wrong.

Stdlib-only and imports nothing from this package, which is why the default
host lives here rather than in `client`.

`scripts/camera_hook.sh` is the one place the port is duplicated rather than
imported -- it is bash on the camera node -- and carries a comment saying to
keep the two in step.
"""

from __future__ import annotations

# Deliberately below 32768, where the Linux ephemeral range starts: a listener
# above it can find its port already held by an unrelated outbound connection,
# which fails only on restart.
DEFAULT_PORT = 28861

# The loopback default, spelled as a URL because that is what every client's
# --host takes. Loopback and not 0.0.0.0: `check_auth` exempts a loopback peer
# from the token, so the default configuration is the one that needs no secret.
DEFAULT_HOST = f"http://127.0.0.1:{DEFAULT_PORT}"
