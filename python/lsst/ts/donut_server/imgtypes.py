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

"""Which IMGTYPEs are worth a wavefront fit.

Compared in the front-end, by `/submit`, against the image type a `resolve`
returns.
"""

from __future__ import annotations

# Image types that are never worth a wavefront fit. Calibration frames have no
# stars, so they would burn a full flight to arrive at an empty donut catalog.
SKIP_IMGTYPES = frozenset({"DARK", "BIAS", "FLAT"})

# Types a wavefront fit is meaningful for. Anything else is processed but
# flagged, the same way run_sequence.py flags it.
EXPECTED_IMGTYPES = frozenset({"CWFS", "ACQ", "SCIENCE", "OBJECT"})
