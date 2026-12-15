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

"""Component reads through the coordinator's in-memory butler.

ts_wep's corner task (from DM-57486) reads the band and visit info as two
header components of a deferred raw handle, which upstream
`InMemoryLimitedButler` cannot serve.  `ComponentReadingButler` can, and must
leave every other read -- all an older ts_wep ever makes -- as upstream does.
"""

import pytest

import lsst.afw.image as afwImage
import lsst.geom
from lsst.daf.butler import DataCoordinate, DatasetRef, DatasetType, DimensionUniverse
from lsst.pipe.base.tests.in_memory_limited_butler import InMemoryLimitedButler
from lsst.ts.donut_server import coordinator

_FILTER = afwImage.FilterLabel(band="r", physical="r_57")


def _store(butler_class: type) -> tuple:
    """One raw-shaped exposure put into a fresh butler of ``butler_class``."""
    universe = DimensionUniverse()
    dataset_type = DatasetType("raw", ("instrument", "detector"), "Exposure", universe=universe)
    data_id = DataCoordinate.standardize({"instrument": "LSSTCam", "detector": 191}, universe=universe)
    ref = DatasetRef(dataset_type, data_id, run="run")
    exposure = afwImage.ExposureF(8, 8)
    exposure.info.setVisitInfo(afwImage.VisitInfo(id=2026071300478, exposureTime=30.0))
    exposure.setFilter(_FILTER)
    butler = butler_class(universe, [dataset_type])
    butler.put(exposure, ref)
    return butler, ref, exposure


def test_a_deferred_handle_reads_header_components() -> None:
    """The task's own read: components off the handle runQuantum resolves."""
    butler, ref, exposure = _store(coordinator.ComponentReadingButler)
    handle = butler.getDeferred(ref)

    visit_info = handle.get(component="visitInfo")
    assert isinstance(visit_info, afwImage.VisitInfo)
    assert visit_info == exposure.info.getVisitInfo()
    assert handle.get(component="filter") == _FILTER


def test_a_component_ref_reads_its_component() -> None:
    butler, ref, exposure = _store(coordinator.ComponentReadingButler)
    assert butler.get(ref.makeComponentRef("visitInfo")).id == 2026071300478


def test_a_full_read_is_upstreams() -> None:
    """All an older ts_wep reads, and every worker's raw: upstream's copy."""
    butler, ref, exposure = _store(coordinator.ComponentReadingButler)
    read = butler.getDeferred(ref).get()
    assert isinstance(read, afwImage.ExposureF)
    assert read is not exposure
    assert read.getBBox() == lsst.geom.Box2I(lsst.geom.Point2I(0, 0), lsst.geom.Extent2I(8, 8))


def test_upstream_still_drops_the_component() -> None:
    """Canary: once this fails, pipe_base has fixed its get and the subclass
    can go.
    """
    butler, ref, _ = _store(InMemoryLimitedButler)
    with pytest.raises(TypeError, match="VisitInfo"):
        butler.getDeferred(ref).get(component="visitInfo")
