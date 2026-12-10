"""Guards on the level-7 reference catalog store.

The geometry and dataId tests need no data. The store and shard-cache tests
read real shards from the input repo, so they skip without
DONUT_SERVER_INPUT_BUTLER; its search path must hold the default catalog (see
README). Reading the catalog itself is covered by
`test_refcat_backend_butler.py`.
"""
import glob
import os

import pytest

from lsst.ts.donut_server import butler_inputs, refcat_store
from lsst.sphgeom import HtmPixelization

# Unset is a skip, not an error: these tests are data-dependent by design, and
# the repo and directories are the user's to locate. os.environ directly rather
# than butler_inputs.input_butler() / client.raw_dir(), which raise when unset.
REPO = os.environ.get("DONUT_SERVER_INPUT_BUTLER", "")
NO_REPO = f"needs DONUT_SERVER_INPUT_BUTLER, got {REPO!r}"
RAW_DIR = os.environ.get("DONUT_SERVER_RAW_DIR", "")
RAW_PATHS = sorted(glob.glob(os.path.join(RAW_DIR, "raw_*_r_57.fits"))) if RAW_DIR else []
NO_RAWS = f"no raw_*.fits in {RAW_DIR or '$DONUT_SERVER_RAW_DIR (unset)'}"

# The r_57 exposure's boresight, and the shards a FIELD_RADIUS_DEG circle about
# it covers. Recorded from a measurement, not derived, so that a change in
# FIELD_RADIUS_DEG or in the envelope logic shows up here. Their level-5
# parents are exactly the ten shards the old level-5 tree read for this field.
BORESIGHT = (283.666, -28.1326)
EXPECTED_SHARDS = [
    181572, 181584, 181585, 181586, 181587, 181589, 181590, 181591,
    181592, 181593, 181594, 181595, 181596, 181597, 181598, 181599,
    181618, 181624, 181625, 181627, 181629, 181664, 181666, 181667,
    181696, 181697, 181698, 181699, 181705, 181709, 181710, 181711,
    182024, 182026, 182027, 182048, 182049, 182050, 182051, 182052,
    182053, 182054, 182055, 182057, 182058, 182059, 182060, 182061,
    182062, 182063, 182065, 182068, 182069, 182070, 182071, 182076,
    182078, 182079, 182160, 182224, 182225, 182227, 182230, 182238,
]


def test_shard_ids_for_known_pointing():
    assert refcat_store.shard_ids_for_pointing(*BORESIGHT) == EXPECTED_SHARDS


def test_field_radius_reaches_past_the_corner_sensors():
    """The real check on FIELD_RADIUS_DEG: derive the reach from the raws.

    A literal comparison would not catch the thing that actually goes wrong
    here -- the margin the loader queries drifting away from
    COVERAGE_MARGIN_PX.
    """
    if not RAW_PATHS:
        pytest.skip(NO_RAWS)

    import lsst.afw.image as afwImage
    import lsst.geom as geom

    worst = 0.0
    for path in RAW_PATHS:
        exp = afwImage.ExposureF.readFits(path)
        boresight = exp.getInfo().getVisitInfo().boresightRaDec
        box = geom.Box2D(exp.getBBox())
        box.grow(refcat_store.COVERAGE_MARGIN_PX)
        wcs = exp.getWcs()
        for corner in box.getCorners():
            worst = max(worst, boresight.separation(wcs.pixelToSky(corner)).asDegrees())

    assert worst < refcat_store.FIELD_RADIUS_DEG, (
        f"corner sensors reach {worst:.4f} deg but FIELD_RADIUS_DEG is "
        f"{refcat_store.FIELD_RADIUS_DEG}"
    )


def test_coverage_margin_matches_the_loader():
    # loadPixelBox grows the bbox by the task's pixelMargin and then
    # _makeBoxRegion grows the outer region -- the one shard selection uses --
    # by bboxToSpherePadding. Both terms must be in COVERAGE_MARGIN_PX.
    import inspect

    from lsst.meas.algorithms import ReferenceObjectLoader

    signature = inspect.signature(ReferenceObjectLoader.loadPixelBox)
    assert (
        signature.parameters["bboxToSpherePadding"].default
        == refcat_store.LOADER_BBOX_PADDING_PX
    )
    assert refcat_store.COVERAGE_MARGIN_PX == (
        refcat_store.TASK_PIXEL_MARGIN_PX + refcat_store.LOADER_BBOX_PADDING_PX
    )


def test_shard_ids_reject_bad_pointings():
    with pytest.raises(ValueError):
        refcat_store.shard_ids_for_pointing(float("nan"), 0.0)
    with pytest.raises(ValueError):
        refcat_store.shard_ids_for_pointing(0.0, 91.0)
    with pytest.raises(ValueError):
        refcat_store.shard_ids_for_pointing(*BORESIGHT, radius_deg=0.0)


def test_shard_ids_are_all_at_the_load_level():
    for shard_id in refcat_store.shard_ids_for_pointing(*BORESIGHT):
        assert HtmPixelization.level(shard_id) == refcat_store.LOAD_LEVEL


def test_load_level_matches_the_connection():
    # If upstream ever reshards the_monster to another HTM level, the
    # connection dimension moves and LOAD_LEVEL has to move with it. Without
    # this the mismatch would surface as an unbuildable DatasetRef deep inside
    # a push.
    from lsst.ts.wep.blitz.donutBlitzCorner import DonutBlitzCornerConfig

    config = DonutBlitzCornerConfig()
    conns = config.connections.ConnectionsClass(config=config)
    (dimension,) = tuple(conns.refCat.dimensions)
    assert dimension == refcat_store.LOAD_DIMENSION


# An arbitrary level-7 pixel, for the dataId tests below.
HTM_INDEX = 197520


@pytest.fixture(scope="module")
def universe():
    from lsst.daf.butler import DimensionUniverse

    return DimensionUniverse()


def test_htm_data_id_carries_its_region(universe):
    data_id = refcat_store.htm_data_id(universe, HTM_INDEX)
    assert data_id.hasRecords()
    assert data_id.region == HtmPixelization(refcat_store.LOAD_LEVEL).pixel(HTM_INDEX)


def test_htm_data_id_region_is_absent_without_the_record(universe):
    # The failure this guards against: standardize() alone looks fine but
    # leaves the region unavailable, and the loader dereferences it.
    from lsst.daf.butler import DataCoordinate

    bare = DataCoordinate.standardize(
        {refcat_store.LOAD_DIMENSION: HTM_INDEX}, universe=universe
    )
    assert not bare.hasRecords()


def test_htm_data_id_keeps_the_index(universe):
    data_id = refcat_store.htm_data_id(universe, HTM_INDEX)
    assert data_id[refcat_store.LOAD_DIMENSION] == HTM_INDEX


@pytest.fixture(autouse=True)
def clean_shard_cache():
    """_SHARD_CACHE is module-level and shared across stores, so a test that
    asserts on what a fresh store had to load is otherwise order-dependent."""
    refcat_store._SHARD_CACHE.clear()
    yield
    refcat_store._SHARD_CACHE.clear()


# The cache is keyed by (dataset type, shard id); these tests all read the
# default catalog, so they name it once rather than per id.
REFCAT = butler_inputs.DEFAULT_REFCAT

# Four shards of the field, all non-empty, for the cap tests.
CAP_SHARDS = EXPECTED_SHARDS[1:5]


def ensure_shards(*shard_ids):
    """`_ensure_shards` for the default catalog, which these tests drive."""
    return refcat_store._ensure_shards(REFCAT, frozenset(shard_ids))


@pytest.mark.skipif(not REPO, reason=NO_REPO)
def test_store_reuses_on_a_repeat_pointing():
    store = refcat_store.RefCatStore(REFCAT)
    first = store.ensure(*BORESIGHT)
    assert not first["reused"]

    shards = store.shards
    # Keyed on the shard set, not the boresight, so a small dither still hits.
    second = store.ensure(BORESIGHT[0] + 0.001, BORESIGHT[1])
    assert second["reused"]
    assert store.shards is shards


@pytest.mark.skipif(not REPO, reason=NO_REPO)
def test_a_slew_loads_only_the_shards_it_does_not_already_have():
    """The point of the module-level shard cache: a new shard set is a cold
    path for the store but should still only read the shards nobody has read
    yet."""
    slewed = (BORESIGHT[0] + 2.0, BORESIGHT[1])
    overlap = set(refcat_store.shard_ids_for_pointing(*BORESIGHT)) & set(
        refcat_store.shard_ids_for_pointing(*slewed)
    )
    assert overlap, "pick a slew that actually shares some shards"

    store = refcat_store.RefCatStore(REFCAT)
    first = store.ensure(*BORESIGHT)
    assert first["n_shards_loaded"] == first["n_shards"]

    second = store.ensure(*slewed)
    assert not second["reused"]  # the set really did change
    assert second["n_shards_reused"] == len(overlap)
    assert second["n_shards_loaded"] == second["n_shards"] - len(overlap)


@pytest.mark.skipif(not REPO, reason=NO_REPO)
def test_a_second_store_at_the_same_pointing_reads_nothing():
    """Each PreparedEntry builds its own RefCatStore, so the cache is only
    worth having if it is shared between instances."""
    refcat_store.RefCatStore(REFCAT).ensure(*BORESIGHT)

    fresh = refcat_store.RefCatStore(REFCAT).ensure(*BORESIGHT)

    assert not fresh["reused"]  # a fresh store's own shard set was empty
    assert fresh["n_shards_loaded"] == 0
    assert fresh["n_shards_reused"] == fresh["n_shards"]


@pytest.mark.skipif(not REPO, reason=NO_REPO)
def test_shard_cache_cap_evicts_least_recently_used(monkeypatch):
    # The cap is in rows, and shard sizes are data-dependent, so size it from
    # the shards themselves: exactly enough for the three that should survive.
    a, b, c, d = CAP_SHARDS
    ensure_shards(a, b, c, d)
    rows = {key[1]: len(catalog) for key, catalog in refcat_store._SHARD_CACHE.items()}
    refcat_store._SHARD_CACHE.clear()
    assert rows[b] > 0, "the LRU victim must be non-empty or the cap never bites"
    monkeypatch.setattr(refcat_store, "SHARD_CACHE_ROWS", rows[a] + rows[c] + rows[d])

    ensure_shards(a, b)
    ensure_shards(a, c)  # touches a
    ensure_shards(d)  # over cap: drops b

    assert set(refcat_store._SHARD_CACHE) == {(REFCAT, a), (REFCAT, c), (REFCAT, d)}


@pytest.mark.skipif(not REPO, reason=NO_REPO)
def test_a_wanted_set_larger_than_the_cap_is_still_returned_whole(monkeypatch):
    """Eviction runs after composition and spares the live set, so asking for
    more rows than the cap holds must neither lose shards on the way out nor
    forget what the caller is about to hand to the task."""
    monkeypatch.setattr(refcat_store, "SHARD_CACHE_ROWS", 1)
    a, b = CAP_SHARDS[:2]

    shards, loaded = ensure_shards(a, b)

    assert loaded == 2
    assert sorted(shards) == [a, b]
    assert set(refcat_store._SHARD_CACHE) == {(REFCAT, a), (REFCAT, b)}


@pytest.mark.skipif(not REPO, reason=NO_REPO)
def test_the_cap_evicts_once_the_live_pointing_moves_on(monkeypatch):
    """The live set outranks the cap only while it is live: the shards spared
    above must go as soon as a different pointing asks."""
    monkeypatch.setattr(refcat_store, "SHARD_CACHE_ROWS", 1)
    a, b, c = CAP_SHARDS[:3]
    ensure_shards(a, b)
    assert len(refcat_store._SHARD_CACHE) == 2

    ensure_shards(c)

    assert set(refcat_store._SHARD_CACHE) == {(REFCAT, c)}


@pytest.mark.skipif(not REPO, reason=NO_REPO)
def test_store_reports_uncovered_shards():
    store = refcat_store.RefCatStore(REFCAT)
    store.ensure(*BORESIGHT)
    assert store.uncovered(set(EXPECTED_SHARDS)) == set()
    # The first level-7 id, nowhere near this field.
    assert store.uncovered({131072}) == {131072}
