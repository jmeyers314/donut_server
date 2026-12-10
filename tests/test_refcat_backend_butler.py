"""The butler refcat backend: discovery, bulk resolution, and the reshard.

Needs a repo and a collection, so the whole module skips without both -- the
same convention test_calib_backend_butler.py uses -- and it pins itself to
`butler`, so an exported DONUT_SERVER_REFCAT_BACKEND=files cannot retarget it.

The three collections this was written against hold the same stars sharded three
ways:

    u/jmeyers3/refcats/monster_20250219_aostrim_htm{5,6,7}

so the module is deliberately level-agnostic: every test reads the level off the
backend rather than assuming 5, which is what lets the same suite be pointed at
each in turn. The one test that cares names the level it needs and skips
otherwise.

What is worth testing here is that the catalogs handed to the task are
indistinguishable from the ones the files backend builds -- see
`test_the_two_backends_agree_shard_for_shard`, the test that says this migration
is content-neutral -- plus the two preconditions `ReferenceObjectLoader` imposes
and the discovery that makes the level a property of the data rather than of the
environment.
"""
import glob
import os

import numpy as np
import pytest

from lsst.ts.donut_server import coordinator, refcat_store
from lsst.meas.algorithms.loadReferenceObjects import (
    getFormatVersionFromRefCat,
    getRefFluxField,
)
from lsst.sphgeom import HtmPixelization

REPO = os.environ.get("DONUT_SERVER_REFCAT_REPO") or os.environ.get(
    "DONUT_SERVER_INPUT_BUTLER", ""
)
COLLECTION = os.environ.get("DONUT_SERVER_REFCAT_COLLECTION", "")
NO_BUTLER_REFCAT = (
    f"needs DONUT_SERVER_REFCAT_COLLECTION (got {COLLECTION!r}) and a repo in "
    f"DONUT_SERVER_REFCAT_REPO or DONUT_SERVER_INPUT_BUTLER (got {REPO!r})"
)

pytestmark = pytest.mark.skipif(not (REPO and COLLECTION), reason=NO_BUTLER_REFCAT)

# The level-5 pointing the rest of the suite uses, for the coverage of a real
# field rather than an arbitrary shard.
BORESIGHT = (283.666, -28.1326)

# One shard per level, each covering the same patch of sky: the level-5 parent
# test_refcat_store.py reshards, and its first child at each finer level. Picked
# so the equivalence test below has an id the files tree also holds.
SHARD_BY_LEVEL = {5: 12345, 6: 12345 * 4, 7: 12345 * 16}

FILES_DIR = os.environ.get("DONUT_SERVER_REFCAT_DIR", "")
FILES_PATHS = sorted(glob.glob(os.path.join(FILES_DIR, "*.fits"))) if FILES_DIR else []


@pytest.fixture(autouse=True)
def butler_backend(monkeypatch):
    """Pin the butler backend and empty the caches it shares with the store.

    `_SOURCE_CACHE` is keyed on the configuration, so it is cleared rather than
    trusted: a test that monkeypatches the dataset type would otherwise be
    answered from a neighbour's lookup.
    """
    monkeypatch.setenv("DONUT_SERVER_REFCAT_BACKEND", "butler")
    refcat_store._SOURCE_CACHE.clear()
    refcat_store._SHARD_CACHE.clear()
    yield
    refcat_store._SOURCE_CACHE.clear()
    refcat_store._SHARD_CACHE.clear()


@pytest.fixture
def backend():
    return refcat_store.refcat_backend()


def test_the_backend_is_selected_by_the_environment(backend):
    assert isinstance(backend, refcat_store.ButlerRefCatBackend)
    assert backend.name == "butler"
    assert refcat_store.shard_level() == backend.level


def test_an_unknown_backend_names_the_valid_values(monkeypatch):
    monkeypatch.setenv("DONUT_SERVER_REFCAT_BACKEND", "bogus")
    with pytest.raises(RuntimeError, match="valid values are 'files'"):
        refcat_store.refcat_backend()


def test_the_level_comes_off_the_dataset_type(backend):
    """The whole point of discovering rather than configuring it: the level and
    the data cannot disagree, because there is only one of them."""
    from lsst.daf.butler import Butler

    butler = Butler.from_config(refcat_store.refcat_repo(), writeable=False)
    try:
        dataset_type = butler.get_dataset_type(backend.dataset_type)
    finally:
        butler.close()

    assert tuple(dataset_type.dimensions.names) == (f"htm{backend.level}",)
    assert dataset_type.storageClass_name == "SimpleCatalog"


def test_the_dataset_type_is_discovered_from_the_collection(backend):
    # Not asserted as a literal: the collection is the user's to name. What is
    # being checked is that discovery agrees with the override path below.
    assert backend.dataset_type
    assert not refcat_store.refcat_dataset_type(), (
        "this test is about discovery; unset DONUT_SERVER_REFCAT_DATASET_TYPE"
    )


def test_an_explicit_dataset_type_wins(monkeypatch, backend):
    discovered = backend.dataset_type
    refcat_store._SOURCE_CACHE.clear()
    monkeypatch.setenv("DONUT_SERVER_REFCAT_DATASET_TYPE", discovered)

    assert refcat_store.refcat_backend().dataset_type == discovered


def test_a_dataset_type_that_is_not_a_refcat_is_rejected(monkeypatch):
    """The guard that keeps a mistyped collection from becoming an unbuildable
    DatasetRef deep inside a push: a refcat is sharded on one htmN dimension and
    nothing else."""
    monkeypatch.setenv("DONUT_SERVER_REFCAT_DATASET_TYPE", "raw")
    with pytest.raises(RuntimeError, match="exactly one htmN dimension"):
        refcat_store.refcat_backend().level


def test_check_passes_and_warms_the_memo(backend):
    backend.check()

    assert refcat_store._SOURCE_CACHE, "check() resolved the type; keep it"
    # No second lookup: the memo answers, so /prepare pays nothing for this.
    assert backend.level in (5, 6, 7)


def test_check_reports_an_unopenable_repo(monkeypatch):
    monkeypatch.setenv("DONUT_SERVER_REFCAT_REPO", "/no/such/repo")
    with pytest.raises(RuntimeError, match="cannot be resolved from repo"):
        refcat_store.refcat_backend().check()


def test_check_reports_a_collection_that_is_not_there(monkeypatch):
    monkeypatch.setenv("DONUT_SERVER_REFCAT_COLLECTION", "u/nobody/not-a-collection")
    with pytest.raises(RuntimeError, match="cannot be resolved from repo"):
        refcat_store.refcat_backend().check()


def test_a_missing_collection_is_a_fatal_startup_error(monkeypatch):
    """coordinator retags every refcat config failure as ConfigError, which
    is what the front-end treats as non-retryable -- so a mistyped collection
    takes the server down at bring-up instead of 500ing every /prepare."""
    monkeypatch.setenv("DONUT_SERVER_REFCAT_COLLECTION", "u/nobody/not-a-collection")
    with pytest.raises(coordinator.ConfigError, match="cannot be resolved from repo"):
        coordinator.check_refcat_config()


def test_an_unknown_backend_is_a_fatal_startup_error(monkeypatch):
    monkeypatch.setenv("DONUT_SERVER_REFCAT_BACKEND", "bogus")
    with pytest.raises(coordinator.ConfigError, match="valid values are 'files'"):
        coordinator.check_refcat_config()


@pytest.fixture(scope="module")
def one_shard():
    """`(shard id, {level-7 index: catalog})` for one shard of this level."""
    backend = refcat_store.ButlerRefCatBackend()
    shard_id = SHARD_BY_LEVEL[backend.level]
    ((loaded_id, children),) = list(backend.load([shard_id]))
    assert loaded_id == shard_id
    return shard_id, children


def test_children_are_level_7_and_inside_the_source_shard(backend, one_shard):
    shard_id, children = one_shard
    span = 4 ** (refcat_store.LOAD_LEVEL - backend.level)
    first = shard_id * span

    assert set(children) <= set(range(first, first + span))
    assert children, "a shard of a whole-sky collection cannot be empty"
    for index in children:
        assert HtmPixelization.level(index) == refcat_store.LOAD_LEVEL


def test_every_row_lands_in_its_own_pixel(one_shard):
    from lsst.sphgeom import UnitVector3d

    _, children = one_shard
    for index, catalog in children.items():
        pixel = HtmPixelization(refcat_store.LOAD_LEVEL).pixel(index)
        for record in catalog:
            assert pixel.contains(UnitVector3d(record.getCoord().getVector()))


def test_no_rows_are_lost_in_the_reshard(backend, one_shard):
    """Against the source catalog itself, which is the only thing that can say
    the split dropped nothing -- a sum over the children cannot."""
    from lsst.daf.butler import Butler

    shard_id, children = one_shard
    butler = Butler.from_config(refcat_store.refcat_repo(), writeable=False)
    try:
        ref = butler.find_dataset(
            backend.dataset_type,
            {f"htm{backend.level}": shard_id},
            collections=refcat_store.refcat_collections(),
        )
        n_source = len(butler.get(ref))
    finally:
        butler.close()

    assert sum(len(catalog) for catalog in children.values()) == n_source


def test_the_loaders_two_preconditions_hold_on_a_child(one_shard):
    """Both are easy to lose in a reshard and neither fails until a push: the
    format version lives in table metadata that a shallow copy would drop, and
    the flux units are what keep the loader off the version check in the first
    place."""
    _, children = one_shard
    catalog = max(children.values(), key=len)

    assert getFormatVersionFromRefCat(catalog) == 2
    assert getRefFluxField(catalog.schema, "phot_g_mean") == "phot_g_mean_flux"
    assert catalog.schema.find("phot_g_mean_flux").field.getUnits() == "nJy"


def test_children_are_contiguous_and_share_one_schema(one_shard):
    """`loadRegion` raises TypeError on any schema mismatch between the first
    shard and the rest, and reads whole columns -- which a masked subset that was
    never deep-copied cannot serve."""
    _, children = one_shard
    catalogs = list(children.values())

    for catalog in catalogs:
        assert catalog.isContiguous()
        assert catalog.schema == catalogs[0].schema


def test_fluxes_are_populated(one_shard):
    _, children = one_shard
    catalog = max(children.values(), key=len)
    # phot_g_mean alone: the monster_ComCam_* columns are legitimately sparse
    # (u is ~93% NaN), so asserting on them would be asserting on the sky.
    assert np.isfinite(catalog["phot_g_mean_flux"]).any()


def test_a_level_7_collection_is_passed_straight_through(backend, one_shard):
    if backend.level != refcat_store.LOAD_LEVEL:
        pytest.skip(f"configured collection is htm{backend.level}, not htm7")

    shard_id, children = one_shard
    assert list(children) == [shard_id]


def test_a_shard_the_collection_does_not_hold_says_so(backend):
    # Level 5 ids stop at 16383, so this one cannot exist at any level -- and the
    # message has to blame the collection rather than the pointing, because a
    # whole-sky collection missing a shard the geometry asked for is a partial
    # export.
    with pytest.raises(RuntimeError, match="are incomplete"):
        list(backend.load([1]))


def test_refs_are_resolved_in_one_query(backend, monkeypatch):
    """Not a timing assertion but the thing a timing assertion would be about:
    per-dataId resolution measured 50 ms each, 5.6 s against 0.28 s over a
    pointing, which would dominate prepare."""
    from lsst.daf.butler import Butler

    calls = []
    original = Butler.query_datasets

    def counted(self, *args, **kwargs):
        calls.append(kwargs.get("where", ""))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Butler, "query_datasets", counted)
    wanted = refcat_store.shard_ids_for_pointing(*BORESIGHT, level=backend.level)
    assert len(wanted) > 1

    for _ in backend.load(wanted):
        pass

    assert len(calls) == 1
    assert f"htm{backend.level} IN (" in calls[0]


def test_the_store_loads_a_pointing_and_reports_the_source_level(backend):
    store = refcat_store.RefCatStore()

    timings = store.ensure(*BORESIGHT)

    assert timings["backend"] == "butler"
    assert timings["source_level"] == backend.level
    assert timings["n_source_shards"] == timings["n_shards_loaded"] > 0
    assert timings["n_rows"] > 0
    assert store.level == backend.level
    # What the task is handed is level 7 whatever the source was.
    for index in store.shards:
        assert HtmPixelization.level(index) == refcat_store.LOAD_LEVEL


def test_the_cache_is_not_shared_between_backends(backend):
    """Keyed by (backend name, shard id): at a common level the two id spaces are
    identical, so a bare id would let one backend be served the other's shards --
    hiding exactly the difference these tests exist to measure."""
    shard_id = SHARD_BY_LEVEL[backend.level]
    refcat_store._SHARD_CACHE[("files", shard_id)] = refcat_store._Cached({}, 0)

    shards, loaded = refcat_store._ensure_shards(backend, frozenset({shard_id}))

    assert loaded == 1, "the files entry must not answer for the butler one"
    assert shards
    assert ("butler", shard_id) in refcat_store._SHARD_CACHE


@pytest.mark.skipif(not FILES_PATHS, reason="needs DONUT_SERVER_REFCAT_DIR too")
def test_the_two_backends_agree_shard_for_shard(backend):
    """The test that says the migration is content-neutral.

    Only meaningful against the htm5 collection, which holds the same sharding
    as the files tree; at finer levels the source ids are not ids the directory
    has. Compared column for column rather than by row count, since a reshard
    that mixed up two children would keep the counts.
    """
    if backend.level != refcat_store.FILES_LEVEL:
        pytest.skip(f"configured collection is htm{backend.level}, not htm5")

    shard_id = SHARD_BY_LEVEL[refcat_store.FILES_LEVEL]
    from_butler = refcat_store.load_and_reshard([shard_id], backend=backend)
    from_files = refcat_store.load_and_reshard(
        [shard_id], backend=refcat_store.FilesRefCatBackend()
    )

    assert sorted(from_butler) == sorted(from_files)
    for index, butler_catalog in from_butler.items():
        files_catalog = from_files[index]
        assert len(butler_catalog) == len(files_catalog)
        # Sorted by id: the two paths group rows the same way but need not emit
        # them in the same order within a child.
        butler_order = np.argsort(butler_catalog["id"])
        files_order = np.argsort(files_catalog["id"])
        for column in ("id", "coord_ra", "coord_dec", "phot_g_mean_flux"):
            np.testing.assert_array_equal(
                np.asarray(butler_catalog[column])[butler_order],
                np.asarray(files_catalog[column])[files_order],
                err_msg=f"{column} differs in level-7 shard {index}",
            )
