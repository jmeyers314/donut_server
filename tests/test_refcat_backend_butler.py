"""The reference catalog from the input repo: the catalog check, the bulk read,
and what the task is handed.

Needs a repo whose search path holds the default catalog -- at USDF,
DONUT_SERVER_INPUT_COLLECTIONS=LSSTCam/defaults,u/jmeyers3/refcats/the_monster_20250219_aos_trim
-- so the whole module skips without DONUT_SERVER_INPUT_BUTLER, the same
convention test_calib_backend_butler.py uses.

What is worth testing here is that the check refuses what the loader cannot be
handed, that the shards meet the two preconditions `ReferenceObjectLoader`
imposes, that a pointing's refs are resolved in one query, and that a request's
own `connections.refCat` neither borrows the default's shards nor gets past the
check.
"""
import os

import numpy as np
import pytest

from lsst.ts.donut_server import butler_inputs, coordinator, refcat_store
from lsst.meas.algorithms.loadReferenceObjects import (
    getFormatVersionFromRefCat,
    getRefFluxField,
)
from lsst.sphgeom import HtmPixelization

REPO = os.environ.get("DONUT_SERVER_INPUT_BUTLER", "")
NO_REPO = f"needs DONUT_SERVER_INPUT_BUTLER, got {REPO!r}"

pytestmark = pytest.mark.skipif(not REPO, reason=NO_REPO)

# The pointing the rest of the suite uses, for the coverage of a real field
# rather than an arbitrary shard.
BORESIGHT = (283.666, -28.1326)
CALIB_TIME = "2026-07-14T05:42:02.206"

REFCAT = butler_inputs.DEFAULT_REFCAT


@pytest.fixture(autouse=True)
def clean_caches():
    """Empty the shard cache and the catalog-check memo.

    The memo is cleared rather than trusted: a test that monkeypatches the
    default would otherwise be answered from a neighbor's check.
    """
    refcat_store._SHARD_CACHE.clear()
    butler_inputs._CHECKED_REFCATS.clear()
    yield
    refcat_store._SHARD_CACHE.clear()
    butler_inputs._CHECKED_REFCATS.clear()


def test_the_default_catalog_is_one_the_loader_can_be_handed():
    with butler_inputs.open_butler() as butler:
        dataset_type = butler.get_dataset_type(REFCAT)

    assert tuple(dataset_type.dimensions.names) == (refcat_store.LOAD_DIMENSION,)
    assert dataset_type.storageClass_name == "SimpleCatalog"


def test_check_passes_and_remembers_the_default():
    butler_inputs.check()
    assert (REPO, REFCAT) in butler_inputs._CHECKED_REFCATS


def test_a_dataset_type_that_is_not_a_refcat_is_rejected(monkeypatch):
    """The guard that keeps a mistyped name from becoming an unbuildable
    DatasetRef deep inside a push. `flat` because the calib tests need it in
    the path anyway, so this exercises the dimension check and not the
    lookup."""
    monkeypatch.setattr(butler_inputs, "DEFAULT_REFCAT", "flat")
    with pytest.raises(coordinator.ConfigError, match="must be sharded on htm7"):
        butler_inputs.check()


def test_an_unregistered_catalog_is_rejected(monkeypatch):
    monkeypatch.setattr(butler_inputs, "DEFAULT_REFCAT", "no_such_refcat")
    with pytest.raises(coordinator.ConfigError, match="is not a dataset type"):
        butler_inputs.check()


def test_a_search_path_without_the_catalog_is_a_fatal_config_error(monkeypatch):
    """What a production repo whose chain lacks the trimmed catalog looks like:
    every other check passes, so only this one stands between a server that
    comes up ready and one whose every prepare fails."""
    with butler_inputs.open_butler() as butler:
        flat = butler_inputs._flatten_collections(butler, butler_inputs.input_collections())
        without = [
            info.name
            for info in butler.collections.query_info(
                flat, include_summary=True, summary_datasets=[REFCAT]
            )
            if REFCAT not in (info.dataset_types or ())
        ]
    if not without:
        pytest.skip("every collection in the search path holds the catalog")

    monkeypatch.setenv("DONUT_SERVER_INPUT_COLLECTIONS", ",".join(without))
    with pytest.raises(coordinator.ConfigError, match="holds the reference catalog"):
        butler_inputs.check()


def test_a_request_naming_a_non_refcat_is_an_operator_error():
    """A request's own `connections.refCat` is checked at its first prepare,
    and a bad one is a ConfigOverrideError -- a 400 -- rather than a 500."""
    command = {
        "physical_filter": "r_57",
        "boresight_ra": BORESIGHT[0],
        "boresight_dec": BORESIGHT[1],
        "calib_time": CALIB_TIME,
        "config_overrides": [
            {"kind": "value", "field": "connections.refCat", "value": "flat"}
        ],
    }
    key = coordinator._prepare_key(command)
    with pytest.raises(coordinator.ConfigOverrideError, match="connections.refCat"):
        coordinator._build_entry(key, command)


def test_the_baseline_check_refuses_a_non_refcat():
    """The reload check runs the refCat check a prepare does, so a baseline
    naming a bad catalog is refused before it is installed rather than at the
    next exposure."""
    with pytest.raises(coordinator.ConfigOverrideError, match="connections.refCat"):
        coordinator.check_overrides(
            [{"kind": "value", "field": "connections.refCat", "value": "flat"}]
        )


def test_the_baseline_check_passes_the_default_catalog():
    coordinator.check_overrides([])


def test_the_task_config_names_the_default_catalog():
    task, _ = coordinator.build_task(None)
    assert task.config.connections.refCat == REFCAT


@pytest.fixture(scope="module")
def field_shards():
    """`{shard id: catalog}` for a few shards of the field."""
    wanted = refcat_store.shard_ids_for_pointing(*BORESIGHT)[1:4]
    return dict(butler_inputs.load_shards(REFCAT, wanted))


def test_every_row_lands_in_its_own_pixel(field_shards):
    """The collection's own sharding, which nothing here re-derives."""
    from lsst.sphgeom import UnitVector3d

    for index, catalog in field_shards.items():
        assert HtmPixelization.level(index) == refcat_store.LOAD_LEVEL
        pixel = HtmPixelization(refcat_store.LOAD_LEVEL).pixel(index)
        for record in catalog:
            assert pixel.contains(UnitVector3d(record.getCoord().getVector()))


def test_the_loaders_two_preconditions_hold(field_shards):
    """Neither fails until a push: the format version lives in table metadata,
    and the flux units are what keep the loader off the version check in the
    first place."""
    catalog = max(field_shards.values(), key=len)

    assert getFormatVersionFromRefCat(catalog) == 2
    assert catalog.schema.find("phot_g_mean_flux").field.getUnits() == "nJy"


def test_the_filters_the_task_asks_for_are_in_the_catalog(field_shards):
    """Nothing in a dataset type says which columns a catalog has, so a catalog
    of the right shape can still lack the fluxes the task reads."""
    from lsst.ts.wep.blitz.donutBlitzCorner import DonutBlitzCornerConfig

    config = DonutBlitzCornerConfig()
    # photoRefFilter, when set, replaces the prefix path entirely -- so the
    # prefix below is only the filter the task will actually ask for while it
    # stays None.
    assert config.photoRefFilter is None
    wanted = {config.astromRefFilter}
    wanted.update(f"{config.photoRefFilterPrefix}_{band}" for band in "ugrizy")

    schema = next(iter(field_shards.values())).schema
    for filt in wanted:
        assert getRefFluxField(schema, filt) == f"{filt}_flux"
        assert schema.find(f"{filt}_flux").field.getUnits() == "nJy"


def test_shards_are_contiguous_and_share_one_schema(field_shards):
    """`loadRegion` raises TypeError on any schema mismatch between the first
    shard and the rest, and reads whole columns."""
    catalogs = list(field_shards.values())
    assert len(catalogs) > 1

    for catalog in catalogs:
        assert catalog.isContiguous()
        assert catalog.schema == catalogs[0].schema


def test_fluxes_are_populated(field_shards):
    catalog = max(field_shards.values(), key=len)
    # phot_g_mean alone: the monster_ComCam_* columns are legitimately sparse
    # (u is ~93% NaN), so asserting on them would be asserting on the sky.
    assert np.isfinite(catalog["phot_g_mean_flux"]).any()


def test_a_shard_is_handed_over_as_read():
    """Nothing is resharded or copied on the way to the task: the store holds
    the very catalogs the cache does."""
    store = refcat_store.RefCatStore(REFCAT)
    store.ensure(*BORESIGHT)

    for index, catalog in store.shards.items():
        assert catalog is refcat_store._SHARD_CACHE[(REFCAT, index)]


def test_a_shard_the_catalog_does_not_hold_says_so():
    # Level-7 ids start at 131072, so this one cannot exist -- and the message
    # has to blame the catalog or the search path rather than the pointing.
    with pytest.raises(RuntimeError, match="hold no"):
        list(butler_inputs.load_shards(REFCAT, [1]))


def test_refs_are_resolved_in_one_query(monkeypatch):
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
    wanted = refcat_store.shard_ids_for_pointing(*BORESIGHT)
    assert len(wanted) > 1

    for _ in butler_inputs.load_shards(REFCAT, wanted):
        pass

    assert len(calls) == 1
    assert f"{refcat_store.LOAD_DIMENSION} IN (" in calls[0]


def test_the_store_loads_a_pointing():
    store = refcat_store.RefCatStore(REFCAT)

    timings = store.ensure(*BORESIGHT)

    assert set(timings) == {
        "reused", "elapsed_s", "dataset_type", "n_shards", "n_rows",
        "n_shards_loaded", "n_shards_reused", "boresight",
    }
    assert timings["dataset_type"] == REFCAT
    assert timings["n_shards"] == timings["n_shards_loaded"] == len(store.shards) > 0
    assert timings["n_rows"] > 0


def test_another_catalog_keeps_its_own_cache_entries():
    """Keyed by (dataset type, shard id): every level-7 catalog shares one id
    space, so a bare id would let a request's own catalog be served the
    default's stars, or the other way round."""
    shard_id = refcat_store.shard_ids_for_pointing(*BORESIGHT)[0]
    # Sized, since eviction sums every entry's rows; empty, so it is never the
    # thing a cap evicts for.
    other: list = []
    refcat_store._SHARD_CACHE[("some_other_refcat", shard_id)] = other

    shards, loaded = refcat_store._ensure_shards(REFCAT, frozenset({shard_id}))

    assert loaded == 1, "the other catalog's entry must not answer for this one"
    assert shards[shard_id] is not other
    assert (REFCAT, shard_id) in refcat_store._SHARD_CACHE


def test_reading_leaves_no_butler_behind(opened_butlers):
    """Fork safety, for the loader as for the calibs: drained or abandoned and
    closed, it leaves every Butler it opened closed."""
    wanted = refcat_store.shard_ids_for_pointing(*BORESIGHT)[:3]

    for _ in butler_inputs.load_shards(REFCAT, wanted):
        pass
    loader = butler_inputs.load_shards(REFCAT, wanted)
    next(loader)
    loader.close()

    assert len(opened_butlers) == 2
    assert all(record.closed for record in opened_butlers)
