"""Reference catalog shards for the wavefront pipeline.

The task's `refCat` connection declares `dimensions=("htm7",)`, and the catalog
is read at exactly that level, one dataset per htm7 pixel, from the input repo
through `butler_inputs.load_shards`. So a shard as stored is a shard as the
task is handed it: nothing here builds a schema, attaches metadata or reshards,
and the catalogs arrive with both. Which catalog is the task config's own
`connections.refCat`, defaulted by the coordinator to
`butler_inputs.DEFAULT_REFCAT` and overridable per request, as a pipeline YAML
would override it.

Level 7 rather than a coarser level resharded in memory, for two measured
reasons. `InMemoryLimitedButler` deep-copies on every `get()`, and
`ReferenceObjectLoader` calls `.get()` once per overlapping shard *per
detector*: level-5 shards are large (up to 1.19M rows, 629 ms to deep-copy), so
handing them over directly cost 1268 ms of the push critical path, against 118
ms at level 7. And a level-7 envelope of the field circle is 2.6x tighter than
a level-5 one, so there is less catalog to read at all: refcat prepare on the
r_57 field measured 0.99 s from an htm7 collection, against 1.84-2.50 s at
level 5, and the production bench agreed (0.84 s against 1.97 s over a
sequence).

Imported only by `coordinator.py` -- the FastAPI process must import no LSST
code.
"""
from __future__ import annotations

import contextlib
import math
import time
from collections import OrderedDict
from typing import Any

import lsst.geom as geom
from lsst.daf.butler import DataCoordinate
from lsst.sphgeom import Angle, Circle, ConvexPolygon, HtmPixelization, LonLat, UnitVector3d
from lsst.ts.donut_server import butler_inputs

# What the loader is handed, and so what the input catalog must be sharded at.
# Must equal the level in the refCat connection's declared dimensions --
# guarded by a test, since a silent mismatch would make every DatasetRef
# unbuildable (or, worse, buildable with the wrong region).
LOAD_LEVEL = butler_inputs.REFCAT_LEVEL
LOAD_DIMENSION = butler_inputs.REFCAT_DIMENSION

# What `loadPixelBox` really queries, and therefore what the push-time coverage
# check has to match. Both terms are needed: the task sets `pixelMargin = 300`
# as a bare literal in its run() (donutBlitzCorner.py), `loadPixelBox` grows
# the bbox by that, and then `_makeBoxRegion` grows the *outer* region -- the
# one shard selection uses -- by another `bboxToSpherePadding=100`. Checking
# only the 300 lets the guard pass while the loader reaches into an unloaded
# shard.
TASK_PIXEL_MARGIN_PX = 300
LOADER_BBOX_PADDING_PX = 100
COVERAGE_MARGIN_PX = TASK_PIXEL_MARGIN_PX + LOADER_BBOX_PADDING_PX

# Measured max angular distance from boresight to any corner-sensor pixel, with
# COVERAGE_MARGIN_PX included: 1.878 deg. The slack over that costs 4 extra
# shards on the r_57 field (64 rather than the 60 a 1.878 deg circle needs) and
# buys tolerance for dithers between prepare and push. Guarded by a test
# against the real raws.
FIELD_RADIUS_DEG = 2.0


def _range_set_ids(range_set) -> list[int]:
    """Flatten a sphgeom RangeSet of half-open (begin, end) pairs."""
    ids: list[int] = []
    for begin, end in range_set:
        ids.extend(range(begin, end))
    return ids


def shard_ids_for_pointing(
    ra_deg: float, dec_deg: float, radius_deg: float = FIELD_RADIUS_DEG
) -> list[int]:
    """Level-7 shard ids covering a circle of `radius_deg` about a boresight.

    Rotator angle is deliberately not a parameter: the region is a circle
    centered on the boresight, so rotation cannot change which shards it
    touches.
    """
    if not (math.isfinite(ra_deg) and math.isfinite(dec_deg)):
        raise ValueError(f"non-finite boresight: ra={ra_deg!r} dec={dec_deg!r}")
    if not -90.0 <= dec_deg <= 90.0:
        raise ValueError(f"boresight dec out of range: {dec_deg!r}")
    if not radius_deg > 0.0:
        raise ValueError(f"radius must be positive: {radius_deg!r}")

    circle = Circle(
        UnitVector3d(LonLat.fromDegrees(ra_deg, dec_deg)), Angle.fromDegrees(radius_deg)
    )
    return sorted(_range_set_ids(HtmPixelization(LOAD_LEVEL).envelope(circle)))


def shard_ids_for_exposures(exposures: dict[str, Any]) -> set[int]:
    """Shard ids the raws actually need, from their own WCSs.

    Used at push time to check that prepare loaded a covering set. Exact where
    an angular tolerance on the boresight would be a guess, and it costs about
    0.3 ms. The `ConvexPolygon` of the padded box corners is the same
    construction `ReferenceObjectLoader._makeBoxRegion` uses, so the two
    regions agree.
    """
    pixelization = HtmPixelization(LOAD_LEVEL)
    ids: set[int] = set()
    for exp in exposures.values():
        box = geom.Box2D(exp.getBBox())
        box.grow(COVERAGE_MARGIN_PX)
        wcs = exp.getWcs()
        vertices = [
            UnitVector3d(wcs.pixelToSky(corner).getVector()) for corner in box.getCorners()
        ]
        ids.update(_range_set_ids(pixelization.envelope(ConvexPolygon.convexHull(vertices))))
    return ids


def htm_data_id(universe: Any, index: int) -> Any:
    """A skypix DataCoordinate that actually carries its region.

    Unlike every other dataId the coordinator builds, refCat's has to carry a
    dimension *record*: `ReferenceObjectLoader` filters shards on
    `dataId.region`, and `DataCoordinate.standardize` alone leaves
    `hasRecords()` False and `region` None, which surfaces as
    `AttributeError: 'NoneType' object has no attribute 'intersects'`. skypix
    regions are pure geometry, so the record needs no Registry to build.

    Built here rather than taken from the refs the shards were read through:
    those come back from a query that does not expand dimension records, so
    their region is None too.

    The region comes off the universe's own pixelization rather than a locally
    constructed one, so it cannot disagree with the dimension it is keyed by.
    """
    dimension = universe[LOAD_DIMENSION]
    record = dimension.RecordClass(id=index, region=dimension.pixelization.pixel(index))
    return DataCoordinate.standardize(
        {LOAD_DIMENSION: index}, universe=universe
    ).expanded({LOAD_DIMENSION: record})


# One shard per entry, insertion order as LRU (the same idiom
# coordinator._PREPARED_CACHE uses). Module-level rather than per-store because
# each PreparedEntry builds its own RefCatStore, so an instance-level cache
# would share nothing across pointings.
#
# Keyed by (dataset type, shard id), not the bare id: a request can name
# another catalog through `connections.refCat`, every catalog at level 7 shares
# the same id space, and a bare id would serve one catalog's stars as
# another's.
#
# The catalogs here are *shared* by every store that wants the same shard,
# which is safe because nothing mutates them: build_quantum_context hands them
# to an InMemoryLimitedButler that deep-copies on every get().
_SHARD_CACHE: "OrderedDict[tuple[str, int], Any]" = OrderedDict()

# Rows, not shards: shard sizes span two orders of magnitude -- measured 180 to
# 21_729 rows for one level-7 shard across the fields sampled, since a shard is
# a fixed patch of sky and star density is not -- so a cap counted in shards
# bounds memory only on a sparse sky.
#
# Resident cost is ~175 B/row: 88 B of columns (the on-disk row is 88 B too,
# and uncompressed) plus ~80 B of afw per-record overhead, which is flat in
# schema width and so cannot be trimmed by dropping flux columns. That puts
# this cap at ~4 GB -- roughly 50 pointings as dense as the r_57 field (447k
# rows, near the galactic plane), or hundreds on a sparse sky.
#
# It bounds the *cache* only -- a live RefCatStore holds its own references to
# the catalogs it was built from, so an evicted shard still in use is not freed
# until that store is evicted too.
SHARD_CACHE_ROWS = 24_000_000


def _evict(keep: frozenset[tuple[str, int]]) -> None:
    """Drop least-recently-used shards until the cache is under the row cap.

    Nothing in `keep` is evicted. The caller is about to hand those catalogs to
    the task, so a cap smaller than a single pointing should cost more memory
    than it asked for rather than make every pointing re-read what it has just
    loaded. `move_to_end` already parks them at the MRU end, so this only bites
    when the cap really is that small.

    The total is summed per call rather than carried in a module global, which
    cannot drift out of step with a cache someone else has cleared -- the test
    suite clears `_SHARD_CACHE` directly between tests.
    """
    rows = sum(len(catalog) for catalog in _SHARD_CACHE.values())
    while rows > SHARD_CACHE_ROWS:
        oldest = next(iter(_SHARD_CACHE))
        if oldest in keep:
            break
        rows -= len(_SHARD_CACHE.pop(oldest))


def _ensure_shards(dataset_type: str, wanted: frozenset[int]) -> tuple[dict[int, Any], int]:
    """`{shard id: catalog}` for every id in `wanted`, plus how many shards
    actually had to be read.

    Only the missing shards are loaded, which is the whole point: a slew that
    shifts a third of the shards should not re-read the rest. They go to
    `load_shards` in one call, which resolves the set in one query rather than
    one per shard. Touched shards move to MRU so the ones a pointing is
    actively using are the last evicted.
    """
    missing = sorted(
        shard_id for shard_id in wanted if (dataset_type, shard_id) not in _SHARD_CACHE
    )
    # Inserted as each read returns, so a failure part way through keeps what
    # it had already read rather than discarding it or caching a hole.
    # `closing`, because the loader is a generator holding a Butler open:
    # abandoned unclosed, it would keep that Butler alive until garbage
    # collection.
    with contextlib.closing(butler_inputs.load_shards(dataset_type, missing)) as loaded:
        for shard_id, catalog in loaded:
            _SHARD_CACHE[(dataset_type, shard_id)] = catalog

    shards: dict[int, Any] = {}
    for shard_id in sorted(wanted):
        key = (dataset_type, shard_id)
        _SHARD_CACHE.move_to_end(key)
        shards[shard_id] = _SHARD_CACHE[key]

    # After composing, so a `wanted` larger than the cap still returns every
    # shard it asked for rather than tripping over its own eviction.
    _evict(frozenset((dataset_type, shard_id) for shard_id in wanted))

    return shards, len(missing)


class RefCatStore:
    """Cache of level-7 shard catalogs for the current pointing.

    Keyed on the *set of shard ids*, not on the boresight itself, so an AOS
    sequence dithering within one pointing keeps hitting the cache. When the
    set does change, the shards come from the module-level `_SHARD_CACHE`, so
    only the ones no store has read yet are loaded.

    `dataset_type` is the catalog this store reads, fixed for its life: the
    PreparedEntry it belongs to was built for one task config, and so for one
    `connections.refCat`. Constructing one reads nothing, because
    coordinator.py builds one at import to stand in until a prepare arrives.
    """

    def __init__(self, dataset_type: str) -> None:
        self.dataset_type = dataset_type
        # What was requested, which is what `uncovered` compares against.
        self.shard_ids: frozenset[int] = frozenset()
        self.shards: dict[int, Any] = {}
        self.n_rows = 0

    def ensure(self, ra_deg: float, dec_deg: float) -> dict:
        t0 = time.monotonic()
        wanted = frozenset(shard_ids_for_pointing(ra_deg, dec_deg))
        reused = wanted == self.shard_ids
        n_loaded = 0

        if not reused:
            shards, n_loaded = _ensure_shards(self.dataset_type, wanted)
            # Rebind rather than mutate, so a failure above leaves the previous
            # pointing's cache intact instead of half-replaced.
            self.shards = shards
            self.shard_ids = wanted
            self.n_rows = sum(len(catalog) for catalog in shards.values())

        # Same keys either way, so /prepare's response shape does not change
        # between a cold call and a reused one. `reused` keeps its original
        # meaning -- this store's shard set was already the wanted one -- while
        # n_shards_loaded exposes the partial case: a new set that mostly came
        # out of the shared _SHARD_CACHE reads only the shards it lacked.
        return {
            "reused": reused,
            "elapsed_s": time.monotonic() - t0,
            "dataset_type": self.dataset_type,
            "n_shards": len(self.shard_ids),
            "n_rows": self.n_rows,
            "n_shards_loaded": n_loaded,
            "n_shards_reused": 0 if reused else len(wanted) - n_loaded,
            "boresight": [ra_deg, dec_deg],
        }

    def uncovered(self, needed: set[int]) -> set[int]:
        """Shard ids in `needed` that this store was not built for."""
        return needed - self.shard_ids
