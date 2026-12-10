"""Reference catalog shards for the wavefront pipeline.

The task's `refCat` connection declares `dimensions=("htm7",)`, so whatever the
catalogs are sharded at on the way in, what the task is handed is always level 7.
Where they come from is a backend, selected by `DONUT_SERVER_REFCAT_BACKEND`:

- **`files`** (the default) reads the local extraction in `ref_cat/`, which is
  sharded at HTM **level 5**: file `N.fits` holds exactly level-5 pixel `N`, i.e.
  exactly the 16 level-7 children `N*16 .. N*16+15`. Ids run 8192..16383, the
  complete level-5 range (`8*4^5 .. 16*4^5-1`), so the local set covers the whole
  sky and a shard can never be missing. Those files are **not** afw-format
  refcats -- plain BinTables with no afw schema headers, no TUNIT and no
  REFCAT_FORMAT_VERSION, so `SimpleCatalog.readFits` silently returns only
  `id, coord_ra, coord_dec` and drops the nine flux/error columns. They have to
  be read with astropy and assembled into `SimpleCatalog`s against `schema()`.

- **`butler`** reads a collection of real afw refcats, one dataset per shard with
  a single `htmN` dimension. Nothing here builds a schema or attaches metadata on
  that path: the catalogs arrive with both. The shard level is **discovered** from
  the dataset type's own dimension rather than configured, so htm5, htm6 and htm7
  collections of the same data differ by one environment variable and nothing
  else -- which is what makes them comparable.

Either way shards are resharded to level 7 **in memory**, at prepare time, from
the pointing alone. The exception is a level-7 source, where there is nothing to
reshard and the catalog is handed over as it was read.

The reshard is not merely a format fix, and survives the butler backend for a
second reason: `InMemoryLimitedButler` deep-copies on every `get()`, and
`ReferenceObjectLoader` calls `.get()` once per overlapping shard *per detector*.
Level-5 shards are large (up to 1.19M rows, 629 ms to deep-copy), so handing them
over directly costs 1268 ms of the push critical path. Resharding to level 7 gives
bit-identical output for 118 ms, and moves the read and rebuild into prepare,
where there is slack.

Imported only by `coordinator.py` -- the FastAPI process must import no LSST
code.
"""
from __future__ import annotations

import glob
import math
import os
import time
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
from astropy.io import fits

import esutil.htm
import lsst.afw.table as afwTable
import lsst.geom as geom
from lsst.daf.butler import Butler, DataCoordinate
from lsst.meas.algorithms.convertReferenceCatalog import addRefCatMetadata
from lsst.sphgeom import Angle, Circle, ConvexPolygon, HtmPixelization, LonLat, UnitVector3d

# The level the `files` backend is sharded at, and the only one its `<htmid>.fits`
# filename grammar can express. The butler backend has no fixed level: it reads
# one off the configured collection, which is the point of having it.
FILES_LEVEL = 5

# What we reshard to before handing shards to the loader. Must equal the level in
# the refCat connection's declared dimensions -- guarded by a test, since a
# silent mismatch would make every DatasetRef unbuildable (or, worse, buildable
# with the wrong region).
LOAD_LEVEL = 7
LOAD_DIMENSION = f"htm{LOAD_LEVEL}"

# What `loadPixelBox` really queries, and therefore what the push-time coverage
# check has to match. Both terms are needed: the task sets `pixelMargin = 300` as
# a bare literal in its run() (donutBlitzCorner.py), `loadPixelBox` grows
# the bbox by that, and then `_makeBoxRegion` grows the *outer* region -- the one
# shard selection uses -- by another `bboxToSpherePadding=100`. Checking only the
# 300 lets the guard pass while the loader reaches into an unloaded shard.
TASK_PIXEL_MARGIN_PX = 300
LOADER_BBOX_PADDING_PX = 100
COVERAGE_MARGIN_PX = TASK_PIXEL_MARGIN_PX + LOADER_BBOX_PADDING_PX

# Measured max angular distance from boresight to any corner-sensor pixel, with
# COVERAGE_MARGIN_PX included: 1.878 deg. The slack over that costs 2 extra
# level-5 shards (10 rather than the 8 strictly needed) and buys tolerance for
# dithers between prepare and push. Guarded by a test against the real raws.
FIELD_RADIUS_DEG = 2.0


def refcat_dir() -> str:
    """The level-5 shard directory, located by the caller's environment.

    Resolved per call rather than at import so that importing this module costs
    nothing and needs no data -- the geometry and schema tests rely on that.
    """
    d = os.environ.get("DONUT_SERVER_REFCAT_DIR")
    if not d:
        raise RuntimeError(
            "DONUT_SERVER_REFCAT_DIR is not set; point it at the directory "
            f"holding the level-{FILES_LEVEL} <htmid>.fits shards (see README). "
            "Required only under DONUT_SERVER_REFCAT_BACKEND=files (the default)."
        )
    return d


def refcat_repo() -> str:
    """The butler repo the `butler` refcat backend reads, from the environment.

    Its own variable, falling back to the calib one: the refcat and the calibs
    need not live together -- the released refcat is in a shared repo while
    calibs may come from a local export -- but a host holding both in one repo
    should not have to say so twice.
    """
    d = os.environ.get("DONUT_SERVER_REFCAT_REPO") or os.environ.get(
        "DONUT_SERVER_INPUT_BUTLER"
    )
    if not d:
        raise RuntimeError(
            "Neither DONUT_SERVER_REFCAT_REPO nor DONUT_SERVER_INPUT_BUTLER is "
            "set, but DONUT_SERVER_REFCAT_BACKEND=butler requires one; point it "
            "at a butler repo root or an alias (see README)."
        )
    return d


def refcat_collections() -> list[str]:
    """The collections to resolve refcat shards from, highest priority first.

    Comma-separated, and required: unlike the calibs' `LSSTCam/defaults` there is
    no conventional collection name a refcat could be defaulted to, and guessing
    one would turn a missing variable into a confusing empty query.
    """
    raw = os.environ.get("DONUT_SERVER_REFCAT_COLLECTION") or ""
    names = [part.strip() for part in raw.split(",") if part.strip()]
    if not names:
        raise RuntimeError(
            "DONUT_SERVER_REFCAT_COLLECTION is not set, but "
            "DONUT_SERVER_REFCAT_BACKEND=butler requires it; name the collection "
            "holding the refcat shards, e.g. "
            "u/jmeyers3/refcats/monster_20250219_aostrim_htm5 (see README)."
        )
    return names


def refcat_dataset_type() -> str:
    """An explicit refcat dataset type, or `""` to discover it.

    Only needed to break a tie: the collection summary names the dataset types a
    collection holds, and a refcat collection normally holds exactly one.
    """
    return (os.environ.get("DONUT_SERVER_REFCAT_DATASET_TYPE") or "").strip()


# The task reads astromRefFilter ("phot_g_mean") for the WCS fit and
# "{photoRefFilterPrefix}_{band}" ("monster_ComCam_r" etc.) for donut selection.
# These are the flux columns present in the local extraction; upstream notes
# there are no monster_LSSTCam_* columns in any released refcat version. Not
# derivable from the task config: this schema is built once for all bands.
FLUX_FILTERS = ("phot_g_mean",) + tuple(f"monster_ComCam_{b}" for b in "ugrizy")

_SCHEMA: Any = None


def schema() -> Any:
    """The one schema every `files` shard catalog is built against.

    A single shared object, not an equal-valued copy per shard: `loadRegion`
    raises `TypeError("Reference catalogs have mismatching schemas")` on any
    mismatch between the first shard and the rest.

    The butler backend needs none of this -- its catalogs carry their own schema,
    and afw `Schema` compares by value, so shards read separately still match.
    """
    global _SCHEMA
    if _SCHEMA is None:
        sch = afwTable.SimpleTable.makeMinimalSchema()
        # Yields coord_raErr/coord_decErr as float32 in rad, matching what the
        # real refcat writer produces.
        afwTable.CovarianceMatrix2fKey.addFields(
            schema=sch, prefix="coord", names=["ra", "dec"], units=["rad", "rad"],
            diagonalOnly=True,
        )
        for filt in FLUX_FILTERS:
            # units="nJy" is load-bearing: the loader only consults
            # getFormatVersionFromRefCat() when the flux units are *not* nJy, and
            # that raises on these files. addRefCatMetadata below covers the same
            # ground, so neither is load-bearing alone.
            sch.addField(f"{filt}_flux", type=np.float64, units="nJy", doc=f"{filt} flux")
        _SCHEMA = sch
    return _SCHEMA


def _range_set_ids(range_set) -> list[int]:
    """Flatten a sphgeom RangeSet of half-open (begin, end) pairs."""
    ids: list[int] = []
    for begin, end in range_set:
        ids.extend(range(begin, end))
    return ids


def shard_ids_for_pointing(
    ra_deg: float, dec_deg: float, radius_deg: float = FIELD_RADIUS_DEG,
    level: int | None = None,
) -> list[int]:
    """Shard ids covering a circle of `radius_deg` about a boresight.

    `level` defaults to the configured backend's, which is what every caller in
    the service wants -- the ids are only ever used to ask that backend for
    shards. Passing one explicitly is for tests, which check the geometry at
    levels no backend happens to be configured for.

    Rotator angle is deliberately not a parameter: the region is a circle
    centred on the boresight, so rotation cannot change which shards it touches.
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
    pixelization = HtmPixelization(shard_level() if level is None else level)
    return sorted(_range_set_ids(pixelization.envelope(circle)))


def shard_ids_for_exposures(exposures: dict[str, Any], level: int | None = None) -> set[int]:
    """Shard ids the raws actually need, from their own WCSs.

    Used at push time to check that prepare loaded a covering set. Exact where an
    angular tolerance on the boresight would be a guess, and it costs ~0.3 ms.
    The `ConvexPolygon` of the padded box corners is the same construction
    `ReferenceObjectLoader._makeBoxRegion` uses, so the two regions agree.

    `level` defaults to the configured backend's, as in `shard_ids_for_pointing`
    -- and the comparison this feeds is only meaningful at the level the store
    was built from.
    """
    pixelization = HtmPixelization(shard_level() if level is None else level)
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

    Built here even under the butler backend, whose refs do carry a dataId
    already: those come back from a query that does not expand dimension
    records, so their region is None too.

    The region comes off the universe's own pixelization rather than a locally
    constructed one, so it cannot disagree with the dimension it is keyed by.
    """
    dimension = universe[LOAD_DIMENSION]
    record = dimension.RecordClass(id=index, region=dimension.pixelization.pixel(index))
    return DataCoordinate.standardize(
        {LOAD_DIMENSION: index}, universe=universe
    ).expanded({LOAD_DIMENSION: record})


def _child_ids(ra_rad: np.ndarray, dec_rad: np.ndarray) -> np.ndarray:
    """The level-`LOAD_LEVEL` index of every row, from radian coordinates.

    `esutil.htm`, which is vectorised over whole columns; `lsst.sphgeom`'s
    `HtmPixelization.index` is per-point and would be far too slow at ~1M rows.
    It takes degrees, hence the rad2deg -- the stored values are radians.
    """
    return esutil.htm.HTM(LOAD_LEVEL).lookup_id(np.rad2deg(ra_rad), np.rad2deg(dec_rad))


def _build_catalog(columns: dict[str, np.ndarray], mask: np.ndarray) -> Any:
    """One level-7 shard catalog, from the rows of its `files` parent."""
    catalog = afwTable.SimpleCatalog(schema())
    catalog.resize(int(mask.sum()))
    for name, values in columns.items():
        catalog[name] = values[mask]
    addRefCatMetadata(catalog)
    return catalog


def _split_catalog(catalog: Any, shard_id: int, level: int) -> dict[int, Any]:
    """One already-afw source catalog as `{level-7 index: SimpleCatalog}`.

    A level-7 source is passed straight through under its own id: there is
    nothing to split, and skipping the reshard entirely is the whole reason a
    level-7 collection is worth configuring.

    Otherwise each child is `catalog[mask].copy(deep=True)`. The deep copy is not
    optional -- a masked subset is non-contiguous, and the loader's column access
    needs contiguity -- and it is also what carries the parent's metadata
    (REFCAT_FORMAT_VERSION included) and its schema onto the child, so neither
    has to be rebuilt here.
    """
    if level == LOAD_LEVEL:
        return {int(shard_id): catalog}
    child_ids = _child_ids(catalog["coord_ra"], catalog["coord_dec"])
    return {
        int(child_id): catalog[child_ids == child_id].copy(deep=True)
        for child_id in np.unique(child_ids)
    }


class FilesRefCatBackend:
    """Shards as `<htmid>.fits` files under refcat_dir(), the default backend.

    The testing path, and the only one that needs no repo. Its level is fixed:
    the filename grammar names a level-5 pixel and has no slot for another level.
    """

    name = "files"
    level = FILES_LEVEL

    def check(self) -> None:
        """Startup check: the shard directory exists and holds something.

        Only the directory, not all 8192 ids -- a partial tree is a per-pointing
        error with a per-pointing message (see `load`), while an empty or absent
        directory is a server that cannot serve any pointing at all.
        """
        d = refcat_dir()
        if not os.path.isdir(d):
            raise RuntimeError(f"DONUT_SERVER_REFCAT_DIR {d!r} is not a directory.")
        if not glob.glob(os.path.join(d, "*.fits")):
            raise RuntimeError(
                f"DONUT_SERVER_REFCAT_DIR {d!r} holds no .fits files; expected "
                f"level-{FILES_LEVEL} <htmid>.fits shards, ids 8192..16383 (see README)."
            )

    def load(self, shard_ids: Sequence[int]) -> Iterator[tuple[int, dict[int, Any]]]:
        """`(shard id, its level-7 children)`, one file read at a time."""
        directory = refcat_dir()
        for shard_id in shard_ids:
            path = os.path.join(directory, f"{shard_id}.fits")
            if not os.path.exists(path):
                # The whole sky is covered when the directory is complete, so a
                # miss means the local copy is partial -- say that rather than
                # letting a bare FileNotFoundError imply the pointing was wrong.
                raise RuntimeError(
                    f"{directory} is incomplete: no shard {shard_id} at {path}. "
                    f"Expected all 8192 level-{FILES_LEVEL} files, ids 8192..16383."
                )
            record = fits.getdata(path)
            columns = {name: np.asarray(record[name]) for name in record.dtype.names}
            child_ids = _child_ids(columns["coord_ra"], columns["coord_dec"])
            yield shard_id, {
                int(child_id): _build_catalog(columns, child_ids == child_id)
                for child_id in np.unique(child_ids)
            }


class _Source(NamedTuple):
    """What a refcat collection turned out to hold."""

    dataset_type: str
    level: int
    storage_class: str


# Keyed by (repo, collections, explicit dataset type). A dataset type's dimensions
# and storage class are repo-wide facts that cannot change under a running
# process, and discovering them costs a Butler construction, so this is memoised
# rather than re-asked per prepare. The tests clear it.
_SOURCE_CACHE: dict[tuple[str, tuple[str, ...], str], _Source] = {}


def _sole_dataset_type(butler: Any, collections: Sequence[str]) -> str:
    """The one dataset type the collections hold, from their summaries.

    Cheap (measured 0.2 s) and self-describing, which is the point: the shard
    level then comes off the data rather than out of a second environment
    variable that could contradict it.
    """
    names: set[str] = set()
    for info in butler.collections.query_info(list(collections), include_summary=True):
        names.update(info.dataset_types or ())
    if len(names) != 1:
        raise RuntimeError(
            f"collections {list(collections)!r} hold {len(names)} dataset types "
            f"({sorted(names)}); name the one to use in "
            "DONUT_SERVER_REFCAT_DATASET_TYPE."
        )
    return names.pop()


def _htm_level(dataset_type: Any) -> int:
    """The HTM level of a refcat dataset type, from its single dimension."""
    names = tuple(dataset_type.dimensions.names)
    if len(names) != 1 or not names[0].startswith("htm"):
        raise RuntimeError(
            f"dataset type {dataset_type.name!r} has dimensions {names}; a refcat "
            "must be sharded on exactly one htmN dimension."
        )
    return int(names[0][len("htm"):])


def _discover_source(repo: str, collections: tuple[str, ...], override: str) -> _Source:
    """What the configured collections hold, memoised per process.

    Opens a Butler and closes it, as everything else on this path does, so
    nothing butler-shaped survives to the fork; see ButlerRefCatBackend.
    """
    key = (repo, collections, override)
    cached = _SOURCE_CACHE.get(key)
    if cached is not None:
        return cached

    butler = Butler.from_config(repo, writeable=False)
    try:
        name = override or _sole_dataset_type(butler, collections)
        dataset_type = butler.get_dataset_type(name)
        source = _Source(name, _htm_level(dataset_type), dataset_type.storageClass_name)
    finally:
        butler.close()

    _SOURCE_CACHE[key] = source
    return source


class ButlerRefCatBackend:
    """Shards resolved through a butler collection of real afw refcats.

    The Butler is constructed per load and closed, never cached, for the reason
    butler_inputs.open_butler gives: the task forks eight cutout workers per
    push, and an inherited live registry connection is unsupported even where it
    appears to work -- for the PostgreSQL registry a production repo actually
    has, a libpq socket shared between parent and child corrupts both sides'
    protocol state.
    `load` is a generator, so its butler lives exactly as long as the loop that
    drains it, which is inside one /prepare and well before any fork.

    Refs are resolved in **one** bulk query rather than a `find_dataset` per
    shard. That is not a micro-optimisation: per-dataId resolution measured 50 ms
    each in registry round trips, 5.6 s against 0.28 s for a 112-shard set, which
    would dominate prepare at the levels this backend exists to compare.
    """

    name = "butler"

    def _source(self) -> _Source:
        return _discover_source(
            refcat_repo(), tuple(refcat_collections()), refcat_dataset_type()
        )

    @property
    def level(self) -> int:
        """The HTM level of the configured collection, read off its dataset type."""
        return self._source().level

    @property
    def dataset_type(self) -> str:
        return self._source().dataset_type

    def check(self) -> None:
        """Startup check: the repo opens, the collections name one usable refcat.

        Deliberately stops short of reading a shard -- which shards are needed
        belongs to a pointing, not to a server -- but it does resolve the dataset
        type, because everything downstream is keyed on the level that comes with
        it. Resolving it here also warms the memo, so the first /prepare does not
        pay for it.
        """
        repo, collections = refcat_repo(), tuple(refcat_collections())
        try:
            source = self._source()
        except Exception as exc:
            # The stack's own message names the path or the collection and
            # explains itself, so it is quoted rather than replaced.
            raise RuntimeError(
                f"the reference catalog cannot be resolved from repo {repo!r}, "
                f"collections {list(collections)!r}: {exc}"
            ) from exc
        if source.storage_class != "SimpleCatalog":
            raise RuntimeError(
                f"refcat dataset type {source.dataset_type!r} has storage class "
                f"{source.storage_class!r}, not SimpleCatalog; this is not an "
                "afw reference catalog."
            )
        if source.level > LOAD_LEVEL:
            raise RuntimeError(
                f"refcat dataset type {source.dataset_type!r} is sharded at level "
                f"{source.level}, finer than the level-{LOAD_LEVEL} refCat "
                "connection; there is no way to combine its shards into one."
            )

    def load(self, shard_ids: Sequence[int]) -> Iterator[tuple[int, dict[int, Any]]]:
        """`(shard id, its level-7 children)` for each id, one `get` at a time."""
        if not shard_ids:
            return
        source = self._source()
        dimension = f"htm{source.level}"
        collections = refcat_collections()

        butler = Butler.from_config(refcat_repo(), writeable=False)
        try:
            # explain=False: an id the collection does not hold is reported by the
            # miss below, which names the shard, rather than by the query raising
            # a diagnostic about an empty result.
            refs = {
                ref.dataId[dimension]: ref
                for ref in butler.query_datasets(
                    source.dataset_type,
                    collections=collections,
                    where=f"{dimension} IN ({','.join(str(int(i)) for i in shard_ids)})",
                    find_first=True,
                    limit=None,
                    explain=False,
                )
            }
            for shard_id in shard_ids:
                ref = refs.get(shard_id)
                if ref is None:
                    # Same class of error as a missing file, and the same
                    # reasoning: a whole-sky collection cannot miss a shard the
                    # geometry asked for, so this is a partial collection rather
                    # than a bad pointing.
                    raise RuntimeError(
                        f"collections {collections!r} are incomplete: no "
                        f"{source.dataset_type} for {dimension}={shard_id}."
                    )
                yield shard_id, _split_catalog(butler.get(ref), shard_id, source.level)
        finally:
            # Drops the registry's connection, so nothing butler-shaped survives
            # into the fork path.
            butler.close()


def refcat_backend() -> FilesRefCatBackend | ButlerRefCatBackend:
    """The configured refcat backend, resolved per call like refcat_dir().

    Per call rather than at import for the same reason: importing this module
    must need no data and no repo, and the tests set the variable per test.
    Construction reads no files and opens no butler -- only `level`, `check` and
    `load` do -- so this is cheap enough to call on every request.
    """
    kind = os.environ.get("DONUT_SERVER_REFCAT_BACKEND") or "files"
    if kind == "files":
        return FilesRefCatBackend()
    if kind == "butler":
        return ButlerRefCatBackend()
    raise RuntimeError(
        f"DONUT_SERVER_REFCAT_BACKEND is {kind!r}; valid values are 'files' "
        "(the default, <htmid>.fits under DONUT_SERVER_REFCAT_DIR) and 'butler' "
        "(a collection named by DONUT_SERVER_REFCAT_COLLECTION)."
    )


def shard_level() -> int:
    """The HTM level the configured backend shards at."""
    return refcat_backend().level


def load_and_reshard(shard_ids: Sequence[int], backend: Any = None) -> dict[int, Any]:
    """Read source shards and split them into one catalog per level-7 child.

    Returns `{level-7 index: SimpleCatalog}`, flattened across every parent.
    Uncached: `_ensure_shards` is where reuse is decided.
    """
    backend = refcat_backend() if backend is None else backend
    shards: dict[int, Any] = {}
    for _, children in backend.load(list(shard_ids)):
        shards.update(children)
    return shards


class _Cached(NamedTuple):
    """One source shard's level-7 children, with their total row count.

    The count is stored rather than re-summed because eviction needs it after
    the catalogs have been handed out, and `len()` on 16 catalogs per entry per
    eviction pass adds up.
    """

    children: dict[int, Any]
    n_rows: int


# One source shard per entry, insertion order as LRU (the same idiom
# coordinator._PREPARED_CACHE uses). Module-level rather than per-store because
# each PreparedEntry builds its own RefCatStore, so an instance-level cache
# would share nothing across pointings.
#
# Keyed by (backend name, shard id), not the bare id. HTM ids do not collide
# across levels -- level 5 is 8192..16383, level 6 32768..65535, level 7
# 131072..262143 -- but two *backends* at the same level do, and serving a
# butler-sourced pointing out of shards read from files would hide exactly the
# difference between them that this is all here to measure.
#
# The catalogs here are *shared* by every store that wants the same shard, which
# is safe because nothing mutates them: build_quantum_context hands them to an
# InMemoryLimitedButler that deep-copies on every get().
_SHARD_CACHE: "OrderedDict[tuple[str, int], _Cached]" = OrderedDict()

# Rows, not shards: shard sizes span two orders of magnitude -- measured
# 2_764 to 437_881 rows for one level-5 shard, since a shard is a fixed
# patch of sky and star density is not -- so a cap counted in shards bounds
# memory only on a sparse sky.
#
# Resident cost is ~175 B/row: 88 B of columns (the on-disk row is 88 B too,
# and uncompressed) plus ~80 B of afw per-record overhead, which is flat in
# schema width and so cannot be trimmed by dropping flux columns. That puts
# this cap at ~4 GB -- roughly 20 pointings on the galactic plane, or
# hundreds on a sparse sky.
#
# It bounds the *cache* only -- a live RefCatStore holds its own references
# to the children it was built from, so an evicted shard still in use is
# not freed until that store is evicted too.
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
    rows = sum(entry.n_rows for entry in _SHARD_CACHE.values())
    while rows > SHARD_CACHE_ROWS:
        oldest = next(iter(_SHARD_CACHE))
        if oldest in keep:
            break
        rows -= _SHARD_CACHE.pop(oldest).n_rows


def _ensure_shards(backend: Any, wanted: frozenset[int]) -> tuple[dict[int, Any], int]:
    """Level-7 children for every source id in `wanted`, flattened, plus how
    many shards actually had to be read.

    Only the missing shards are loaded, which is the whole point: a slew that
    shifts 3 of 10 shards should not re-read the 7 it kept. They go to the
    backend in one call, so a backend that can resolve a set more cheaply than
    its members -- the butler one -- gets the chance to. Touched shards move to
    MRU so the ones a pointing is actively using are the last evicted.
    """
    missing = sorted(
        shard_id for shard_id in wanted if (backend.name, shard_id) not in _SHARD_CACHE
    )
    # Inserted as each read returns, so a failure part way through keeps what it
    # had already read rather than discarding it or caching a hole.
    for shard_id, children in backend.load(missing):
        _SHARD_CACHE[(backend.name, shard_id)] = _Cached(
            children, sum(len(catalog) for catalog in children.values())
        )

    shards: dict[int, Any] = {}
    for shard_id in sorted(wanted):
        key = (backend.name, shard_id)
        _SHARD_CACHE.move_to_end(key)
        shards.update(_SHARD_CACHE[key].children)

    # After composing, so a `wanted` larger than the cap still returns every
    # child it asked for rather than tripping over its own eviction.
    _evict(frozenset((backend.name, shard_id) for shard_id in wanted))

    return shards, len(missing)


class RefCatStore:
    """Cache of level-7 shard catalogs for the current pointing.

    Keyed on the *set of source shard ids*, not on the boresight itself, so an
    AOS sequence dithering within one pointing keeps hitting the cache. When the
    set does change, the children come from the module-level `_SHARD_CACHE`, so
    only the shards this store has never seen are read.

    The backend is resolved once and then held for the store's life: one that
    switched source mid-life would compare shard-id sets from two different
    levels, and the id spaces do not even overlap.

    Resolved on first use rather than in the constructor, though, because
    coordinator.py builds one of these at import to stand in until a prepare
    arrives -- and an unknown DONUT_SERVER_REFCAT_BACKEND should be the startup
    check's error message, not a traceback out of an import.
    """

    def __init__(self, backend: Any = None) -> None:
        self._backend = backend
        # shard_ids records what was *requested*, which is what `uncovered` has to
        # compare against -- deriving it from `shards` (via `index >> 4`) would
        # report a requested-but-empty shard as uncovered.
        self.shard_ids: frozenset[int] = frozenset()
        self.shards: dict[int, Any] = {}
        self.n_rows = 0

    @property
    def backend(self) -> Any:
        if self._backend is None:
            self._backend = refcat_backend()
        return self._backend

    @property
    def level(self) -> int:
        """The HTM level this store's shard ids are at."""
        return self.backend.level

    def ensure(self, ra_deg: float, dec_deg: float) -> dict:
        t0 = time.monotonic()
        level = self.backend.level
        wanted = frozenset(shard_ids_for_pointing(ra_deg, dec_deg, level=level))
        reused = wanted == self.shard_ids
        n_loaded = 0

        if not reused:
            shards, n_loaded = _ensure_shards(self.backend, wanted)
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
        #
        # n_source_shards is named for neither a level nor a file: under the
        # butler backend the source is a dataset rather than a file, and under a
        # level-7 collection it is the same number as n_level7_shards. source_level
        # is what tells those cases apart.
        return {
            "reused": reused,
            "elapsed_s": time.monotonic() - t0,
            "backend": self.backend.name,
            "source_level": level,
            "n_source_shards": len(self.shard_ids),
            "n_level7_shards": len(self.shards),
            "n_rows": self.n_rows,
            "n_shards_loaded": n_loaded,
            "n_shards_reused": 0 if reused else len(wanted) - n_loaded,
            "boresight": [ra_deg, dec_deg],
        }

    def uncovered(self, needed: set[int]) -> set[int]:
        """Source ids in `needed` that this store was not built for."""
        return needed - self.shard_ids
