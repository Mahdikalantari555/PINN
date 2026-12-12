"""Real-data path for RADIANT: locked split proposal -> per-farm TokenBatch chunks.

Fail-closed by construction:

* ``locked_split_from_proposal`` returns a split only for a proposal the owner
  has explicitly authorized and locked;
* a partition source holds one TokenBatch per farm (``group_id`` = farm id),
  built from the archived HLS scenes of that partition's years and the
  corrected Stage-1 weather of the farm, so no chunk mixes partitions;
* farm pixels are pixel centres inside the complete polygon after a one-pixel
  erosion. A pixel without a clear acquisition in the partition's years is
  dropped and counted, never imputed.

Weather arrays are supplied by the caller, so this module does not read the
weather archive and does not know its fetch contract.
"""
from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import numpy as np

from .evaluation import RadiantSplit
from .tokens import WEATHER_UNITS, build_token_batch, discover_scenes, load_scene

PROPOSAL_SCHEMA = "radiant-split-proposal-v2"
PARTITIONS = ("calibration", "train", "validation", "test")
#: Partitions a training run reads. Calibration is reserved for threshold
#: quantiles; nothing in the training path builds the test partition.
TRAINING_PARTITIONS = ("train", "validation")
#: Daily weather columns in TokenBatch order: Rs, Tmin, Tmax, Tmean, P, ET0, u2.
WEATHER_ORDER = ("rad", "tmin", "tmax", "tmean", "precip", "et0", "u2")


def partition_farms(proposal, partition):
    """Farm ids and years of one partition of a proposal; implies no authorization."""
    if not isinstance(proposal, dict) or proposal.get("schema_version") != PROPOSAL_SCHEMA:
        raise RuntimeError(f"split proposal schema is not {PROPOSAL_SCHEMA}")
    if partition not in PARTITIONS:
        raise ValueError(f"unknown partition {partition!r}")
    block = proposal["partitions"][partition]
    return tuple(sorted(int(f) for f in block["farm_ids"])), tuple(int(y) for y in block["years"])


def locked_split_from_proposal(proposal):
    """RadiantSplit of a proposal the owner has explicitly authorized and locked."""
    farms = {name: partition_farms(proposal, name) for name in PARTITIONS}
    if proposal.get("owner_authorized") is not True or proposal.get("locked") is not True:
        raise PermissionError("split proposal is not locked: owner_authorized and locked must "
                              f"both be explicitly true (owner_authorized={proposal.get('owner_authorized')!r}, "
                              f"locked={proposal.get('locked')!r})")
    # Flags alone can be typed into a file. A lock also carries the owner's
    # written statement, as written by lock_split_proposal.py.
    if not str(proposal.get("authorization_statement") or "").strip() or not str(
            proposal.get("authorized_by") or "").strip():
        raise PermissionError("locked split has no owner authorization statement on record")
    check = proposal.get("embargo_check") or {}
    if check.get("compliant") is not True or proposal.get("embargo_violations"):
        raise RuntimeError("split proposal does not satisfy its own embargo")
    groups = {name: tuple(f"farm_{fid}" for fid in farms[name][0]) for name in PARTITIONS}
    split = RadiantSplit(
        train_indices=farms["train"][0], validation_indices=farms["validation"][0],
        calibration_indices=farms["calibration"][0], test_indices=farms["test"][0],
        train_groups=groups["train"], validation_groups=groups["validation"],
        calibration_groups=groups["calibration"], test_groups=groups["test"],
        train_years=farms["train"][1], validation_years=farms["validation"][1], test_years=farms["test"][1],
        spatial_holdout_id=(f"geometry_sha256={proposal.get('geometry_sha256')}; "
                            f"embargo_m={proposal.get('embargo_m')}"),
        owner_authorized=True)
    return split.validate()


def year_window(years):
    """Start date and number of daily steps covering whole calendar years."""
    years = tuple(sorted(int(y) for y in years))
    if not years or any(b != a + 1 for a, b in zip(years, years[1:])):
        raise ValueError("partition years must be a non-empty consecutive range")
    start, end = date(years[0], 1, 1), date(years[-1], 12, 31)
    return start.isoformat(), (end - start).days + 1


def load_scene_archive(archive, angles_dir, *, years):
    """Archived scenes of the given years in chronological order; every scene must load."""
    wanted = {int(y) for y in years}
    scenes = [load_scene(path, angles_dir=angles_dir) for path in discover_scenes(archive)
              if int(path.name[:4]) in wanted]
    if {int(scene.date[:4]) for scene in scenes} != wanted:
        raise RuntimeError(f"archive has no scene for one of the partition years {sorted(wanted)}")
    return scenes


def scene_grid(scene_dir):
    """CRS, affine transform and shape of the archive grid, read from one band of one scene."""
    import rasterio
    with rasterio.open(Path(scene_dir) / "blue.tif") as source:
        return source.crs, source.transform, (source.height, source.width)


def farm_pixel_masks(farms_geojson, crs, transform, shape, farm_ids, *, farms_crs="EPSG:4979"):
    """Pixel centres inside each complete farm polygon, then one-pixel erosion; no fallback."""
    import rasterio
    from pyproj import Transformer
    from rasterio.features import rasterize
    from scipy.ndimage import binary_erosion
    from shapely.geometry import shape as as_geometry
    from shapely.ops import transform as project
    document = json.loads(Path(farms_geojson).read_text(encoding="utf-8"))
    to_raster = Transformer.from_crs(farms_crs, crs, always_xy=True).transform
    wanted, masks = {int(f) for f in farm_ids}, {}
    for feature in document.get("features", []):
        fid = int((feature.get("properties") or {}).get("OGC_FID", -1))
        if fid not in wanted:
            continue
        geom = as_geometry(feature["geometry"])
        if geom.is_empty or not geom.is_valid or geom.geom_type not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"farm {fid}: invalid or non-polygon geometry")
        raw = rasterize([(project(to_raster, geom), 1)], out_shape=tuple(shape), transform=transform,
                        all_touched=False, fill=0, dtype="uint8").astype(bool)
        masks[fid] = binary_erosion(raw, structure=np.ones((3, 3), bool), border_value=0)
    missing = sorted(wanted - set(masks))
    if missing:
        raise ValueError(f"farm polygons absent from {farms_geojson}: {missing}")
    empty = [fid for fid, mask in masks.items() if not mask.any()]
    if empty:
        raise ValueError(f"farms without a pixel after erosion: {empty}")
    return masks


def select_farm_pixels(scenes, masks):
    """Eroded farm pixels that have at least one clear acquisition; the rest are counted."""
    any_clear = np.zeros(masks[next(iter(masks))].shape, bool)
    for scene in scenes:
        any_clear |= np.asarray(scene.valid, bool)
    out = {}
    for fid, mask in masks.items():
        keep = mask & any_clear
        rows, cols = np.nonzero(keep)
        out[fid] = {"pixels": np.stack([rows, cols], axis=1),
                    "dropped_without_clear_acquisition": int(mask.sum() - keep.sum())}
    return out


class FarmChunkSource:
    """Re-iterable source of one TokenBatch per farm for a single partition.

    Chunks are built on the first iteration and cached; every later iteration
    yields the same objects in the same order, which ``train_radiant`` relies on
    for its validation, hash and epoch passes.
    """
    def __init__(self, partition, farm_ids, *, scenes, farm_pixels, weather_by_farm,
                 weather_provenance_by_farm, start_date, days, years=()):
        if partition not in PARTITIONS:
            raise ValueError(f"unknown partition {partition!r}")
        self.partition, self.farm_ids = partition, tuple(int(f) for f in farm_ids)
        self.scenes, self.farm_pixels = list(scenes), farm_pixels
        self.weather_by_farm, self.weather_provenance_by_farm = weather_by_farm, weather_provenance_by_farm
        self.start_date, self.days = str(start_date), int(days)
        self.years = tuple(sorted(int(y) for y in years))
        self._chunks = None

    def __len__(self):
        return len(self.farm_ids)

    def __iter__(self):
        if self._chunks is None:
            self._chunks = [self._build(fid) for fid in self.farm_ids]
        return iter(self._chunks)

    def _build(self, fid):
        daily = self.weather_by_farm[fid]
        first = int(np.searchsorted(np.asarray(daily["dates"]), self.start_date))
        window = np.stack([np.asarray(daily[key], float) for key in WEATHER_ORDER], axis=1)[first:first + self.days]
        if window.shape != (self.days, 7) or not np.isfinite(window).all():
            raise RuntimeError(f"farm {fid}: weather does not cover {self.start_date} for {self.days} finite days")
        pixels = self.farm_pixels[fid]["pixels"]
        return build_token_batch(
            self.scenes, weather=window.astype("float32"), weather_units=WEATHER_UNITS,
            start_date=self.start_date, pixels=[tuple(int(v) for v in pair) for pair in pixels],
            group_ids=[f"farm_{fid}"] * len(pixels),
            weather_provenance=self.weather_provenance_by_farm[fid])

    def inventory(self):
        """Farm, pixel and valid-token counts per platform; builds the chunks."""
        rows = []
        for fid, chunk in zip(self.farm_ids, self):
            valid, platform = np.asarray(chunk.token_mask, bool), np.asarray(chunk.platform_id)
            rows.append({"farm": fid, "pixels": int(valid.shape[0]),
                         "dropped_without_clear_acquisition":
                             self.farm_pixels[fid]["dropped_without_clear_acquisition"],
                         "valid_tokens": int(valid.sum()),
                         "valid_tokens_by_platform": {str(p): int((valid & (platform == p)).sum())
                                                      for p in np.unique(platform[valid])}})
        return {"partition": self.partition, "years": list(self.years),
                "start_date": self.start_date, "days": self.days, "scenes": len(self.scenes),
                "farms": rows, "pixels": sum(r["pixels"] for r in rows),
                "valid_tokens": sum(r["valid_tokens"] for r in rows)}


def build_partition_source(partition, proposal, *, scenes, farm_masks, weather_by_farm,
                           weather_provenance_by_farm):
    """Chunk source of one partition from scenes already limited to its years."""
    farm_ids, years = partition_farms(proposal, partition)
    start_date, days = year_window(years)
    if {int(scene.date[:4]) for scene in scenes} != set(years):
        raise RuntimeError(f"scenes must cover exactly the years of the {partition} partition: {years}")
    missing = [fid for fid in farm_ids if fid not in farm_masks or fid not in weather_by_farm]
    if missing:
        raise RuntimeError(f"partition {partition}: no pixels or weather for farms {missing}")
    return FarmChunkSource(partition, farm_ids, scenes=scenes,
                           farm_pixels=select_farm_pixels(scenes, {f: farm_masks[f] for f in farm_ids}),
                           weather_by_farm=weather_by_farm, weather_provenance_by_farm=weather_provenance_by_farm,
                           start_date=start_date, days=days, years=years)
