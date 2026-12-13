"""Unified data source loader for Flood Mapper MVP (Offline, Uploaded GeoTIFF, Live GEE).

Every source returns a `SceneBundle` with aligned arrays, rasterio profile,
EPSG:4326 bounds, and mandatory acquisition metadata (dates, orbit, cloud %).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from scipy.ndimage import uniform_filter
from shapely.geometry import shape

from core.db import DEFAULT_DB_PATH, PROJECT_ROOT, list_events

logger = logging.getLogger(__name__)

HAND_DIR = PROJECT_ROOT / "dataset" / "data" / "flood_events" / "HandLabeled"
TERRAIN_DIR = PROJECT_ROOT / "dataset" / "derived" / "TerrainHand"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits" / "flood_handlabeled"
DEMO_STACKS_DIR = PROJECT_ROOT / "data" / "stacks"

EVENT_PREFIX_TO_DB_NAME = {
    "Mekong": "Cambodia",
}

S2_SIX_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
CLOUD_SCORE_THRESHOLD = 0.60


@dataclass
class SceneBundle:
    """Aligned multi-sensor scene ready for FloodModel inference and Folium display."""

    scene_id: str
    source: str  # offline | upload | gee | gee_s2
    event_name: str | None
    s1: np.ndarray | None  # (2, H, W) float32 VV, VH in dB (None for optical-only scenes)
    profile: dict[str, Any]
    bounds_wgs84: tuple[float, float, float, float]  # (west, south, east, north)
    event_id: int | None = None
    polygon_geojson: dict[str, Any] | None = None
    s2: np.ndarray | None = None  # (13, H, W) or (6, H, W)
    terrain: np.ndarray | None = None  # (4, H, W) slope, hand, dem_rel, merit_wat
    perm_water: np.ndarray | None = None  # (H, W) uint8
    label: np.ndarray | None = None  # (H, W) int16 {-1, 0, 1}
    s1_date: str | None = None
    s2_date: str | None = None
    orbit: str | None = None
    cloud_pct: float | None = None


def sanitize_scene_id(raw: str) -> str:
    """Sanitize untrusted filenames into safe identifier tokens for output paths."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(raw).stem).strip("_")
    return cleaned[:80] or "scene"


def _bounds_to_wgs84(bounds: Any, crs: Any) -> tuple[float, float, float, float]:
    if crs is not None and str(crs).upper() != "EPSG:4326":
        w, s, e, n = transform_bounds(
            crs, "EPSG:4326", bounds.left, bounds.bottom, bounds.right, bounds.top
        )
        return (float(w), float(s), float(e), float(n))
    return (float(bounds.left), float(bounds.bottom), float(bounds.right), float(bounds.top))


# ---------------------------------------------------------------------------
# 1. Offline Sen1Floods11 & prepackaged demo stacks
# ---------------------------------------------------------------------------

def list_offline_chips(split: str = "bolivia") -> list[dict[str, str]]:
    """List available offline HandLabeled chips for a split (`bolivia`, `test`, `valid`, `demo`)."""
    if split == "demo" or not HAND_DIR.exists():
        if not DEMO_STACKS_DIR.exists():
            return []
        stems: set[str] = set()
        for p in DEMO_STACKS_DIR.glob("*_S1Hand.tif"):
            stems.add(p.name.replace("_S1Hand.tif", ""))
        for p in DEMO_STACKS_DIR.glob("*_S2Hand.tif"):
            stems.add(p.name.replace("_S2Hand.tif", ""))
        return [
            {"stem": stem, "event": stem.split("_")[0], "split": "demo"}
            for stem in sorted(stems)
        ]

    csv_map = {
        "bolivia": SPLITS_DIR / "flood_bolivia_data.csv",
        "test": SPLITS_DIR / "flood_test_data.csv",
        "valid": SPLITS_DIR / "flood_valid_data.csv",
        "train": SPLITS_DIR / "flood_train_data.csv",
    }
    csv_path = csv_map.get(split)
    if csv_path is None or not csv_path.exists():
        return []

    items = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0].strip():
                stem = row[0].strip().replace("_S1Hand.tif", "")
                items.append({"stem": stem, "event": stem.split("_")[0], "split": split})
    return items


def _find_offline_file(subdir: str, filename: str, derived: bool = False) -> Path | None:
    if derived:
        p = TERRAIN_DIR / filename
        if p.exists():
            return p
    else:
        p = HAND_DIR / subdir / filename
        if p.exists():
            return p
    demo_p = DEMO_STACKS_DIR / filename
    return demo_p if demo_p.exists() else None


def load_offline_scene(stem: str, db_path: Path | str = DEFAULT_DB_PATH) -> SceneBundle:
    """Load an aligned Sen1Floods11 HandLabeled chip (or demo stack, including S2-only) as a SceneBundle."""
    import json

    s1_path = _find_offline_file("S1Hand", f"{stem}_S1Hand.tif")
    s2_path = _find_offline_file("S2Hand", f"{stem}_S2Hand.tif")
    if s1_path is None and s2_path is None:
        raise FileNotFoundError(f"Offline chip not found for stem: {stem}")

    s1 = None
    profile: dict[str, Any] = {}
    bounds_wgs84: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    if s1_path is not None:
        with rasterio.open(s1_path) as src:
            s1 = src.read().astype(np.float32)
            profile = src.profile.copy()
            bounds_wgs84 = _bounds_to_wgs84(src.bounds, src.crs)

    s2 = None
    if s2_path is not None:
        with rasterio.open(s2_path) as src:
            s2 = src.read()
            if not profile:
                profile = src.profile.copy()
                bounds_wgs84 = _bounds_to_wgs84(src.bounds, src.crs)

    terrain_path = _find_offline_file("", f"{stem}_TerrainHand.tif", derived=True)
    terrain = None
    if terrain_path is not None:
        with rasterio.open(terrain_path) as src:
            terrain = src.read().astype(np.float32)

    label_path = _find_offline_file("LabelHand", f"{stem}_LabelHand.tif")
    label = None
    if label_path is not None:
        with rasterio.open(label_path) as src:
            label = src.read(1).astype(np.int16)

    # Combine JRC permanent water with MERIT Hydro permanent channels when both exist
    jrc_mask = None
    jrc_path = _find_offline_file("JRCWaterHand", f"{stem}_JRCWaterHand.tif")
    if jrc_path is not None:
        with rasterio.open(jrc_path) as src:
            jrc_mask = src.read(1) == 1

    merit_mask = (terrain[3] > 0.5) if (terrain is not None and terrain.shape[0] >= 4) else None

    if jrc_mask is not None and merit_mask is not None:
        perm_water = (jrc_mask | merit_mask).astype(np.uint8)
    elif jrc_mask is not None:
        perm_water = jrc_mask.astype(np.uint8)
    elif merit_mask is not None:
        perm_water = merit_mask.astype(np.uint8)
    else:
        perm_water = None

    event_prefix = stem.split("_")[0]
    db_event_name = EVENT_PREFIX_TO_DB_NAME.get(event_prefix, event_prefix)
    ev_meta = next((e for e in list_events(db_path) if e["name"] == db_event_name), None)

    demo_meta: dict[str, Any] = {}
    meta_path = DEMO_STACKS_DIR / f"{stem}_meta.json"
    if meta_path.is_file():
        try:
            demo_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            demo_meta = {}

    return SceneBundle(
        scene_id=stem,
        source="offline",
        event_name=str(demo_meta.get("event_name") or event_prefix),
        event_id=int(ev_meta["id"]) if ev_meta else None,
        s1=s1,
        s2=s2,
        terrain=terrain,
        perm_water=perm_water,
        label=label,
        profile=profile,
        bounds_wgs84=bounds_wgs84,
        s1_date=demo_meta.get("s1_date") or (ev_meta["s1_date"] if ev_meta else None),
        s2_date=demo_meta.get("s2_date") or (ev_meta["s2_date"] if ev_meta else None),
        orbit=demo_meta.get("orbit") or (ev_meta["orbit"] if ev_meta else None),
        cloud_pct=demo_meta.get("cloud_pct"),
    )


def save_scene_as_demo_stack(scene: SceneBundle, stack_name: str | None = None) -> str:
    """Persist a SceneBundle (S1, S2, Terrain, JRC/MERIT water & metadata) into `data/stacks/` for offline demo reuse."""
    import json

    stem = sanitize_scene_id(stack_name or scene.scene_id)
    DEMO_STACKS_DIR.mkdir(parents=True, exist_ok=True)

    base_prof = scene.profile.copy()
    base_prof.update(driver="GTiff", compress="deflate", nodata=None)

    if scene.s1 is not None:
        s1_prof = base_prof.copy()
        s1_prof.update(count=2, dtype="float32")
        with rasterio.open(DEMO_STACKS_DIR / f"{stem}_S1Hand.tif", "w", **s1_prof) as dst:
            dst.write(scene.s1.astype(np.float32))
            dst.descriptions = ("VV", "VH")

    if scene.terrain is not None:
        t_prof = base_prof.copy()
        t_prof.update(count=scene.terrain.shape[0], dtype="float32")
        with rasterio.open(DEMO_STACKS_DIR / f"{stem}_TerrainHand.tif", "w", **t_prof) as dst:
            dst.write(scene.terrain.astype(np.float32))
            dst.descriptions = ("slope", "hand", "dem_rel", "merit_wat")[: scene.terrain.shape[0]]

    if scene.s2 is not None:
        s2_prof = base_prof.copy()
        s2_prof.update(count=scene.s2.shape[0], dtype="float32")
        with rasterio.open(DEMO_STACKS_DIR / f"{stem}_S2Hand.tif", "w", **s2_prof) as dst:
            dst.write(scene.s2.astype(np.float32))

    if scene.perm_water is not None:
        p_prof = base_prof.copy()
        p_prof.update(count=1, dtype="uint8")
        with rasterio.open(DEMO_STACKS_DIR / f"{stem}_JRCWaterHand.tif", "w", **p_prof) as dst:
            dst.write((scene.perm_water > 0).astype(np.uint8), 1)

    meta = {
        "event_name": scene.event_name,
        "s1_date": scene.s1_date,
        "s2_date": scene.s2_date,
        "orbit": scene.orbit,
        "cloud_pct": scene.cloud_pct,
    }
    (DEMO_STACKS_DIR / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return stem


# ---------------------------------------------------------------------------
# 2. CRS / Grid alignment helpers & Uploaded GeoTIFF loader
# ---------------------------------------------------------------------------

def estimate_pixel_resolution_m(profile: dict[str, Any]) -> float:
    """Estimate ground pixel size in meters from any geographic or projected rasterio profile."""
    raw_crs = profile.get("crs")
    if raw_crs is None:
        return 10.0
    crs = rasterio.crs.CRS.from_user_input(raw_crs)
    t = profile["transform"]
    rx = math.hypot(float(t.a), float(t.d))
    ry = math.hypot(float(t.b), float(t.e))
    if crs.is_geographic:
        h = int(profile["height"])
        w = int(profile["width"])
        _, south, _, north = array_bounds(h, w, t)
        lat_mid = 0.5 * (float(south) + float(north))
        res_x_m = rx * 111_320.0 * max(0.10, math.cos(math.radians(lat_mid)))
        res_y_m = ry * 111_132.0
        return max(0.1, float(max(res_x_m, res_y_m)))
    unit_m = float(getattr(crs, "linear_units_factor", ("metre", 1.0))[1] or 1.0)
    return max(0.1, float(max(rx, ry) * unit_m))


def reproject_array_to_grid(
    src_arr: np.ndarray,
    src_transform: Any,
    src_crs: Any,
    dst_profile: dict[str, Any],
    *,
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float | None = np.nan,
    dst_nodata: float | None = np.nan,
) -> np.ndarray:
    """Reproject a 2D `(H, W)` or 3D `(C, H, W)` raster array onto `dst_profile`'s exact grid.

    Reusable for aligning Sentinel-2, external high-resolution DEMs (e.g. MDE-Ar 5 m / LiDAR),
    or discrete masks (`Resampling.nearest`) to the active analysis grid.
    """
    dst_h = int(dst_profile["height"])
    dst_w = int(dst_profile["width"])
    dst_crs = dst_profile["crs"]
    dst_transform = dst_profile["transform"]

    is_2d = src_arr.ndim == 2
    src_3d = src_arr[None, ...] if is_2d else src_arr
    use_float = dst_nodata is None or (isinstance(dst_nodata, float) and math.isnan(dst_nodata))
    dst_dtype = np.float32 if use_float else src_3d.dtype
    fill_val = np.nan if use_float else dst_nodata
    dst_3d = np.full((src_3d.shape[0], dst_h, dst_w), fill_val, dtype=dst_dtype)

    for idx in range(src_3d.shape[0]):
        reproject(
            source=src_3d[idx].astype(dst_dtype, copy=False),
            destination=dst_3d[idx],
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=resampling,
            src_nodata=src_nodata,
            dst_nodata=dst_nodata,
        )
    return dst_3d[0] if is_2d else dst_3d


def _is_north_up_wgs84(crs: Any, transform: Any) -> bool:
    if crs is None:
        return False
    rio_crs = rasterio.crs.CRS.from_user_input(crs)
    if rio_crs.to_epsg() != 4326:
        return False
    return (
        abs(float(transform.b)) < 1e-12
        and abs(float(transform.d)) < 1e-12
        and float(transform.a) > 0.0
        and float(transform.e) < 0.0
    )


def _normalize_raster_to_wgs84(
    arr: np.ndarray,
    src_profile: dict[str, Any],
    *,
    resampling: Resampling = Resampling.bilinear,
) -> tuple[np.ndarray, dict[str, Any], tuple[float, float, float, float]]:
    """Normalize any projected or rotated raster into a north-up `EPSG:4326` grid preserving detail."""
    src_crs = src_profile.get("crs")
    if src_crs is None:
        raise ValueError("El raster no tiene sistema de referencia espacial (CRS).")
    src_transform = src_profile["transform"]
    src_h = int(src_profile["height"])
    src_w = int(src_profile["width"])

    if _is_north_up_wgs84(src_crs, src_transform):
        west, south, east, north = array_bounds(src_h, src_w, src_transform)
        out_prof = src_profile.copy()
        out_prof.update(crs=rasterio.crs.CRS.from_epsg(4326), count=arr.shape[0], dtype="float32", nodata=None)
        return arr, out_prof, (float(west), float(south), float(east), float(north))

    src_bounds = array_bounds(src_h, src_w, src_transform)
    dst_crs = rasterio.crs.CRS.from_epsg(4326)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs,
        dst_crs,
        src_w,
        src_h,
        *src_bounds,
    )
    dst_profile = src_profile.copy()
    dst_profile.update(
        driver="GTiff",
        crs=dst_crs,
        transform=dst_transform,
        width=int(dst_w),
        height=int(dst_h),
        count=int(arr.shape[0]),
        dtype="float32",
        nodata=None,
    )
    reproj = reproject_array_to_grid(
        arr,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_profile=dst_profile,
        resampling=resampling,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    west, south, east, north = array_bounds(int(dst_h), int(dst_w), dst_transform)
    return reproj, dst_profile, (float(west), float(south), float(east), float(north))


def load_uploaded_geotiff(
    s1_bytes: bytes,
    filename: str = "uploaded_s1.tif",
    s2_bytes: bytes | None = None,
    fetch_terrain_from_gee: bool = False,
) -> SceneBundle:
    """Load a user-uploaded 2-band Sentinel-1 GeoTIFF (VV, VH in dB) into a SceneBundle.

    Validates CRS strictly, normalizes projected/rotated rasters to north-up `EPSG:4326`,
    reprojects optional Sentinel-2 (`6` or `13` bands) onto the exact `S1` grid via
    `rasterio.warp.reproject`, and passes true metric `pixel_res_m` to GEE terrain enrichment.
    """
    with rasterio.MemoryFile(s1_bytes) as mem, mem.open() as src:
        if src.crs is None:
            raise ValueError(
                "El GeoTIFF de Sentinel-1 no contiene sistema de referencia (CRS). "
                "Exportalo con una proyección válida (p. ej. EPSG:4326 o UTM) antes de subirlo."
            )
        s1 = src.read().astype(np.float32)
        profile = src.profile.copy()
        nodata_val = src.nodata
        descriptions = tuple((d or "").lower() for d in (src.descriptions or ()))

    if s1.shape[0] < 2:
        raise ValueError("El GeoTIFF de Sentinel-1 debe tener al menos 2 bandas (VV y VH en dB).")
    s1 = s1[:2]

    # Guard against accidentally uploading a Flood Mapper output mask instead of raw S1 VV/VH
    desc_joined = " ".join(descriptions[:2])
    is_output_desc = any(tok in desc_joined for tok in ("flood", "proba", "mask", "inund"))
    b0_fin = s1[0][np.isfinite(s1[0])]
    b1_fin = s1[1][np.isfinite(s1[1])]
    is_output_values = False
    if b0_fin.size > 0 and b1_fin.size > 0:
        b0_in_unit = float(b0_fin.min()) >= -1e-4 and float(b0_fin.max()) <= 1.0001
        b1_unique = set(np.unique(np.round(b1_fin, 3)).tolist())
        b1_is_binary = b1_unique.issubset({0.0, 1.0, 255.0, -1.0})
        is_output_values = b0_in_unit and b1_is_binary
    if is_output_desc or is_output_values:
        raise ValueError(
            "Este archivo es una máscara de salida exportada por Flood Mapper (probabilidad + máscara binaria), "
            "no un GeoTIFF crudo de Sentinel-1 (VV/VH en dB). "
            "Para reabrir un análisis guardado, usá la pestaña 'Historial' → 'Cargar en el Mapa'."
        )

    # Mask numeric nodata and zero-padded rotated borders to NaN BEFORE any reprojection
    if nodata_val is not None and np.isfinite(nodata_val):
        s1[s1 == float(nodata_val)] = np.nan
    zero_pad = (s1[0] == 0.0) & (s1[1] == 0.0)
    if np.any(zero_pad):
        s1[:, zero_pad] = np.nan

    pixel_res_m = estimate_pixel_resolution_m(profile)
    s1, profile, bounds_wgs84 = _normalize_raster_to_wgs84(s1, profile, resampling=Resampling.bilinear)
    valid_s1 = np.isfinite(s1[0]) & np.isfinite(s1[1])

    s2 = None
    if s2_bytes is not None:
        with rasterio.MemoryFile(s2_bytes) as mem, mem.open() as src:
            if src.crs is None:
                raise ValueError(
                    "El GeoTIFF de Sentinel-2 no contiene sistema de referencia (CRS). "
                    "Exportalo con una proyección válida (p. ej. UTM o EPSG:4326) antes de subirlo."
                )
            s2_raw = src.read().astype(np.float32)
            s2_crs = src.crs
            s2_transform = src.transform
            s2_nodata = src.nodata

        if s2_raw.shape[0] not in (6, 13):
            raise ValueError(
                f"El GeoTIFF de Sentinel-2 debe tener 6 bandas (B2,B3,B4,B8,B11,B12) o 13 bandas L1C; "
                f"se recibieron {s2_raw.shape[0]}."
            )
        if s2_nodata is not None and np.isfinite(s2_nodata):
            s2_raw[s2_raw == float(s2_nodata)] = np.nan

        same_grid = (
            s2_crs == profile["crs"]
            and s2_raw.shape[1:] == (int(profile["height"]), int(profile["width"]))
            and s2_transform.almost_equals(profile["transform"], precision=1e-6)
        )
        if same_grid:
            s2 = s2_raw
        else:
            s2 = reproject_array_to_grid(
                s2_raw,
                src_transform=s2_transform,
                src_crs=s2_crs,
                dst_profile=profile,
                resampling=Resampling.bilinear,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )

        s2_valid = np.all(np.isfinite(s2), axis=0) & (np.sum(s2, axis=0) > 1e-4)
        if not np.any(s2_valid & valid_s1):
            raise ValueError(
                "El GeoTIFF de Sentinel-2 no se superpone geográficamente con Sentinel-1 tras reproyectar "
                "al mismo CRS. Verifica que ambas imágenes cubran la misma zona."
            )

    terrain = None
    perm_water = None
    if fetch_terrain_from_gee and gee_is_configured():
        terrain = fetch_gee_terrain_for_profile(profile, pixel_res_m=pixel_res_m)
        perm_water = (terrain[3] > 0.5).astype(np.uint8)
        terrain[:, ~valid_s1] = np.nan

    date_m = re.search(r"(20\d{2}-\d{2}-\d{2})", filename)
    s1_date = date_m.group(1) if date_m else None

    return SceneBundle(
        scene_id=sanitize_scene_id(filename),
        source="upload",
        event_name="Custom GeoTIFF",
        s1=s1,
        s2=s2,
        terrain=terrain,
        perm_water=perm_water,
        label=None,
        profile=profile,
        bounds_wgs84=bounds_wgs84,
        s1_date=s1_date,
    )


# ---------------------------------------------------------------------------
# 3. Live Google Earth Engine (S1, S2 L1C + Cloud Score+, GLO-30, MERIT HAND)
# ---------------------------------------------------------------------------

_EE_INITIALIZED = False


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter to protect shared GEE quotas in public deployments."""

    def __init__(self, max_calls: int = 5, window_seconds: float = 600.0) -> None:
        import threading
        from collections import deque

        self.max_calls = max(1, int(max_calls))
        self.window_seconds = max(1.0, float(window_seconds))
        self._timestamps: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def remaining(self, now: float | None = None) -> int:
        import time

        ts = time.monotonic() if now is None else now
        with self._lock:
            self._prune(ts)
            return max(0, self.max_calls - len(self._timestamps))

    def try_acquire(self, now: float | None = None) -> tuple[bool, int]:
        """Attempt to consume 1 slot. Returns `(allowed, retry_after_seconds)`."""
        import math
        import time

        ts = time.monotonic() if now is None else now
        with self._lock:
            self._prune(ts)
            if len(self._timestamps) < self.max_calls:
                self._timestamps.append(ts)
                return True, 0
            retry_after = max(1, math.ceil(self._timestamps[0] + self.window_seconds - ts))
            return False, retry_after


def init_gee() -> bool:
    """Initialize Earth Engine using service account JSON (Space) or local OAuth credentials."""
    global _EE_INITIALIZED
    if os.getenv("ENABLE_GEE", "true").strip().lower() in ("0", "false", "no", "off"):
        return False
    if _EE_INITIALIZED:
        return True
    try:
        import ee
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
        if os.getenv("ENABLE_GEE", "true").strip().lower() in ("0", "false", "no", "off"):
            return False
        project_id = os.getenv("GEE_PROJECT_ID")
        sa_json_str = os.getenv("GEE_SERVICE_ACCOUNT_JSON")
        sa_key_path = os.getenv("GEE_SERVICE_ACCOUNT_KEY")

        if sa_json_str:
            info = json.loads(sa_json_str)
            creds = ee.ServiceAccountCredentials(info["client_email"], key_data=sa_json_str)
            ee.Initialize(credentials=creds, project=project_id or info.get("project_id"))
        elif sa_key_path and Path(sa_key_path).exists():
            info = json.loads(Path(sa_key_path).read_text(encoding="utf-8"))
            creds = ee.ServiceAccountCredentials(info["client_email"], key_file=sa_key_path)
            ee.Initialize(credentials=creds, project=project_id or info.get("project_id"))
        else:
            if not project_id:
                logger.warning("GEE_PROJECT_ID no configurado; modo GEE en vivo deshabilitado.")
                return False
            ee.Initialize(project=project_id)

        _EE_INITIALIZED = True
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("No se pudo inicializar Google Earth Engine: %s", exc)
        return False


def gee_is_configured() -> bool:
    return init_gee()


def _compute_dem_rel(
    dem: np.ndarray,
    pixel_res_m: float = 10.0,
    window_meters: float = 510.0,
) -> np.ndarray:
    """Compute local relative elevation over a fixed metric radius (~510 m = 51 px at 10 m)."""
    finite = np.isfinite(dem)
    if not np.any(finite):
        return np.zeros_like(dem, dtype=np.float32)
    fill = float(np.median(dem[finite]))
    dem_clean = np.where(finite, dem, fill).astype(np.float32)
    win_px = max(3, round(window_meters / max(pixel_res_m, 1.0)) | 1)
    return (dem_clean - uniform_filter(dem_clean, size=win_px, mode="reflect")).astype(np.float32)


def _ee_compute_pixels(ee_img: Any, profile: dict[str, Any]) -> np.ndarray:
    import ee

    t = profile["transform"]
    crs_code = (
        profile["crs"].to_string() if hasattr(profile["crs"], "to_string") else str(profile["crs"])
    )
    request = {
        "expression": ee_img,
        "fileFormat": "GEO_TIFF",
        "grid": {
            "dimensions": {"width": int(profile["width"]), "height": int(profile["height"])},
            "affineTransform": {
                "scaleX": float(t.a),
                "shearX": float(t.b),
                "translateX": float(t.c),
                "shearY": float(t.d),
                "scaleY": float(t.e),
                "translateY": float(t.f),
            },
            "crsCode": crs_code,
        },
    }
    raw_bytes = ee.data.computePixels(request)
    with rasterio.MemoryFile(raw_bytes) as mem, mem.open() as src:
        return src.read().astype(np.float32)


def fetch_gee_terrain_for_profile(
    profile: dict[str, Any],
    pixel_res_m: float = 10.0,
) -> np.ndarray:
    """Download `(slope, hand, dem_rel, perm_wat)` aligned to an arbitrary raster profile.

    Preserves exact train-serving parity for `slope` (GLO-30 per-tile slope) and `hand` (MERIT),
    while combining JRC Global Surface Water 30 m (`occurrence >= 80%`) with MERIT Hydro `wat`
    (90 m) in band 4 for crisp permanent water masking in post-processing.
    """
    import ee

    init_gee()
    dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem = dem_col.mosaic().rename("dem")
    slope = dem_col.map(ee.Terrain.slope).mosaic().rename("slope")
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    hand = merit.select("hnd").unmask(0).rename("hand")
    merit_wat = merit.select("wat").unmask(0).gt(0)
    jrc_wat = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).gte(80)
    perm_wat = jrc_wat.Or(merit_wat).rename("merit_wat")

    terrain_img = ee.Image.cat([slope, hand, dem, perm_wat]).toFloat()
    raw = _ee_compute_pixels(terrain_img, profile)
    arr = raw.copy()
    arr[2] = _compute_dem_rel(raw[2], pixel_res_m=pixel_res_m)
    return arr


def list_gee_s1_scenes(
    polygon_geojson: dict[str, Any],
    start_date: str,
    end_date: str,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """List available Sentinel-1 IW (VV+VH) scenes over a drawn polygon."""
    import ee

    if not init_gee():
        raise RuntimeError("Google Earth Engine no está autenticado en este entorno.")

    geom = ee.Geometry(polygon_geojson)
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(geom)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .sort("system:time_start", False)
        .limit(limit)
    )
    info = col.getInfo()
    scenes: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for feat in info.get("features", []):
        props = feat.get("properties", {})
        ts_ms = props.get("system:time_start")
        date_str = (
            datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")
            if ts_ms
            else ""
        )
        orbit = props.get("orbitProperties_pass", "")
        key = (date_str, orbit)
        if key in seen:
            continue
        seen.add(key)
        scenes.append({"date": date_str, "orbit": orbit, "scene_id": feat.get("id", "")})
    return scenes


def build_bbox_polygon_around_point(
    lat: float,
    lon: float,
    side_km: float = 10.0,
) -> dict[str, Any]:
    """Create an exact metric square GeoJSON Polygon (`side_km × side_km`) centered on `(lat, lon)`."""
    from shapely.geometry import Point, mapping

    side_m = max(1000.0, min(float(side_km) * 1000.0, 35_000.0))
    pt_gdf = gpd.GeoDataFrame(geometry=[Point(float(lon), float(lat))], crs="EPSG:4326")
    utm = pt_gdf.estimate_utm_crs()
    pt_utm = pt_gdf.to_crs(utm).geometry.iloc[0]
    half = side_m / 2.0
    from shapely.geometry import box as shapely_box

    sq_utm = shapely_box(pt_utm.x - half, pt_utm.y - half, pt_utm.x + half, pt_utm.y + half)
    sq_wgs = gpd.GeoDataFrame(geometry=[sq_utm], crs=utm).to_crs("EPSG:4326").geometry.iloc[0]
    return dict(mapping(sq_wgs))


def fetch_gee_scene(
    polygon_geojson: dict[str, Any],
    s1_date: str,
    orbit: str | None = None,
    max_side_km: float = 20.0,
    max_area_km2: float = 400.0,
    target_res_m: float = 10.0,
    max_dim_px: int = 1024,
) -> SceneBundle:
    """Fetch polygon-clipped S1 + Terrain + Cloud-Score+ masked S2 L1C (±3d) from GEE."""
    import ee

    if not init_gee():
        raise RuntimeError("Google Earth Engine no está autenticado en este entorno.")

    poly = shape(polygon_geojson)
    gdf = gpd.GeoDataFrame(geometry=[poly], crs="EPSG:4326")
    utm = gdf.estimate_utm_crs()
    bounds_m = gdf.to_crs(utm).total_bounds
    width_km = (bounds_m[2] - bounds_m[0]) / 1000.0
    height_km = (bounds_m[3] - bounds_m[1]) / 1000.0
    bbox_area_km2 = width_km * height_km
    if width_km > max_side_km or height_km > max_side_km or bbox_area_km2 > max_area_km2:
        raise ValueError(
            f"El polígono mide {width_km:.1f}×{height_km:.1f} km ({bbox_area_km2:.0f} km²). "
            f"Máximo permitido en este modo: {max_side_km:.0f} km/lado y {max_area_km2:.0f} km²."
        )

    west, south, east, north = poly.bounds
    width_px = int(np.clip(round((width_km * 1000.0) / target_res_m), 64, max_dim_px))
    height_px = int(np.clip(round((height_km * 1000.0) / target_res_m), 64, max_dim_px))
    eff_res_m = max((width_km * 1000.0) / width_px, (height_km * 1000.0) / height_px)

    transform = from_bounds(west, south, east, north, width_px, height_px)
    profile = {
        "driver": "GTiff",
        "width": width_px,
        "height": height_px,
        "count": 2,
        "dtype": "float32",
        "crs": rasterio.crs.CRS.from_epsg(4326),
        "transform": transform,
    }

    # Exact polygon interior mask so pixels outside the drawn shape are excluded from inference & area
    inside_poly = rasterize(
        [(poly, 1)],
        out_shape=(height_px, width_px),
        transform=transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    ee_geom = ee.Geometry(polygon_geojson)
    dt = datetime.strptime(s1_date[:10], "%Y-%m-%d")
    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(ee_geom)
        .filterDate(s1_date[:10], (dt + timedelta(days=1)).strftime("%Y-%m-%d"))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
    )
    if orbit:
        s1_col = s1_col.filter(ee.Filter.eq("orbitProperties_pass", orbit))

    s1_img = s1_col.select(["VV", "VH"]).mosaic().toFloat()
    s1 = _ee_compute_pixels(s1_img, profile)
    s1[:, ~inside_poly] = np.nan

    terrain = fetch_gee_terrain_for_profile(profile, pixel_res_m=eff_res_m)
    perm_water = ((terrain[3] > 0.5) & inside_poly).astype(np.uint8)
    terrain[:, ~inside_poly] = np.nan

    # Search nearest S2 L1C within ±3 days and mask clouds inside the polygon via Cloud Score+
    s2_start = (dt - timedelta(days=3)).strftime("%Y-%m-%d")
    s2_end = (dt + timedelta(days=4)).strftime("%Y-%m-%d")
    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(ee_geom)
        .filterDate(s2_start, s2_end)
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )
    s2_info = s2_col.limit(1).getInfo()
    s2 = None
    s2_date = None
    cloud_pct = None
    if s2_info.get("features"):
        feat = s2_info["features"][0]
        props = feat.get("properties", {})
        ts_ms = props.get("system:time_start")
        s2_date = (
            datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")
            if ts_ms
            else None
        )
        if s2_date is not None:
            s2_next_day = (datetime.strptime(s2_date, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
            # Mosaic all MGRS tiles from the chosen date so polygons straddling tile borders stay complete
            s2_day_col = (
                ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
                .filterBounds(ee_geom)
                .filterDate(s2_date, s2_next_day)
                .sort("CLOUDY_PIXEL_PERCENTAGE")
            )
            s2_img = s2_day_col.select(S2_SIX_BANDS).mosaic().toFloat()
            cs_col = (
                ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
                .filterBounds(ee_geom)
                .filterDate(s2_date, s2_next_day)
            )
            cs_img = cs_col.select("cs_cdf").mosaic().unmask(1.0).rename("cs_cdf")
            s2_and_cs = ee.Image.cat([s2_img, cs_img]).toFloat()
            s2_raw = _ee_compute_pixels(s2_and_cs, profile)
            s2 = s2_raw[:6]
            cs_cdf = s2_raw[6]

            s2_has_data = np.all(np.isfinite(s2), axis=0) & (np.sum(s2, axis=0) > 1e-4)
            cloudy = (cs_cdf < CLOUD_SCORE_THRESHOLD) | (~s2_has_data)
            poly_px = max(int(inside_poly.sum()), 1)
            cloud_pct = round(100.0 * float((cloudy & inside_poly).sum()) / poly_px, 1)
            s2[:, cloudy | (~inside_poly)] = np.nan

    return SceneBundle(
        scene_id=f"gee_{s1_date[:10]}",
        source="gee",
        event_name="Polígono GEE en vivo",
        polygon_geojson=polygon_geojson,
        s1=s1,
        s2=s2,
        terrain=terrain,
        perm_water=perm_water,
        label=None,
        profile=profile,
        bounds_wgs84=(float(west), float(south), float(east), float(north)),
        s1_date=s1_date[:10],
        s2_date=s2_date,
        orbit=orbit,
        cloud_pct=cloud_pct,
    )


def list_gee_s2_scenes(
    polygon_geojson: dict[str, Any],
    start_date: str,
    end_date: str,
    *,
    max_cloud_pct: float = 50.0,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """List independent Sentinel-2 L1C acquisitions intersecting a polygon (`<= max_cloud_pct` tile clouds)."""
    import ee

    if not init_gee():
        return []

    geom = ee.Geometry(polygon_geojson)
    col = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(geom)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", float(max_cloud_pct)))
        .sort("system:time_start", False)
        .limit(limit * 2)
    )
    info = col.getInfo()
    by_date: dict[str, dict[str, Any]] = {}
    for feat in info.get("features", []):
        props = feat.get("properties", {})
        ts_ms = props.get("system:time_start")
        date_str = (
            datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")
            if ts_ms
            else ""
        )
        if not date_str:
            continue
        tile_cloud = round(float(props.get("CLOUDY_PIXEL_PERCENTAGE", 100.0)), 1)
        prev = by_date.get(date_str)
        if prev is None or tile_cloud < prev["cloud_pct_tile"]:
            by_date[date_str] = {
                "date": date_str,
                "sensor": "S2",
                "orbit": "Óptico",
                "cloud_pct_tile": tile_cloud,
                "scene_id": feat.get("id", ""),
            }
    return sorted(by_date.values(), key=lambda x: x["date"], reverse=True)[:limit]


def fetch_gee_s2_only_scene(
    polygon_geojson: dict[str, Any],
    s2_date: str,
    *,
    max_side_km: float = 20.0,
    max_area_km2: float = 400.0,
    target_res_m: float = 10.0,
    max_dim_px: int = 1024,
) -> SceneBundle:
    """Fetch a polygon-clipped independent Sentinel-2 L1C (Cloud Score+ masked) + Terrain scene from GEE."""
    import ee

    if not init_gee():
        raise RuntimeError("Google Earth Engine no está autenticado en este entorno.")

    poly = shape(polygon_geojson)
    gdf = gpd.GeoDataFrame(geometry=[poly], crs="EPSG:4326")
    utm = gdf.estimate_utm_crs()
    bounds_m = gdf.to_crs(utm).total_bounds
    width_km = (bounds_m[2] - bounds_m[0]) / 1000.0
    height_km = (bounds_m[3] - bounds_m[1]) / 1000.0
    bbox_area_km2 = width_km * height_km
    if width_km > max_side_km or height_km > max_side_km or bbox_area_km2 > max_area_km2:
        raise ValueError(
            f"El polígono mide {width_km:.1f}×{height_km:.1f} km ({bbox_area_km2:.0f} km²). "
            f"Máximo permitido en este modo: {max_side_km:.0f} km/lado y {max_area_km2:.0f} km²."
        )

    west, south, east, north = poly.bounds
    width_px = int(np.clip(round((width_km * 1000.0) / target_res_m), 64, max_dim_px))
    height_px = int(np.clip(round((height_km * 1000.0) / target_res_m), 64, max_dim_px))
    eff_res_m = max((width_km * 1000.0) / width_px, (height_km * 1000.0) / height_px)

    transform = from_bounds(west, south, east, north, width_px, height_px)
    profile = {
        "driver": "GTiff",
        "width": width_px,
        "height": height_px,
        "count": 6,
        "dtype": "float32",
        "crs": rasterio.crs.CRS.from_epsg(4326),
        "transform": transform,
    }

    inside_poly = rasterize(
        [(poly, 1)],
        out_shape=(height_px, width_px),
        transform=transform,
        fill=0,
        dtype="uint8",
    ).astype(bool)

    ee_geom = ee.Geometry(polygon_geojson)
    day_str = s2_date[:10]
    next_day = (datetime.strptime(day_str, "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")

    s2_col = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(ee_geom)
        .filterDate(day_str, next_day)
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )
    if s2_col.size().getInfo() == 0:
        raise ValueError(f"No se encontró imagen Sentinel-2 para el {day_str} en esta zona.")

    s2_img = s2_col.select(S2_SIX_BANDS).mosaic().toFloat()
    cs_col = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(ee_geom)
        .filterDate(day_str, next_day)
    )
    cs_img = cs_col.select("cs_cdf").mosaic().unmask(1.0).rename("cs_cdf")
    s2_and_cs = ee.Image.cat([s2_img, cs_img]).toFloat()
    s2_raw = _ee_compute_pixels(s2_and_cs, profile)
    s2 = s2_raw[:6]
    cs_cdf = s2_raw[6]

    s2_has_data = np.all(np.isfinite(s2), axis=0) & (np.sum(s2, axis=0) > 1e-4)
    cloudy = (cs_cdf < CLOUD_SCORE_THRESHOLD) | (~s2_has_data)
    poly_px = max(int(inside_poly.sum()), 1)
    cloud_pct = round(100.0 * float((cloudy & inside_poly).sum()) / poly_px, 1)
    s2[:, cloudy | (~inside_poly)] = np.nan

    terrain = fetch_gee_terrain_for_profile(profile, pixel_res_m=eff_res_m)
    perm_water = ((terrain[3] > 0.5) & inside_poly).astype(np.uint8)
    terrain[:, ~inside_poly] = np.nan

    return SceneBundle(
        scene_id=f"gee_s2_{day_str}",
        source="gee_s2",
        event_name="Polígono GEE (Sentinel-2)",
        polygon_geojson=polygon_geojson,
        s1=None,
        s2=s2,
        terrain=terrain,
        perm_water=perm_water,
        label=None,
        profile=profile,
        bounds_wgs84=(float(west), float(south), float(east), float(north)),
        s1_date=None,
        s2_date=day_str,
        orbit="Óptico",
        cloud_pct=cloud_pct,
    )

