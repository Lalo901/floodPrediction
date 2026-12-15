"""Metric area analytics, terrain zonal stats, S1-S2 lag checks, and analysis DB logging."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
from shapely.geometry import box, shape

from core.db import DEFAULT_DB_PATH, PROJECT_ROOT, get_connection, init_db
from core.postproc import PostprocResult


def compute_s1_s2_lag_days(s1_date: str | None, s2_date: str | None) -> int | None:
    """Return absolute day difference between S1 and S2 acquisition dates."""
    if not s1_date or not s2_date:
        return None
    d1 = datetime.strptime(s1_date.replace("/", "-")[:10], "%Y-%m-%d")
    d2 = datetime.strptime(s2_date.replace("/", "-")[:10], "%Y-%m-%d")
    return abs((d1 - d2).days)


def check_config_b_eligibility(
    s2_available: bool,
    cloud_pct: float | None = None,
    s1_s2_lag_days: int | None = None,
    max_cloud_pct: float = 35.0,
    max_lag_days: int = 3,
    allow_cloudy_override: bool = False,
    override_max_cloud_pct: float = 50.0,
) -> tuple[bool, str]:
    """Validate whether Config B (S1+S2+terrain) can be safely used for a scene.

    Default cap is `35%` cloud cover. If `allow_cloudy_override=True`, scenes with
    `35% < cloud_pct <= 50%` are permitted with an explicit operational warning.
    Above `50%` is always blocked to preserve scientific validity.
    """
    if not s2_available:
        return False, "No hay escena Sentinel-2 disponible para esta zona/fecha. Usa Config A (SAR + Terreno)."
    if s1_s2_lag_days is not None and s1_s2_lag_days > max_lag_days:
        msg = (
            f"Desfase S1–S2 de {s1_s2_lag_days} días (máximo permitido: {max_lag_days}). "
            "Usa Config A para evitar inconsistencias temporales."
        )
        return False, msg
    if cloud_pct is not None and cloud_pct > max_cloud_pct:
        if allow_cloudy_override and cloud_pct <= override_max_cloud_pct:
            msg = (
                f"Advertencia: Sentinel-2 presenta {cloud_pct:.1f}% de nubes "
                f"(override activo hasta {override_max_cloud_pct:.0f}%). "
                "Las zonas cubiertas por nubes quedan enmascaradas; contrastar con Config A (SAR)."
            )
            return True, msg
        cap_txt = (
            f"supera el límite máximo absoluto ({override_max_cloud_pct:.0f}%)"
            if allow_cloudy_override
            else f"(máximo estándar: {max_cloud_pct:.0f}%; puedes habilitar override hasta {override_max_cloud_pct:.0f}%)"
        )
        msg = (
            f"Cobertura de nubes en Sentinel-2 de {cloud_pct:.1f}% {cap_txt}. "
            "Usa Config A (SAR penetra nubes)."
        )
        return False, msg
    return True, "Sentinel-2 útil y dentro de los límites de nubes y desfase temporal."


def compute_aoi_area_ha(
    bounds: tuple[float, float, float, float],
    crs: Any = "EPSG:4326",
    polygon_geojson: dict[str, Any] | None = None,
) -> float:
    """Compute exact area in hectares of a GeoJSON polygon or bounding box."""
    geom = shape(polygon_geojson) if polygon_geojson is not None else box(*bounds)
    gdf = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326" if polygon_geojson else crs)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")
    utm = gdf.estimate_utm_crs()
    return float(gdf.to_crs(utm).geometry.area.iloc[0] / 10_000.0)


def compute_zonal_stats(
    flood_mask: np.ndarray,
    terrain: np.ndarray | None,
) -> dict[str, dict[str, float]]:
    """Compute summary stats of slope, HAND, and DEM_rel inside the flooded area."""
    if terrain is None or terrain.ndim != 3 or terrain.shape[0] < 3:
        return {}

    in_flood = flood_mask > 0
    if not np.any(in_flood):
        return {}

    names = ("slope_deg", "hand_m", "dem_rel_m")
    stats: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(names):
        vals = terrain[idx][in_flood]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        stats[name] = {
            "mean": round(float(np.mean(vals)), 3),
            "median": round(float(np.median(vals)), 3),
            "p90": round(float(np.percentile(vals, 90)), 3),
            "max": round(float(np.max(vals)), 3),
        }
    return stats


def compute_confidence_breakdown(
    flood_mask: np.ndarray,
    proba_map: np.ndarray,
    valid_mask: np.ndarray,
    flooded_ha: float,
    high_conf_thr: float = 0.80,
) -> dict[str, float]:
    """Split flooded hectares into High Confidence (P >= 0.80) vs Moderate Confidence."""
    in_flood = (flood_mask > 0) & valid_mask
    n_flood = int(np.count_nonzero(in_flood))
    n_valid = max(int(np.count_nonzero(valid_mask)), 1)

    if n_flood == 0:
        high_ratio = 0.0
    else:
        n_high = int(np.count_nonzero(in_flood & (proba_map >= high_conf_thr)))
        high_ratio = n_high / n_flood

    high_ha = flooded_ha * high_ratio
    mod_ha = flooded_ha * (1.0 - high_ratio)
    uncertain_px = int(np.count_nonzero(valid_mask & (proba_map >= 0.35) & (proba_map <= 0.65)))
    return {
        "high_conf_ha": round(high_ha, 2),
        "moderate_conf_ha": round(mod_ha, 2),
        "high_conf_pct": round(high_ratio * 100.0, 1),
        "uncertain_area_pct": round(100.0 * uncertain_px / n_valid, 2),
    }


def _deep_interior_point(geom: Any) -> Any:
    """Compute the Pole of Inaccessibility (deepest interior point) for a Polygon/MultiPolygon in metric CRS."""
    from contextlib import suppress

    from shapely.ops import polylabel

    target = geom
    if hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if getattr(g, "area", 0.0) > 0.0]
        if polys:
            target = max(polys, key=lambda g: g.area)
    with suppress(Exception):
        pt = polylabel(target, tolerance=1.0)
        if target.contains(pt) or target.covers(pt):
            return pt
    return target.representative_point()


def extract_top_hotspots(
    flood_gdf: gpd.GeoDataFrame,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return top-N largest water bodies with deepest interior WGS84 coordinates (polylabel) and Google Maps link."""
    if len(flood_gdf) == 0:
        return []
    ordered = flood_gdf.sort_values("area_ha", ascending=False).head(top_n)
    utm_crs = ordered.estimate_utm_crs()
    utm_geoms = ordered.to_crs(utm_crs).geometry
    pts_utm = gpd.GeoSeries([_deep_interior_point(g) for g in utm_geoms], crs=utm_crs)
    pts_wgs84 = pts_utm.to_crs("EPSG:4326")

    hotspots: list[dict[str, Any]] = []
    for rank, ((_, row), pt) in enumerate(zip(ordered.iterrows(), pts_wgs84, strict=True), start=1):
        lat = round(float(pt.y), 5)
        lon = round(float(pt.x), 5)
        hotspots.append(
            {
                "foco": f"#{rank}",
                "area_ha": round(float(row["area_ha"]), 2),
                "lat": lat,
                "lon": lon,
                "google_maps": f"https://www.google.com/maps?q={lat},{lon}",
            }
        )
    return hotspots


def _estimate_utm_info(
    bounds: tuple[float, float, float, float],
    crs: Any = "EPSG:4326",
    polygon_geojson: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Return `(epsg_code, human_utm_zone)` for the local metric UTM CRS used for area calculations."""
    geom = shape(polygon_geojson) if polygon_geojson is not None else box(*bounds)
    gdf = gpd.GeoDataFrame(geometry=[geom], crs="EPSG:4326" if polygon_geojson else crs)
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")
    utm = gdf.estimate_utm_crs()
    epsg = utm.to_epsg()
    if epsg is not None:
        code = f"EPSG:{epsg}"
        if 32601 <= epsg <= 32660:
            zone_lbl = f"UTM {epsg - 32600}N"
        elif 32701 <= epsg <= 32760:
            zone_lbl = f"UTM {epsg - 32700}S"
        else:
            zone_lbl = utm.name or code
        return code, zone_lbl
    return str(utm), utm.name or "UTM local"


def compute_scene_reliability_badge(
    config_used: str,
    cloud_pct: float | None = None,
    lag_days: int | None = None,
    uncertain_area_pct: float = 0.0,
) -> dict[str, str]:
    """Classify operational sensor mode and scientific caveats for decision-makers."""
    if config_used == "S2_only":
        if cloud_pct is not None and cloud_pct > 35.0:
            return {
                "level": "warning",
                "title": f"Advertencia: Sentinel-2 óptico con nubosidad elevada ({cloud_pct:.1f}% · override activo)",
                "detail": (
                    "Escena óptica independiente (Sentinel-2 + Terreno). "
                    "Los píxeles cubiertos por nubes quedan enmascarados sin detección óptica."
                ),
            }
        if cloud_pct is None or cloud_pct <= 15.0:
            return {
                "level": "high",
                "title": "Modo óptico despejado (Sentinel-2 + Terreno)",
                "detail": (
                    "Escena óptica de ~10 m con baja nubosidad. "
                    "Sin agua detectada no equivale a zona segura (posible omisión bajo vegetación o sombras)."
                ),
            }
        return {
            "level": "medium",
            "title": f"Modo óptico Sentinel-2 ({cloud_pct:.1f}% nubes · S2 + Terreno)",
            "detail": (
                "Detección supervisada sobre bandas Sentinel-2 + terreno; "
                "los sectores bajo nube quedan enmascarados."
            ),
        }
    if config_used == "B" and cloud_pct is not None and cloud_pct > 35.0:
        return {
            "level": "warning",
            "title": f"Advertencia: Config B con nubosidad elevada ({cloud_pct:.1f}% S2 · override activo)",
            "detail": (
                "Escena procesada con override diagnóstico de nubes (35%–50%). "
                "Los píxeles cubiertos por nubes en Sentinel-2 quedan enmascarados; "
                "contrastar los sectores nubosos con Config A (SAR)."
            ),
        }
    if config_used == "B" and (cloud_pct is None or cloud_pct <= 15.0) and (lag_days is None or lag_days <= 2):
        return {
            "level": "high",
            "title": "Modo multimodal despejado (Config B: S1 + S2 + Terreno)",
            "detail": (
                "Fusión SAR + óptica con baja nubosidad y desfase mínimo. "
                "Sin agua detectada no implica ausencia total (puede haber omisión bajo vegetación)."
            ),
        }
    if uncertain_area_pct > 12.0:
        layers_hint = (
            "Probabilidad y MNDWI"
            if config_used in ("B", "S2_only")
            else "Probabilidad y S1 SAR (Radar VV/VH)"
        )
        return {
            "level": "warning",
            "title": "Precaución: zona con incertidumbre moderada/alta",
            "detail": (
                f"El {uncertain_area_pct:.1f}% del área presenta probabilidades intermedias (0.35–0.65). "
                f"Revisa las capas de {layers_hint} antes de tomar decisiones."
            ),
        }
    if config_used == "A":
        return {
            "level": "medium",
            "title": "Modo operativo todo-clima (Config A: SAR + Terreno)",
            "detail": (
                "Funciona bajo nubes y tormentas. En zonas áridas planas puede haber falsos positivos en suelo seco; "
                "validar con HAND y, cuando despeje, con escena óptica."
            ),
        }
    return {
        "level": "medium",
        "title": "Modo referencia (Solo SAR — ablación)",
        "detail": "Sin variables de terreno ni Sentinel-2; úsalo solo como referencia comparativa.",
    }


def summarize_analysis(
    post: PostprocResult,
    valid_mask: np.ndarray,
    bounds: tuple[float, float, float, float],
    crs: Any,
    terrain: np.ndarray | None = None,
    polygon_geojson: dict[str, Any] | None = None,
    proba_map: np.ndarray | None = None,
) -> dict[str, Any]:
    """Produce structured metric area + zonal statistics + largest water bodies summary for UI and AI tools."""
    aoi_ha = compute_aoi_area_ha(bounds, crs=crs, polygon_geojson=polygon_geojson)
    utm_crs_code, utm_zone_label = _estimate_utm_info(bounds, crs=crs, polygon_geojson=polygon_geojson)
    flooded_ha = float(post.flood_gdf["area_ha"].sum()) if len(post.flood_gdf) > 0 else 0.0
    perm_water_ha = (
        float(post.perm_water_gdf["area_ha"].sum()) if len(post.perm_water_gdf) > 0 else 0.0
    )

    valid_px = int(np.count_nonzero(valid_mask))
    total_px = max(int(valid_mask.size), 1)
    valid_pixel_pct = 100.0 * valid_px / total_px
    # Metric observed footprint area: exact polygon area when polygon_geojson is clipped,
    # or proportional valid coverage of the raster bbox when sensor swath has NaN margins
    bbox_ha = compute_aoi_area_ha(bounds, crs=crs, polygon_geojson=None)
    valid_area_ha = bbox_ha * (valid_px / total_px)
    flooded_pct = (100.0 * flooded_ha / valid_area_ha) if valid_area_ha > 0 else 0.0

    conf = (
        compute_confidence_breakdown(post.flood_mask, proba_map, valid_mask, flooded_ha)
        if proba_map is not None
        else {"high_conf_ha": 0.0, "moderate_conf_ha": 0.0, "high_conf_pct": 0.0, "uncertain_area_pct": 0.0}
    )

    return {
        "aoi_ha": round(aoi_ha, 2),
        "bbox_ha": round(bbox_ha, 2),
        "valid_area_ha": round(valid_area_ha, 2),
        "valid_pixels": valid_px,
        "total_pixels": total_px,
        "utm_crs": utm_crs_code,
        "utm_zone": utm_zone_label,
        "flooded_ha": round(flooded_ha, 2),
        "perm_water_ha": round(perm_water_ha, 2),
        "total_water_ha": round(flooded_ha + perm_water_ha, 2),
        "flood_polygon_count": len(post.flood_gdf),
        "largest_polygon_ha": round(float(post.flood_gdf["area_ha"].max()), 2)
        if len(post.flood_gdf) > 0
        else 0.0,
        "flooded_pct_of_valid": round(flooded_pct, 2),
        "valid_pixel_pct": round(valid_pixel_pct, 2),
        "confidence": conf,
        "hotspots": extract_top_hotspots(post.flood_gdf, top_n=5),
        "zonal_stats": compute_zonal_stats(post.flood_mask, terrain),
    }


def _to_rel_path(path: Path | str | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


def save_analysis_record(
    *,
    polygon_geojson: dict[str, Any] | str,
    model_id: int | None,
    flooded_ha: float,
    perm_water_ha: float,
    event_id: int | None = None,
    s1_date: str | None = None,
    s2_date: str | None = None,
    cloud_pct: float | None = None,
    s1_s2_lag_days: int | None = None,
    live_iou: float | None = None,
    raster_path: Path | str | None = None,
    vector_path: Path | str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Persist an analysis execution into SQLite `analyses` table and return its ID."""
    init_db(db_path)
    poly_str = (
        polygon_geojson if isinstance(polygon_geojson, str) else json.dumps(polygon_geojson)
    )
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analyses (
                event_id, polygon_geojson, s1_date, s2_date, cloud_pct, s1_s2_lag_days,
                model_id, flooded_ha, perm_water_ha, live_iou, raster_path, vector_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                poly_str,
                s1_date,
                s2_date,
                cloud_pct,
                s1_s2_lag_days,
                model_id,
                flooded_ha,
                perm_water_ha,
                live_iou,
                _to_rel_path(raster_path),
                _to_rel_path(vector_path),
            ),
        )
        return int(cur.lastrowid)
