"""GIS interoperability exports: QGIS (.qml), MapLibre/GeoLibre JSON, UTM safety buffer, and Markdown report.

Zero Streamlit dependencies so exports can be reused from CLI, API, or plugins.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import geopandas as gpd


def build_qgis_qml_style(
    *,
    fill_rgba: str = "0,180,255,166",
    stroke_rgba: str = "0,119,182,255",
    stroke_width_mm: float = 0.4,
) -> str:
    """Generate a QGIS 3.x QML style file matching the Copernicus EMS flood cyan palette."""
    return f"""<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34.0" styleCategories="Symbology">
  <renderer-v2 type="singleSymbol" symbollevels="0" enableorderby="0" forceraster="0">
    <symbols>
      <symbol type="fill" name="0" alpha="1" clip_to_extent="1">
        <layer class="SimpleFill" enabled="1" locked="0" pass="0">
          <Option type="Map">
            <Option type="QString" name="color" value="{fill_rgba}"/>
            <Option type="QString" name="outline_color" value="{stroke_rgba}"/>
            <Option type="QString" name="outline_style" value="solid"/>
            <Option type="QString" name="outline_width" value="{stroke_width_mm}"/>
            <Option type="QString" name="outline_width_unit" value="MM"/>
            <Option type="QString" name="style" value="solid"/>
          </Option>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
  <blendMode>0</blendMode>
  <featureBlendMode>0</featureBlendMode>
</qgis>
"""


def build_maplibre_style_layer(
    geojson_filename: str,
    bounds_wgs84: tuple[float, float, float, float],
    *,
    source_id: str = "flood-mask-source",
    layer_prefix: str = "flood-detected",
) -> str:
    """Generate a MapLibre GL JS / GeoLibre JSON style snippet for the exported GeoJSON."""
    west, south, east, north = bounds_wgs84
    center = [round((west + east) / 2.0, 6), round((south + north) / 2.0, 6)]
    payload = {
        "schema": "maplibre-gl-style-snippet/v1",
        "center": center,
        "bounds": [round(west, 6), round(south, 6), round(east, 6), round(north, 6)],
        "sources": {
            source_id: {
                "type": "geojson",
                "data": f"./{geojson_filename}",
            }
        },
        "layers": [
            {
                "id": f"{layer_prefix}-fill",
                "type": "fill",
                "source": source_id,
                "paint": {
                    "fill-color": "#00B4FF",
                    "fill-opacity": 0.55,
                },
            },
            {
                "id": f"{layer_prefix}-outline",
                "type": "line",
                "source": source_id,
                "paint": {
                    "line-color": "#0077B6",
                    "line-width": 1.5,
                },
            },
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def build_safety_buffer_geojson(
    flood_gdf: gpd.GeoDataFrame,
    buffer_m: float = 100.0,
) -> tuple[bytes, float]:
    """Compute a metric UTM safety buffer around detected flood polygons and return (geojson_bytes, area_ha)."""
    if buffer_m <= 0 or buffer_m > 5000:
        raise ValueError("El radio de buffer debe estar entre 1 m y 5000 m.")

    if flood_gdf is None or len(flood_gdf) == 0:
        empty = json.dumps({"type": "FeatureCollection", "features": []}).encode("utf-8")
        return empty, 0.0

    gdf = flood_gdf if flood_gdf.crs is not None else flood_gdf.set_crs("EPSG:4326")
    utm_crs = gdf.estimate_utm_crs()
    gdf_utm = gdf.to_crs(utm_crs)
    buffered_geom = gdf_utm.geometry.buffer(float(buffer_m))
    dissolved = gpd.GeoDataFrame(geometry=buffered_geom, crs=utm_crs).dissolve()
    area_ha = round(float(dissolved.geometry.area.sum()) / 10_000.0, 2)
    dissolved["buffer_m"] = float(buffer_m)
    dissolved["area_ha"] = area_ha

    out_wgs84 = dissolved.to_crs("EPSG:4326")
    return out_wgs84.to_json().encode("utf-8"), area_ha


def build_lowland_buffer_geojson(
    flood_gdf: gpd.GeoDataFrame,
    buffer_m: float = 100.0,
    *,
    terrain: Any = None,
    profile: dict[str, Any] | None = None,
    valid_mask: Any = None,
    flood_mask: Any = None,
    perm_water_mask: Any = None,
    max_hand_m: float = 2.0,
    max_slope_deg: float = 5.0,
) -> tuple[bytes, float, bool]:
    """Compute an adjacent low-elevation terrain fringe (`UTM buffer` intersected with `HAND <= max_hand_m`
    and `Slope <= max_slope_deg`), strictly excluding already-flooded and permanent water pixels.

    Returns `(geojson_bytes, area_ha, is_topographic)`. Falls back to an exterior geometric UTM ring
    when terrain data is unavailable (`is_topographic=False`).
    """
    import numpy as np
    from rasterio.features import rasterize, shapes
    from shapely.geometry import shape as shapely_shape

    if buffer_m <= 0 or buffer_m > 5000:
        raise ValueError("El radio de buffer debe estar entre 1 m y 5000 m.")

    has_terrain = (
        terrain is not None
        and profile is not None
        and getattr(terrain, "ndim", 0) == 3
        and terrain.shape[0] >= 2
    )
    empty_bytes = json.dumps({"type": "FeatureCollection", "features": []}).encode("utf-8")
    if flood_gdf is None or len(flood_gdf) == 0:
        return empty_bytes, 0.0, bool(has_terrain)

    gdf = flood_gdf if flood_gdf.crs is not None else flood_gdf.set_crs("EPSG:4326")
    utm_crs = gdf.estimate_utm_crs()
    gdf_utm = gdf.to_crs(utm_crs)
    flood_union = gdf_utm.geometry.union_all()
    buffered_union = gdf_utm.geometry.buffer(float(buffer_m)).union_all()
    ring_utm = buffered_union.difference(flood_union)
    if ring_utm is None or ring_utm.is_empty:
        return empty_bytes, 0.0, bool(has_terrain)

    if has_terrain:
        dst_crs = profile["crs"]
        dst_transform = profile["transform"]
        h, w = int(terrain.shape[1]), int(terrain.shape[2])
        ring_native = gpd.GeoDataFrame(geometry=[ring_utm], crs=utm_crs).to_crs(dst_crs).geometry.iloc[0]
        ring_mask = rasterize(
            [(ring_native, 1)],
            out_shape=(h, w),
            transform=dst_transform,
            fill=0,
            dtype="uint8",
        ).astype(bool)

        slope = terrain[0].astype(np.float32)
        hand = terrain[1].astype(np.float32)
        low_ok = (
            ring_mask
            & np.isfinite(hand)
            & (hand <= float(max_hand_m))
            & np.isfinite(slope)
            & (slope <= float(max_slope_deg))
        )
        if valid_mask is not None and valid_mask.shape == (h, w):
            low_ok = low_ok & valid_mask.astype(bool)
        if flood_mask is not None and flood_mask.shape == (h, w):
            low_ok = low_ok & (flood_mask == 0)
        if perm_water_mask is not None and perm_water_mask.shape == (h, w):
            low_ok = low_ok & (perm_water_mask == 0)

        if not np.any(low_ok):
            return empty_bytes, 0.0, True

        geoms = [
            shapely_shape(g)
            for g, v in shapes(low_ok.astype(np.uint8), mask=low_ok, transform=dst_transform)
            if v == 1
        ]
        if not geoms:
            return empty_bytes, 0.0, True

        low_gdf = gpd.GeoDataFrame(geometry=geoms, crs=dst_crs)
        if low_gdf.crs is not None and low_gdf.crs.to_epsg() != 4326:
            low_gdf = low_gdf.to_crs("EPSG:4326")
        low_utm = low_gdf.to_crs(utm_crs)
        areas_ha = low_utm.geometry.area / 10_000.0
        low_utm = low_utm[areas_ha >= 0.05]
        if len(low_utm) == 0:
            return empty_bytes, 0.0, True

        dissolved = low_utm.dissolve()
        area_ha = round(float(dissolved.geometry.area.sum()) / 10_000.0, 2)
        dissolved["buffer_m"] = float(buffer_m)
        dissolved["max_hand_m"] = float(max_hand_m)
        dissolved["max_slope_deg"] = float(max_slope_deg)
        dissolved["area_ha"] = area_ha
        dissolved["mode"] = "topographic_hand"
        dissolved["label"] = f"Franja cota baja (+{int(buffer_m)} m · HAND ≤ {max_hand_m:g} m)"
        dissolved["nota"] = "Terreno seco adyacente de cota baja (no es simulación hidráulica de crecida)"
        out_wgs84 = dissolved.to_crs("EPSG:4326")
        return out_wgs84.to_json().encode("utf-8"), area_ha, True

    # Geometric exterior ring fallback when scene has no terrain arrays
    ring_gdf = gpd.GeoDataFrame(geometry=[ring_utm], crs=utm_crs)
    area_ha = round(float(ring_gdf.geometry.area.sum()) / 10_000.0, 2)
    ring_gdf["buffer_m"] = float(buffer_m)
    ring_gdf["area_ha"] = area_ha
    ring_gdf["mode"] = "geometric_utm"
    ring_gdf["label"] = f"Perímetro geométrico UTM (+{int(buffer_m)} m · sin filtro HAND)"
    ring_gdf["nota"] = "Perímetro geométrico exterior sin filtro topográfico (terreno no disponible)"
    out_wgs84 = ring_gdf.to_crs("EPSG:4326")
    return out_wgs84.to_json().encode("utf-8"), area_ha, False


def build_executive_report_md(
    res: dict[str, Any],
    *,
    res2: dict[str, Any] | None = None,
    badge: dict[str, str] | None = None,
) -> str:
    """Generate a downloadable Markdown operational report for emergency response teams."""
    sc = res["scene"]
    m_row = res["model_row"]
    summary = res["summary"]
    conf = summary["confidence"]
    live_m = res.get("live_metrics")
    now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    cloud_txt = f"{sc.cloud_pct:.1f}%" if sc.cloud_pct is not None else "N/D"
    lag_val = res.get("lag_days")
    lag_txt = f"{lag_val} d" if lag_val is not None else "N/D"

    lines = [
        f"# Reporte Operativo de Detección de Agua Superficial — {sc.scene_id}",
        "",
        f"- **Generado:** {now_utc}",
        f"- **Evento / Origen:** {sc.event_name} (`{sc.source}`)",
        f"- **Modelo principal (M1):** `{m_row['name']}` (Config `{m_row['config']}`)",
        f"- **Fechas de captura:** Sentinel-1 `{sc.s1_date or 'N/D'}` ({sc.orbit or 'N/D'}) | Sentinel-2 `{sc.s2_date or 'No disponible'}`",
        f"- **Nubosidad S2:** {cloud_txt} | **Desfase S1-S2:** {lag_txt}",
        "",
    ]

    if badge:
        lines.extend(
            [
                "## Confiabilidad Operativa",
                f"**{badge['title']}** — {badge['detail']}",
                "",
            ]
        )

    valid_area_ha = summary.get("valid_area_ha", summary["aoi_ha"])
    lines.extend(
        [
            f"## Indicadores Clave (CRS Métrico {summary.get('utm_crs', 'UTM')})",
            f"- **Agua detectada (no permanente):** {summary['flooded_ha']:,.2f} ha ({summary['flooded_pct_of_valid']:.2f}% del área válida observada)",
            f"- **Prob. del modelo >= 0.80:** {conf['high_conf_ha']:,.2f} ha ({conf['high_conf_pct']:.1f}%)",
            f"- **Prob. del modelo < 0.80 (moderada):** {conf['moderate_conf_ha']:,.2f} ha",
            f"- **Agua permanente descontada (JRC 30 m + MERIT 90 m):** {summary['perm_water_ha']:,.2f} ha",
            f"- **Cuerpos de agua detectados:** {summary['flood_polygon_count']:,} (mayor: {summary['largest_polygon_ha']:,.2f} ha)",
            f"- **Área válida observada:** {valid_area_ha:,.2f} ha (Bbox / AOI total: {summary['aoi_ha']:,.2f} ha)",
            "",
        ]
    )

    if live_m:
        lines.extend(
            [
                "## Validación contra Etiqueta Manual (LabelHand, ignorando -1)",
                f"- **IoU de este chip:** `{live_m['iou']:.4f}` | **F1:** `{live_m['f1']:.4f}` | **Precisión:** `{live_m['precision']:.4f}` | **Recall:** `{live_m['recall']:.4f}`",
                "",
            ]
        )

    if res2 is not None:
        m2_row = res2["model_row"]
        sum2 = res2["summary"]
        delta_ha = sum2["flooded_ha"] - summary["flooded_ha"]
        lines.extend(
            [
                "## Comparación con Modelo Secundario (M2)",
                f"- **Modelo 2:** `{m2_row['name']}` (Config `{m2_row['config']}`)",
                f"- **Agua detectada M2:** {sum2['flooded_ha']:,.2f} ha (Delta M2 - M1: `{delta_ha:+.2f} ha`)",
                "",
            ]
        )

    hotspots = summary.get("hotspots", [])
    if hotspots:
        lines.extend(
            [
                "## 5 Mayores Cuerpos de Agua (punto interior representativo)",
                "| # | Área (ha) | Latitud | Longitud | Ubicación |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for hs in hotspots:
            lines.append(
                f"| {hs['foco']} | {hs['area_ha']:.2f} | {hs['lat']:.5f} | {hs['lon']:.5f} | {hs['google_maps']} |"
            )
        lines.append("")

    zstats = summary.get("zonal_stats", {})
    if zstats:
        lines.extend(
            [
                "## Estadísticas Zonales de Terreno (dentro de la inundación)",
                "| Variable | Mediana | Media | P90 |",
                "|---|---:|---:|---:|",
            ]
        )
        for var_name, vals in zstats.items():
            lines.append(
                f"| {var_name} | {vals.get('median', 'N/D')} | {vals.get('mean', 'N/D')} | {vals.get('p90', 'N/D')} |"
            )
        lines.append("")

    lines.extend(
        [
            "---",
            "**Nota científica:** Este reporte refleja únicamente *agua superficial presente* en la fecha de captura satelital. No constituye predicción de riesgo futuro ni reemplaza estudios hidrológicos o de caudal.",
        ]
    )
    return "\n".join(lines) + "\n"


def _alpha_composite_rgb(base_rgb: Any, overlay_rgba: Any, opacity_scale: float = 1.0) -> Any:
    import numpy as np

    alpha = (overlay_rgba[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity_scale)
    ov = overlay_rgba[:, :, :3].astype(np.float32)
    out = base_rgb.astype(np.float32) * (1.0 - alpha) + ov * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


_MODEL_FAMILY_LABELS = {
    "rf": "Random Forest",
    "lightgbm": "LightGBM",
    "deeplabv3plus": "DeepLabV3+",
    "xgboost": "XGBoost",
}

_CONFIG_SENSOR_LABELS = {
    "A": "SAR + Terreno",
    "B": "SAR + Óptico + Terreno",
    "S1_only": "Solo SAR S1",
    "S2_only": "Óptico S2 + Terreno",
}


def format_model_display_name(model_row: dict[str, Any]) -> str:
    """Return a clean human-readable model label, e.g. `Random Forest A (SAR + Terreno)`."""
    name = str(model_row.get("name") or "").strip()
    cfg = str(model_row.get("config") or "").strip()
    low = name.lower()
    if low == "s2_mndwi_terrain":
        return "Sentinel-2 Óptico (MNDWI + Terreno · Físico)"
    if low == "lightgbm_s1_only" or cfg == "S1_only":
        return "LightGBM (Solo SAR S1)"
    if cfg == "S2_only":
        for prefix, pretty in _MODEL_FAMILY_LABELS.items():
            if low.startswith(f"{prefix}_") or low == prefix:
                return f"{pretty} S2 (Óptico + Terreno)"
        return f"{name} (Óptico S2 + Terreno)"
    for prefix, pretty in _MODEL_FAMILY_LABELS.items():
        if low.startswith(f"{prefix}_") or low == prefix:
            sensor = _CONFIG_SENSOR_LABELS.get(cfg, cfg or "SAR")
            return f"{pretty} {cfg} ({sensor})".strip()
    if cfg:
        return f"{name} (Config {cfg})"
    return name or "Modelo de inundación"


def _fetch_esri_basemap_wgs84(
    west: float,
    south: float,
    east: float,
    north: float,
    width_px: int,
    height_px: int,
    *,
    timeout_s: float = 5.0,
) -> Any:
    """Fetch Esri World Imagery tiles and resample exactly from Web Mercator to WGS84 bounds.

    Returns a PIL RGB Image of `(width_px, height_px)`, or `None` if offline / tiles unavailable.
    """
    import io
    import math
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import requests
    from PIL import Image
    from scipy.ndimage import map_coordinates

    def _lon_to_tx(lon: Any, zoom: int) -> Any:
        return (lon + 180.0) / 360.0 * (2**zoom)

    def _lat_to_ty(lat: Any, zoom: int) -> Any:
        lat_rad = np.radians(np.clip(lat, -85.0511, 85.0511))
        return (1.0 - np.arcsinh(np.tan(lat_rad)) / math.pi) / 2.0 * (2**zoom)

    # Choose highest zoom that keeps tile count reasonable (higher cap for 300 DPI print maps)
    max_tiles = 64 if width_px > 1000 else 36
    max_z = 16 if width_px > 1000 else 15
    chosen_z = 11
    for z in range(max_z, 7, -1):
        x0 = math.floor(float(_lon_to_tx(west, z)))
        x1 = math.floor(float(_lon_to_tx(east, z)))
        y0 = math.floor(float(_lat_to_ty(north, z)))
        y1 = math.floor(float(_lat_to_ty(south, z)))
        n_tiles = (x1 - x0 + 1) * (y1 - y0 + 1)
        if n_tiles <= max_tiles:
            chosen_z = z
            if (x1 - x0 + 1) * 256 >= width_px * 0.85 or z <= 12:
                break

    n_max = (2**chosen_z) - 1
    x_min = max(0, math.floor(float(_lon_to_tx(west, chosen_z))))
    x_max = min(n_max, math.floor(float(_lon_to_tx(east, chosen_z))))
    y_min = max(0, math.floor(float(_lat_to_ty(north, chosen_z))))
    y_max = min(n_max, math.floor(float(_lat_to_ty(south, chosen_z))))
    if (x_max - x_min + 1) * (y_max - y_min + 1) > max(49, max_tiles + 16):
        return None

    tile_coords = [(x, y) for y in range(y_min, y_max + 1) for x in range(x_min, x_max + 1)]
    headers = {"User-Agent": "FloodMapperMVP/1.0 (https://github.com/Lalo901/floodPrediction)"}

    def _get_tile(xy: tuple[int, int]) -> tuple[int, int, np.ndarray | None]:
        tx, ty = xy
        url = (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            f"World_Imagery/MapServer/tile/{chosen_z}/{ty}/{tx}"
        )
        try:
            resp = requests.get(url, headers=headers, timeout=timeout_s)
            resp.raise_for_status()
            im = Image.open(io.BytesIO(resp.content)).convert("RGB")
            return tx, ty, np.asarray(im, dtype=np.uint8)
        except Exception:  # noqa: BLE001
            return tx, ty, None

    tiles_w = (x_max - x_min + 1) * 256
    tiles_h = (y_max - y_min + 1) * 256
    mosaic = np.full((tiles_h, tiles_w, 3), 226, dtype=np.uint8)
    ok_count = 0

    with ThreadPoolExecutor(max_workers=6) as pool:
        for tx, ty, arr in pool.map(_get_tile, tile_coords):
            if arr is not None and arr.shape == (256, 256, 3):
                ox = (tx - x_min) * 256
                oy = (ty - y_min) * 256
                mosaic[oy : oy + 256, ox : ox + 256] = arr
                ok_count += 1

    if ok_count < max(1, len(tile_coords) // 2):
        return None

    # Exact Web Mercator -> WGS84 bilinear resampling using pixel centers `(i + 0.5) / N`
    lons = west + (np.arange(width_px, dtype=np.float64) + 0.5) * (east - west) / width_px
    lats = north - (np.arange(height_px, dtype=np.float64) + 0.5) * (north - south) / height_px
    col_f = (_lon_to_tx(lons, chosen_z) - x_min) * 256.0 - 0.5
    row_f = (_lat_to_ty(lats, chosen_z) - y_min) * 256.0 - 0.5
    col_f = np.clip(col_f, 0.0, tiles_w - 1.001)
    row_f = np.clip(row_f, 0.0, tiles_h - 1.001)
    rr, cc = np.meshgrid(row_f, col_f, indexing="ij")

    out = np.empty((height_px, width_px, 3), dtype=np.uint8)
    for ch in range(3):
        sampled = map_coordinates(mosaic[:, :, ch].astype(np.float32), [rr, cc], order=1, mode="nearest")
        out[:, :, ch] = np.clip(sampled, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _draw_dashed_polyline(
    draw: Any,
    pts: list[tuple[float, float]],
    *,
    color: tuple[int, int, int],
    halo_color: tuple[int, int, int] = (255, 255, 255),
    width: int = 2,
    dash_px: float = 9.0,
    gap_px: float = 5.0,
) -> None:
    """Draw a crisp dashed polyline with subtle contrast halo so ROI edges pop over satellite imagery."""
    import math

    if len(pts) < 2:
        return
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-3:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        pos = 0.0
        while pos < seg_len:
            end = min(pos + dash_px, seg_len)
            sx, sy = x0 + ux * pos, y0 + uy * pos
            ex, ey = x0 + ux * end, y0 + uy * end
            draw.line([(sx, sy), (ex, ey)], fill=halo_color, width=width + 2)
            draw.line([(sx, sy), (ex, ey)], fill=color, width=width)
            pos += dash_px + gap_px


def _extract_roi_outline_wgs84(sc: Any, valid_mask: Any) -> list[list[tuple[float, float]]]:
    """Return exterior ring(s) of the ROI in WGS84 `(lon, lat)` coordinates."""
    import numpy as np
    from rasterio.features import shapes
    from rasterio.transform import from_bounds
    from shapely.geometry import shape as shapely_shape
    from shapely.ops import unary_union

    poly_gj = getattr(sc, "polygon_geojson", None)
    rings: list[list[tuple[float, float]]] = []
    if isinstance(poly_gj, dict) and poly_gj.get("type"):
        try:
            geom = shapely_shape(poly_gj)
            geoms = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
            for g in geoms:
                if hasattr(g, "exterior"):
                    rings.append([(float(x), float(y)) for x, y in g.exterior.coords])
        except Exception:  # noqa: BLE001
            rings = []
    if rings:
        return rings

    # Fallback: trace exterior contour of valid_mask in WGS84 bounds
    west, south, east, north = sc.bounds_wgs84
    h, w = valid_mask.shape
    tf = from_bounds(west, south, east, north, w, h)
    try:
        polys = [
            shapely_shape(g)
            for g, v in shapes(valid_mask.astype(np.uint8), mask=valid_mask.astype(bool), transform=tf)
            if v == 1
        ]
        if polys:
            merged = unary_union(polys).simplify((east - west) * 0.004, preserve_topology=True)
            geoms = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
            for g in geoms:
                if hasattr(g, "exterior"):
                    rings.append([(float(x), float(y)) for x, y in g.exterior.coords])
    except Exception:  # noqa: BLE001
        rings = []

    if not rings:
        rings.append([(west, south), (east, south), (east, north), (west, north), (west, south)])
    return rings


def _compute_scale_bar(west: float, east: float, lat_center: float, map_width_px: int) -> tuple[float, str]:
    """Return exact `(bar_fraction_of_map_width, label)` for a cartographic scale bar without silent clamping."""
    import math

    total_m = max(10.0, (east - west) * 111_320.0 * max(0.15, math.cos(math.radians(lat_center))))
    target_m = total_m * 0.18
    candidates = [50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000, 25000, 50000]
    in_range = [c for c in candidates if 0.08 * total_m <= c <= 0.24 * total_m]
    if in_range:
        chosen = min(in_range, key=lambda c: abs(c - target_m))
        frac = chosen / total_m
    else:
        chosen = min(candidates, key=lambda c: abs(c - target_m))
        frac = max(0.06, min(0.28, chosen / total_m))
    label = f"{chosen / 1000:g} km" if chosen >= 1000 else f"{chosen} m"
    _ = map_width_px
    return float(frac), label


def _nice_graticule_ticks(vmin: float, vmax: float, target_n: int = 4) -> tuple[list[float], float]:
    """Compute clean sexagesimal (arc-second / arc-minute / degree) Lat/Lon graticule ticks strictly inside `(vmin, vmax)`."""
    import math

    span_deg = max(vmax - vmin, 1e-6)
    span_sec = span_deg * 3600.0
    raw_step_sec = span_sec / max(target_n + 0.5, 2.0)
    nice_steps_sec = [
        5, 10, 15, 30,
        60, 120, 300, 600, 900, 1800,
        3600, 7200, 18000, 36000,
    ]
    step_sec = min(nice_steps_sec, key=lambda s: abs(s - raw_step_sec))
    margin_sec = span_sec * 0.065
    start_idx = math.ceil((vmin * 3600.0 + margin_sec) / step_sec)
    end_idx = math.floor((vmax * 3600.0 - margin_sec) / step_sec)
    ticks = [round((i * step_sec) / 3600.0, 8) for i in range(start_idx, end_idx + 1)]
    if len(ticks) < 2:
        step_sec = max(5, round(span_sec / 3.5))
        ticks = [round(vmin + span_deg * f, 8) for f in (0.2, 0.5, 0.8)]
    elif len(ticks) > 5:
        stride = math.ceil(len(ticks) / 4)
        ticks = ticks[::stride]
        step_sec = step_sec * stride
    return ticks, step_sec / 3600.0


def _format_coord_label(val: float, *, is_lat: bool, step: float) -> str:
    """Format geographic coordinate in standard Spanish sexagesimal notation (e.g. `14°14'S`, `65°15'O`, or `14°14'30"S`)."""
    hemi = ("N" if val >= 0 else "S") if is_lat else ("E" if val >= 0 else "O")
    total_sec = round(abs(val) * 3600.0)
    deg, rem = divmod(total_sec, 3600)
    mins, secs = divmod(rem, 60)
    step_sec = step * 3600.0
    if step_sec >= 3599.5 and mins == 0 and secs == 0:
        return f"{deg}°{hemi}"
    if step_sec >= 59.5 and secs == 0:
        return f"{deg}°{mins:02d}'{hemi}"
    return f"{deg}°{mins:02d}'{secs:02d}\"{hemi}"


def _render_north_arrow_badge(size_px: int, dpi: int) -> Any:
    """Render a crisp translucent cartographic North rose badge (PIL RGBA) placed INSIDE the map frame."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches
    from PIL import Image

    fig = plt.figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi, facecolor="none")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Translucent circular backing with slate rim for instant readability over satellite or light maps
    ax.add_patch(
        patches.Circle((0.50, 0.50), 0.45, facecolor=(1.0, 1.0, 1.0, 0.86), edgecolor="#1E293B", lw=1.2)
    )
    ax.add_patch(
        patches.Circle((0.50, 0.50), 0.39, facecolor="none", edgecolor="#94A3B8", lw=0.6)
    )
    # Classic split cartographic North arrow (left dark navy, right white)
    left_half = patches.Polygon([(0.50, 0.84), (0.35, 0.35), (0.50, 0.44)], closed=True, facecolor="#0F172A", edgecolor="#0F172A", lw=0.7)
    right_half = patches.Polygon([(0.50, 0.84), (0.65, 0.35), (0.50, 0.44)], closed=True, facecolor="#FFFFFF", edgecolor="#0F172A", lw=0.7)
    ax.add_patch(left_half)
    ax.add_patch(right_half)
    ax.text(0.50, 0.21, "N", color="#0F172A", fontsize=8.8, fontweight="bold", ha="center", va="center")

    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=dpi, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA").resize((size_px, size_px), Image.Resampling.LANCZOS)


def _render_graticule_collar_png(
    out_path: Any,
    *,
    frame_w: int,
    frame_h: int,
    collar_l: int,
    collar_t: int,
    out_w: int,
    out_h: int,
    fw: float,
    fs: float,
    fe: float,
    fn: float,
    lon_ticks: list[float],
    lon_step: float,
    lat_ticks: list[float],
    lat_step: float,
    dpi: int,
) -> None:
    """Render crisp white cartographic coordinate collar with Lat/Lon ticks and labels on all 4 edges."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches

    fig = plt.figure(figsize=(frame_w / dpi, frame_h / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
    ax.set_xlim(0, frame_w)
    ax.set_ylim(frame_h, 0)  # top-down pixel coordinates matching PIL sheet exactly
    ax.axis("off")

    scale = dpi / 150.0
    tick_len = 5.5 * scale
    x_left = float(collar_l)
    x_right = float(collar_l + out_w)
    y_top = float(collar_t)
    y_bot = float(collar_t + out_h)

    # Outer subtle collar frame + crisp inner map neatline frame
    ax.add_patch(
        patches.Rectangle((0.5, 0.5), frame_w - 1.0, frame_h - 1.0, fill=False, edgecolor="#CBD5E1", lw=0.8)
    )
    ax.add_patch(
        patches.Rectangle((x_left - 1.0, y_top - 1.0), out_w + 2.0, out_h + 2.0, fill=False, edgecolor="#334155", lw=1.2)
    )

    for lon in lon_ticks:
        px = x_left + (lon - fw) / max(fe - fw, 1e-9) * out_w
        lbl = _format_coord_label(lon, is_lat=False, step=lon_step)
        ax.plot([px, px], [y_top - tick_len, y_top], color="#334155", lw=0.9)
        ax.plot([px, px], [y_bot, y_bot + tick_len], color="#334155", lw=0.9)
        ax.text(px, y_top - tick_len - 2.5 * scale, lbl, color="#1E293B", fontsize=6.4, ha="center", va="bottom")
        ax.text(px, y_bot + tick_len + 2.5 * scale, lbl, color="#1E293B", fontsize=6.4, ha="center", va="top")

    for lat in lat_ticks:
        py = y_top + (fn - lat) / max(fn - fs, 1e-9) * out_h
        lbl = _format_coord_label(lat, is_lat=True, step=lat_step)
        ax.plot([x_left - tick_len, x_left], [py, py], color="#334155", lw=0.9)
        ax.plot([x_right, x_right + tick_len], [py, py], color="#334155", lw=0.9)
        ax.text(x_left - tick_len - 3.0 * scale, py, lbl, color="#1E293B", fontsize=6.4, ha="right", va="center")

    fig.savefig(out_path, dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)


def _render_geopdf_header_png(
    out_path: Any,
    *,
    width_px: int,
    height_px: int,
    title: str,
    subtitle: str,
    dpi: int = 300,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches

    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle top-frame border and left accent bar
    ax.add_patch(patches.Rectangle((0.0, 0.0), 0.008, 1.0, facecolor="#0284C7", edgecolor="none"))
    ax.add_patch(patches.Rectangle((0.001, 0.01), 0.998, 0.98, fill=False, edgecolor="#CBD5E1", lw=1.0))

    title_size = 12.0 if len(title) <= 64 else (10.3 if len(title) <= 84 else 9.0)
    ax.text(0.022, 0.66, title, color="#0F172A", fontsize=title_size, fontweight="bold", va="center")
    ax.text(0.022, 0.27, subtitle, color="#334155", fontsize=8.3, va="center")

    # Clean right cartographic badge (no internal standards jargon)
    ax.text(0.982, 0.68, "FLOOD MAPPER", color="#0369A1", fontsize=7.6, fontweight="bold", ha="right", va="center")
    ax.text(0.982, 0.30, f"MAPA TEMÁTICO · {dpi} DPI", color="#64748B", fontsize=6.6, ha="right", va="center")

    fig.savefig(out_path, dpi=dpi, facecolor="#F8FAFC")
    plt.close(fig)


def _blend_swatch_hex(
    fg_rgb: tuple[int, int, int],
    alpha_eff: float,
    bg_rgb: tuple[int, int, int],
) -> str:
    """Return hex color matching an alpha-composited map layer over its background tone."""
    a = max(0.0, min(1.0, float(alpha_eff)))
    r = round(fg_rgb[0] * a + bg_rgb[0] * (1.0 - a))
    g = round(fg_rgb[1] * a + bg_rgb[1] * (1.0 - a))
    b = round(fg_rgb[2] * a + bg_rgb[2] * (1.0 - a))
    return f"#{r:02X}{g:02X}{b:02X}"


def _fetch_esri_locator_wgs84(
    lat_c: float,
    lon_c: float,
    span_lon: float,
    span_lat: float,
    width_px: int,
    height_px: int,
    *,
    timeout_s: float = 4.5,
) -> tuple[Any, tuple[float, float, float, float]]:
    """Fetch a compact regional Esri World_Topo_Map locator inset around `(lat_c, lon_c)`.

    Returns `(PIL_RGB_image_or_None, (west, south, east, north))`. Fails gracefully offline.
    """
    import io
    import math
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import requests
    from PIL import Image
    from scipy.ndimage import map_coordinates

    west = max(-179.5, lon_c - span_lon / 2.0)
    east = min(179.5, lon_c + span_lon / 2.0)
    south = max(-80.0, lat_c - span_lat / 2.0)
    north = min(80.0, lat_c + span_lat / 2.0)
    loc_bounds = (west, south, east, north)

    def _lon_to_tx(lo: Any, z: int) -> Any:
        return (lo + 180.0) / 360.0 * (2**z)

    def _lat_to_ty(la: Any, z: int) -> Any:
        rad = np.radians(np.clip(la, -85.0511, 85.0511))
        return (1.0 - np.arcsinh(np.tan(rad)) / math.pi) / 2.0 * (2**z)

    chosen_z = 5
    for z in (7, 6, 5, 4):
        x0 = math.floor(float(_lon_to_tx(west, z)))
        x1 = math.floor(float(_lon_to_tx(east, z)))
        y0 = math.floor(float(_lat_to_ty(north, z)))
        y1 = math.floor(float(_lat_to_ty(south, z)))
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= 9:
            chosen_z = z
            break

    n_max = (2**chosen_z) - 1
    x_min = max(0, math.floor(float(_lon_to_tx(west, chosen_z))))
    x_max = min(n_max, math.floor(float(_lon_to_tx(east, chosen_z))))
    y_min = max(0, math.floor(float(_lat_to_ty(north, chosen_z))))
    y_max = min(n_max, math.floor(float(_lat_to_ty(south, chosen_z))))
    tile_coords = [(x, y) for y in range(y_min, y_max + 1) for x in range(x_min, x_max + 1)]
    headers = {"User-Agent": "FloodMapperMVP/1.0 (https://github.com/Lalo901/floodPrediction)"}

    def _get_tile(xy: tuple[int, int]) -> tuple[int, int, np.ndarray | None]:
        tx, ty = xy
        url = (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            f"World_Topo_Map/MapServer/tile/{chosen_z}/{ty}/{tx}"
        )
        try:
            resp = requests.get(url, headers=headers, timeout=timeout_s)
            resp.raise_for_status()
            return tx, ty, np.asarray(Image.open(io.BytesIO(resp.content)).convert("RGB"), dtype=np.uint8)
        except Exception:  # noqa: BLE001
            return tx, ty, None

    tiles_w = (x_max - x_min + 1) * 256
    tiles_h = (y_max - y_min + 1) * 256
    mosaic = np.full((tiles_h, tiles_w, 3), 232, dtype=np.uint8)
    ok_count = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for tx, ty, arr in pool.map(_get_tile, tile_coords):
            if arr is not None and arr.shape == (256, 256, 3):
                ox = (tx - x_min) * 256
                oy = (ty - y_min) * 256
                mosaic[oy : oy + 256, ox : ox + 256] = arr
                ok_count += 1
    if ok_count < max(1, len(tile_coords) // 2):
        return None, loc_bounds

    lons = west + (np.arange(width_px, dtype=np.float64) + 0.5) * (east - west) / width_px
    lats = north - (np.arange(height_px, dtype=np.float64) + 0.5) * (north - south) / height_px
    col_f = np.clip((_lon_to_tx(lons, chosen_z) - x_min) * 256.0 - 0.5, 0.0, tiles_w - 1.001)
    row_f = np.clip((_lat_to_ty(lats, chosen_z) - y_min) * 256.0 - 0.5, 0.0, tiles_h - 1.001)
    rr, cc = np.meshgrid(row_f, col_f, indexing="ij")
    out = np.empty((height_px, width_px, 3), dtype=np.uint8)
    for ch in range(3):
        sampled = map_coordinates(mosaic[:, :, ch].astype(np.float32), [rr, cc], order=1, mode="nearest")
        out[:, :, ch] = np.clip(sampled, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB"), loc_bounds


def _render_hotspot_numbers_png(
    out_path: Any,
    *,
    hotspots: list[dict[str, Any]],
    fw: float,
    fs: float,
    fe: float,
    fn: float,
    out_w: int,
    out_h: int,
    dpi: int,
) -> None:
    """Render crisp centered bold white digits `1..5` inside each numbered water-body marker."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(out_w / dpi, out_h / dpi), dpi=dpi, facecolor="none")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(fw, fe)
    ax.set_ylim(fs, fn)
    ax.axis("off")

    for rank, hs in enumerate(hotspots[:5], start=1):
        ax.text(
            float(hs["lon"]),
            float(hs["lat"]),
            str(rank),
            color="#FFFFFF",
            fontsize=5.4,
            fontweight="bold",
            ha="center",
            va="center",
        )
    fig.savefig(out_path, format="PNG", dpi=dpi, transparent=True)
    plt.close(fig)


def _load_model_bolivia_reference(model_row: dict[str, Any]) -> dict[str, Any] | None:
    """Load Bolivia OOD (15 chips) reference metrics for the active model from `data/metrics_<name>.json`
    with clean fallback to SQLite `model_row` fields (`bolivia_iou`, `bolivia_f1`)."""
    from contextlib import suppress

    from core.db import PROJECT_ROOT

    m_name = str(model_row.get("name") or "").strip()
    if m_name:
        metrics_json = PROJECT_ROOT / "data" / f"metrics_{m_name}.json"
        if metrics_json.is_file():
            with suppress(OSError, ValueError, json.JSONDecodeError):
                raw = json.loads(metrics_json.read_text(encoding="utf-8"))
                bol = raw.get("bolivia")
                if isinstance(bol, dict) and bol.get("iou") is not None:
                    return bol
    if model_row.get("bolivia_iou") is not None:
        return {
            "iou": float(model_row["bolivia_iou"]),
            "f1": float(model_row["bolivia_f1"]) if model_row.get("bolivia_f1") is not None else None,
            "precision": None,
            "recall": None,
            "tp": None,
            "fp": None,
            "fn": None,
            "tn": None,
        }
    return None


def _fmt_int_es(val: float | None) -> str:
    if val is None:
        return "N/D"
    return f"{round(val):,}".replace(",", ".")


def _fmt_num_es(val: float | None, dec: int = 3) -> str:
    if val is None:
        return "N/D"
    return f"{float(val):.{dec}f}".replace(".", ",")


def _fmt_es(val: float | None, dec: int = 1) -> str:
    if val is None:
        return "N/D"
    return f"{float(val):,.{dec}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _render_nodata_badge(width_px: int, height_px: int, dpi: int, text: str = "Sin datos S1") -> Any:
    """Render a crisp translucent 'Sin datos S1' label badge for partial-swath footprints."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches
    from PIL import Image

    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="none")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        patches.FancyBboxPatch(
            (0.04, 0.14),
            0.92,
            0.72,
            boxstyle="round,pad=0.03,rounding_size=0.14",
            facecolor=(1.0, 1.0, 1.0, 0.86),
            edgecolor="#475569",
            linewidth=0.9,
        )
    )
    ax.text(0.50, 0.50, text, color="#1E293B", fontsize=6.9, fontweight="bold", ha="center", va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="PNG", dpi=dpi, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA").resize((width_px, height_px), Image.Resampling.LANCZOS)


def _render_geopdf_footer_png(
    out_path: Any,
    *,
    width_px: int,
    height_px: int,
    map_width_px: int,
    roi_bounds_wgs84: tuple[float, float, float, float],
    frame_bounds_wgs84: tuple[float, float, float, float],
    has_basemap: bool,
    opacity_pct: int,
    dpi: int = 300,
    utm_crs: str = "UTM",
    utm_zone: str = "",
    pixel_res_m: float = 10.0,
    sources_text: str = "Sentinel-1 GRD · Sentinel-2 L1C",
    author: str = "Flood Mapper MVP",
    elaborated_date: str | None = None,
) -> None:
    from datetime import date

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches

    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0.001, 0.02), 0.998, 0.96, fill=False, edgecolor="#CBD5E1", lw=0.9))

    _ = roi_bounds_wgs84, utm_crs, utm_zone
    fw, fs, fe, fn = frame_bounds_wgs84
    elab_str = elaborated_date or date.today().isoformat()

    ax.text(
        0.018,
        0.79,
        f"CRS: EPSG:4326 (WGS 84)  |  Resolución: ~{pixel_res_m:.0f} m/px  |  Opacidad: {opacity_pct}%  |  {dpi} DPI",
        color="#0F172A",
        fontsize=5.95,
        fontweight="bold",
        va="center",
    )
    base_part = "Base Esri World Imagery (fecha ≠ evento)" if has_basemap else "Base cartográfica neutra"
    ax.text(
        0.018,
        0.49,
        f"Fuentes: {sources_text} · {base_part}",
        color="#334155",
        fontsize=5.55,
        va="center",
    )
    ax.text(
        0.018,
        0.20,
        f"Autor: {author}  |  Elaborado: {elab_str}  |  Apoyo a la decisión; no reemplaza la verificación en terreno.",
        color="#475569",
        fontsize=5.35,
        va="center",
    )

    # Exact graphic scale bar proportional to actual map viewport width (accounting for collar width)
    lat_mid = 0.5 * (fs + fn)
    bar_frac_map, bar_lbl = _compute_scale_bar(fw, fe, lat_mid, map_width_px)
    bar_frac_footer = bar_frac_map * (float(map_width_px) / max(float(width_px), 1.0))
    x1 = 0.978
    x0 = max(0.77, x1 - bar_frac_footer)
    xm = 0.5 * (x0 + x1)
    ax.add_patch(patches.Rectangle((x0, 0.36), xm - x0, 0.19, facecolor="#0F172A", edgecolor="#0F172A", lw=0.8))
    ax.add_patch(patches.Rectangle((xm, 0.36), x1 - xm, 0.19, facecolor="#FFFFFF", edgecolor="#0F172A", lw=0.8))
    ax.text(x0, 0.74, "0", color="#0F172A", fontsize=6.0, ha="left", va="center")
    ax.text(x1, 0.74, bar_lbl, color="#0F172A", fontsize=6.0, fontweight="bold", ha="right", va="center")

    fig.savefig(out_path, dpi=dpi, facecolor="#F8FAFC")
    plt.close(fig)


def _render_geopdf_legend_png(
    out_path: Any,
    *,
    width_px: int,
    height_px: int,
    legend_entries: list[dict[str, Any]],
    res: dict[str, Any],
    dpi: int = 300,
    extra_kpis: list[str] | None = None,
    is_partial_footprint: bool = False,
    pixel_res_m: float = 10.0,
    include_locator: bool = True,
) -> None:
    import math

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import patches
    from matplotlib.colors import LinearSegmentedColormap

    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0.002, 0.002), 0.996, 0.996, fill=False, edgecolor="#CBD5E1", lw=1.0))

    ax.text(0.055, 0.976, "REFERENCIAS", color="#0F172A", fontsize=8.6, fontweight="bold", va="top")
    ax.plot([0.055, 0.945], [0.948, 0.948], color="#CBD5E1", lw=0.9)

    sc = res["scene"]
    summary = res["summary"]
    conf = summary["confidence"]
    live_m = res.get("live_metrics")
    bol_ref = _load_model_bolivia_reference(res["model_row"]) if live_m is not None else None

    valid_area_ha = float(summary.get("valid_area_ha", summary["aoi_ha"]))
    bbox_ha = float(summary.get("bbox_ha", summary["aoi_ha"]))
    valid_pct = float(summary.get("valid_pixel_pct", 100.0))
    m_thr = res["model_row"].get("threshold")
    thr_lbl = _fmt_num_es(float(m_thr), 2) if m_thr is not None else "0,50"

    kpi_lines = [
        f"Agua detectada (P ≥ {thr_lbl} · no perm.): {_fmt_es(summary['flooded_ha'])} ha ({_fmt_es(summary['flooded_pct_of_valid'])}%)",
        f"  └ Subconjunto P ≥ 0,80: {_fmt_es(conf['high_conf_ha'])} ha ({_fmt_es(conf['high_conf_pct'])}% del agua)",
        f"Agua permanente descontada: {_fmt_es(summary['perm_water_ha'])} ha",
        f"Cuerpos de agua (MMU ≥ 0,10 ha): {_fmt_int_es(summary['flood_polygon_count'])}",
    ]
    hotspots = summary.get("hotspots") or []
    if hotspots:
        hs_txt = " · ".join(f"{i}) {_fmt_es(h['area_ha'])}" for i, h in enumerate(hotspots[:5], start=1))
        kpi_lines.append(f"Top 1–5 (ha): {hs_txt}")
    if is_partial_footprint:
        kpi_lines.append(
            f"Área válida: {_fmt_es(valid_area_ha)} ha ({_fmt_es(valid_pct)}% de {_fmt_es(bbox_ha)} ha)"
        )
    else:
        kpi_lines.append(f"Área analizada: {_fmt_es(valid_area_ha)} ha")
    if extra_kpis:
        kpi_lines.extend(extra_kpis)

    # Reserve exact vertical layout zones for REFERENCIAS, LOCALIZACIÓN inset, RESUMEN, VALIDACIÓN (demo), and NOTAS
    has_demo_val = live_m is not None
    y_note_top = 0.084
    if has_demo_val:
        val_block_h = 0.276
        y_val_top = y_note_top + val_block_h
        kpi_block_h = 0.036 + 0.0245 * len(kpi_lines)
        y_kpi_top = min(0.585, y_val_top + kpi_block_h + 0.014)
    else:
        y_val_top = y_note_top
        kpi_block_h = 0.044 + 0.028 * len(kpi_lines)
        y_kpi_top = min(0.40, max(0.28, y_note_top + kpi_block_h + 0.016))

    # Draw compact legend entries from top down so unused gap opens cleanly for the locator inset map
    avail_leg_h = max(0.18, 0.928 - (y_kpi_top + 0.020))
    step = min(0.0305 if has_demo_val else 0.038, avail_leg_h / max(len(legend_entries), 1))
    lbl_fs = 6.35 if (has_demo_val or len(legend_entries) > 7) else 6.8
    y = 0.924

    for item in legend_entries:
        kind = item["kind"]
        label = item["label"]
        if kind == "box":
            rect = patches.Rectangle(
                (0.055, y - 0.011),
                0.088,
                0.017,
                facecolor=item["color"],
                edgecolor=item.get("edge", "#475569"),
                linewidth=item.get("lw", 0.9),
                linestyle=item.get("ls", "-"),
                hatch=item.get("hatch"),
            )
            ax.add_patch(rect)
            ax.text(0.164, y - 0.0025, label, color="#1E293B", fontsize=lbl_fs, va="center")
        elif kind == "chip_frame":
            # Slate backing + crisp inner white rectangle so the white chip border is unmistakably visible
            ax.add_patch(
                patches.Rectangle((0.055, y - 0.011), 0.088, 0.017, facecolor="#475569", edgecolor="#475569", lw=0.6)
            )
            ax.add_patch(
                patches.Rectangle((0.061, y - 0.0085), 0.076, 0.012, fill=False, edgecolor="#FFFFFF", lw=1.0)
            )
            ax.text(0.164, y - 0.0025, label, color="#1E293B", fontsize=lbl_fs, va="center")
        elif kind == "circle":
            diam_x = 0.028
            diam_y = diam_x * (width_px / max(height_px, 1))
            circ = patches.Ellipse(
                (0.099, y - 0.0025),
                width=diam_x,
                height=diam_y,
                facecolor=item["color"],
                edgecolor="#0F172A",
                linewidth=0.85,
            )
            ax.add_patch(circ)
            ax.text(0.099, y - 0.0025, "1", color="#FFFFFF", fontsize=4.8, fontweight="bold", ha="center", va="center")
            ax.text(0.164, y - 0.0025, label, color="#1E293B", fontsize=lbl_fs, va="center")
        elif kind == "gradient":
            cmap = LinearSegmentedColormap.from_list("r", item["colors"])
            grad = np.linspace(0, 1, 64).reshape(1, -1)
            ax.imshow(grad, aspect="auto", cmap=cmap, extent=[0.055, 0.143, y - 0.011, y + 0.006], zorder=3)
            ax.add_patch(
                patches.Rectangle((0.055, y - 0.011), 0.088, 0.017, fill=False, edgecolor="#475569", lw=0.7, zorder=4)
            )
            ax.text(0.164, y - 0.0025, label, color="#1E293B", fontsize=lbl_fs - 0.1, va="center")
        y -= step

    # --- Regional Locator Inset Map (`LOCALIZACIÓN`) filling the open space cleanly ---
    y_leg_bottom = y + step - 0.014
    gap_for_loc = y_leg_bottom - (y_kpi_top + 0.020)
    if gap_for_loc >= 0.105:
        loc_h = min(0.20, gap_for_loc - 0.014)
        loc_y0 = y_kpi_top + 0.022 + max(0.0, (gap_for_loc - 0.014 - loc_h) * 0.5)
        loc_y1 = loc_y0 + loc_h
        loc_x0, loc_x1 = 0.055, 0.945
        box_w_px = max(80, round((loc_x1 - loc_x0) * width_px))
        box_h_px = max(50, round((loc_y1 - loc_y0) * height_px))

        rw, rs, re_, rn = sc.bounds_wgs84
        lat_c = 0.5 * (rs + rn)
        lon_c = 0.5 * (rw + re_)
        cos_lat = max(0.25, math.cos(math.radians(lat_c)))
        loc_aspect = box_w_px / max(box_h_px, 1)
        span_lat = max(2.2, (rn - rs) * 42.0)
        span_lon = min(14.0, (span_lat * loc_aspect) / cos_lat)
        loc_img, (lw, ls_, le, ln) = (
            _fetch_esri_locator_wgs84(lat_c, lon_c, span_lon, span_lat, box_w_px, box_h_px)
            if include_locator
            else (None, (lon_c - span_lon / 2, lat_c - span_lat / 2, lon_c + span_lon / 2, lat_c + span_lat / 2))
        )

        if loc_img is not None:
            ax.imshow(np.asarray(loc_img), aspect="auto", extent=[loc_x0, loc_x1, loc_y0, loc_y1], zorder=2)
        else:
            ax.add_patch(
                patches.Rectangle((loc_x0, loc_y0), loc_x1 - loc_x0, loc_y1 - loc_y0, facecolor="#E2E8F0", edgecolor="none", zorder=2)
            )
            # Subtle regional crosshair grid when offline
            for frac in (0.25, 0.5, 0.75):
                ax.plot([loc_x0 + (loc_x1 - loc_x0) * frac] * 2, [loc_y0, loc_y1], color="#CBD5E1", lw=0.6, zorder=2.5)
                ax.plot([loc_x0, loc_x1], [loc_y0 + (loc_y1 - loc_y0) * frac] * 2, color="#CBD5E1", lw=0.6, zorder=2.5)

        # Red AOI indicator centered on the scene inside the regional inset
        cx = loc_x0 + (lon_c - lw) / max(le - lw, 1e-6) * (loc_x1 - loc_x0)
        cy = loc_y0 + (lat_c - ls_) / max(ln - ls_, 1e-6) * (loc_y1 - loc_y0)
        mw = max(0.030, (re_ - rw) / max(le - lw, 1e-6) * (loc_x1 - loc_x0))
        mh = max(0.018, (rn - rs) / max(ln - ls_, 1e-6) * (loc_y1 - loc_y0))
        ax.add_patch(
            patches.Rectangle(
                (cx - mw / 2, cy - mh / 2),
                mw,
                mh,
                facecolor=(0.86, 0.15, 0.15, 0.25),
                edgecolor="#DC2626",
                lw=1.4,
                zorder=4,
            )
        )
        ax.plot([cx], [cy], marker="o", markersize=2.6, color="#DC2626", zorder=5)
        ax.add_patch(
            patches.Rectangle((loc_x0, loc_y0), loc_x1 - loc_x0, loc_y1 - loc_y0, fill=False, edgecolor="#64748B", lw=0.8, zorder=6)
        )
        # Compact title pill & regional width label
        ax.text(
            loc_x0 + 0.016,
            loc_y1 - 0.008,
            "LOCALIZACIÓN",
            color="#0F172A",
            fontsize=5.3,
            fontweight="bold",
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": (1, 1, 1, 0.85), "edgecolor": "#94A3B8", "lw": 0.5},
            zorder=7,
        )
        span_km = round((le - lw) * 111.32 * cos_lat / 10.0) * 10
        ax.text(
            loc_x1 - 0.014,
            loc_y0 + 0.006,
            f"ancho ≈ {span_km:,} km".replace(",", "."),
            color="#1E293B",
            fontsize=5.0,
            va="bottom",
            ha="right",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": (1, 1, 1, 0.82), "edgecolor": "none"},
            zorder=7,
        )

    # --- Operational KPI summary block ---
    ax.plot([0.055, 0.945], [y_kpi_top + 0.008, y_kpi_top + 0.008], color="#CBD5E1", lw=0.9)
    ax.text(
        0.055,
        y_kpi_top - 0.003,
        "RESUMEN MÉTRICO",
        color="#0369A1",
        fontsize=7.35,
        fontweight="bold",
        va="top",
    )

    yk = y_kpi_top - 0.025
    kpi_bottom = (y_val_top + 0.012) if has_demo_val else (y_note_top + 0.010)
    kpi_step = min(0.0245, max(0.019, (yk - kpi_bottom) / max(len(kpi_lines), 1)))
    kpi_fs = 6.15 if has_demo_val else 6.55
    for line in kpi_lines:
        color_ln = "#475569" if line.startswith("  └") else "#334155"
        ax.text(0.055, yk, line, color=color_ln, fontsize=kpi_fs, va="top")
        yk -= kpi_step

    # --- Compact Validation block (ONLY in demo mode when ground-truth `live_metrics` exists) ---
    if has_demo_val:
        ax.plot([0.055, 0.945], [y_val_top + 0.006, y_val_top + 0.006], color="#CBD5E1", lw=0.9)
        ax.text(
            0.055,
            y_val_top - 0.005,
            "VALIDACIÓN (MODO DEMOSTRACIÓN)",
            color="#0369A1",
            fontsize=7.3,
            fontweight="bold",
            va="top",
        )

        # Table header bar
        y_hdr = y_val_top - 0.029
        ax.add_patch(
            patches.Rectangle((0.055, y_hdr - 0.021), 0.890, 0.023, facecolor="#E2E8F0", edgecolor="#CBD5E1", lw=0.6)
        )
        chip_col_lbl = f"Este chip ({sc.scene_id[:15]})"
        ax.text(0.068, y_hdr - 0.010, "Métrica", color="#0F172A", fontsize=5.95, fontweight="bold", va="center")
        ax.text(0.635, y_hdr - 0.010, chip_col_lbl, color="#0F172A", fontsize=5.8, fontweight="bold", ha="right", va="center")
        ax.text(0.935, y_hdr - 0.010, "Bolivia (15 chips)", color="#0F172A", fontsize=5.8, fontweight="bold", ha="right", va="center")

        rows = [
            ("IoU agua", _fmt_num_es(live_m.get("iou")), _fmt_num_es(bol_ref.get("iou") if bol_ref else None)),
            ("Precisión", _fmt_num_es(live_m.get("precision")), _fmt_num_es(bol_ref.get("precision") if bol_ref else None)),
            ("Recall", _fmt_num_es(live_m.get("recall")), _fmt_num_es(bol_ref.get("recall") if bol_ref else None)),
            ("F1", _fmt_num_es(live_m.get("f1")), _fmt_num_es(bol_ref.get("f1") if bol_ref else None)),
        ]
        yt = y_hdr - 0.033
        row_h = 0.021
        for idx, (m_lbl, v_chip, v_bol) in enumerate(rows):
            if idx % 2 == 1:
                ax.add_patch(patches.Rectangle((0.055, yt - 0.010), 0.890, row_h, facecolor="#F1F5F9", edgecolor="none"))
            fw_row = "bold" if m_lbl in ("IoU agua", "Recall") else "normal"
            ax.text(0.068, yt, m_lbl, color="#1E293B", fontsize=6.0, fontweight=fw_row, va="center")
            ax.text(0.635, yt, v_chip, color="#0F172A", fontsize=6.0, fontweight=fw_row, ha="right", va="center")
            ax.text(0.935, yt, v_bol, color="#334155", fontsize=6.0, fontweight=fw_row, ha="right", va="center")
            yt -= row_h

        # Compact confusion counts (TP / FP / FN / TN)
        chip_cm = (
            f"TP/FP/FN/TN chip: {_fmt_int_es(live_m.get('tp'))} / {_fmt_int_es(live_m.get('fp'))} / "
            f"{_fmt_int_es(live_m.get('fn'))} / {_fmt_int_es(live_m.get('tn'))}"
        )
        ax.text(0.055, yt - 0.004, chip_cm, color="#334155", fontsize=5.55, va="top")
        yt -= 0.0195
        if bol_ref and bol_ref.get("tp") is not None:
            bol_cm = (
                f"Bolivia (15 chips): {_fmt_int_es(bol_ref.get('tp'))} / {_fmt_int_es(bol_ref.get('fp'))} / "
                f"{_fmt_int_es(bol_ref.get('fn'))} / {_fmt_int_es(bol_ref.get('tn'))}"
            )
            ax.text(0.055, yt - 0.002, bol_cm, color="#475569", fontsize=5.55, va="top")
            yt -= 0.0215

        # Explicit 2-line validation footnotes (zero wrap overlap)
        ref_px = live_m.get("valid_pixels")
        mapped_px = summary.get("valid_pixels") or int(np.count_nonzero(res["valid_mask"]))
        note_ref = (
            f"Contra etiqueta manual (LabelHand), ~{pixel_res_m:.0f} m/px.\n"
            f"{_fmt_int_es(ref_px)} px con referencia de {_fmt_int_es(mapped_px)} mapeados."
        )
        rec_v = float(live_m.get("recall") or 0.0)
        prec_v = float(live_m.get("precision") or 0.0)
        if rec_v < prec_v:
            note_bias = (
                "Recall < Precisión: tiende a omitir agua (p. ej. bajo\n"
                "vegetación); sin detección ≠ zona segura."
            )
        else:
            note_bias = (
                "Evaluación sobre píxeles válidos (ignorando -1);\n"
                "sin agua detectada ≠ zona segura."
            )
        ax.text(0.055, yt - 0.004, note_ref, color="#475569", fontsize=5.4, va="top", linespacing=1.26)
        ax.text(0.055, yt - 0.043, note_bias, color="#92400E", fontsize=5.4, fontweight="bold", va="top", linespacing=1.26)

    # --- Source-aware methodological limits footer ---
    ax.plot([0.055, 0.945], [y_note_top - 0.005, y_note_top - 0.005], color="#E2E8F0", lw=0.7)
    src_kind = getattr(sc, "source", "offline")
    if src_kind in ("gee", "gee_s2"):
        lim_txt = (
            "Nubes S2 filtradas con Cloud Score+ (S1 radar penetra nubes).\n"
            "Agua perm.: JRC 30 m + MERIT 90 m (res. gruesa en cauces finos).\n"
            "Detecta agua superficial observada; no predice riesgo futuro."
        )
    elif src_kind == "offline":
        lim_txt = (
            "Nubes/NoData excluidas como -1 en Sen1Floods11 (offline).\n"
            "Agua perm.: MERIT 90 m (res. gruesa en arroyos) + JRC 30 m.\n"
            "Detecta agua superficial observada; no predice riesgo futuro."
        )
    else:
        lim_txt = (
            "Agua perm.: JRC 30 m + MERIT 90 m (res. gruesa si GEE activo).\n"
            "Detecta agua superficial observada en la fecha satelital;\n"
            "no predice riesgo ni susceptibilidad futura."
        )
    ax.text(0.055, 0.012, lim_txt, color="#64748B", fontsize=5.45, va="bottom", linespacing=1.26)

    fig.savefig(out_path, dpi=dpi, facecolor="#F8FAFC")
    plt.close(fig)


def _load_gdal_cdll() -> Any:
    """Return the already-bundled GDAL shared library used by `rasterio` (zero extra dependencies)."""
    import ctypes
    import glob
    from pathlib import Path

    import rasterio

    rio_dir = Path(rasterio.__file__).resolve().parent
    for pattern in (
        str(rio_dir.parent / "rasterio.libs" / "*gdal*.so*"),
        str(rio_dir / ".dylibs" / "*gdal*.dylib"),
    ):
        for lib_path in sorted(glob.glob(pattern)):
            return ctypes.CDLL(lib_path)
    return ctypes.CDLL(None)


def _create_geopdf_from_composition(xml_path: Any, out_pdf: Any) -> None:
    """Invoke GDAL's native PDF driver `COMPOSITION_FILE` builder (ISO 32000 + OCG layers + vector attributes)."""
    import ctypes

    import rasterio

    gdal = _load_gdal_cdll()
    gdal.GDALGetDriverByName.argtypes = [ctypes.c_char_p]
    gdal.GDALGetDriverByName.restype = ctypes.c_void_p
    gdal.GDALCreate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    gdal.GDALCreate.restype = ctypes.c_void_p
    gdal.GDALClose.argtypes = [ctypes.c_void_p]
    gdal.CSLSetNameValue.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    gdal.CSLSetNameValue.restype = ctypes.c_void_p
    gdal.CSLDestroy.argtypes = [ctypes.c_void_p]

    with rasterio.Env():
        drv = gdal.GDALGetDriverByName(b"PDF")
        if not drv:
            raise RuntimeError("Driver GDAL PDF no disponible en este entorno.")
        opts = gdal.CSLSetNameValue(None, b"COMPOSITION_FILE", str(xml_path).encode("utf-8"))
        opts = gdal.CSLSetNameValue(opts, b"COMPRESS", b"DEFLATE")
        dst = None
        try:
            dst = gdal.GDALCreate(drv, str(out_pdf).encode("utf-8"), 0, 0, 0, 0, opts)
            if not dst:
                raise RuntimeError("GDAL no pudo generar el GeoPDF multicapa desde COMPOSITION_FILE.")
        finally:
            if opts:
                gdal.CSLDestroy(opts)
            if dst:
                gdal.GDALClose(dst)


def _write_rgba_geotiff(
    rgba_arr: Any,
    bounds_wgs84: tuple[float, float, float, float],
    out_path: Any,
    *,
    alpha_scale: float = 1.0,
) -> None:
    """Write a compact LZW-compressed 4-band RGBA GeoTIFF in EPSG:4326 for a toggleable PDF layer."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    arr = np.asarray(rgba_arr, dtype=np.uint8).copy()
    if alpha_scale < 0.999:
        arr[:, :, 3] = np.clip(np.round(arr[:, :, 3].astype(np.float32) * float(alpha_scale)), 0, 255).astype(np.uint8)
    h, w = arr.shape[:2]
    tf = from_bounds(*bounds_wgs84, w, h)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=4,
        dtype="uint8",
        crs="EPSG:4326",
        transform=tf,
        compress="LZW",
    ) as dst:
        dst.write(np.transpose(arr, (2, 0, 1)))


def _xml_esc(text: str) -> str:
    from xml.sax.saxutils import escape

    return escape(str(text), {'"': "&quot;", "'": "&apos;"})


def build_geopdf_map(
    res: dict[str, Any],
    *,
    active_layers: list[str],
    res2: dict[str, Any] | None = None,
    mask_opacity: float = 0.85,
    place_name: str | None = None,
    custom_title: str | None = None,
    include_basemap: bool = True,
    show_roi_outline: bool = True,
    dpi: int = 300,
    buffer_m: int | None = None,
) -> bytes:
    """Export a true multi-layer ISO 32000 Georeferenced GeoPDF (`.pdf`) at 300 DPI (default) or 150 DPI:
    - Independent toggleable PDF layers (`/OCGs`) for basemap, terrain/indices, permanent water, water vectors, footprint & top-5 markers
    - Real vector geometries with clickable attributes (`/UserProperties`: sector, area_ha, prob_media_pct, modelo, lat, lon)
    - Single displayed CRS (`EPSG:4326 · WGS 84`), true sexagesimal DMS graticule collar, internal North rose & exact scale bar
    - Compact validation table (IoU, Precision, Recall, F1, TP/FP/FN/TN) strictly in demo mode (`live_metrics != None`)."""
    import math
    import tempfile
    from pathlib import Path

    import geopandas as gpd
    import numpy as np
    from PIL import Image, ImageDraw
    from shapely.geometry import LineString, Point, box
    from shapely.geometry import shape as shapely_shape

    from app.layers import (
        FLOOD_WATER_RGB,
        MODEL2_WATER_RGB,
        PERM_WATER_RGB,
        cmap_hex_stops,
        render_comparison_rgba,
        render_error_map_rgba,
        render_hand_rgba,
        render_low_hand_rgba,
        render_mask_rgba,
        render_probability_rgba,
        render_s1_rgba,
        render_s2_rgb_rgba,
        render_slope_rgba,
        render_water_index_rgba,
    )
    from core.analytics import _estimate_utm_info
    from core.data import estimate_pixel_resolution_m

    sc = res["scene"]
    valid_mask = res["valid_mask"]
    summary = res["summary"]
    op = max(0.30, min(float(mask_opacity), 1.0))
    dpi_val = 300 if int(dpi) >= 250 else 150
    scale = dpi_val / 150.0
    pt_per_px = 72.0 / float(dpi_val)

    # Internal UTM info (kept for area/resolution accuracy; map output displays single CRS EPSG:4326)
    utm_crs = summary.get("utm_crs")
    utm_zone = summary.get("utm_zone")
    if not utm_crs:
        utm_crs, utm_zone = _estimate_utm_info(sc.bounds_wgs84, "EPSG:4326", getattr(sc, "polygon_geojson", None))
    sc_profile = getattr(sc, "profile", None)
    pixel_res_m = estimate_pixel_resolution_m(sc_profile) if isinstance(sc_profile, dict) and sc_profile.get("crs") else 10.0

    valid_pct = float(summary.get("valid_pixel_pct", 100.0 * float(np.mean(valid_mask))))
    is_partial_footprint = getattr(sc, "polygon_geojson", None) is None and valid_pct < 95.0

    # Expand map frame around ROI (~26% padding per side) so surrounding satellite context is visible
    rw, rs, re_, rn = sc.bounds_wgs84
    lon_span = max(re_ - rw, 1e-4)
    lat_span = max(rn - rs, 1e-4)
    margin = 0.26 if include_basemap else 0.06
    fw = max(-179.99, rw - margin * lon_span)
    fe = min(179.99, re_ + margin * lon_span)
    fs = max(-85.0, rs - margin * lat_span)
    fn = min(85.0, rn + margin * lat_span)
    frame_box = box(fw, fs, fe, fn)

    # True ground aspect ratio (accounting for cos(lat)) scaled cleanly to 150 or 300 DPI
    lat_mid = 0.5 * (fs + fn)
    ground_w = (fe - fw) * max(0.15, math.cos(math.radians(lat_mid)))
    ground_h = fn - fs
    aspect = max(0.68, min(1.50, ground_w / max(ground_h, 1e-6)))
    if aspect >= 1.0:
        out_w = round(760 * scale)
        out_h = max(round(480 * scale), round(out_w / aspect))
    else:
        out_h = round(720 * scale)
        out_w = max(round(500 * scale), round(out_h * aspect))

    # Page layout geometry in pixels & PDF points (origin bottom-left for PDF composition)
    pad = round(28 * scale)
    hdr_h = round(106 * scale)
    ftr_h = round(74 * scale)
    leg_w = round(470 * scale)
    gap = round(18 * scale)
    collar_l = round(76 * scale)
    collar_r = round(18 * scale)
    collar_t = round(26 * scale)
    collar_b = round(26 * scale)

    frame_w = collar_l + out_w + collar_r
    frame_h = collar_t + out_h + collar_b
    page_w = pad + frame_w + gap + leg_w + pad
    page_h = pad + hdr_h + gap + frame_h + gap + ftr_h + pad
    frame_x0 = pad
    frame_y0 = pad + hdr_h + gap
    map_x0 = frame_x0 + collar_l
    map_y0 = frame_y0 + collar_t
    sidebar_h = frame_h + gap + ftr_h

    page_w_pt = page_w * pt_per_px
    page_h_pt = page_h * pt_per_px
    mx1 = map_x0 * pt_per_px
    mx2 = (map_x0 + out_w) * pt_per_px
    my1 = (page_h - (map_y0 + out_h)) * pt_per_px
    my2 = (page_h - map_y0) * pt_per_px

    # Exact ROI pixel dimensions inside map viewport (used for crisp 300 DPI raster overlays)
    roi_x0 = max(0, round((rw - fw) / (fe - fw) * out_w))
    roi_x1 = min(out_w, round((re_ - fw) / (fe - fw) * out_w))
    roi_y0 = max(0, round((fn - rn) / (fn - fs) * out_h))
    roi_y1 = min(out_h, round((fn - rs) / (fn - fs) * out_h))
    roi_w = max(4, roi_x1 - roi_x0)
    roi_h = max(4, roi_y1 - roi_y0)

    # 1. Surrounding satellite basemap (Esri World Imagery)
    basemap_img = (
        _fetch_esri_basemap_wgs84(fw, fs, fe, fn, out_w, out_h)
        if include_basemap
        else None
    )
    has_basemap = basemap_img is not None
    swatch_bg = (42, 72, 38) if has_basemap else (226, 232, 240)

    m1_name = res["model_row"]["name"]
    m1_cfg = str(res["model_row"].get("config") or "")
    m1_sensors = _CONFIG_SENSOR_LABELS.get(m1_cfg, m1_cfg or "SAR")
    m1_thr = res["model_row"].get("threshold")

    # Sensor product provenance for cartographic footer
    src_kind = getattr(sc, "source", "offline")
    src_parts: list[str] = []
    if sc.s1 is not None and bool(np.any(np.isfinite(sc.s1))):
        src_parts.append("Sentinel-1 GRD")
    if sc.s2 is not None:
        src_parts.append("Sentinel-2 L2A" if src_kind in ("gee", "gee_s2") else "Sentinel-2 L1C")
    if not src_parts:
        src_parts.append("GeoTIFF")
    sources_text = " · ".join(src_parts)

    # Resolve scientifically exact location title & neutral technical subtitle
    clean_custom = (custom_title or "").strip()
    if clean_custom:
        title = clean_custom
    else:
        loc_label = (place_name or "").strip()
        if not loc_label:
            ev = (sc.event_name or "").strip()
            if ev and ev not in ("Polígono GEE en vivo", "Polígono GEE (Sentinel-2)", "Custom GeoTIFF"):
                loc_label = ev
            else:
                loc_label = f"{(rs + rn) / 2:.3f}, {(rw + re_) / 2:.3f}"
        title = f"Agua superficial detectada — {loc_label}"

    date_parts = []
    if sc.s1_date:
        date_parts.append(f"S1: {sc.s1_date}")
    if sc.s2_date:
        date_parts.append(f"S2: {sc.s2_date}")
    date_str = "  |  ".join(date_parts) if date_parts else f"Escena: {sc.scene_id}"
    thr_txt = f"  |  Umbral: {_fmt_num_es(float(m1_thr), 2)}" if m1_thr is not None else ""
    subtitle = f"Modelo: {m1_name} ({m1_sensors}){thr_txt}  |  {date_str}"

    lon_ticks, lon_step = _nice_graticule_ticks(fw, fe, target_n=4)
    lat_ticks, lat_step = _nice_graticule_ticks(fs, fn, target_n=4)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        gpkg_path = tmp / "geopdf_vectors.gpkg"
        hdr_png = tmp / "header.png"
        ftr_png = tmp / "footer.png"
        leg_png = tmp / "legend.png"
        col_png = tmp / "collar.png"
        frame_png = tmp / "frame_sheet.png"
        basemap_png = tmp / "basemap_esri.png"
        decor_png = tmp / "graticule_north.png"
        hs_nums_png = tmp / "hotspot_nums.png"
        comp_xml = tmp / "composition.xml"
        out_pdf = tmp / "flood_map.pdf"

        legend_entries: list[dict[str, Any]] = []
        extra_kpis: list[str] = []
        ocg_layers: list[tuple[str, str]] = []  # (layer_id, display_name)
        content_blocks: list[str] = []

        def _add_raster_ocg(
            layer_id: str,
            display_name: str,
            rgba_arr: np.ndarray,
            *,
            opacity_scale: float = 1.0,
            nearest: bool = False,
        ) -> None:
            resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
            ov_img = Image.fromarray(rgba_arr, mode="RGBA").resize((roi_w, roi_h), resample)
            tif_p = tmp / f"lyr_{layer_id}.tif"
            _write_rgba_geotiff(np.asarray(ov_img, dtype=np.uint8), sc.bounds_wgs84, tif_p, alpha_scale=opacity_scale)
            ocg_layers.append((layer_id, display_name))
            content_blocks.append(
                f'      <IfLayerOn layerId="{layer_id}">\n'
                f'        <Raster dataset="{_xml_esc(str(tif_p))}" georeferencingId="georef" tileSize="512">\n'
                f'          <Blending function="Normal" opacity="1.0"/>\n'
                f'        </Raster>\n'
                f'      </IfLayerOn>'
            )

        def _add_vector_ocg(
            layer_id: str,
            gpkg_layer: str,
            display_name: str,
            gdf: gpd.GeoDataFrame,
            *,
            style_passes: list[str],
            extra_raster_xml: str = "",
        ) -> None:
            if len(gdf) == 0:
                return
            gdf_clean = gdf.copy()
            if gdf_clean.crs is None:
                gdf_clean = gdf_clean.set_crs("EPSG:4326")
            elif gdf_clean.crs.to_epsg() != 4326:
                gdf_clean = gdf_clean.to_crs("EPSG:4326")
            gdf_clean["geometry"] = gdf_clean.geometry.intersection(frame_box)
            gdf_clean = gdf_clean[~gdf_clean.geometry.is_empty & gdf_clean.geometry.notna()].reset_index(drop=True)
            if len(gdf_clean) == 0:
                return
            gdf_clean.to_file(gpkg_path, driver="GPKG", layer=gpkg_layer)
            ocg_layers.append((layer_id, display_name))
            vec_xml_parts: list[str] = []
            last_idx = len(style_passes) - 1
            for idx, ogr_style in enumerate(style_passes):
                log_struct = (
                    f'          <LogicalStructure displayLayerName="{_xml_esc(display_name)}" fieldToDisplay="etiqueta"/>\n'
                    if idx == last_idx
                    else ""
                )
                vec_xml_parts.append(
                    f'        <Vector dataset="{_xml_esc(str(gpkg_path))}" layer="{_xml_esc(gpkg_layer)}" georeferencingId="georef">\n'
                    f"{log_struct}"
                    f'          <OGRStyleString>{_xml_esc(ogr_style)}</OGRStyleString>\n'
                    f"        </Vector>"
                )
            if extra_raster_xml:
                vec_xml_parts.append(extra_raster_xml)
            content_blocks.append(
                f'      <IfLayerOn layerId="{layer_id}">\n' + "\n".join(vec_xml_parts) + "\n      </IfLayerOn>"
            )

        # Layer 1: Cartographic sheet frame (header, DMS collar, neutral map backing, footer & sidebar)
        ocg_layers.append(("l_frame", "Marco cartográfico y referencias"))
        content_blocks.append(
            f'      <IfLayerOn layerId="l_frame">\n'
            f'        <Raster dataset="{_xml_esc(str(frame_png))}" x1="0" y1="0" x2="{page_w_pt:.6f}" y2="{page_h_pt:.6f}" tileSize="4096"/>\n'
            f'      </IfLayerOn>'
        )

        # Layer 2: Toggleable Esri World Imagery satellite base
        if has_basemap and basemap_img is not None:
            basemap_img.save(basemap_png, format="PNG")
            ocg_layers.append(("l_basemap", "Base satelital de contexto (Esri)"))
            content_blocks.append(
                f'      <IfLayerOn layerId="l_basemap">\n'
                f'        <Raster dataset="{_xml_esc(str(basemap_png))}" x1="{mx1:.6f}" y1="{my1:.6f}" x2="{mx2:.6f}" y2="{my2:.6f}" tileSize="2048"/>\n'
                f'      </IfLayerOn>'
            )

        # Footprint label (prepared early so legend stays in clean logical order)
        footprint_lbl = (
            "Huella de datos S1 válidos"
            if (is_partial_footprint and sc.s1 is not None)
            else ("Huella de datos válidos" if is_partial_footprint else "Polígono analizado (AOI)")
        )
        if show_roi_outline:
            legend_entries.append(
                {"kind": "box", "color": "none", "edge": "#D97706", "ls": "-", "lw": 1.5, "label": footprint_lbl}
            )

        # Layer 3: Partial-swath "Sin datos S1" hatch + pill badge + chip border (toggleable)
        if is_partial_footprint:
            nodata_small = (~valid_mask.astype(bool)).astype(np.uint8) * 255
            nodata_roi = (
                np.asarray(Image.fromarray(nodata_small, mode="L").resize((roi_w, roi_h), Image.Resampling.NEAREST)) > 127
            )
            if np.any(nodata_roi):
                nodata_badge_txt = "Sin datos S1" if sc.s1 is not None else "Sin datos"
                nodata_lbl = "Sin datos S1 (fuera de huella)" if sc.s1 is not None else "Sin datos (fuera de huella)"
                yy, xx = np.indices((roi_h, roi_w))
                stripe_period = max(8, round(10 * scale))
                stripe_w = max(1, round(1.5 * scale))
                stripe = ((xx + yy) % stripe_period) < stripe_w
                nd_rgba = np.zeros((roi_h, roi_w, 4), dtype=np.uint8)
                nd_rgba[nodata_roi] = (148, 163, 184, 72)
                nd_rgba[nodata_roi & stripe] = (241, 245, 249, 122)
                nd_pil = Image.fromarray(nd_rgba, mode="RGBA")
                nd_draw = ImageDraw.Draw(nd_pil)
                nd_draw.rectangle((0, 0, roi_w - 1, roi_h - 1), outline=(241, 245, 249, 225), width=max(1, round(1.3 * scale)))
                ys_nd, xs_nd = np.nonzero(nodata_roi)
                nd_w, nd_h = round(108 * scale), round(26 * scale)
                nd_badge = _render_nodata_badge(nd_w, nd_h, dpi_val, text=nodata_badge_txt)
                bx = max(4, min(roi_w - nd_w - 4, int(np.median(xs_nd)) - nd_w // 2))
                by = max(4, min(roi_h - nd_h - 4, int(np.median(ys_nd)) - nd_h // 2))
                nd_pil.alpha_composite(nd_badge, (bx, by))
                _add_raster_ocg("l_nodata", nodata_lbl, np.asarray(nd_pil, dtype=np.uint8), nearest=True)
                legend_entries.append(
                    {"kind": "box", "color": "#CBD5E1", "edge": "#64748B", "hatch": "///", "lw": 0.9, "label": nodata_lbl}
                )
                legend_entries.append(
                    {"kind": "chip_frame", "label": "Límite del chip (encuadre total)"}
                )

        # Layer 4+: Optional ROI imagery, spectral indices, terrain & validation rasters (each independently toggleable!)
        if "s2_rgb" in active_layers and sc.s2 is not None:
            _add_raster_ocg("l_s2_rgb", "Sentinel-2 RGB Natural", render_s2_rgb_rgba(sc.s2, valid_mask=valid_mask))
            legend_entries.append({"kind": "box", "color": "#4B7A47", "label": "Sentinel-2 RGB Natural"})
        if "s1_sar" in active_layers and sc.s1 is not None and np.any(np.isfinite(sc.s1)):
            _add_raster_ocg("l_s1_sar", "S1 SAR (Radar VV/VH)", render_s1_rgba(sc.s1, valid_mask=valid_mask), opacity_scale=0.92)
            legend_entries.append(
                {"kind": "gradient", "colors": ["#111827", "#6B7280", "#F9FAFB"], "label": "S1 SAR (Oscuro=agua · Claro=urbano)"}
            )
        if "mndwi" in active_layers and sc.s2 is not None:
            _add_raster_ocg("l_mndwi", "MNDWI (Sentinel-2)", render_water_index_rgba(sc.s2, index="mndwi", valid_mask=valid_mask), opacity_scale=0.80)
            legend_entries.append(
                {"kind": "gradient", "colors": cmap_hex_stops("water_index"), "label": "MNDWI (-0.5 seco -> +0.5 agua)"}
            )
        if "ndwi" in active_layers and sc.s2 is not None:
            _add_raster_ocg("l_ndwi", "NDWI (Sentinel-2)", render_water_index_rgba(sc.s2, index="ndwi", valid_mask=valid_mask), opacity_scale=0.80)
            legend_entries.append(
                {"kind": "gradient", "colors": cmap_hex_stops("water_index"), "label": "NDWI (-0.5 seco -> +0.5 agua)"}
            )
        if "hand" in active_layers and sc.terrain is not None:
            _add_raster_ocg("l_hand", "HAND (Altura sobre drenaje)", render_hand_rgba(sc.terrain, valid_mask=valid_mask), opacity_scale=0.72)
            legend_entries.append(
                {"kind": "gradient", "colors": cmap_hex_stops("hand"), "label": "HAND (0 m drenaje -> >=25 m)"}
            )
        if "low_hand" in active_layers and sc.terrain is not None:
            _add_raster_ocg("l_low_hand", "Zonas bajas (HAND <= 2 m)", render_low_hand_rgba(sc.terrain, valid_mask=valid_mask), opacity_scale=0.70, nearest=True)
            legend_entries.append({"kind": "box", "color": "#6366F1", "label": "Zonas bajas (HAND <= 2 m)"})
        if "slope" in active_layers and sc.terrain is not None:
            _add_raster_ocg("l_slope", "Pendiente (Slope)", render_slope_rgba(sc.terrain, valid_mask=valid_mask), opacity_scale=0.72)
            legend_entries.append(
                {"kind": "gradient", "colors": cmap_hex_stops("slope"), "label": "Pendiente (0° plano -> >=20°)"}
            )

        perm_mask = res["post"].perm_water_mask
        if "perm_water" in active_layers and perm_mask is not None and perm_mask.any():
            _add_raster_ocg(
                "l_perm_water",
                "Agua permanente (JRC 30m + MERIT 90m)",
                render_mask_rgba(perm_mask, rgb=PERM_WATER_RGB, alpha=225),
                opacity_scale=op,
                nearest=True,
            )
            perm_swatch = _blend_swatch_hex(PERM_WATER_RGB, op * (225.0 / 255.0), swatch_bg)
            legend_entries.append({"kind": "box", "color": perm_swatch, "edge": "#1E3A8A", "label": "Agua permanente (JRC 30m + MERIT 90m)"})

        if "proba" in active_layers:
            _add_raster_ocg("l_proba", "Probabilidad del modelo", render_probability_rgba(res["proba"], valid_mask), opacity_scale=op)
            legend_entries.append(
                {"kind": "gradient", "colors": cmap_hex_stops("proba"), "label": "Prob. del modelo (0,25 -> >=0,80)"}
            )
        if "flood_m2" in active_layers and res2 is not None:
            m2_name = res2["model_row"]["name"]
            _add_raster_ocg(
                "l_flood_m2",
                f"Agua detectada ({m2_name})",
                render_mask_rgba(res2["post"].flood_mask, rgb=MODEL2_WATER_RGB, alpha=210),
                opacity_scale=op,
                nearest=True,
            )
            m2_swatch = _blend_swatch_hex(MODEL2_WATER_RGB, op * (210.0 / 255.0), swatch_bg)
            legend_entries.append({"kind": "box", "color": m2_swatch, "label": f"Agua detectada ({m2_name})"})
        if "comparison" in active_layers and res2 is not None:
            _add_raster_ocg(
                "l_comparison",
                "Comparación M1 vs M2",
                render_comparison_rgba(res["post"].flood_mask, res2["post"].flood_mask, valid_mask),
                opacity_scale=op,
                nearest=True,
            )
            legend_entries.append({"kind": "box", "color": "#008CFF", "label": "Consenso (M1 y M2)"})
            legend_entries.append({"kind": "box", "color": "#F97316", "label": f"Solo {m1_name}"})
            legend_entries.append({"kind": "box", "color": "#D946EF", "label": f"Solo {res2['model_row']['name']}"})
        if "error_map" in active_layers and sc.label is not None:
            _add_raster_ocg(
                "l_errors",
                "Errores (TP / FP / FN)",
                render_error_map_rgba(sc.label, res["post"].raw_water_mask, valid_mask),
                opacity_scale=op,
                nearest=True,
            )
            legend_entries.append({"kind": "box", "color": "#008CFF", "label": "TP (Acierto agua)"})
            legend_entries.append({"kind": "box", "color": "#F97316", "label": "FP (Exceso / falso pos.)"})
            legend_entries.append({"kind": "box", "color": "#D946EF", "label": "FN (Omisión / falso neg.)"})

        # --- Real Vector Layers with Clickable Attributes (`/UserProperties`) ---

        # Vector Layer A: Optional Topographic Lowland Buffer (Option A: Buffer UTM + HAND <= 2 m)
        if "lowland_buffer" in active_layers and buffer_m and int(buffer_m) > 0:
            buf_bytes, buf_ha, buf_is_topo = build_lowland_buffer_geojson(
                getattr(res["post"], "flood_gdf", None),
                buffer_m=float(buffer_m),
                terrain=sc.terrain,
                profile=sc_profile,
                valid_mask=valid_mask,
                flood_mask=res["post"].flood_mask,
                perm_water_mask=res["post"].perm_water_mask,
            )
            buf_fc = json.loads(buf_bytes.decode("utf-8"))
            buf_geoms = [shapely_shape(f["geometry"]) for f in buf_fc.get("features", []) if f.get("geometry")]
            buf_lbl = (
                f"Franja cota baja (+{int(buffer_m)}m · HAND<=2m)"
                if buf_is_topo
                else f"Perímetro UTM (+{int(buffer_m)}m · sin HAND)"
            )
            if buf_geoms:
                buf_alpha = f"{round(op * 125):02X}"
                buf_gdf = gpd.GeoDataFrame(
                    {
                        "etiqueta": [f"{buf_lbl} ({_fmt_es(buf_ha)} ha)"] * len(buf_geoms),
                        "capa": [buf_lbl] * len(buf_geoms),
                        "radio_m": [int(buffer_m)] * len(buf_geoms),
                        "area_ha": [round(float(buf_ha), 2)] * len(buf_geoms),
                        "modo": ["topographic_hand_slope" if buf_is_topo else "geometric_utm"] * len(buf_geoms),
                        "alcance": ["Terreno seco adyacente (no es simulación hidráulica)"] * len(buf_geoms),
                    },
                    geometry=buf_geoms,
                    crs="EPSG:4326",
                )
                _add_vector_ocg(
                    "l_lowland_buf",
                    "franja_cota_baja",
                    buf_lbl,
                    buf_gdf,
                    style_passes=[f"BRUSH(fc:#F59E0B{buf_alpha});PEN(c:#D97706,w:1.0pt)"],
                )
            legend_entries.append({"kind": "box", "color": "#FCD34D", "edge": "#D97706", "ls": "-", "lw": 1.1, "label": buf_lbl})
            extra_kpis.append(f"Franja cota baja (+{int(buffer_m)} m): {_fmt_es(buf_ha)} ha")

        # Vector Layer B: Primary detected water polygons with per-polygon attributes (or raster fallback if no flood_gdf)
        if "flood_m1" in active_layers:
            flood_gdf = getattr(res["post"], "flood_gdf", None)
            if isinstance(flood_gdf, gpd.GeoDataFrame) and len(flood_gdf) > 0:
                fg = flood_gdf.sort_values("area_ha", ascending=False).reset_index(drop=True)
                geoms_v = fg.geometry
                if len(fg) > 600:
                    geoms_v = geoms_v.simplify(0.00003, preserve_topology=True)
                rows_attr: list[dict[str, Any]] = []
                for idx_r, row in fg.iterrows():
                    rank = idx_r + 1
                    a_ha = round(float(row["area_ha"]), 2)
                    p_pct = round(float(row["conf_pct"]), 1) if "conf_pct" in fg.columns and np.isfinite(row["conf_pct"]) else None
                    cat_p = ("Prob. >= 0,8" if (p_pct is not None and p_pct >= 80.0) else "Prob. < 0,8") if p_pct is not None else "N/D"
                    lat_v = round(float(row["centroid_lat"]), 5) if "centroid_lat" in fg.columns else round(float(row.geometry.representative_point().y), 5)
                    lon_v = round(float(row["centroid_lon"]), 5) if "centroid_lon" in fg.columns else round(float(row.geometry.representative_point().x), 5)
                    rows_attr.append(
                        {
                            "etiqueta": f"Cuerpo #{rank} ({_fmt_es(a_ha, 2)} ha)",
                            "sector": f"Cuerpo #{rank}",
                            "area_ha": a_ha,
                            "prob_media_pct": p_pct if p_pct is not None else -1.0,
                            "categoria_prob": cat_p,
                            "modelo": m1_name,
                            "fecha_s1": sc.s1_date or "N/D",
                            "fecha_s2": sc.s2_date or "N/D",
                            "lat": lat_v,
                            "lon": lon_v,
                        }
                    )
                water_gdf = gpd.GeoDataFrame(rows_attr, geometry=list(geoms_v), crs=fg.crs or "EPSG:4326")
                fill_alpha = f"{round(op * 215):02X}"
                _add_vector_ocg(
                    "l_flood_m1",
                    "agua_detectada",
                    f"Agua detectada no perm. ({m1_name})",
                    water_gdf,
                    style_passes=[f"BRUSH(fc:#00B4FF{fill_alpha});PEN(c:#0284C7,w:0.65pt)"],
                )
            else:
                _add_raster_ocg(
                    "l_flood_m1",
                    f"Agua detectada no perm. ({m1_name})",
                    render_mask_rgba(res["post"].flood_mask, rgb=FLOOD_WATER_RGB, alpha=220),
                    opacity_scale=op,
                    nearest=True,
                )
            water_swatch = _blend_swatch_hex(FLOOD_WATER_RGB, op * (215.0 / 255.0), swatch_bg)
            legend_entries.append(
                {"kind": "box", "color": water_swatch, "edge": "#0284C7", "label": f"Agua detectada no perm. ({m1_name})"}
            )

        if has_basemap:
            legend_entries.append(
                {"kind": "box", "color": "#516E46", "edge": "#475569", "label": "Base satelital contexto (Esri · fecha ≠ evento)"}
            )

        # Vector Layer C: Valid-data footprint / AOI outline with scene metadata attributes
        if show_roi_outline:
            rings = _extract_roi_outline_wgs84(sc, valid_mask)
            ring_lines = [LineString(r) for r in rings if len(r) >= 2]
            if ring_lines:
                valid_ha_attr = round(float(summary.get("valid_area_ha", summary["aoi_ha"])), 2)
                bbox_ha_attr = round(float(summary.get("bbox_ha", summary["aoi_ha"])), 2)
                fp_gdf = gpd.GeoDataFrame(
                    {
                        "etiqueta": [footprint_lbl] * len(ring_lines),
                        "escena": [sc.scene_id] * len(ring_lines),
                        "evento": [sc.event_name or "N/D"] * len(ring_lines),
                        "area_valida_ha": [valid_ha_attr] * len(ring_lines),
                        "area_chip_ha": [bbox_ha_attr] * len(ring_lines),
                        "cobertura_pct": [round(valid_pct, 1)] * len(ring_lines),
                        "modelo": [m1_name] * len(ring_lines),
                        "crs_mapa": ["EPSG:4326"] * len(ring_lines),
                    },
                    geometry=ring_lines,
                    crs="EPSG:4326",
                )
                _add_vector_ocg(
                    "l_footprint",
                    "huella_datos",
                    footprint_lbl,
                    fp_gdf,
                    style_passes=[
                        "PEN(c:#FFFFFFD8,w:2.2pt)",
                        "PEN(c:#D97706,w:1.25pt)",
                    ],
                )

        # Vector Layer D: 5 Largest Water Bodies (numbered 1-5 white-halo orange dots + clickable attributes)
        if "hotspots" in active_layers and summary.get("hotspots"):
            hs_list = summary["hotspots"][:5]
            hs_gdf = gpd.GeoDataFrame(
                {
                    "etiqueta": [f"Mayor {h['foco']} ({_fmt_es(h['area_ha'], 2)} ha)" for h in hs_list],
                    "ranking": [str(h["foco"]) for h in hs_list],
                    "area_ha": [round(float(h["area_ha"]), 2) for h in hs_list],
                    "lat": [float(h["lat"]) for h in hs_list],
                    "lon": [float(h["lon"]) for h in hs_list],
                    "google_maps": [str(h.get("google_maps", "")) for h in hs_list],
                },
                geometry=[Point(float(h["lon"]), float(h["lat"])) for h in hs_list],
                crs="EPSG:4326",
            )
            _render_hotspot_numbers_png(
                hs_nums_png,
                hotspots=hs_list,
                fw=fw,
                fs=fs,
                fe=fe,
                fn=fn,
                out_w=out_w,
                out_h=out_h,
                dpi=dpi_val,
            )
            hs_nums_xml = (
                f'        <Raster dataset="{_xml_esc(str(hs_nums_png))}" '
                f'x1="{mx1:.6f}" y1="{my1:.6f}" x2="{mx2:.6f}" y2="{my2:.6f}" tileSize="2048"/>'
            )
            _add_vector_ocg(
                "l_hotspots",
                "mayores_cuerpos",
                "5 mayores cuerpos de agua (1–5)",
                hs_gdf,
                style_passes=[
                    'SYMBOL(id:"ogr-sym-3",c:#FFFFFF,s:9.4pt)',
                    'SYMBOL(id:"ogr-sym-3",c:#FF5722,s:7.2pt)',
                ],
                extra_raster_xml=hs_nums_xml,
            )
            legend_entries.append({"kind": "circle", "color": "#FF5722", "label": "5 mayores cuerpos (numerados 1–5)"})

        # Top-most transparent cartographic decoration layer: subtle graticule hairlines + internal North rose
        decor_img = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
        decor_draw = ImageDraw.Draw(decor_img)
        hair_color = (255, 255, 255, 72) if has_basemap else (71, 85, 105, 65)
        grid_w = max(1, round(scale))
        for lon in lon_ticks:
            gx = (lon - fw) / max(fe - fw, 1e-9) * out_w - 0.5
            decor_draw.line([(gx, 0), (gx, out_h - 1)], fill=hair_color, width=grid_w)
        for lat in lat_ticks:
            gy = (fn - lat) / max(fn - fs, 1e-9) * out_h - 0.5
            decor_draw.line([(0, gy), (out_w - 1, gy)], fill=hair_color, width=grid_w)
        north_sz = round(58 * scale)
        north_margin = round(12 * scale)
        decor_img.alpha_composite(_render_north_arrow_badge(north_sz, dpi_val), (out_w - north_sz - north_margin, north_margin))
        decor_img.save(decor_png, format="PNG")
        ocg_layers.append(("l_decor", "Grilla y rosa de los vientos"))
        content_blocks.append(
            f'      <IfLayerOn layerId="l_decor">\n'
            f'        <Raster dataset="{_xml_esc(str(decor_png))}" x1="{mx1:.6f}" y1="{my1:.6f}" x2="{mx2:.6f}" y2="{my2:.6f}" tileSize="2048"/>\n'
            f'      </IfLayerOn>'
        )

        # Render header, DMS coordinate collar, footer & right sidebar (now that `legend_entries` is finalized)
        _render_geopdf_header_png(
            hdr_png,
            width_px=page_w - 2 * pad,
            height_px=hdr_h,
            title=title,
            subtitle=subtitle,
            dpi=dpi_val,
        )
        _render_graticule_collar_png(
            col_png,
            frame_w=frame_w,
            frame_h=frame_h,
            collar_l=collar_l,
            collar_t=collar_t,
            out_w=out_w,
            out_h=out_h,
            fw=fw,
            fs=fs,
            fe=fe,
            fn=fn,
            lon_ticks=lon_ticks,
            lon_step=lon_step,
            lat_ticks=lat_ticks,
            lat_step=lat_step,
            dpi=dpi_val,
        )
        _render_geopdf_footer_png(
            ftr_png,
            width_px=frame_w,
            height_px=ftr_h,
            map_width_px=out_w,
            roi_bounds_wgs84=sc.bounds_wgs84,
            frame_bounds_wgs84=(fw, fs, fe, fn),
            has_basemap=has_basemap,
            opacity_pct=int(op * 100),
            dpi=dpi_val,
            utm_crs=utm_crs,
            utm_zone=utm_zone,
            pixel_res_m=pixel_res_m,
            sources_text=sources_text,
        )
        _render_geopdf_legend_png(
            leg_png,
            width_px=leg_w,
            height_px=sidebar_h,
            legend_entries=legend_entries,
            res=res,
            dpi=dpi_val,
            extra_kpis=extra_kpis,
            is_partial_footprint=is_partial_footprint,
            pixel_res_m=pixel_res_m,
            include_locator=include_basemap,
        )

        # Assemble clean white print frame sheet with neutral backing inside map viewport (visible when Esri toggled off)
        sheet = Image.new("RGB", (page_w, page_h), (255, 255, 255))
        hdr_img = Image.open(hdr_png).convert("RGB").resize((page_w - 2 * pad, hdr_h), Image.Resampling.LANCZOS)
        col_img = Image.open(col_png).convert("RGB").resize((frame_w, frame_h), Image.Resampling.LANCZOS)
        ftr_img = Image.open(ftr_png).convert("RGB").resize((frame_w, ftr_h), Image.Resampling.LANCZOS)
        leg_img = Image.open(leg_png).convert("RGB").resize((leg_w, sidebar_h), Image.Resampling.LANCZOS)

        sheet.paste(hdr_img, (pad, pad))
        sheet.paste(col_img, (frame_x0, frame_y0))
        sheet.paste(Image.new("RGB", (out_w, out_h), (226, 232, 240)), (map_x0, map_y0))
        sheet.paste(ftr_img, (frame_x0, frame_y0 + frame_h + gap))
        sheet.paste(leg_img, (frame_x0 + frame_w + gap, frame_y0))
        sheet.save(frame_png, format="PNG")

        # Build GDAL PDF COMPOSITION_FILE XML (top-to-bottom display order in PDF Layers panel: top overlays first!)
        layer_tree_xml = "\n".join(
            f'    <Layer id="{lid}" name="{_xml_esc(lname)}" initiallyVisible="true"/>'
            for lid, lname in reversed(ocg_layers)
        )
        subject_txt = f"Detección de agua superficial — {m1_name} ({m1_sensors})"
        comp_xml.write_text(
            f"""<PDFComposition>
  <Metadata>
    <Title>{_xml_esc(title)}</Title>
    <Author>Flood Mapper MVP</Author>
    <Subject>{_xml_esc(subject_txt)}</Subject>
    <Creator>Flood Mapper MVP (GDAL ISO 32000 Multi-Layer GeoPDF)</Creator>
  </Metadata>
  <LayerTree displayOnlyOnVisiblePages="true">
{layer_tree_xml}
  </LayerTree>
  <Page>
    <DPI>{dpi_val}</DPI>
    <Width>{page_w_pt:.6f}</Width>
    <Height>{page_h_pt:.6f}</Height>
    <Georeferencing id="georef" ISO32000ExtensionFormat="true">
      <SRS dataAxisToSRSAxisMapping="2,1">EPSG:4326</SRS>
      <BoundingBox x1="{mx1:.6f}" y1="{my1:.6f}" x2="{mx2:.6f}" y2="{my2:.6f}"/>
      <ControlPoint x="{mx1:.6f}" y="{my1:.6f}" GeoX="{fw:.8f}" GeoY="{fs:.8f}"/>
      <ControlPoint x="{mx2:.6f}" y="{my1:.6f}" GeoX="{fe:.8f}" GeoY="{fs:.8f}"/>
      <ControlPoint x="{mx2:.6f}" y="{my2:.6f}" GeoX="{fe:.8f}" GeoY="{fn:.8f}"/>
      <ControlPoint x="{mx1:.6f}" y="{my2:.6f}" GeoX="{fw:.8f}" GeoY="{fn:.8f}"/>
    </Georeferencing>
    <Content>
{chr(10).join(content_blocks)}
    </Content>
  </Page>
</PDFComposition>""",
            encoding="utf-8",
        )

        _create_geopdf_from_composition(comp_xml, out_pdf)
        return out_pdf.read_bytes()


