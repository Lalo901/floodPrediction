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

    lines.extend(
        [
            "## Indicadores Clave (CRS Métrico UTM)",
            f"- **Área inundada detectada (nueva):** {summary['flooded_ha']:,.2f} ha ({summary['flooded_pct_of_valid']:.2f}% del área válida)",
            f"- **Alta confianza (P >= 0.80):** {conf['high_conf_ha']:,.2f} ha ({conf['high_conf_pct']:.1f}%)",
            f"- **Confianza moderada:** {conf['moderate_conf_ha']:,.2f} ha",
            f"- **Agua permanente descontada (JRC + MERIT):** {summary['perm_water_ha']:,.2f} ha",
            f"- **Polígonos / Focos detectados:** {summary['flood_polygon_count']:,} (mayor: {summary['largest_polygon_ha']:,.2f} ha)",
            f"- **Área total de interés (AOI):** {summary['aoi_ha']:,.2f} ha",
            "",
        ]
    )

    if live_m:
        lines.extend(
            [
                "## Evaluación contra Ground Truth (LabelHand, ignorando -1)",
                f"- **Flood IoU:** `{live_m['iou']:.4f}` | **F1:** `{live_m['f1']:.4f}` | **Precision:** `{live_m['precision']:.4f}` | **Recall:** `{live_m['recall']:.4f}`",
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
                f"- **Área inundada M2:** {sum2['flooded_ha']:,.2f} ha (Delta M2 - M1: `{delta_ha:+.2f} ha`)",
                "",
            ]
        )

    hotspots = summary.get("hotspots", [])
    if hotspots:
        lines.extend(
            [
                "## Top 5 Focos Críticos (Priorización en Terreno)",
                "| Foco | Área (ha) | Latitud | Longitud | Ubicación |",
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

    # Choose highest zoom that keeps tile count <= 36 (fast & crisp)
    chosen_z = 11
    for z in range(15, 7, -1):
        x0 = math.floor(float(_lon_to_tx(west, z)))
        x1 = math.floor(float(_lon_to_tx(east, z)))
        y0 = math.floor(float(_lat_to_ty(north, z)))
        y1 = math.floor(float(_lat_to_ty(south, z)))
        n_tiles = (x1 - x0 + 1) * (y1 - y0 + 1)
        if n_tiles <= 36:
            chosen_z = z
            if (x1 - x0 + 1) * 256 >= width_px * 0.85 or z <= 12:
                break

    n_max = (2**chosen_z) - 1
    x_min = max(0, math.floor(float(_lon_to_tx(west, chosen_z))))
    x_max = min(n_max, math.floor(float(_lon_to_tx(east, chosen_z))))
    y_min = max(0, math.floor(float(_lat_to_ty(north, chosen_z))))
    y_max = min(n_max, math.floor(float(_lat_to_ty(south, chosen_z))))
    if (x_max - x_min + 1) * (y_max - y_min + 1) > 49:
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

    # Exact Web Mercator -> WGS84 bilinear resampling (sub-pixel alignment at any latitude)
    lons = np.linspace(west, east, width_px, dtype=np.float64)
    lats = np.linspace(north, south, height_px, dtype=np.float64)
    col_f = (_lon_to_tx(lons, chosen_z) - x_min) * 256.0
    row_f = (_lat_to_ty(lats, chosen_z) - y_min) * 256.0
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
    """Return `(bar_fraction_of_map_width, label)` for a clean cartographic scale bar."""
    import math

    total_m = max(10.0, (east - west) * 111_320.0 * max(0.15, math.cos(math.radians(lat_center))))
    target_m = total_m * 0.19
    candidates = [100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000, 20000, 50000]
    chosen = min(candidates, key=lambda c: abs(c - target_m))
    frac = max(0.08, min(0.22, chosen / total_m))
    label = f"{chosen / 1000:g} km" if chosen >= 1000 else f"{chosen} m"
    _ = map_width_px
    return frac, label


def _render_geopdf_header_png(
    out_path: Any,
    *,
    width_px: int,
    height_px: int,
    title: str,
    subtitle: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches

    dpi = 150
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Subtle top-frame border and left accent bar
    ax.add_patch(patches.Rectangle((0.0, 0.0), 0.008, 1.0, facecolor="#0284C7", edgecolor="none"))
    ax.add_patch(patches.Rectangle((0.001, 0.01), 0.998, 0.98, fill=False, edgecolor="#CBD5E1", lw=1.0))

    title_size = 12.2 if len(title) <= 58 else (10.5 if len(title) <= 78 else 9.2)
    ax.text(0.024, 0.66, title, color="#0F172A", fontsize=title_size, fontweight="bold", va="center")
    ax.text(0.024, 0.27, subtitle, color="#334155", fontsize=8.4, va="center")

    # Clean dark-navy North arrow on top right
    ax.annotate(
        "",
        xy=(0.962, 0.86),
        xytext=(0.962, 0.34),
        arrowprops={"arrowstyle": "-|>", "color": "#0F172A", "lw": 1.8},
    )
    ax.text(0.962, 0.17, "N", color="#0F172A", fontsize=9.0, fontweight="bold", ha="center", va="center")

    fig.savefig(out_path, dpi=dpi, facecolor="#F8FAFC")
    plt.close(fig)


def _render_geopdf_footer_png(
    out_path: Any,
    *,
    width_px: int,
    height_px: int,
    roi_bounds_wgs84: tuple[float, float, float, float],
    frame_bounds_wgs84: tuple[float, float, float, float],
    has_basemap: bool,
    opacity_pct: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patches

    dpi = 150
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0.001, 0.02), 0.998, 0.96, fill=False, edgecolor="#CBD5E1", lw=0.9))

    rw, rs, re_, rn = roi_bounds_wgs84
    fw, fs, fe, fn = frame_bounds_wgs84
    ax.text(
        0.02,
        0.68,
        f"CRS: EPSG:4326  |  ROI: [{rs:.3f}, {rw:.3f}] a [{rn:.3f}, {re_:.3f}]",
        color="#0F172A",
        fontsize=6.9,
        fontweight="bold",
        va="center",
    )
    base_lbl = "Base satelital: Esri World Imagery" if has_basemap else "Base cartográfica neutra (sin conexión)"
    ax.text(
        0.02,
        0.27,
        f"{base_lbl}  |  Opacidad de capas: {opacity_pct}%",
        color="#475569",
        fontsize=6.7,
        va="center",
    )

    # Graphic scale bar cleanly separated on the right side
    lat_mid = 0.5 * (fs + fn)
    bar_frac, bar_lbl = _compute_scale_bar(fw, fe, lat_mid, width_px)
    x1 = 0.975
    x0 = max(0.755, x1 - bar_frac)
    xm = 0.5 * (x0 + x1)
    ax.add_patch(patches.Rectangle((x0, 0.28), xm - x0, 0.18, facecolor="#0F172A", edgecolor="#0F172A", lw=0.8))
    ax.add_patch(patches.Rectangle((xm, 0.28), x1 - xm, 0.18, facecolor="#FFFFFF", edgecolor="#0F172A", lw=0.8))
    ax.text(x0, 0.70, "0", color="#0F172A", fontsize=6.7, ha="left", va="center")
    ax.text(x1, 0.70, bar_lbl, color="#0F172A", fontsize=6.7, fontweight="bold", ha="right", va="center")

    fig.savefig(out_path, dpi=dpi, facecolor="#F8FAFC")
    plt.close(fig)


def _render_geopdf_legend_png(
    out_path: Any,
    *,
    width_px: int,
    height_px: int,
    legend_entries: list[dict[str, Any]],
    res: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import patches
    from matplotlib.colors import LinearSegmentedColormap

    dpi = 150
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#F8FAFC")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#F8FAFC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(patches.Rectangle((0.002, 0.002), 0.996, 0.996, fill=False, edgecolor="#CBD5E1", lw=1.0))

    ax.text(0.06, 0.962, "REFERENCIAS", color="#0F172A", fontsize=9.2, fontweight="bold", va="top")
    ax.plot([0.06, 0.94], [0.928, 0.928], color="#CBD5E1", lw=0.9)

    y = 0.892
    step = min(0.058, 0.56 / max(len(legend_entries), 1))
    for item in legend_entries:
        kind = item["kind"]
        label = item["label"]
        if kind == "box":
            rect = patches.Rectangle(
                (0.06, y - 0.017),
                0.10,
                0.025,
                facecolor=item["color"],
                edgecolor=item.get("edge", "#475569"),
                linewidth=item.get("lw", 0.9),
                linestyle=item.get("ls", "-"),
            )
            ax.add_patch(rect)
            ax.text(0.19, y - 0.004, label, color="#1E293B", fontsize=7.3, va="center")
        elif kind == "circle":
            diam_x = 0.036
            diam_y = diam_x * (width_px / max(height_px, 1))
            circ = patches.Ellipse(
                (0.11, y - 0.004),
                width=diam_x,
                height=diam_y,
                facecolor=item["color"],
                edgecolor="#0F172A",
                linewidth=0.9,
            )
            ax.add_patch(circ)
            ax.text(0.19, y - 0.004, label, color="#1E293B", fontsize=7.3, va="center")
        elif kind == "gradient":
            cmap = LinearSegmentedColormap.from_list("r", item["colors"])
            grad = np.linspace(0, 1, 64).reshape(1, -1)
            ax.imshow(grad, aspect="auto", cmap=cmap, extent=[0.06, 0.16, y - 0.017, y + 0.008], zorder=3)
            ax.add_patch(
                patches.Rectangle((0.06, y - 0.017), 0.10, 0.025, fill=False, edgecolor="#475569", lw=0.7, zorder=4)
            )
            ax.text(0.19, y - 0.004, label, color="#1E293B", fontsize=7.1, va="center")
        y -= step

    # Operational KPI summary block at bottom of sidebar
    summary = res["summary"]
    conf = summary["confidence"]
    live_m = res.get("live_metrics")
    y_kpi = min(y - 0.018, 0.31)
    ax.plot([0.06, 0.94], [y_kpi + 0.014, y_kpi + 0.014], color="#CBD5E1", lw=0.9)
    ax.text(0.06, y_kpi - 0.004, "RESUMEN OPERATIVO (UTM)", color="#0369A1", fontsize=8.2, fontweight="bold", va="top")

    kpi_lines = [
        f"Inundación nueva: {summary['flooded_ha']:,.1f} ha ({summary['flooded_pct_of_valid']:.1f}%)",
        f"Alta confianza (P>=0.8): {conf['high_conf_ha']:,.1f} ha",
        f"Agua permanente: {summary['perm_water_ha']:,.1f} ha",
        f"Polígonos / Focos: {summary['flood_polygon_count']:,}",
        f"AOI total: {summary['aoi_ha']:,.1f} ha",
    ]
    if live_m is not None:
        kpi_lines.append(f"Flood IoU (LabelHand): {live_m['iou']:.4f}")

    yk = y_kpi - 0.040
    for line in kpi_lines:
        ax.text(0.06, yk, line, color="#334155", fontsize=7.1, va="top")
        yk -= 0.034

    ax.text(
        0.06,
        0.024,
        "Nota: detecta agua superficial presente en la\nfecha satelital; no predice riesgo futuro.",
        color="#64748B",
        fontsize=6.3,
        va="bottom",
    )

    fig.savefig(out_path, dpi=dpi, facecolor="#F8FAFC")
    plt.close(fig)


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
) -> bytes:
    """Export a print-ready ISO 32000 Georeferenced GeoPDF (`.pdf`) containing:
    - Surrounding Esri World Imagery satellite context outside the ROI (optional)
    - Clipped active ROI overlays and dashed ROI boundary
    - Dynamic location title, readable model subtitle, North arrow, and bottom EPSG + scale bar
    - Crisp light-themed `REFERENCIAS` panel with cartographic symbols and UTM KPI summary."""
    import math
    import tempfile
    from pathlib import Path

    import numpy as np
    import rasterio
    from PIL import Image, ImageDraw
    from rasterio.shutil import copy as rio_copy
    from rasterio.transform import Affine

    from app.layers import (
        FLOOD_WATER_RGB,
        MODEL2_WATER_RGB,
        PERM_WATER_RGB,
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

    sc = res["scene"]
    valid_mask = res["valid_mask"]
    op = max(0.30, min(float(mask_opacity), 1.0))

    # Expand map frame around ROI (~26% padding per side) so surrounding satellite context is visible
    rw, rs, re_, rn = sc.bounds_wgs84
    lon_span = max(re_ - rw, 1e-4)
    lat_span = max(rn - rs, 1e-4)
    margin = 0.26 if include_basemap else 0.06
    fw = max(-179.99, rw - margin * lon_span)
    fe = min(179.99, re_ + margin * lon_span)
    fs = max(-85.0, rs - margin * lat_span)
    fn = min(85.0, rn + margin * lat_span)

    # True ground aspect ratio (accounting for cos(lat)) so cities/squares aren't stretched
    lat_mid = 0.5 * (fs + fn)
    ground_w = (fe - fw) * max(0.15, math.cos(math.radians(lat_mid)))
    ground_h = fn - fs
    aspect = max(0.68, min(1.50, ground_w / max(ground_h, 1e-6)))
    if aspect >= 1.0:
        out_w = 760
        out_h = max(480, round(out_w / aspect))
    else:
        out_h = 720
        out_w = max(500, round(out_h * aspect))

    # 1. Surrounding satellite basemap (Esri World Imagery) or clean light neutral fallback
    basemap_img = (
        _fetch_esri_basemap_wgs84(fw, fs, fe, fn, out_w, out_h)
        if include_basemap
        else None
    )
    has_basemap = basemap_img is not None
    if has_basemap:
        map_rgb = np.asarray(basemap_img, dtype=np.uint8).copy()
    else:
        map_rgb = np.full((out_h, out_w, 3), (226, 232, 240), dtype=np.uint8)

    # Exact ROI pixel box inside expanded map frame
    roi_x0 = max(0, round((rw - fw) / (fe - fw) * out_w))
    roi_x1 = min(out_w, round((re_ - fw) / (fe - fw) * out_w))
    roi_y0 = max(0, round((fn - rn) / (fn - fs) * out_h))
    roi_y1 = min(out_h, round((fn - rs) / (fn - fs) * out_h))
    roi_w = max(4, roi_x1 - roi_x0)
    roi_h = max(4, roi_y1 - roi_y0)

    def _paste_roi_layer(rgba_arr: np.ndarray, opacity_scale: float = 1.0, nearest: bool = False) -> None:
        resample = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
        ov_img = Image.fromarray(rgba_arr, mode="RGBA").resize((roi_w, roi_h), resample)
        ov_arr = np.asarray(ov_img, dtype=np.uint8)
        sub = map_rgb[roi_y0:roi_y1, roi_x0:roi_x1]
        map_rgb[roi_y0:roi_y1, roi_x0:roi_x1] = _alpha_composite_rgb(sub, ov_arr, opacity_scale)

    legend_entries: list[dict[str, Any]] = []
    if show_roi_outline:
        legend_entries.append(
            {"kind": "box", "color": "none", "edge": "#D97706", "ls": "--", "lw": 1.3, "label": "Área de interés (ROI)"}
        )

    # 2. Optional ROI base imagery layers (clipped strictly to valid_mask)
    if "s2_rgb" in active_layers and sc.s2 is not None:
        _paste_roi_layer(render_s2_rgb_rgba(sc.s2, valid_mask=valid_mask), 1.0)
        legend_entries.append({"kind": "box", "color": "#4B7A47", "label": "Sentinel-2 RGB Natural"})
    if "s1_sar" in active_layers and sc.s1 is not None:
        _paste_roi_layer(render_s1_rgba(sc.s1, valid_mask=valid_mask), 0.92)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#111827", "#6B7280", "#F9FAFB"], "label": "S1 SAR (Oscuro=agua · Claro=urbano)"}
        )

    # 3. Spectral indices & terrain (strictly clipped to valid_mask)
    if "mndwi" in active_layers and sc.s2 is not None:
        _paste_roi_layer(render_water_index_rgba(sc.s2, index="mndwi", valid_mask=valid_mask), 0.80)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#8C510A", "#F5F5F5", "#0066DC"], "label": "MNDWI (-0.5 seco -> +0.5 agua)"}
        )
    if "ndwi" in active_layers and sc.s2 is not None:
        _paste_roi_layer(render_water_index_rgba(sc.s2, index="ndwi", valid_mask=valid_mask), 0.80)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#8C510A", "#F5F5F5", "#0066DC"], "label": "NDWI (-0.5 seco -> +0.5 agua)"}
        )
    if "hand" in active_layers and sc.terrain is not None:
        _paste_roi_layer(render_hand_rgba(sc.terrain, valid_mask=valid_mask), 0.72)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#146EE0", "#78D078", "#E6A030"], "label": "HAND (0 m drenaje -> >=25 m)"}
        )
    if "low_hand" in active_layers and sc.terrain is not None:
        _paste_roi_layer(render_low_hand_rgba(sc.terrain, valid_mask=valid_mask), 0.70, nearest=True)
        legend_entries.append({"kind": "box", "color": "#6366F1", "label": "Zonas bajas (HAND < 2 m)"})
    if "slope" in active_layers and sc.terrain is not None:
        _paste_roi_layer(render_slope_rgba(sc.terrain, valid_mask=valid_mask), 0.72)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#1EC85A", "#E6D228", "#DC2626"], "label": "Pendiente (0° plano -> >=20°)"}
        )

    # 4. Water / flood masks & validation layers
    perm_mask = res["post"].perm_water_mask
    if "perm_water" in active_layers and perm_mask is not None and perm_mask.any():
        _paste_roi_layer(render_mask_rgba(perm_mask, rgb=PERM_WATER_RGB, alpha=220), op, nearest=True)
        legend_entries.append({"kind": "box", "color": "#0F3D91", "label": "Agua permanente (JRC+MERIT)"})

    m1_name = res["model_row"]["name"]
    m1_pretty = format_model_display_name(res["model_row"])
    if "flood_m1" in active_layers:
        _paste_roi_layer(render_mask_rgba(res["post"].flood_mask, rgb=FLOOD_WATER_RGB, alpha=220), op, nearest=True)
        legend_entries.append({"kind": "box", "color": "#00B4FF", "edge": "#0369A1", "label": f"Inundación ({m1_name})"})

    if "proba" in active_layers:
        _paste_roi_layer(render_probability_rgba(res["proba"], valid_mask), op)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#B4EBFF", "#0F4CFF"], "label": "Probabilidad (0.25 -> >=0.80)"}
        )

    if "flood_m2" in active_layers and res2 is not None:
        m2_name = res2["model_row"]["name"]
        _paste_roi_layer(render_mask_rgba(res2["post"].flood_mask, rgb=MODEL2_WATER_RGB, alpha=210), op, nearest=True)
        legend_entries.append({"kind": "box", "color": "#A855F7", "label": f"Inundación ({m2_name})"})

    if "comparison" in active_layers and res2 is not None:
        _paste_roi_layer(
            render_comparison_rgba(res["post"].flood_mask, res2["post"].flood_mask, valid_mask), op, nearest=True
        )
        legend_entries.append({"kind": "box", "color": "#008CFF", "label": "Consenso (M1 y M2)"})
        legend_entries.append({"kind": "box", "color": "#F97316", "label": f"Solo {m1_name}"})
        legend_entries.append({"kind": "box", "color": "#D946EF", "label": f"Solo {res2['model_row']['name']}"})

    if "error_map" in active_layers and sc.label is not None:
        _paste_roi_layer(
            render_error_map_rgba(sc.label, res["post"].raw_water_mask, valid_mask), op, nearest=True
        )
        legend_entries.append({"kind": "box", "color": "#22C55E", "label": "TP (Acierto agua)"})
        legend_entries.append({"kind": "box", "color": "#EF4444", "label": "FP (Falso positivo)"})
        legend_entries.append({"kind": "box", "color": "#FACC15", "label": "FN (Falso negativo)"})

    if has_basemap:
        legend_entries.append({"kind": "box", "color": "#6B8E5A", "edge": "#475569", "label": "Imagen satelital lindera (Esri)"})

    pil_map = Image.fromarray(map_rgb, mode="RGB")
    draw = ImageDraw.Draw(pil_map)

    def _wgs84_to_px(lon: float, lat: float) -> tuple[float, float]:
        px = (lon - fw) / max(fe - fw, 1e-9) * (out_w - 1)
        py = (fn - lat) / max(fn - fs, 1e-9) * (out_h - 1)
        return px, py

    # 5. Draw dashed ROI polygon boundary over the map
    if show_roi_outline:
        for ring in _extract_roi_outline_wgs84(sc, valid_mask):
            pts = [_wgs84_to_px(lon, lat) for lon, lat in ring]
            _draw_dashed_polyline(draw, pts, color=(217, 119, 6), halo_color=(255, 255, 255), width=2)

    # 6. Draw Top-5 Hotspot markers directly on the georeferenced map frame
    if "hotspots" in active_layers and res["summary"].get("hotspots"):
        for hs in res["summary"]["hotspots"][:5]:
            px_x, px_y = _wgs84_to_px(hs["lon"], hs["lat"])
            r = 8
            draw.ellipse(
                (round(px_x) - r, round(px_y) - r, round(px_x) + r, round(px_y) + r),
                fill=(255, 87, 34),
                outline=(255, 255, 255),
                width=2,
            )
        legend_entries.append({"kind": "circle", "color": "#FF5722", "label": "Focos críticos (Top 5)"})

    # 7. Assemble print-ready light cartographic sheet (150 DPI) with exact EPSG:4326 Affine + NEATLINE
    dpi = 150
    pad = 28
    hdr_h = 114
    ftr_h = 56
    leg_w = 435
    gap = 18

    page_w = pad + out_w + gap + leg_w + pad
    page_h = pad + hdr_h + gap + out_h + gap + ftr_h + pad
    map_x0 = pad
    map_y0 = pad + hdr_h + gap
    sidebar_h = out_h + gap + ftr_h

    # Resolve dynamic location title & human-readable model subtitle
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
        title = f"Zona de inundación de {loc_label}"

    date_parts = []
    if sc.s1_date:
        date_parts.append(f"S1: {sc.s1_date}")
    if sc.s2_date:
        date_parts.append(f"S2: {sc.s2_date}")
    date_str = "  |  ".join(date_parts) if date_parts else f"Escena: {sc.scene_id}"
    subtitle = f"Modelo: {m1_pretty}  |  {date_str}"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src_tif = tmp / "geopdf_sheet.tif"
        hdr_png = tmp / "header.png"
        ftr_png = tmp / "footer.png"
        leg_png = tmp / "legend.png"
        out_pdf = tmp / "flood_map.pdf"

        _render_geopdf_header_png(
            hdr_png,
            width_px=page_w - 2 * pad,
            height_px=hdr_h,
            title=title,
            subtitle=subtitle,
        )
        _render_geopdf_footer_png(
            ftr_png,
            width_px=out_w,
            height_px=ftr_h,
            roi_bounds_wgs84=sc.bounds_wgs84,
            frame_bounds_wgs84=(fw, fs, fe, fn),
            has_basemap=has_basemap,
            opacity_pct=int(op * 100),
        )
        _render_geopdf_legend_png(
            leg_png,
            width_px=leg_w,
            height_px=sidebar_h,
            legend_entries=legend_entries,
            res=res,
        )

        # Clean white print canvas
        sheet = Image.new("RGB", (page_w, page_h), (255, 255, 255))
        hdr_img = Image.open(hdr_png).convert("RGB").resize((page_w - 2 * pad, hdr_h), Image.Resampling.LANCZOS)
        ftr_img = Image.open(ftr_png).convert("RGB").resize((out_w, ftr_h), Image.Resampling.LANCZOS)
        leg_img = Image.open(leg_png).convert("RGB").resize((leg_w, sidebar_h), Image.Resampling.LANCZOS)

        sheet.paste(hdr_img, (pad, pad))
        sheet.paste(pil_map, (map_x0, map_y0))
        sheet.paste(ftr_img, (map_x0, map_y0 + out_h + gap))
        sheet.paste(leg_img, (map_x0 + out_w + gap, map_y0))

        # Crisp dark-slate frame around the georeferenced map viewport
        frame_draw = ImageDraw.Draw(sheet)
        frame_draw.rectangle(
            (map_x0 - 1, map_y0 - 1, map_x0 + out_w, map_y0 + out_h),
            outline=(71, 85, 105),
            width=2,
        )

        # Exact Affine transform mapping pixel (map_x0..map_x0+out_w, map_y0..map_y0+out_h) -> expanded frame WGS84
        scale_x = (fe - fw) / out_w
        scale_y = -(fn - fs) / out_h
        origin_x = fw - map_x0 * scale_x
        origin_y = fn - map_y0 * scale_y
        sheet_transform = Affine(scale_x, 0.0, origin_x, 0.0, scale_y, origin_y)
        neatline_wkt = f"POLYGON (({fw} {fs}, {fe} {fs}, {fe} {fn}, {fw} {fn}, {fw} {fs}))"

        sheet_arr = np.transpose(np.asarray(sheet, dtype=np.uint8), (2, 0, 1))
        with rasterio.open(
            src_tif,
            "w",
            driver="GTiff",
            height=page_h,
            width=page_w,
            count=3,
            dtype="uint8",
            crs="EPSG:4326",
            transform=sheet_transform,
        ) as dst:
            dst.write(sheet_arr)

        rio_copy(
            src_tif,
            out_pdf,
            driver="PDF",
            DPI=dpi,
            GEO_ENCODING="ISO32000",
            NEATLINE=neatline_wkt,
            TITLE=title,
            AUTHOR="Flood Mapper MVP",
            SUBJECT=f"Detección de agua superficial — {m1_pretty}",
        )
        return out_pdf.read_bytes()

