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


def _render_geopdf_header_png(
    out_path: Any,
    *,
    width_px: int,
    height_px: int,
    title: str,
    subtitle: str,
    bounds_wgs84: tuple[float, float, float, float],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dpi = 150
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#11161F")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#11161F")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    west, south, east, north = bounds_wgs84
    ax.text(0.02, 0.66, title, color="#F8FAFC", fontsize=11.5, fontweight="bold", va="center")
    ax.text(0.02, 0.28, subtitle, color="#94A3B8", fontsize=7.8, va="center")
    ax.text(
        0.92,
        0.28,
        f"EPSG:4326 | [{south:.3f}, {west:.3f}] a [{north:.3f}, {east:.3f}]",
        color="#CBD5E1",
        fontsize=7.0,
        ha="right",
        va="center",
    )
    # Crisp North arrow symbol
    ax.annotate(
        "",
        xy=(0.965, 0.86),
        xytext=(0.965, 0.34),
        arrowprops={"arrowstyle": "-|>", "color": "#00B4FF", "lw": 1.6},
    )
    ax.text(0.965, 0.16, "N", color="#F8FAFC", fontsize=8.5, fontweight="bold", ha="center", va="center")

    fig.savefig(out_path, dpi=dpi, facecolor="#11161F")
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
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#11161F")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#11161F")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.06, 0.96, "REFERENCIAS (CAPAS ACTIVAS)", color="#F8FAFC", fontsize=8.5, fontweight="bold", va="top")
    ax.plot([0.06, 0.94], [0.925, 0.925], color="#334155", lw=0.8)

    y = 0.89
    step = min(0.062, 0.56 / max(len(legend_entries), 1))
    for item in legend_entries:
        kind = item["kind"]
        label = item["label"]
        if kind == "box":
            rect = patches.Rectangle(
                (0.06, y - 0.018),
                0.10,
                0.026,
                facecolor=item["color"],
                edgecolor=item.get("edge", "#CBD5E1"),
                linewidth=0.8,
                linestyle=item.get("ls", "-"),
            )
            ax.add_patch(rect)
            ax.text(0.19, y - 0.005, label, color="#E2E8F0", fontsize=7.2, va="center")
        elif kind == "circle":
            diam_x = 0.036
            diam_y = diam_x * (width_px / max(height_px, 1))
            circ = patches.Ellipse(
                (0.11, y - 0.005),
                width=diam_x,
                height=diam_y,
                facecolor=item["color"],
                edgecolor="#FFFFFF",
                linewidth=1.0,
            )
            ax.add_patch(circ)
            ax.text(0.19, y - 0.005, label, color="#E2E8F0", fontsize=7.2, va="center")
        elif kind == "gradient":
            cmap = LinearSegmentedColormap.from_list("r", item["colors"])
            grad = np.linspace(0, 1, 64).reshape(1, -1)
            ax.imshow(grad, aspect="auto", cmap=cmap, extent=[0.06, 0.16, y - 0.018, y + 0.008], zorder=3)
            ax.add_patch(
                patches.Rectangle((0.06, y - 0.018), 0.10, 0.026, fill=False, edgecolor="#64748B", lw=0.6, zorder=4)
            )
            ax.text(0.19, y - 0.005, label, color="#E2E8F0", fontsize=7.0, va="center")
        y -= step

    # Operational KPI summary block at bottom of sidebar
    summary = res["summary"]
    conf = summary["confidence"]
    live_m = res.get("live_metrics")
    y_kpi = min(y - 0.02, 0.32)
    ax.plot([0.06, 0.94], [y_kpi + 0.015, y_kpi + 0.015], color="#334155", lw=0.8)
    ax.text(0.06, y_kpi - 0.005, "RESUMEN OPERATIVO (UTM)", color="#00B4FF", fontsize=8.0, fontweight="bold", va="top")

    kpi_lines = [
        f"Inundación nueva: {summary['flooded_ha']:,.1f} ha ({summary['flooded_pct_of_valid']:.1f}%)",
        f"Alta confianza (P>=0.8): {conf['high_conf_ha']:,.1f} ha",
        f"Agua permanente: {summary['perm_water_ha']:,.1f} ha",
        f"Polígonos / Focos: {summary['flood_polygon_count']:,}",
        f"AOI total: {summary['aoi_ha']:,.1f} ha",
    ]
    if live_m is not None:
        kpi_lines.append(f"Flood IoU (LabelHand): {live_m['iou']:.4f}")

    yk = y_kpi - 0.042
    for line in kpi_lines:
        ax.text(0.06, yk, line, color="#CBD5E1", fontsize=7.0, va="top")
        yk -= 0.036

    ax.text(
        0.06,
        0.025,
        "Nota: detecta agua superficial presente en la\nfecha satelital; no predice riesgo futuro.",
        color="#64748B",
        fontsize=6.2,
        va="bottom",
    )

    fig.savefig(out_path, dpi=dpi, facecolor="#11161F")
    plt.close(fig)


def build_geopdf_map(
    res: dict[str, Any],
    *,
    active_layers: list[str],
    res2: dict[str, Any] | None = None,
    mask_opacity: float = 0.85,
) -> bytes:
    """Export an ISO 32000 Georeferenced GeoPDF (`.pdf`) containing the clipped AOI map,
    selected active layers, hotspot markers, metadata banner, and cartographic color legend."""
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
    h, w = valid_mask.shape
    op = max(0.30, min(float(mask_opacity), 1.0))

    # Dark neutral canvas outside valid_mask so clipped AOI polygon edges stand out cleanly
    comp = np.full((h, w, 3), (22, 27, 34), dtype=np.uint8)
    legend_entries: list[dict[str, Any]] = []

    # 1. Base imagery
    if "s2_rgb" in active_layers and sc.s2 is not None:
        comp = _alpha_composite_rgb(comp, render_s2_rgb_rgba(sc.s2, valid_mask=valid_mask))
        legend_entries.append({"kind": "box", "color": "#4B7A47", "label": "Sentinel-2 RGB Natural"})
    elif "s1_sar" in active_layers:
        comp = _alpha_composite_rgb(comp, render_s1_rgba(sc.s1))
        legend_entries.append(
            {"kind": "gradient", "colors": ["#D94646", "#22C55E", "#3B82F6"], "label": "S1 SAR (R=VV G=VH B=VV-VH)"}
        )

    # 2. Spectral indices & terrain (strictly clipped to valid_mask)
    if "mndwi" in active_layers and sc.s2 is not None:
        comp = _alpha_composite_rgb(comp, render_water_index_rgba(sc.s2, index="mndwi", valid_mask=valid_mask), 0.85)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#8C510A", "#F5F5F5", "#0066DC"], "label": "MNDWI (-0.5 seco -> +0.5 agua)"}
        )
    if "ndwi" in active_layers and sc.s2 is not None:
        comp = _alpha_composite_rgb(comp, render_water_index_rgba(sc.s2, index="ndwi", valid_mask=valid_mask), 0.85)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#8C510A", "#F5F5F5", "#0066DC"], "label": "NDWI (-0.5 seco -> +0.5 agua)"}
        )
    if "hand" in active_layers and sc.terrain is not None:
        comp = _alpha_composite_rgb(comp, render_hand_rgba(sc.terrain, valid_mask=valid_mask), 0.78)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#146EE0", "#78D078", "#E6A030"], "label": "HAND (0 m drenaje -> >=25 m)"}
        )
    if "low_hand" in active_layers and sc.terrain is not None:
        comp = _alpha_composite_rgb(comp, render_low_hand_rgba(sc.terrain, valid_mask=valid_mask), 0.75)
        legend_entries.append({"kind": "box", "color": "#6366F1", "label": "Zonas bajas (HAND < 2 m)"})
    if "slope" in active_layers and sc.terrain is not None:
        comp = _alpha_composite_rgb(comp, render_slope_rgba(sc.terrain, valid_mask=valid_mask), 0.78)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#1EC85A", "#E6D228", "#DC2626"], "label": "Pendiente (0° plano -> >=20°)"}
        )

    # 3. Water / flood masks & validation layers
    perm_mask = res["post"].perm_water_mask
    if "perm_water" in active_layers and perm_mask is not None and perm_mask.any():
        comp = _alpha_composite_rgb(comp, render_mask_rgba(perm_mask, rgb=PERM_WATER_RGB, alpha=220), op)
        legend_entries.append({"kind": "box", "color": "#0F3D91", "label": "Agua permanente (JRC+MERIT)"})

    m1_name = res["model_row"]["name"]
    if "flood_m1" in active_layers:
        comp = _alpha_composite_rgb(comp, render_mask_rgba(res["post"].flood_mask, rgb=FLOOD_WATER_RGB, alpha=215), op)
        legend_entries.append({"kind": "box", "color": "#00B4FF", "edge": "#0077B6", "label": f"Inundación {m1_name}"})

    if "proba" in active_layers:
        comp = _alpha_composite_rgb(comp, render_probability_rgba(res["proba"], valid_mask), op)
        legend_entries.append(
            {"kind": "gradient", "colors": ["#B4EBFF", "#0F4CFF"], "label": "Probabilidad (0.25 -> >=0.80)"}
        )

    if "flood_m2" in active_layers and res2 is not None:
        m2_name = res2["model_row"]["name"]
        comp = _alpha_composite_rgb(comp, render_mask_rgba(res2["post"].flood_mask, rgb=MODEL2_WATER_RGB, alpha=205), op)
        legend_entries.append({"kind": "box", "color": "#A855F7", "label": f"Inundación {m2_name}"})

    if "comparison" in active_layers and res2 is not None:
        comp = _alpha_composite_rgb(
            comp, render_comparison_rgba(res["post"].flood_mask, res2["post"].flood_mask, valid_mask), op
        )
        legend_entries.append({"kind": "box", "color": "#008CFF", "label": "Consenso (M1 y M2)"})
        legend_entries.append({"kind": "box", "color": "#F97316", "label": f"Solo {m1_name}"})
        legend_entries.append({"kind": "box", "color": "#D946EF", "label": f"Solo {res2['model_row']['name']}"})

    if "error_map" in active_layers and sc.label is not None:
        comp = _alpha_composite_rgb(
            comp, render_error_map_rgba(sc.label, res["post"].raw_water_mask, valid_mask), op
        )
        legend_entries.append({"kind": "box", "color": "#22C55E", "label": "TP (Acierto agua)"})
        legend_entries.append({"kind": "box", "color": "#EF4444", "label": "FP (Falso positivo)"})
        legend_entries.append({"kind": "box", "color": "#FACC15", "label": "FN (Falso negativo)"})

    # Upscale/normalize to crisp printable dimensions (~720 px on long side, exact bounds preserved)
    pil_map = Image.fromarray(comp, mode="RGB")
    target_long = 720
    scale = target_long / max(w, h)
    out_w = max(320, round(w * scale))
    out_h = max(320, round(h * scale))
    pil_map = pil_map.resize((out_w, out_h), Image.Resampling.BILINEAR)

    # 4. Draw Top-5 Hotspot markers directly on the georeferenced map canvas
    west, south, east, north = sc.bounds_wgs84
    if "hotspots" in active_layers and res["summary"].get("hotspots"):
        draw = ImageDraw.Draw(pil_map)
        for hs in res["summary"]["hotspots"][:5]:
            px_x = round((hs["lon"] - west) / max(east - west, 1e-9) * (out_w - 1))
            px_y = round((north - hs["lat"]) / max(north - south, 1e-9) * (out_h - 1))
            r = 8
            draw.ellipse((px_x - r, px_y - r, px_x + r, px_y + r), fill=(255, 87, 34), outline=(255, 255, 255), width=2)
        legend_entries.append({"kind": "circle", "color": "#FF5722", "label": "Focos críticos (Top 5)"})

    # GDAL PDF unified cartographic sheet (150 DPI) with exact EPSG:4326 Affine + NEATLINE
    dpi = 150
    pad = 28
    hdr_h = 110
    leg_w = 430
    gap = 20

    page_w = pad + out_w + gap + leg_w + pad
    page_h = pad + hdr_h + gap + out_h + pad
    map_x0 = pad
    map_y0 = pad + hdr_h + gap

    title = f"Flood Mapper MVP — {sc.scene_id} ({sc.event_name or sc.source})"
    subtitle = (
        f"Modelo: {m1_name} (Cfg {res['model_row']['config']}) | "
        f"S1: {sc.s1_date or 'N/D'} | S2: {sc.s2_date or 'N/D'} | Opacidad: {int(op * 100)}%"
    )

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src_tif = tmp / "geopdf_sheet.tif"
        hdr_png = tmp / "header.png"
        leg_png = tmp / "legend.png"
        out_pdf = tmp / "flood_map.pdf"

        _render_geopdf_header_png(
            hdr_png,
            width_px=page_w - 2 * pad,
            height_px=hdr_h,
            title=title,
            subtitle=subtitle,
            bounds_wgs84=sc.bounds_wgs84,
        )
        _render_geopdf_legend_png(
            leg_png,
            width_px=leg_w,
            height_px=out_h,
            legend_entries=legend_entries,
            res=res,
        )

        # Assemble full dark cartographic sheet
        sheet = Image.new("RGB", (page_w, page_h), (13, 17, 23))
        hdr_img = Image.open(hdr_png).convert("RGB").resize((page_w - 2 * pad, hdr_h), Image.Resampling.LANCZOS)
        leg_img = Image.open(leg_png).convert("RGB").resize((leg_w, out_h), Image.Resampling.LANCZOS)
        sheet.paste(hdr_img, (pad, pad))
        sheet.paste(pil_map, (map_x0, map_y0))
        sheet.paste(leg_img, (map_x0 + out_w + gap, map_y0))

        # Subtle crisp border around the georeferenced map frame
        frame_draw = ImageDraw.Draw(sheet)
        frame_draw.rectangle(
            (map_x0 - 1, map_y0 - 1, map_x0 + out_w, map_y0 + out_h),
            outline=(56, 189, 248),
            width=2,
        )

        # Exact Affine transform mapping pixel (map_x0..map_x0+out_w, map_y0..map_y0+out_h) -> WGS84 bounds
        scale_x = (east - west) / out_w
        scale_y = -(north - south) / out_h
        origin_x = west - map_x0 * scale_x
        origin_y = north - map_y0 * scale_y
        sheet_transform = Affine(scale_x, 0.0, origin_x, 0.0, scale_y, origin_y)
        neatline_wkt = (
            f"POLYGON (({west} {south}, {east} {south}, {east} {north}, {west} {north}, {west} {south}))"
        )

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
            SUBJECT="Detección de agua superficial (Sentinel-1/2 + Terreno)",
        )
        return out_pdf.read_bytes()
