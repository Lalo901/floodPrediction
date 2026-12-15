"""Flood Mapper MVP — Streamlit application (Offline Sen1Floods11 + Upload GeoTIFF + Live GEE).

Map-first, icon-free desktop-GIS layout with:
  - Compact top menu bar (Mapa, Modelos, Historial, Datos, Herramientas, Complementos, Ayuda, Asistente IA).
  - Always-visible interactive base map on startup with Satellite / Streets / Relief / Dark switcher
    and Country/City/Coordinates geocoding search bar.
  - Slim toggleable left Data dock (1-3) and right scrollable AI Assistant dock.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from folium.plugins import Draw, Fullscreen, MousePosition
from shapely.geometry import shape as shapely_shape
from streamlit_folium import st_folium

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.assistant_panel import render_assistant_dock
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
    rgba_to_data_url,
)
from app.plugins_panel import (
    get_cached_lowland_buffer,
    render_geopdf_export_section,
    render_plugins_popover_content,
    render_references_popover_content,
    render_tools_popover_content,
)
from core.analytics import (
    check_config_b_eligibility,
    compute_s1_s2_lag_days,
    compute_scene_reliability_badge,
    save_analysis_record,
    summarize_analysis,
)
from core.data import (
    SceneBundle,
    SlidingWindowRateLimiter,
    build_bbox_polygon_around_point,
    fetch_gee_s2_only_scene,
    fetch_gee_scene,
    gee_is_configured,
    list_gee_s1_scenes,
    list_gee_s2_scenes,
    list_offline_chips,
    load_offline_scene,
    load_uploaded_geotiff,
    save_scene_as_demo_stack,
)
from core.db import (
    DEFAULT_DB_PATH,
    DEFAULT_METADATA_GEOJSON,
    get_connection,
    init_db,
    list_events,
    seed_events_from_geojson,
)
from core.geocoding import geocode_place
from core.metrics import compute_binary_metrics
from core.optical import (
    OPTICAL_MODEL_NAME,
    ensure_optical_model_registered,
    predict_s2_mndwi_terrain,
)
from core.postproc import export_raster_geotiff, export_vector, run_postprocessing
from core.registry import list_models, load_model

st.set_page_config(
    page_title="Flood Mapper MVP",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_MODE = os.getenv("APP_MODE", "local")
OUTPUTS_DIR = PROJECT_ROOT / "data" / "outputs"
MAX_STORED_OUTPUT_FILES = 60  # ~20 analyses x 3 files to protect ephemeral Space disk

BASEMAP_SPECS: dict[str, dict[str, Any]] = {
    "Satélite": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri World Imagery",
        "label": "Satélite (Esri)",
        "max_zoom": 19,
        "max_native_zoom": 17,
    },
    "Argenmap": {
        "tiles": (
            "https://wms.ign.gob.ar/geoserver/gwc/service/wmts?"
            "layer=capabaseargenmap&style=default&tilematrixset=EPSG:3857"
            "&Service=WMTS&Request=GetTile&Version=1.0.0&Format=image/png"
            "&TileMatrix=EPSG:3857:{z}&TileCol={x}&TileRow={y}"
        ),
        "attr": "Instituto Geográfico Nacional (IGN Argentina) — Argenmap",
        "label": "Argenmap (IGN)",
        "max_zoom": 19,
        "max_native_zoom": 17,
    },
    "Calles": {
        "tiles": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "attr": "© OpenStreetMap contributors",
        "label": "Calles (OSM)",
        "max_zoom": 19,
        "max_native_zoom": 19,
    },
    "Relieve": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri World Topographic Map (HERE, Garmin, FAO, NOAA, USGS)",
        "label": "Relieve (Esri Topo)",
        "max_zoom": 19,
        "max_native_zoom": 17,
    },
    "Oscuro": {
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        "reference_tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        "attr": "Esri Dark Gray Canvas",
        "label": "Oscuro (Esri Dark)",
        "max_zoom": 19,
        "max_native_zoom": 16,
    },
}

_LAYER_CONTROL_CSS = """
<style>
.leaflet-control-layers {
    background: rgba(15, 23, 42, 0.92) !important;
    backdrop-filter: blur(6px) !important;
    -webkit-backdrop-filter: blur(6px) !important;
    color: #E5E7EB !important;
    border: 1px solid #334155 !important;
    border-radius: 7px !important;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.48) !important;
}
.leaflet-control-layers-expanded {
    width: 256px !important;
    max-width: 268px !important;
    max-height: 350px !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    padding: 7px 9px !important;
    font-size: 11.5px !important;
    line-height: 1.38 !important;
    scrollbar-width: thin;
    scrollbar-color: #64748B #0F172A;
}
.leaflet-control-layers-expanded::-webkit-scrollbar {
    width: 6px;
}
.leaflet-control-layers-expanded::-webkit-scrollbar-track {
    background: #0F172A;
}
.leaflet-control-layers-expanded::-webkit-scrollbar-thumb {
    background: #64748B;
    border-radius: 3px;
}
.leaflet-control-layers label {
    color: #E2E8F0 !important;
    margin-bottom: 3px !important;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    display: block !important;
    cursor: pointer !important;
}
.leaflet-control-layers label:hover {
    color: #FFFFFF !important;
}
.leaflet-control-layers-separator {
    border-top: 1px solid #334155 !important;
    margin: 5px 0 !important;
}
.fm-layer-section-hdr {
    font-size: 9.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: #94A3B8 !important;
    margin: 1px 0 4px 1px !important;
    user-select: none !important;
}
.fm-tech-toggle {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    width: 100% !important;
    margin: 6px 0 2px 0 !important;
    padding: 5px 8px !important;
    background: rgba(30, 41, 59, 0.85) !important;
    color: #CBD5E1 !important;
    border: 1px solid #334155 !important;
    border-radius: 5px !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    text-align: left !important;
    transition: background 0.14s ease, border-color 0.14s ease, color 0.14s ease !important;
}
.fm-tech-toggle:hover {
    background: rgba(51, 65, 85, 0.92) !important;
    border-color: #64748B !important;
    color: #F8FAFC !important;
}
.fm-tech-toggle.has-active {
    border-color: rgba(56, 189, 248, 0.7) !important;
    color: #E0F2FE !important;
}
.fm-tech-group {
    margin: 4px 0 2px 2px !important;
    padding: 4px 0 2px 8px !important;
    border-left: 2px solid rgba(56, 189, 248, 0.40) !important;
    background: rgba(15, 23, 42, 0.45) !important;
    border-radius: 0 4px 4px 0 !important;
}
.fm-tech-group label {
    color: #CBD5E1 !important;
    font-size: 11px !important;
}
/* Translucent glassmorphic tooltips so underlying water polygons stay visible on hover */
.leaflet-tooltip,
.leaflet-tooltip.foliumtooltip {
    background: rgba(15, 23, 42, 0.68) !important;
    backdrop-filter: blur(4px) !important;
    -webkit-backdrop-filter: blur(4px) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(56, 189, 248, 0.55) !important;
    border-radius: 6px !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.32) !important;
    padding: 5px 9px !important;
    font-size: 11.5px !important;
    line-height: 1.35 !important;
    pointer-events: none !important;
}
.leaflet-tooltip table,
.leaflet-tooltip.foliumtooltip table {
    border-collapse: collapse !important;
    margin: 0 !important;
}
.leaflet-tooltip th,
.leaflet-tooltip.foliumtooltip th {
    color: #94A3B8 !important;
    font-weight: 600 !important;
    text-align: left !important;
    padding: 1px 8px 1px 0 !important;
}
.leaflet-tooltip td,
.leaflet-tooltip.foliumtooltip td {
    color: #F8FAFC !important;
    font-weight: 500 !important;
    padding: 1px 0 !important;
}
.leaflet-tooltip-top::before { border-top-color: rgba(15, 23, 42, 0.68) !important; }
.leaflet-tooltip-bottom::before { border-bottom-color: rgba(15, 23, 42, 0.68) !important; }
.leaflet-tooltip-left::before { border-left-color: rgba(15, 23, 42, 0.68) !important; }
.leaflet-tooltip-right::before { border-right-color: rgba(15, 23, 42, 0.68) !important; }
/* Matching dark-slate popups on click */
.leaflet-popup-content-wrapper {
    background: rgba(15, 23, 42, 0.90) !important;
    backdrop-filter: blur(6px) !important;
    -webkit-backdrop-filter: blur(6px) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(56, 189, 248, 0.50) !important;
    border-radius: 7px !important;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45) !important;
}
.leaflet-popup-tip {
    background: rgba(15, 23, 42, 0.90) !important;
}
.leaflet-popup-content {
    color: #F8FAFC !important;
    font-size: 12px !important;
    margin: 8px 11px !important;
}
.leaflet-popup-content th {
    color: #94A3B8 !important;
    padding-right: 8px !important;
    text-align: left !important;
}
.leaflet-popup-content td {
    color: #F8FAFC !important;
}
.leaflet-container .leaflet-control-mouseposition {
    margin: 0 0 6px 10px !important;
    background: rgba(15, 23, 42, 0.88) !important;
    color: #F1F5F9 !important;
    border: 1px solid #334155 !important;
    border-radius: 4px !important;
    padding: 3px 9px !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important;
    font-size: 11px !important;
    white-space: nowrap !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.35) !important;
}
</style>
"""


@st.cache_resource
def _init_database() -> None:
    init_db(DEFAULT_DB_PATH)
    if not list_events(DEFAULT_DB_PATH) and DEFAULT_METADATA_GEOJSON.exists():
        seed_events_from_geojson(DEFAULT_METADATA_GEOJSON, DEFAULT_DB_PATH)


@st.cache_resource
def _cached_load_model(model_name: str):
    return load_model(model_name, DEFAULT_DB_PATH)


@st.cache_resource(max_entries=8)
def _cached_load_offline_scene(stem: str) -> SceneBundle:
    return load_offline_scene(stem, DEFAULT_DB_PATH)


@st.cache_resource
def _get_gee_rate_limiter() -> SlidingWindowRateLimiter:
    max_calls = int(os.getenv("GEE_MAX_DOWNLOADS_PER_10MIN", "5"))
    return SlidingWindowRateLimiter(max_calls=max_calls, window_seconds=600.0)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_geocode(query: str) -> list[dict[str, Any]]:
    return geocode_place(query, limit=5)


def _prune_old_outputs(max_files: int = MAX_STORED_OUTPUT_FILES) -> None:
    if not OUTPUTS_DIR.exists():
        return
    files = sorted(OUTPUTS_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[max_files:]:
        if old.is_file():
            old.unlink(missing_ok=True)


_UNIFORM_POPOVER_CSS = """
<style>
.stMainBlockContainer,
[data-testid="stMainBlockContainer"] {
    padding-top: 0.55rem !important;
    padding-bottom: 0.75rem !important;
    padding-left: 0.95rem !important;
    padding-right: 0.95rem !important;
    max-width: 100% !important;
}
header[data-testid="stHeader"] {
    height: 1.6rem !important;
    background: transparent !important;
}
[data-testid="stPopoverBody"] {
    width: 390px !important;
    min-width: 390px !important;
    max-width: 390px !important;
    max-height: 460px !important;
    overflow-y: auto !important;
}
</style>
"""


def _safe_output_file(raw_path: str | None) -> Path | None:
    """Resolve a DB-stored export path and ensure it strictly resides inside `data/outputs/`."""
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    try:
        resolved = candidate.resolve()
        if resolved.is_relative_to(OUTPUTS_DIR.resolve()) and resolved.is_file():
            return resolved
    except (OSError, ValueError):
        return None
    return None


def _list_recent_analyses(limit: int = 20) -> list[dict[str, Any]]:
    with get_connection(DEFAULT_DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.created_at, e.name AS event, a.s1_date, a.s2_date, a.cloud_pct,
                   m.name AS model_name, m.config, a.flooded_ha, a.perm_water_ha, a.live_iou,
                   a.raster_path, a.vector_path
            FROM analyses a
            LEFT JOIN models m ON a.model_id = m.id
            LEFT JOIN events e ON a.event_id = e.id
            ORDER BY a.id DESC
            LIMIT ?;
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def _add_basemap_layers(m: folium.Map, active_basemap: str = "Satélite") -> None:
    """Attach the active basemap (switched via toolbar) and inject compact scrollable LayerControl CSS."""
    active = BASEMAP_SPECS.get(active_basemap, BASEMAP_SPECS["Satélite"])
    max_z = int(active.get("max_zoom", 19))
    max_native_z = int(active.get("max_native_zoom", max_z))
    folium.TileLayer(
        tiles=active["tiles"],
        attr=active["attr"],
        name=active["label"],
        max_zoom=max_z,
        max_native_zoom=max_native_z,
        overlay=False,
        control=False,
        show=True,
    ).add_to(m)
    if active.get("reference_tiles"):
        folium.TileLayer(
            tiles=active["reference_tiles"],
            attr=active["attr"],
            name=f"{active['label']} Labels",
            max_zoom=max_z,
            max_native_zoom=max_native_z,
            overlay=True,
            control=False,
            show=True,
        ).add_to(m)
    m.get_root().header.add_child(folium.Element(_LAYER_CONTROL_CSS))


def _build_base_explorer_map(
    *,
    active_basemap: str,
    enable_draw: bool = False,
    preview_scene: SceneBundle | None = None,
    geo_target: dict[str, Any] | None = None,
    active_polygon_geojson: dict[str, Any] | None = None,
) -> folium.Map:
    """Always-visible interactive base map (supports Satellite toggle, search jump, and GEE Draw)."""
    center = [-14.8, -64.9]
    zoom = 5

    if active_polygon_geojson is not None and enable_draw:
        _ap = shapely_shape(active_polygon_geojson)
        w_p, s_p, e_p, n_p = _ap.bounds
        center = [(s_p + n_p) / 2.0, (w_p + e_p) / 2.0]
        zoom = 11
    elif geo_target is not None:
        center = [geo_target["lat"], geo_target["lon"]]
        zoom = int(geo_target.get("zoom", 11))
    elif preview_scene is not None and not enable_draw:
        west, south, east, north = preview_scene.bounds_wgs84
        center = [(south + north) / 2.0, (west + east) / 2.0]
        zoom = 12

    m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
    _add_basemap_layers(m, active_basemap=active_basemap)

    if active_polygon_geojson is not None and enable_draw:
        _ap = shapely_shape(active_polygon_geojson)
        w_p, s_p, e_p, n_p = _ap.bounds
        folium.GeoJson(
            active_polygon_geojson,
            style_function=lambda _f: {
                "color": "#00B4FF",
                "weight": 2.5,
                "dashArray": "6",
                "fillColor": "#00B4FF",
                "fillOpacity": 0.14,
            },
            tooltip="Polígono activo (AOI GEE)",
        ).add_to(m)
        m.fit_bounds([[s_p, w_p], [n_p, e_p]], padding=(28, 28))
    elif geo_target is not None:
        if geo_target.get("bounds"):
            m.fit_bounds(geo_target["bounds"])
        folium.CircleMarker(
            location=[geo_target["lat"], geo_target["lon"]],
            radius=6,
            color="#FFFFFF",
            weight=2,
            fill=True,
            fill_color="#00B4FF",
            fill_opacity=0.9,
            tooltip=geo_target["display_name"],
        ).add_to(m)
    elif preview_scene is not None and not enable_draw:
        west, south, east, north = preview_scene.bounds_wgs84
        bounds = [[south, west], [north, east]]
        folium.Rectangle(
            bounds=bounds,
            color="#00B4FF",
            weight=2,
            dash_array="6",
            fill=True,
            fill_color="#00B4FF",
            fill_opacity=0.12,
            tooltip=f"Escena seleccionada: {preview_scene.scene_id} ({preview_scene.event_name})",
        ).add_to(m)
        m.fit_bounds(bounds)

    if enable_draw:
        Draw(
            export=False,
            draw_options={"polyline": False, "circle": False, "marker": False, "circlemarker": False},
        ).add_to(m)

    _add_gis_controls(m)
    return m


def _add_gis_controls(m: folium.Map) -> None:
    """Attach standard desktop-GIS controls: Fullscreen toggle and live WGS84 MousePosition."""
    Fullscreen(
        position="topleft",
        title="Pantalla completa",
        title_cancel="Salir de pantalla completa",
        force_separate_button=True,
    ).add_to(m)
    MousePosition(
        position="bottomleft",
        separator=" · ",
        empty_string="WGS84: mover cursor",
        lng_first=False,
        num_digits=5,
        prefix="WGS84 ",
    ).add_to(m)


def _get_cached_interactive_flood_geojson(
    res: dict[str, Any],
    *,
    max_polygons: int = 250,
) -> tuple[dict[str, Any] | None, bool]:
    """Build and cache a lightweight, topologically simplified GeoJSON dict for interactive hover/popup."""
    cache: dict[tuple[Any, Any], tuple[dict[str, Any] | None, bool]] = st.session_state.setdefault(
        "_flood_vector_cache", {}
    )
    scene: SceneBundle = res["scene"]
    key = (res.get("analysis_id"), scene.scene_id)
    if key in cache:
        return cache[key]
    if len(cache) >= 4:
        cache.clear()

    flood_gdf = res["post"].flood_gdf
    if flood_gdf is None or len(flood_gdf) == 0:
        cache[key] = (None, True)
        return None, True

    total_polys = len(flood_gdf)
    is_complete = total_polys <= max_polygons
    sub = flood_gdf.sort_values("area_ha", ascending=False).head(max_polygons).copy()
    if sub.crs is not None and sub.crs.to_epsg() != 4326:
        sub = sub.to_crs("EPSG:4326")

    # Adaptive simplification (~0.75 px) keeps st_folium iframe snappy even on 35x35 km macro-basins
    west, south, east, north = scene.bounds_wgs84
    h_px, w_px = res["post"].flood_mask.shape
    px_deg = max((east - west) / max(w_px, 1), (north - south) / max(h_px, 1))
    sub["geometry"] = sub.geometry.simplify(px_deg * 0.75, preserve_topology=True)

    has_centroids = "centroid_lat" in sub.columns and "centroid_lon" in sub.columns
    if not has_centroids:
        utm_crs = sub.estimate_utm_crs()
        pts = sub.to_crs(utm_crs).geometry.centroid.to_crs("EPSG:4326")
        sub["centroid_lat"] = [round(float(p.y), 5) for p in pts]
        sub["centroid_lon"] = [round(float(p.x), 5) for p in pts]

    has_conf = "conf_pct" in sub.columns
    sub["zona"] = [f"Polígono #{i}" for i in range(1, len(sub) + 1)]
    sub["area_txt"] = [f"{float(a):,.2f} ha" for a in sub["area_ha"]]
    if has_conf:
        sub["conf_txt"] = [
            f"{float(c):.1f}% (P ≥ 0,8)" if float(c) >= 80.0 else f"{float(c):.1f}% (P < 0,8)"
            for c in sub["conf_pct"]
        ]
    else:
        sub["conf_txt"] = "N/D"
    sub["coords_txt"] = [
        f"{float(lat):.5f}, {float(lon):.5f}"
        for lat, lon in zip(sub["centroid_lat"], sub["centroid_lon"], strict=True)
    ]

    keep_cols = ["zona", "area_txt", "conf_txt", "coords_txt", "geometry"]
    gj_dict = json.loads(sub[keep_cols].to_json())
    cache[key] = (gj_dict, is_complete)
    return gj_dict, is_complete


def _get_cached_result_overlays(
    res: dict[str, Any],
    res2: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Pre-encode raster PNG data URLs once per `(analysis_id, analysis_id_2)` for <20ms map reruns."""
    cache: dict[tuple[Any, Any], dict[str, str]] = st.session_state.setdefault("_overlay_cache", {})
    key = (res.get("analysis_id"), res2.get("analysis_id") if res2 else None)
    if key in cache:
        return cache[key]
    if len(cache) >= 4:
        cache.clear()

    scene: SceneBundle = res["scene"]
    vm = res["valid_mask"]
    urls: dict[str, str] = {
        "flood1": rgba_to_data_url(
            render_mask_rgba(res["post"].flood_mask, rgb=FLOOD_WATER_RGB, alpha=215)
        ),
        "proba": rgba_to_data_url(render_probability_rgba(res["proba"], vm)),
    }
    if scene.s1 is not None and np.any(np.isfinite(scene.s1)):
        urls["s1"] = rgba_to_data_url(render_s1_rgba(scene.s1, valid_mask=vm))
    if scene.s2 is not None:
        urls["s2"] = rgba_to_data_url(render_s2_rgb_rgba(scene.s2, valid_mask=vm))
        urls["mndwi"] = rgba_to_data_url(render_water_index_rgba(scene.s2, index="mndwi", valid_mask=vm))
        urls["ndwi"] = rgba_to_data_url(render_water_index_rgba(scene.s2, index="ndwi", valid_mask=vm))
    if scene.terrain is not None:
        urls["hand"] = rgba_to_data_url(render_hand_rgba(scene.terrain, valid_mask=vm))
        urls["low_hand"] = rgba_to_data_url(render_low_hand_rgba(scene.terrain, threshold_m=2.0, valid_mask=vm))
        urls["slope"] = rgba_to_data_url(render_slope_rgba(scene.terrain, valid_mask=vm))

    perm_mask = res["post"].perm_water_mask
    if perm_mask is not None and perm_mask.any():
        urls["perm"] = rgba_to_data_url(render_mask_rgba(perm_mask, rgb=PERM_WATER_RGB, alpha=215))

    if res2 is not None:
        urls["flood2"] = rgba_to_data_url(
            render_mask_rgba(res2["post"].flood_mask, rgb=MODEL2_WATER_RGB, alpha=205)
        )
        urls["comp"] = rgba_to_data_url(
            render_comparison_rgba(res["post"].flood_mask, res2["post"].flood_mask, res["valid_mask"])
        )

    if scene.label is not None:
        gt_bin = (scene.label == 1).astype("uint8")
        urls["gt"] = rgba_to_data_url(render_mask_rgba(gt_bin, rgb=(34, 197, 94), alpha=155))
        urls["err"] = rgba_to_data_url(
            render_error_map_rgba(scene.label, res["post"].raw_water_mask, res["valid_mask"])
        )

    cache[key] = urls
    return urls


def _build_result_map(
    res: dict[str, Any],
    *,
    active_basemap: str,
    res2: dict[str, Any] | None = None,
    geo_target: dict[str, Any] | None = None,
    mask_opacity: float = 0.85,
    focused_hotspot: dict[str, Any] | None = None,
    enable_curtain: bool = False,
    show_lowland_buffer: bool = False,
    lowland_buffer_m: int = 100,
) -> folium.Map:
    scene: SceneBundle = res["scene"]
    west, south, east, north = scene.bounds_wgs84
    center = [(south + north) / 2.0, (west + east) / 2.0]
    zoom_init = 12
    if focused_hotspot is not None:
        center = [focused_hotspot["lat"], focused_hotspot["lon"]]
        zoom_init = 15

    m = folium.Map(location=center, zoom_start=zoom_init, tiles=None, control_scale=True)
    _add_basemap_layers(m, active_basemap=active_basemap)
    # Dedicated pane between basemaps (tilePane=200) and model masks (overlayPane=400)
    # so S1/S2 event imagery always sits below masks and works cleanly with the vertical Curtain.
    folium.map.CustomPane("fm_event_pane", z_index=350).add_to(m)

    img_bounds = [[south, west], [north, east]]
    urls = _get_cached_result_overlays(res, res2=res2)
    op = max(0.30, min(float(mask_opacity), 1.0))

    # Profile 1 operational layers (always visible) vs Technical layers (collapsed until clicked)
    operational_order: list[str] = []
    technical_layers: list[str] = []

    model_cfg = str(res["model_row"].get("config") or "")
    has_s1 = "s1" in urls
    has_s2 = "s2" in urls
    primary_event_is_s1 = (model_cfg in ("A", "S1_only") and has_s1) or (has_s1 and not has_s2)

    if has_s1:
        s1_lbl = "S1 SAR (Radar VV/VH)"
        folium.raster_layers.ImageOverlay(
            image=urls["s1"],
            bounds=img_bounds,
            name=s1_lbl,
            opacity=0.88,
            show=False,
            pane="fm_event_pane",
        ).add_to(m)
        if not primary_event_is_s1:
            technical_layers.append(s1_lbl)

    if has_s2:
        folium.raster_layers.ImageOverlay(
            image=urls["s2"],
            bounds=img_bounds,
            name="S2 RGB Natural",
            opacity=0.92,
            show=(not has_s1),
            pane="fm_event_pane",
        ).add_to(m)
        if primary_event_is_s1:
            technical_layers.append("S2 RGB Natural")
        folium.raster_layers.ImageOverlay(
            image=urls["mndwi"], bounds=img_bounds, name="MNDWI (Agua S2 · BrBG)", opacity=0.80, show=False
        ).add_to(m)
        folium.raster_layers.ImageOverlay(
            image=urls["ndwi"], bounds=img_bounds, name="NDWI (Agua S2 · BrBG)", opacity=0.80, show=False
        ).add_to(m)
        technical_layers.extend(["MNDWI (Agua S2 · BrBG)", "NDWI (Agua S2 · BrBG)"])

    if "hand" in urls:
        folium.raster_layers.ImageOverlay(
            image=urls["hand"], bounds=img_bounds, name="HAND (m · terrain)", opacity=0.70, show=False
        ).add_to(m)
        folium.raster_layers.ImageOverlay(
            image=urls["low_hand"], bounds=img_bounds, name="Zonas bajas (HAND <= 2m)", opacity=0.65, show=False
        ).add_to(m)
        folium.raster_layers.ImageOverlay(
            image=urls["slope"], bounds=img_bounds, name="Pendiente (Slope ° · RdYlGn)", opacity=0.70, show=False
        ).add_to(m)
        technical_layers.extend(
            ["HAND (m · terrain)", "Zonas bajas (HAND <= 2m)", "Pendiente (Slope ° · RdYlGn)"]
        )

    if "perm" in urls:
        folium.raster_layers.ImageOverlay(
            image=urls["perm"], bounds=img_bounds, name="Agua permanente (Azul)", opacity=op, show=True
        ).add_to(m)

    # Optional Topographic Lowland Buffer (Option A: Buffer UTM + HAND <= 2 m; OFF by default)
    buf_name: str | None = None
    if res["post"].flood_gdf is not None and len(res["post"].flood_gdf) > 0:
        buf_bytes, _buf_ha, buf_is_topo = get_cached_lowland_buffer(res, int(lowland_buffer_m))
        buf_gj = json.loads(buf_bytes.decode("utf-8"))
        if buf_gj.get("features"):
            buf_name = (
                f"Franja cota baja (+{int(lowland_buffer_m)}m · HAND<=2m)"
                if buf_is_topo
                else f"Perímetro UTM (+{int(lowland_buffer_m)}m · sin HAND)"
            )
            folium.GeoJson(
                buf_gj,
                name=buf_name,
                show=bool(show_lowland_buffer),
                style_function=lambda _f, _op=op: {
                    "color": "#D97706",
                    "weight": 1.6,
                    "dashArray": "5,4",
                    "fillColor": "#F59E0B",
                    "fillOpacity": round(_op * 0.36, 2),
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["label", "area_ha", "nota"],
                    aliases=["Capa:", "Área adyacente (ha):", "Alcance:"],
                    localize=True,
                ),
            ).add_to(m)

    m1_name = res["model_row"]["name"]
    flood_main_lbl = f"Agua detectada {m1_name} (Cian)"
    flood_gj, gj_is_complete = _get_cached_interactive_flood_geojson(res)
    operational_order.append(flood_main_lbl)

    if flood_gj is not None and gj_is_complete:
        # Exact EPSG:3857 vector rendering with crisp white/ice highlight, translucent tooltip & popup
        folium.GeoJson(
            flood_gj,
            name=flood_main_lbl,
            show=(res2 is None),
            style_function=lambda _f, _op=op: {
                "color": "#0284C7",
                "weight": 1.2,
                "fillColor": "#00B4FF",
                "fillOpacity": round(_op * 0.72, 2),
            },
            highlight_function=lambda _f, _op=op: {
                "color": "#FFFFFF",
                "weight": 2.4,
                "fillColor": "#38BDF8",
                "fillOpacity": min(0.88, round(_op * 0.82, 2)),
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["zona", "area_txt", "conf_txt", "coords_txt"],
                aliases=["Sector:", "Área:", "Prob. modelo:", "Centroide (Lat, Lon):"],
                sticky=True,
            ),
            popup=folium.GeoJsonPopup(
                fields=["zona", "area_txt", "conf_txt", "coords_txt"],
                aliases=["Sector", "Área detectada", "Probabilidad del modelo", "Coordenadas WGS84"],
            ),
        ).add_to(m)
        raster_px_lbl = f"Agua detectada {m1_name} (Raster px)"
        folium.raster_layers.ImageOverlay(
            image=urls["flood1"],
            bounds=img_bounds,
            name=raster_px_lbl,
            opacity=op,
            show=False,
        ).add_to(m)
        technical_layers.append(raster_px_lbl)
    else:
        folium.raster_layers.ImageOverlay(
            image=urls["flood1"],
            bounds=img_bounds,
            name=flood_main_lbl,
            opacity=op,
            show=(res2 is None),
        ).add_to(m)
        if flood_gj is not None:
            poly_top_lbl = f"Polígonos interactivos {m1_name} (Top 250)"
            operational_order.append(poly_top_lbl)
            folium.GeoJson(
                flood_gj,
                name=poly_top_lbl,
                show=(res2 is None),
                style_function=lambda _f: {
                    "color": "#0284C7",
                    "weight": 0.9,
                    "fillColor": "#00B4FF",
                    "fillOpacity": 0.04,
                },
                highlight_function=lambda _f: {
                    "color": "#FFFFFF",
                    "weight": 2.4,
                    "fillColor": "#38BDF8",
                    "fillOpacity": 0.35,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["zona", "area_txt", "conf_txt", "coords_txt"],
                    aliases=["Sector:", "Área:", "Prob. modelo:", "Centroide (Lat, Lon):"],
                    sticky=True,
                ),
                popup=folium.GeoJsonPopup(
                    fields=["zona", "area_txt", "conf_txt", "coords_txt"],
                    aliases=["Sector", "Área detectada", "Probabilidad del modelo", "Coordenadas WGS84"],
                ),
            ).add_to(m)

    proba_lbl = f"Probabilidad {m1_name} (YlGnBu)"
    folium.raster_layers.ImageOverlay(
        image=urls["proba"],
        bounds=img_bounds,
        name=proba_lbl,
        opacity=op,
        show=False,
    ).add_to(m)
    technical_layers.append(proba_lbl)

    if res2 is not None:
        m2_name = res2["model_row"]["name"]
        m2_lbl = f"Agua detectada {m2_name} (Violeta)"
        folium.raster_layers.ImageOverlay(
            image=urls["flood2"],
            bounds=img_bounds,
            name=m2_lbl,
            opacity=op,
            show=False,
        ).add_to(m)
        technical_layers.append(m2_lbl)
        folium.raster_layers.ImageOverlay(
            image=urls["comp"],
            bounds=img_bounds,
            name="Comparación M1 vs M2",
            opacity=op,
            show=True,
        ).add_to(m)
        operational_order.append("Comparación M1 vs M2")

    if "perm" in urls:
        operational_order.append("Agua permanente (Azul)")
    if buf_name is not None:
        operational_order.append(buf_name)
    if primary_event_is_s1:
        operational_order.append("S1 SAR (Radar VV/VH)")
    elif has_s2:
        operational_order.append("S2 RGB Natural")

    if "gt" in urls:
        folium.raster_layers.ImageOverlay(
            image=urls["gt"], bounds=img_bounds, name="Ground Truth (Verde)", opacity=0.75, show=False
        ).add_to(m)
        technical_layers.append("Ground Truth (Verde)")
        folium.raster_layers.ImageOverlay(
            image=urls["err"], bounds=img_bounds, name="Errores (TP/FP/FN)", opacity=op, show=False
        ).add_to(m)
        operational_order.append("Errores (TP/FP/FN)")

    for hs in res["summary"].get("hotspots", [])[:5]:
        is_focused = focused_hotspot is not None and hs["foco"] == focused_hotspot["foco"]
        folium.CircleMarker(
            location=[hs["lat"], hs["lon"]],
            radius=10 if is_focused else 6,
            color="#FFFF00" if is_focused else "#FFFFFF",
            weight=3 if is_focused else 2,
            fill=True,
            fill_color="#FF5722",
            fill_opacity=0.95,
            popup=f"Cuerpo de agua {hs['foco']}: {hs['area_ha']} ha ({hs['lat']}, {hs['lon']})",
            tooltip=f"Mayor cuerpo de agua {hs['foco']} ({hs['area_ha']} ha)",
        ).add_to(m)

    if focused_hotspot is not None:
        pass  # keep exact zoom_init=15 centered on focused hotspot
    elif geo_target is not None and geo_target.get("bounds"):
        m.fit_bounds(geo_target["bounds"], padding=(20, 20))
    elif geo_target is not None:
        m.location = [geo_target["lat"], geo_target["lon"]]
    else:
        m.fit_bounds(img_bounds, padding=(24, 24))

    _add_gis_controls(m)
    folium.LayerControl(collapsed=True).add_to(m)
    _add_layer_control_grouping(
        m,
        operational_order=operational_order,
        technical_layers=technical_layers,
    )
    if enable_curtain:
        _add_vertical_curtain(m)
    return m


def _add_layer_control_grouping(
    m: folium.Map,
    *,
    operational_order: list[str],
    technical_layers: list[str],
) -> None:
    """Group Leaflet LayerControl into Profile 1 operational layers + collapsible technical layers drawer."""
    from branca.element import MacroElement
    from jinja2 import Template

    op_json = json.dumps(operational_order, ensure_ascii=False)
    tech_json = json.dumps(technical_layers, ensure_ascii=False)
    tpl = Template(
        """
        {% macro script(this, kwargs) %}
        (function() {
            var map = {{ this._parent.get_name() }};
            var opOrder = """
        + op_json
        + """;
            var techList = """
        + tech_json
        + """;
            var techSet = new Set(techList);
            var expanded = false;

            function organize() {
                var container = map.getContainer();
                if (!container) return;
                var overlaysBox = container.querySelector('.leaflet-control-layers-overlays');
                if (!overlaysBox || overlaysBox.querySelector('.fm-tech-toggle')) return;

                var rawLabels = Array.prototype.slice.call(overlaysBox.querySelectorAll('label'));
                if (!rawLabels.length) return;

                var byName = new Map();
                rawLabels.forEach(function(lbl) {
                    var txt = (lbl.textContent || '').trim();
                    lbl.setAttribute('title', txt);
                    byName.set(txt, lbl);
                });

                var opLabels = [];
                var seen = new Set();
                opOrder.forEach(function(name) {
                    if (byName.has(name) && !seen.has(name)) {
                        opLabels.push(byName.get(name));
                        seen.add(name);
                    }
                });
                rawLabels.forEach(function(lbl) {
                    var txt = (lbl.textContent || '').trim();
                    if (!seen.has(txt) && !techSet.has(txt)) {
                        opLabels.push(lbl);
                        seen.add(txt);
                    }
                });

                var techLabels = [];
                techList.forEach(function(name) {
                    if (byName.has(name) && !seen.has(name)) {
                        techLabels.push(byName.get(name));
                        seen.add(name);
                    }
                });

                var hdr = document.createElement('div');
                hdr.className = 'fm-layer-section-hdr';
                hdr.textContent = 'Capas operativas';
                overlaysBox.insertBefore(hdr, overlaysBox.firstChild);

                opLabels.forEach(function(lbl) {
                    overlaysBox.appendChild(lbl);
                });

                if (techLabels.length > 0) {
                    var toggleBtn = document.createElement('button');
                    toggleBtn.type = 'button';
                    toggleBtn.className = 'fm-tech-toggle';
                    toggleBtn.setAttribute('data-testid', 'fm-tech-layers-toggle');
                    toggleBtn.setAttribute('aria-expanded', 'false');

                    var techGroup = document.createElement('div');
                    techGroup.className = 'fm-tech-group';
                    techGroup.setAttribute('data-testid', 'fm-tech-layers-group');
                    techGroup.style.display = 'none';

                    techLabels.forEach(function(lbl) {
                        techGroup.appendChild(lbl);
                    });

                    function updateToggleLabel() {
                        var activeCount = 0;
                        techGroup.querySelectorAll('input[type="checkbox"]').forEach(function(cb) {
                            if (cb.checked) activeCount += 1;
                        });
                        var arrow = expanded ? '▾' : '▸';
                        var suffix = activeCount > 0
                            ? ' (' + techLabels.length + ' · ' + activeCount + (activeCount === 1 ? ' activa)' : ' activas)')
                            : ' (' + techLabels.length + ')';
                        toggleBtn.textContent = arrow + ' Capas técnicas' + suffix;
                        if (activeCount > 0) {
                            toggleBtn.classList.add('has-active');
                        } else {
                            toggleBtn.classList.remove('has-active');
                        }
                    }

                    L.DomEvent.disableClickPropagation(toggleBtn);
                    L.DomEvent.disableScrollPropagation(toggleBtn);
                    toggleBtn.addEventListener('click', function(e) {
                        e.preventDefault();
                        e.stopPropagation();
                        expanded = !expanded;
                        techGroup.style.display = expanded ? 'block' : 'none';
                        toggleBtn.setAttribute('aria-expanded', expanded ? 'true' : 'false');
                        updateToggleLabel();
                    });
                    techGroup.addEventListener('change', updateToggleLabel);

                    updateToggleLabel();
                    overlaysBox.appendChild(toggleBtn);
                    overlaysBox.appendChild(techGroup);
                }
            }

            map.whenReady(function() {
                organize();
                setTimeout(organize, 80);
            });
            organize();
        })();
        {% endmacro %}
        """
    )

    class _LayerGroupingElement(MacroElement):
        def __init__(self) -> None:
            super().__init__()
            self._template = tpl

    m.add_child(_LayerGroupingElement())


def _add_vertical_curtain(m: folium.Map, start_ratio: float = 0.55) -> None:
    """Attach a smart 3-in-1 draggable vertical wipe curtain to Leaflet:
    - With model masks active + S2/S1 active: clips masks (overlayPane) on the left to reveal the real event image (fm_event_pane) on the right.
    - With model masks active + no S2/S1: clips masks on the left to reveal the dry reference basemap (tilePane) on the right.
    - With only S2/S1 active (no masks): clips the real event image (fm_event_pane) on the left to reveal the dry basemap on the right."""
    from branca.element import MacroElement
    from jinja2 import Template

    init_ratio = max(0.15, min(float(start_ratio), 0.85))
    tpl = Template(
        """
        {% macro html(this, kwargs) %}
        <style>
        .fm-curtain-line {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 3px;
            margin-left: -1px;
            background: #38BDF8;
            box-shadow: 0 0 8px rgba(0, 0, 0, 0.75);
            z-index: 620;
            cursor: ew-resize;
            touch-action: none;
            user-select: none;
        }
        .fm-curtain-grip {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: rgba(15, 23, 42, 0.92);
            border: 2px solid #38BDF8;
            color: #F8FAFC;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 13px;
            font-weight: 700;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.55);
            cursor: ew-resize;
        }
        .fm-curtain-tag {
            position: absolute;
            top: 10px;
            padding: 3px 8px;
            border-radius: 4px;
            background: rgba(15, 23, 42, 0.84);
            border: 1px solid #334155;
            color: #F8FAFC;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.02em;
            z-index: 615;
            pointer-events: none;
        }
        .fm-curtain-tag-left { left: 54px; }
        .fm-curtain-tag-right { right: 54px; }
        </style>
        {% endmacro %}
        {% macro script(this, kwargs) %}
        (function() {
            var map = {{ this._parent.get_name() }};
            var container = map.getContainer();
            var ratio = """
        + f"{init_ratio:.3f}"
        + """;
            var dragging = false;

            var line = document.createElement('div');
            line.className = 'fm-curtain-line';
            line.setAttribute('data-testid', 'fm-curtain-slider');
            line.setAttribute('title', 'Arrastrá para comparar máscaras contra la escena real (S2/S1) o el mapa base');

            var grip = document.createElement('div');
            grip.className = 'fm-curtain-grip';
            grip.innerHTML = '&#9664;&#9654;';
            line.appendChild(grip);

            var tagL = document.createElement('div');
            tagL.className = 'fm-curtain-tag fm-curtain-tag-left';
            tagL.setAttribute('data-testid', 'fm-curtain-tag-left');
            tagL.textContent = 'Agua / capas activas';

            var tagR = document.createElement('div');
            tagR.className = 'fm-curtain-tag fm-curtain-tag-right';
            tagR.setAttribute('data-testid', 'fm-curtain-tag-right');
            tagR.textContent = 'Mapa base (seco)';

            container.appendChild(line);
            container.appendChild(tagL);
            container.appendChild(tagR);

            L.DomEvent.disableClickPropagation(line);
            L.DomEvent.disableScrollPropagation(line);

            function inspectActiveLayers() {
                var activeEvent = null;
                var hasMaskOverlay = false;
                var labels = container.querySelectorAll('.leaflet-control-layers-overlays label');
                for (var i = 0; i < labels.length; i++) {
                    var cb = labels[i].querySelector('input[type="checkbox"]');
                    if (!cb || !cb.checked) continue;
                    var name = (labels[i].textContent || '').trim();
                    if (name.indexOf('S2 RGB') !== -1) {
                        activeEvent = 'Escena real: S2 RGB';
                    } else if (name.indexOf('S1 SAR') !== -1) {
                        if (!activeEvent) activeEvent = 'Escena real: S1 SAR';
                    } else {
                        hasMaskOverlay = true;
                    }
                }
                return { activeEvent: activeEvent, hasMaskOverlay: hasMaskOverlay };
            }

            function setPaneClip(pane, poly) {
                if (!pane) return;
                pane.style.clipPath = poly;
                pane.style.webkitClipPath = poly;
            }

            function updateClip() {
                var size = map.getSize();
                if (!size || size.x <= 0) return;
                var splitX = Math.max(0, Math.min(size.x, Math.round(size.x * ratio)));
                line.style.left = splitX + 'px';

                var nw = map.containerPointToLayerPoint([0, 0]);
                var se = map.containerPointToLayerPoint([size.x, size.y]);
                var sp = map.containerPointToLayerPoint([splitX, 0]);
                var poly = 'polygon(' +
                    nw.x + 'px ' + nw.y + 'px, ' +
                    sp.x + 'px ' + nw.y + 'px, ' +
                    sp.x + 'px ' + se.y + 'px, ' +
                    nw.x + 'px ' + se.y + 'px)';

                var overlayPane = map.getPane('overlayPane');
                var eventPane = map.getPane('fm_event_pane');
                var state = inspectActiveLayers();

                if (state.hasMaskOverlay) {
                    setPaneClip(overlayPane, poly);
                    setPaneClip(eventPane, '');
                    tagL.textContent = 'Agua / capas activas';
                    tagR.textContent = state.activeEvent ? state.activeEvent : 'Mapa base (seco)';
                } else if (state.activeEvent) {
                    setPaneClip(overlayPane, '');
                    setPaneClip(eventPane, poly);
                    tagL.textContent = state.activeEvent;
                    tagR.textContent = 'Mapa base (seco)';
                } else {
                    setPaneClip(overlayPane, poly);
                    setPaneClip(eventPane, '');
                    tagL.textContent = 'Capas activas';
                    tagR.textContent = 'Mapa base (seco)';
                }
            }

            function setFromClientX(clientX) {
                var rect = container.getBoundingClientRect();
                if (rect.width <= 0) return;
                ratio = Math.max(0.0, Math.min(1.0, (clientX - rect.left) / rect.width));
                updateClip();
            }

            line.addEventListener('pointerdown', function(e) {
                dragging = true;
                if (map.dragging) map.dragging.disable();
                if (line.setPointerCapture) line.setPointerCapture(e.pointerId);
                e.preventDefault();
                e.stopPropagation();
            });
            window.addEventListener('pointermove', function(e) {
                if (!dragging) return;
                setFromClientX(e.clientX);
            });
            window.addEventListener('pointerup', function() {
                if (!dragging) return;
                dragging = false;
                if (map.dragging) map.dragging.enable();
            });
            window.addEventListener('pointercancel', function() {
                if (!dragging) return;
                dragging = false;
                if (map.dragging) map.dragging.enable();
            });

            map.on('overlayadd overlayremove baselayerchange move zoom viewreset resize zoomend moveend', updateClip);
            map.whenReady(function() {
                updateClip();
                setTimeout(updateClip, 150);
            });
        })();
        {% endmacro %}
        """
    )

    class _CurtainElement(MacroElement):
        def __init__(self) -> None:
            super().__init__()
            self._template = tpl

    m.add_child(_CurtainElement())


def _run_analysis_pipeline(
    scene: SceneBundle,
    model_row: dict[str, Any],
    median_size: int,
    min_area_ha: float,
    remove_perm_water: bool,
    *,
    save_to_db: bool = True,
    existing_analysis_id: int | None = None,
    existing_tif: Path | None = None,
    existing_gpkg: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    if model_row["name"] == OPTICAL_MODEL_NAME:
        if scene.s2 is None:
            raise ValueError("El detector óptico `s2_mndwi_terrain` requiere bandas Sentinel-2.")
        proba, raw_mask, valid_mask = predict_s2_mndwi_terrain(
            scene.s2,
            terrain=scene.terrain,
            threshold=float(model_row.get("threshold") or 0.50),
        )
    else:
        model = _cached_load_model(model_row["name"])
        proba, raw_mask, valid_mask = model.predict(
            scene.s1,
            terrain=scene.terrain,
            s2=scene.s2,
        )
    post = run_postprocessing(
        raw_mask,
        valid_mask=valid_mask,
        transform=scene.profile["transform"],
        crs=scene.profile["crs"],
        perm_water=scene.perm_water,
        median_size=median_size,
        min_area_ha=min_area_ha,
        remove_perm_water=remove_perm_water,
        proba_map=proba,
    )
    summary = summarize_analysis(
        post,
        valid_mask=valid_mask,
        bounds=scene.bounds_wgs84,
        crs="EPSG:4326",
        terrain=scene.terrain,
        polygon_geojson=scene.polygon_geojson,
        proba_map=proba,
    )

    live_metrics = None
    if scene.label is not None:
        live_metrics = compute_binary_metrics(scene.label, post.raw_water_mask, valid_mask=valid_mask)

    lag_days = compute_s1_s2_lag_days(scene.s1_date, scene.s2_date)

    if save_to_db or existing_tif is None or existing_gpkg is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        stem_out = f"{scene.scene_id}_{model_row['name']}_{ts}"
        tif_path = export_raster_geotiff(post.flood_mask, proba, scene.profile, OUTPUTS_DIR / f"{stem_out}.tif")
        gpkg_path = export_vector(post.flood_gdf, OUTPUTS_DIR / f"{stem_out}.gpkg")
        geojson_path = export_vector(post.flood_gdf, OUTPUTS_DIR / f"{stem_out}.geojson")
        _prune_old_outputs()
    else:
        tif_path = existing_tif
        gpkg_path = existing_gpkg
        candidate_gj = existing_tif.with_suffix(".geojson")
        geojson_path = (
            candidate_gj
            if candidate_gj.is_file()
            else export_vector(post.flood_gdf, candidate_gj)
        )

    if save_to_db:
        west, south, east, north = scene.bounds_wgs84
        poly_geojson = scene.polygon_geojson or {
            "type": "Polygon",
            "coordinates": [[[west, south], [east, south], [east, north], [west, north], [west, south]]],
        }
        analysis_id = save_analysis_record(
            event_id=scene.event_id,
            polygon_geojson=poly_geojson,
            model_id=int(model_row["id"]),
            flooded_ha=summary["flooded_ha"],
            perm_water_ha=summary["perm_water_ha"],
            s1_date=scene.s1_date,
            s2_date=scene.s2_date,
            cloud_pct=scene.cloud_pct,
            s1_s2_lag_days=lag_days,
            live_iou=live_metrics["iou"] if live_metrics else None,
            raster_path=tif_path,
            vector_path=gpkg_path,
        )
    else:
        analysis_id = existing_analysis_id

    return {
        "analysis_id": analysis_id,
        "scene": scene,
        "model_row": model_row,
        "post": post,
        "valid_mask": valid_mask,
        "proba": proba,
        "summary": summary,
        "live_metrics": live_metrics,
        "lag_days": lag_days,
        "elapsed_s": round(time.time() - t0, 2),
        "tif_path": tif_path,
        "gpkg_path": gpkg_path,
        "geojson_path": geojson_path,
    }


def _resolve_model_for_live_scene(
    chosen: dict[str, Any],
    all_models: list[dict[str, Any]],
    b_ok: bool,
    b_msg: str,
) -> dict[str, Any]:
    if chosen["config"] == "B" and not b_ok:
        same_family_a = next(
            (m for m in all_models if m["config"] == "A" and m.get("family") == chosen.get("family")),
            None,
        )
        fallback = same_family_a or next((m for m in all_models if m["config"] == "A"), all_models[0])
        st.info(
            f"`{chosen['name']}` omitido por nubes/desfase ({b_msg}). "
            f"Usando automáticamente **`{fallback['name']}`** (Config A — SAR penetra nubes)."
        )
        return fallback
    return chosen


def _format_model_option(m: dict[str, Any]) -> str:
    tag = "Ablación" if m["config"] == "S1_only" else f"Cfg {m['config']}"
    iou_txt = f"{m['test_iou']:.3f}" if m.get("test_iou") is not None else "N/D"
    return f"{m['name']} ({tag} · {iou_txt})"


def _render_help_popover() -> None:
    st.markdown("**Guía rápida de flujo**")
    st.markdown(
        "1. Usa el **buscador de país/ciudad** sobre el mapa y cambia entre **Satélite / Argenmap / Calles / Relieve / Oscuro**.\n"
        "2. Abre **Datos** para elegir escena (Offline, GeoTIFF o GEE en vivo) y modelo.\n"
        "3. Pasa el mouse o haz clic sobre cualquier polígono inundado para ver hectáreas, confianza y coordenadas.\n"
        "4. Usa **Herramientas** para **GeoPDF (150/300 DPI)**, **Franja de cota baja (Buffer UTM + HAND)**, estilo QGIS (.qml), MapLibre (.json) o reporte (.md).\n"
        "5. Abre **Asistente IA** para consultar métricas o adjuntar una imagen procesada."
    )
    st.divider()
    st.markdown("**Leyenda de capas**")
    st.markdown(
        "- **Azul marino:** Agua permanente (JRC 30 m + MERIT 90 m)\n"
        "- **Azul cian:** Agua superficial detectada (polígonos interactivos)\n"
        "- **Ámbar punteado (opcional):** Franja adyacente de cota baja (Buffer UTM + HAND <= 2 m)\n"
        "- **Puntos naranjas:** 5 mayores cuerpos de agua\n"
        "- **Comparación:** Azul = Consenso | Naranja = Solo M1 | Magenta = Solo M2\n"
        "- **Errores:** Azul = TP | Naranja = FP | Magenta = FN"
    )
    st.divider()
    st.caption(
        "Alcance científico: detecta únicamente agua superficial presente en la fecha satelital. "
        "No predice riesgo futuro ni sustituye estudios hidrológicos."
    )


def _render_map_toolbar() -> tuple[str, dict[str, Any] | None]:
    """Render compact search bar (country/province/city/coords) + basemap switcher above the map."""
    c_form, c_base = st.columns([2.1, 2.8], vertical_alignment="center")

    with c_form, st.form("map_search_form", border=False):
        f_in, f_btn = st.columns([3.8, 1.0], vertical_alignment="center")
        query = f_in.text_input(
            "Buscar ubicación",
            placeholder="País, provincia, ciudad o lat, lon (ej. Salta, Argentina)",
            label_visibility="collapsed",
            key="map_geo_query",
        )
        go_clicked = f_btn.form_submit_button("Buscar", width="stretch")

    active_basemap = c_base.segmented_control(
        "Mapa base",
        options=list(BASEMAP_SPECS.keys()),
        default=st.session_state.get("active_basemap", "Satélite"),
        label_visibility="collapsed",
        key="map_basemap_picker",
    ) or "Satélite"
    st.session_state["active_basemap"] = active_basemap

    if go_clicked and query.strip():
        try:
            with st.spinner(f"Buscando `{query.strip()}`..."):
                matches = _cached_geocode(query.strip())
            if not matches:
                st.warning(f"No se encontraron ubicaciones para `{query.strip()}`.")
                st.session_state["geo_matches"] = []
            else:
                st.session_state["geo_matches"] = matches
                st.session_state["geo_target"] = matches[0]
        except RuntimeError as exc:
            st.error(str(exc))

    matches = st.session_state.get("geo_matches", [])
    if len(matches) > 1:
        m_col, clr_col = st.columns([4.5, 0.8], vertical_alignment="center")
        labels = [m["display_name"] for m in matches]
        picked_lbl = m_col.selectbox(
            "Coincidencias",
            labels,
            index=0,
            label_visibility="collapsed",
            key="geo_match_pick",
        )
        st.session_state["geo_target"] = matches[labels.index(picked_lbl)]
        if clr_col.button("Limpiar", key="geo_clear_btn", width="stretch"):
            st.session_state["geo_matches"] = []
            st.session_state["geo_target"] = None
            st.rerun()
    elif st.session_state.get("geo_target") is not None:
        m_col, clr_col = st.columns([4.5, 0.8], vertical_alignment="center")
        tgt = st.session_state["geo_target"]
        m_col.caption(f"Ubicación centrada: {tgt['display_name']}")
        if clr_col.button("Centrar", key="geo_reset_btn", width="stretch", help="Volver al encuadre de la escena"):
            st.session_state["geo_matches"] = []
            st.session_state["geo_target"] = None
            st.rerun()

    return active_basemap, st.session_state.get("geo_target")


def _render_data_panel(
    models: list[dict[str, Any]],
    *,
    gee_ok: bool,
) -> dict[str, Any]:
    """Slim collapsible left-docked panel (1. Fuente de Datos, 2. Modelo, 3. Postproceso)."""
    hdr_l, hdr_r = st.columns([1.0, 1.25], vertical_alignment="center")
    hdr_l.markdown("**Datos**")
    if hdr_r.button("Cerrar", key="close_data_panel", width="stretch"):
        st.session_state["show_data_panel"] = False
        st.rerun()

    source_options = ["Offline (Sen1Floods11)", "Subir GeoTIFF"]
    if gee_ok:
        source_options.append("Polígono en vivo (GEE)")
    source_mode = st.radio("1. Fuente de Datos", source_options, index=0, key="cfg_source_mode")

    selected_scene: SceneBundle | None = None

    if source_mode == "Offline (Sen1Floods11)":
        split_choice = st.selectbox("Split", ["bolivia", "test", "valid", "demo"], index=0, key="cfg_split")
        chips = list_offline_chips(split_choice)
        if not chips:
            st.warning(f"Sin chips para `{split_choice}`.")
        else:
            events_in_split = sorted({c["event"] for c in chips})
            ev_filter = st.selectbox("Evento", ["Todos"] + events_in_split, key="cfg_ev_filter")
            filtered = [c for c in chips if ev_filter == "Todos" or c["event"] == ev_filter]
            chip_stems = [c["stem"] for c in filtered]
            chosen_stem = st.selectbox("Chip", chip_stems, key="cfg_chip_stem")
            if chosen_stem:
                selected_scene = _cached_load_offline_scene(chosen_stem)

    elif source_mode == "Subir GeoTIFF":
        up_s1 = st.file_uploader("S1 GeoTIFF (VV, VH dB)", type=["tif", "tiff"], key="cfg_up_s1")
        up_s2 = st.file_uploader("S2 GeoTIFF (opcional)", type=["tif", "tiff"], key="cfg_up_s2")
        enrich_gee = st.checkbox("Slope/HAND desde GEE", value=gee_ok, disabled=not gee_ok, key="cfg_enrich")
        if up_s1 is not None:
            try:
                selected_scene = load_uploaded_geotiff(
                    up_s1.getvalue(),
                    filename=up_s1.name,
                    s2_bytes=up_s2.getvalue() if up_s2 is not None else None,
                    fetch_terrain_from_gee=enrich_gee,
                )
            except ValueError as exc:
                st.error(str(exc))
                selected_scene = None

    st.divider()

    config_b_ok = True
    config_b_reason = ""
    if selected_scene is not None:
        lag = compute_s1_s2_lag_days(selected_scene.s1_date, selected_scene.s2_date)
        config_b_ok, config_b_reason = check_config_b_eligibility(
            s2_available=selected_scene.s2 is not None,
            cloud_pct=selected_scene.cloud_pct,
            s1_s2_lag_days=lag,
        )

    is_s2_only_scene = (
        selected_scene is not None
        and selected_scene.s1 is None
        and selected_scene.s2 is not None
    )
    eligible_models = []
    for m in models:
        if m["name"] == OPTICAL_MODEL_NAME:
            continue
        if is_s2_only_scene:
            if m["config"] == "S2_only":
                eligible_models.append(m)
            continue
        if m["config"] == "S2_only":
            continue
        if m["config"] == "B" and selected_scene is not None and not config_b_ok:
            continue
        if m["config"] in ("A", "B") and selected_scene is not None and selected_scene.terrain is None:
            continue
        eligible_models.append(m)

    if selected_scene is not None and not is_s2_only_scene and not config_b_ok:
        st.warning(f"Config B bloqueada: {config_b_reason}")

    if not eligible_models:
        st.error("Sin modelo compatible para esta escena.")
        return {"error": True}

    model_labels = {_format_model_option(m): m for m in eligible_models}
    label_keys = list(model_labels.keys())
    chosen_model_label = st.selectbox("2. Modelo (M1)", label_keys, key="cfg_m1")
    chosen_model = model_labels[chosen_model_label]

    compare_mode = st.checkbox("Comparar con M2", value=False, key="cfg_compare")
    chosen_model_2: dict[str, Any] | None = None
    if compare_mode:
        other_keys = [k for k in label_keys if k != chosen_model_label]
        if other_keys:
            default_idx = next(
                (i for i, k in enumerate(other_keys) if model_labels[k]["config"] != chosen_model["config"]),
                0,
            )
            chosen_label_2 = st.selectbox("Modelo M2", other_keys, index=default_idx, key="cfg_m2")
            chosen_model_2 = model_labels[chosen_label_2]
        else:
            st.caption("Solo hay un modelo compatible.")

    with st.expander("3. Postproceso", expanded=False):
        remove_perm = st.checkbox("Restar agua permanente", value=True, key="cfg_rm_perm")
        median_size = st.select_slider("Mediana (px)", options=[1, 3, 5], value=3, key="cfg_median")
        min_area_ha = st.slider("Área mínima (ha)", 0.0, 2.0, 0.1, 0.05, key="cfg_min_ha")

    run_btn = False
    if source_mode != "Polígono en vivo (GEE)":
        btn_text = "Ejecutar Comparación" if chosen_model_2 else "Ejecutar Detección"
        run_btn = st.button(btn_text, type="primary", width="stretch", key="cfg_run_btn")
    else:
        st.caption("Elige alcance (400 o 900 km²) y dibuja o genera un recuadro en el mapa.")

    if st.session_state.get("last_result") is not None and st.button(
        "Limpiar resultado",
        width="stretch",
        key="cfg_clear_result",
    ):
        st.session_state["last_result"] = None
        st.session_state["last_result_2"] = None
        st.rerun()

    cfg_state = {
        "error": False,
        "source_mode": source_mode,
        "selected_scene": selected_scene,
        "chosen_model": chosen_model,
        "chosen_model_2": chosen_model_2,
        "remove_perm": remove_perm,
        "median_size": median_size,
        "min_area_ha": min_area_ha,
        "run_btn": run_btn,
    }
    st.session_state["last_cfg_state"] = {
        "source_mode": source_mode,
        "chosen_model": chosen_model,
        "chosen_model_2": chosen_model_2,
        "remove_perm": remove_perm,
        "median_size": median_size,
        "min_area_ha": min_area_ha,
    }
    return cfg_state


def _render_map_workspace(
    *,
    cfg: dict[str, Any],
    models: list[dict[str, Any]],
) -> None:
    source_mode = cfg.get("source_mode", "Offline (Sen1Floods11)")
    selected_scene = cfg.get("selected_scene")
    chosen_model = cfg.get("chosen_model", models[0])
    chosen_model_2 = cfg.get("chosen_model_2")
    median_size = int(cfg.get("median_size", 3))
    min_area_ha = float(cfg.get("min_area_ha", 0.1))
    remove_perm = bool(cfg.get("remove_perm", True))
    run_btn = bool(cfg.get("run_btn", False))

    # Always-present search bar + basemap switcher (Satélite / Calles / Relieve / Oscuro)
    active_basemap, geo_target = _render_map_toolbar()

    # Run detection immediately if requested
    if run_btn and selected_scene is not None:
        st.session_state["geo_target"] = None  # focus the processed scene
        geo_target = None
        with st.spinner(f"Ejecutando {chosen_model['name']} sobre {selected_scene.scene_id}..."):
            st.session_state["last_result"] = _run_analysis_pipeline(
                selected_scene, chosen_model, median_size, min_area_ha, remove_perm
            )
        if chosen_model_2 is not None:
            with st.spinner(f"Comparando con {chosen_model_2['name']}..."):
                st.session_state["last_result_2"] = _run_analysis_pipeline(
                    selected_scene, chosen_model_2, median_size, min_area_ha, remove_perm
                )
        else:
            st.session_state["last_result_2"] = None
        st.rerun()

    # --- Mode: Live GEE Polygon Drawing ---
    if source_mode == "Polígono en vivo (GEE)":
        gee_mode_specs = {
            "Alta precisión (20×20 km · máx. 400 km²)": (20.0, 400.0),
            "Macro-cuenca (35 km/lado · máx. 900 km²)": (35.0, 900.0),
        }
        gee_scope_label = st.segmented_control(
            "Alcance espacial GEE",
            options=list(gee_mode_specs.keys()),
            default=st.session_state.get("gee_scope_label", "Alta precisión (20×20 km · máx. 400 km²)"),
            label_visibility="collapsed",
            key="gee_scope_picker",
        ) or "Alta precisión (20×20 km · máx. 400 km²)"
        st.session_state["gee_scope_label"] = gee_scope_label
        max_side_km, max_area_km2 = gee_mode_specs[gee_scope_label]

        g1, g2, g3 = st.columns([1.05, 1.05, 1.9], vertical_alignment="bottom")
        start_d = g1.date_input("Fecha inicio (GEE)", value=date.today() - timedelta(days=30), key="gee_start")
        end_d = g2.date_input("Fecha fin (GEE)", value=date.today(), key="gee_end")

        poly_too_big = False
        poly_eff_res_m: float | None = None
        poly_status_msg = (
            f"Dibuja un rectángulo o polígono (<= {max_side_km:.0f} km/lado, máx. {max_area_km2:.0f} km²) "
            "con las herramientas a la izquierda del mapa, o usa un recuadro rápido tras buscar una ciudad."
        )
        if "gee_polygon" in st.session_state:
            _poly = shapely_shape(st.session_state["gee_polygon"])
            _gdf = gpd.GeoDataFrame(geometry=[_poly], crs="EPSG:4326")
            _bm = _gdf.to_crs(_gdf.estimate_utm_crs()).total_bounds
            _w_km = (_bm[2] - _bm[0]) / 1000.0
            _h_km = (_bm[3] - _bm[1]) / 1000.0
            _area_km2 = _w_km * _h_km
            _w_px = max(64, min(round((_w_km * 1000.0) / 10.0), 1024))
            _h_px = max(64, min(round((_h_km * 1000.0) / 10.0), 1024))
            poly_eff_res_m = max((_w_km * 1000.0) / _w_px, (_h_km * 1000.0) / _h_px)
            poly_too_big = _w_km > max_side_km or _h_km > max_side_km or _area_km2 > max_area_km2
            if poly_too_big:
                poly_status_msg = (
                    f"Polígono de {_w_km:.1f} × {_h_km:.1f} km ({_area_km2:.0f} km²) excede el modo actual "
                    f"(máx. {max_side_km:.0f} km/lado y {max_area_km2:.0f} km²). "
                    "Cambia a Macro-cuenca (900 km²) o dibuja un área menor."
                )
            else:
                res_note = (
                    " · escala macro-cuenca"
                    if poly_eff_res_m > 20.0
                    else " · alta fidelidad"
                )
                poly_status_msg = (
                    f"Polígono válido: {_w_km:.1f} × {_h_km:.1f} km ({_area_km2:.0f} km² / "
                    f"{_area_km2 * 100:,.0f} ha) · resolución efectiva ~{poly_eff_res_m:.1f} m/px{res_note}."
                )

        if g3.button(
            "Buscar escenas satelitales (S1 + S2) en GEE",
            disabled=(poly_too_big or "gee_polygon" not in st.session_state),
            width="stretch",
            key="gee_search_btn",
            help=(
                "Busca pasadas Sentinel-1 (SAR todo-clima + S2 ±3d) y también fechas independientes de "
                "Sentinel-2 óptico (<= 50% nubes) cuando no hubo pasada de radar ese día."
            ),
        ):
            try:
                with st.spinner("Consultando catálogos Sentinel-1 (SAR) y Sentinel-2 (Óptico <=50% nubes) en GEE..."):
                    s1_hits = list_gee_s1_scenes(
                        st.session_state["gee_polygon"],
                        start_d.strftime("%Y-%m-%d"),
                        end_d.strftime("%Y-%m-%d"),
                    )
                    for item in s1_hits:
                        item["sensor"] = "S1"
                    s2_hits = list_gee_s2_scenes(
                        st.session_state["gee_polygon"],
                        start_d.strftime("%Y-%m-%d"),
                        end_d.strftime("%Y-%m-%d"),
                        max_cloud_pct=50.0,
                    )
                    combined = s1_hits + s2_hits
                    combined.sort(key=lambda x: (x["date"], 1 if x.get("sensor") == "S1" else 0), reverse=True)
                    st.session_state["gee_scenes"] = combined
                if not st.session_state["gee_scenes"]:
                    st.info("No se encontraron escenas Sentinel-1 ni Sentinel-2 (<=50% nubes) en ese rango de fechas.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Error consultando GEE: {exc}")

        # Quick metric AOI buttons when a city/location was searched (zero manual drawing needed)
        if geo_target is not None or "gee_polygon" in st.session_state:
            qb1, qb2, qb3 = st.columns([1.3, 1.3, 1.1])
            if geo_target is not None and qb1.button(
                "Recuadro 10×10 km aquí",
                width="stretch",
                key="gee_quick_10km",
            ):
                st.session_state["gee_polygon"] = build_bbox_polygon_around_point(
                    geo_target["lat"], geo_target["lon"], side_km=10.0
                )
                st.session_state["gee_scenes"] = []
                st.session_state["last_result"] = None
                st.session_state["last_result_2"] = None
                st.rerun()
            if geo_target is not None and qb2.button(
                "Recuadro 20×20 km aquí",
                width="stretch",
                key="gee_quick_20km",
            ):
                st.session_state["gee_polygon"] = build_bbox_polygon_around_point(
                    geo_target["lat"], geo_target["lon"], side_km=20.0
                )
                st.session_state["gee_scenes"] = []
                st.session_state["last_result"] = None
                st.session_state["last_result_2"] = None
                st.rerun()
            if "gee_polygon" in st.session_state and qb3.button(
                "Limpiar polígono",
                width="stretch",
                key="gee_clear_poly",
            ):
                st.session_state.pop("gee_polygon", None)
                st.session_state["gee_scenes"] = []
                st.rerun()

        if poly_too_big:
            st.warning(poly_status_msg)
        else:
            st.caption(poly_status_msg)

        scenes_found = st.session_state.get("gee_scenes", [])
        if scenes_found and not poly_too_big:
            gee_limiter = _get_gee_rate_limiter()
            if APP_MODE != "local":
                st.caption(
                    f"Cuota GEE compartida: {gee_limiter.remaining()}/{gee_limiter.max_calls} "
                    "descargas disponibles en esta ventana de 10 min."
                )
            s_pick, s_run = st.columns([2.35, 1.25], vertical_alignment="bottom")
            scene_opts: dict[str, dict[str, Any]] = {}
            for s in scenes_found:
                if s.get("sensor") == "S2":
                    lbl = f"{s['date']} · S2 Óptico ({s.get('cloud_pct_tile', 0.0):.0f}% nubes tile · S2+Terreno)"
                else:
                    lbl = f"{s['date']} · S1 SAR ({s['orbit']}) + S2 ±3d"
                scene_opts[lbl] = s
            pick = s_pick.selectbox("Escena satelital disponible (S1 SAR y S2 Óptico)", list(scene_opts.keys()), key="gee_pick_sc")
            picked_meta = scene_opts[pick]
            chosen_s2_model: dict[str, Any] | None = None
            if picked_meta.get("sensor") == "S2":
                s2_models = [
                    m for m in models if m["config"] == "S2_only" and m["name"] != OPTICAL_MODEL_NAME
                ]
                s2_models.sort(key=lambda m: float(m.get("test_iou") or 0.0), reverse=True)
                if not s2_models:
                    # Emergency fallback only if trained S2_only artifacts are missing
                    s2_models.append(ensure_optical_model_registered(DEFAULT_DB_PATH))
                s2_opt_map = {
                    (
                        f"{m['name']} (Fallback físico · Bolivia 0.705)"
                        if m["name"] == OPTICAL_MODEL_NAME
                        else f"{m['name']} (S2+Terreno · Test {m['test_iou']:.3f} · Bol {m['bolivia_iou']:.3f})"
                    ): m
                    for m in s2_models
                }
                s2_lbl = st.selectbox(
                    "Modelo óptico habilitado (solo Sentinel-2 + Terreno — modelos SAR deshabilitados)",
                    list(s2_opt_map.keys()),
                    index=0,
                    key="gee_s2_model_pick",
                )
                chosen_s2_model = s2_opt_map[s2_lbl]
            allow_s2_override = st.checkbox(
                "Permitir Sentinel-2 con nubes 35%–50% (con advertencia · máx. absoluto 50%)",
                value=False,
                key="gee_s2_cloud_override",
                help=(
                    "Por defecto Sentinel-2 exige <= 35% de nubes en el polígono. Al activar esta opción se permite "
                    "usar Sentinel-2 hasta un 50% de nubosidad mostrando advertencia operativa."
                ),
            )
            if s_run.button("Descargar GEE y ejecutar", type="primary", width="stretch", key="gee_run_btn"):
                if APP_MODE != "local":
                    allowed, retry_s = gee_limiter.try_acquire()
                    if not allowed:
                        mins, secs = divmod(retry_s, 60)
                        st.warning(
                            f"Límite de protección de cuota alcanzado (máx. {gee_limiter.max_calls} "
                            f"descargas GEE cada 10 min). Intenta nuevamente en {mins} min {secs} s."
                        )
                        return
                sc_meta = scene_opts[pick]
                try:
                    if sc_meta.get("sensor") == "S2":
                        with st.spinner("Descargando Sentinel-2 (Cloud Score+) + Slope/HAND desde GEE..."):
                            gee_bundle = fetch_gee_s2_only_scene(
                                st.session_state["gee_polygon"],
                                s2_date=sc_meta["date"],
                                max_side_km=max_side_km,
                                max_area_km2=max_area_km2,
                            )
                            s2_ok, s2_msg = check_config_b_eligibility(
                                True,
                                gee_bundle.cloud_pct,
                                s1_s2_lag_days=0,
                                allow_cloudy_override=allow_s2_override,
                                override_max_cloud_pct=50.0,
                            )
                            if not s2_ok:
                                st.warning(s2_msg)
                                return
                            if gee_bundle.cloud_pct is not None and gee_bundle.cloud_pct > 35.0:
                                st.warning(s2_msg)
                            opt_model_row = chosen_s2_model or ensure_optical_model_registered(DEFAULT_DB_PATH)
                            st.session_state["geo_target"] = None
                            st.session_state["last_result"] = _run_analysis_pipeline(
                                gee_bundle, opt_model_row, median_size, min_area_ha, remove_perm
                            )
                            st.session_state["last_result_2"] = None
                        st.rerun()
                    else:
                        with st.spinner("Descargando S1 + Slope/HAND + S2 (Cloud Score+) desde GEE..."):
                            gee_bundle = fetch_gee_scene(
                                st.session_state["gee_polygon"],
                                s1_date=sc_meta["date"],
                                orbit=sc_meta["orbit"],
                                max_side_km=max_side_km,
                                max_area_km2=max_area_km2,
                            )
                            lag = compute_s1_s2_lag_days(gee_bundle.s1_date, gee_bundle.s2_date)
                            b_ok, b_msg = check_config_b_eligibility(
                                gee_bundle.s2 is not None,
                                gee_bundle.cloud_pct,
                                lag,
                                allow_cloudy_override=allow_s2_override,
                                override_max_cloud_pct=50.0,
                            )
                            if b_ok and gee_bundle.cloud_pct is not None and gee_bundle.cloud_pct > 35.0:
                                st.warning(b_msg)
                            m1_run = _resolve_model_for_live_scene(chosen_model, models, b_ok, b_msg)
                            st.session_state["geo_target"] = None
                            st.session_state["last_result"] = _run_analysis_pipeline(
                                gee_bundle, m1_run, median_size, min_area_ha, remove_perm
                            )
                            if chosen_model_2 is not None:
                                m2_run = _resolve_model_for_live_scene(chosen_model_2, models, b_ok, b_msg)
                                st.session_state["last_result_2"] = (
                                    _run_analysis_pipeline(
                                        gee_bundle, m2_run, median_size, min_area_ha, remove_perm
                                    )
                                    if m2_run["name"] != m1_run["name"]
                                    else None
                                )
                            else:
                                st.session_state["last_result_2"] = None
                        st.rerun()
                except (ValueError, RuntimeError) as exc:
                    st.error(str(exc))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Error descargando/procesando desde GEE: {exc}")

        if st.session_state.get("last_result") is None:
            active_poly = st.session_state.get("gee_polygon")
            poly_tag = (
                f"poly_{round(shapely_shape(active_poly).bounds[0], 3)}_{round(shapely_shape(active_poly).bounds[1], 3)}"
                if active_poly is not None
                else "nopoly"
            )
            view_tag = (
                f"{active_basemap}_{geo_target['lat']:.4f}_{geo_target['lon']:.4f}_{poly_tag}"
                if geo_target is not None
                else f"{active_basemap}_default_{poly_tag}"
            )
            draw_map = _build_base_explorer_map(
                active_basemap=active_basemap,
                enable_draw=True,
                geo_target=geo_target,
                active_polygon_geojson=active_poly,
            )
            draw_out = st_folium(draw_map, height=590, width=None, key=f"gee_draw_map_{view_tag}")
            last_drawn = (draw_out or {}).get("last_active_drawing")
            if (
                last_drawn
                and "geometry" in last_drawn
                and st.session_state.get("gee_polygon") != last_drawn["geometry"]
            ):
                st.session_state["gee_polygon"] = last_drawn["geometry"]
                st.rerun()
        elif st.button("Dibujar nuevo polígono (GEE)", key="gee_redraw_btn"):
            st.session_state["last_result"] = None
            st.session_state["last_result_2"] = None
            st.rerun()

    res = st.session_state.get("last_result")
    res2 = st.session_state.get("last_result_2")

    # --- Initial Startup State (no detection run yet): Show Base Explorer Map immediately ---
    if res is None:
        if source_mode != "Polígono en vivo (GEE)":
            fallback_tag = selected_scene.scene_id if selected_scene is not None else "world"
            base_tag = (
                f"{active_basemap}_{geo_target['lat']:.4f}_{geo_target['lon']:.4f}"
                if geo_target is not None
                else f"{active_basemap}_{fallback_tag}"
            )
            base_map = _build_base_explorer_map(
                active_basemap=active_basemap,
                enable_draw=False,
                preview_scene=selected_scene,
                geo_target=geo_target,
            )
            st_folium(
                base_map,
                height=615,
                width=None,
                returned_objects=[],
                key=f"base_explorer_map_{base_tag}",
            )
            if selected_scene is not None and geo_target is None:
                st.caption(
                    f"Encuadre previsualizado: `{selected_scene.scene_id}` ({selected_scene.event_name}). "
                    "Pulsa **Ejecutar Detección** en el panel Datos para procesar esta escena."
                )
            elif geo_target is None:
                st.caption(
                    "Mapa base listo. Usa el buscador superior para ir a cualquier país, provincia o ciudad, "
                    "o selecciona una fuente en **Datos**."
                )
        return

    # --- Processed Result View (Map first, then KPIs, Hotspots, Zonal Stats, Export) ---
    sc: SceneBundle = res["scene"]
    m_row = res["model_row"]
    summary = res["summary"]
    conf = summary["confidence"]
    live_m = res["live_metrics"]
    hotspots = summary.get("hotspots", [])

    # Quick controls right above the result map: Opacity + Hotspot Focus + Cortina + Referencias + GeoPDF
    ctrl_op, ctrl_hs, ctrl_curt, ctrl_ref, ctrl_pdf = st.columns(
        [1.60, 2.00, 0.74, 0.92, 0.74], vertical_alignment="center"
    )
    op_map = {"40%": 0.40, "65%": 0.65, "85%": 0.85, "100%": 1.00}
    op_pick = ctrl_op.segmented_control(
        "Opacidad máscara",
        options=list(op_map.keys()),
        default=st.session_state.get("mask_opacity_label", "85%"),
        label_visibility="collapsed",
        key="mask_opacity_picker",
    ) or "85%"
    st.session_state["mask_opacity_label"] = op_pick
    mask_opacity = op_map[op_pick]

    focused_hotspot: dict[str, Any] | None = None
    if hotspots:
        hs_opts = ["Escena"] + [hs["foco"] for hs in hotspots[:5]]
        hs_pick = ctrl_hs.segmented_control(
            "Enfocar foco",
            options=hs_opts,
            default="Escena",
            label_visibility="collapsed",
            key=f"hs_focus_picker_{res.get('analysis_id')}",
        ) or "Escena"
        if hs_pick != "Escena":
            focused_hotspot = next((h for h in hotspots if h["foco"] == hs_pick), None)

    curtain_on = bool(st.session_state.get("map_curtain_on", False))
    if ctrl_curt.button(
        "Cortina",
        type="primary" if curtain_on else "secondary",
        width="stretch",
        key="map_curtain_toggle",
        help="Activa el deslizador vertical: compara las máscaras contra el mapa base seco o, si prendés S2 RGB / S1 SAR en Capas, contra la imagen real del evento.",
    ):
        st.session_state["map_curtain_on"] = not curtain_on
        st.rerun()

    with ctrl_ref.popover("Referencias", width="stretch"):
        render_references_popover_content(res=res, res2=res2)

    with ctrl_pdf.popover("GeoPDF", width="stretch"):
        st.markdown("**Imprimir / Exportar GeoPDF multicapa (EPSG:4326)**")
        st.caption("Capas activables (/OCGs) + polígonos vectoriales con atributos (área, prob. y coords) para QGIS y Adobe Reader.")
        render_geopdf_export_section(res=res, res2=res2, key_prefix="mapbar")

    focus_key = (
        f"hs_{focused_hotspot['foco']}"
        if focused_hotspot is not None
        else (
            f"geo_{geo_target['lat']:.4f}_{geo_target['lon']:.4f}"
            if geo_target is not None
            else "scene"
        )
    )
    show_lowland_buf = bool(st.session_state.get("map_show_lowland_buffer", False))
    lowland_buf_m = int(st.session_state.get("tool_buffer_m", 100))
    res_tag = (
        f"{active_basemap}_{op_pick}_{focus_key}_c{int(curtain_on)}_b{int(show_lowland_buf)}_{lowland_buf_m}_"
        f"{sc.scene_id}_{m_row['name']}_{res.get('analysis_id')}"
    )
    fmap = _build_result_map(
        res,
        active_basemap=active_basemap,
        res2=res2,
        geo_target=geo_target,
        mask_opacity=mask_opacity,
        focused_hotspot=focused_hotspot,
        enable_curtain=curtain_on,
        show_lowland_buffer=show_lowland_buf,
        lowland_buffer_m=lowland_buf_m,
    )
    st_folium(fmap, height=590, width=None, returned_objects=[], key=f"result_map_{res_tag}")

    legend_parts = [
        f"**Opacidad:** {op_pick}",
        "**Azul marino:** Agua permanente",
        "**Azul cian:** Agua detectada interactiva (hover/clic)",
        "**Puntos naranjas:** 5 mayores cuerpos de agua",
    ]
    if show_lowland_buf:
        legend_parts.append(f"**Ámbar punteado:** Franja cota baja (+{lowland_buf_m} m · HAND <= 2 m)")
    if focused_hotspot is not None:
        legend_parts.append(
            f"**Enfocado:** Cuerpo de agua {focused_hotspot['foco']} ({focused_hotspot['area_ha']} ha)"
        )
    if res2 is not None:
        legend_parts.append(
            f"**Comparación:** Azul = Consenso · Naranja = `{m_row['name']}` · Magenta = `{res2['model_row']['name']}`"
        )
    if sc.label is not None:
        legend_parts.append("**Errores:** Azul = TP · Naranja = FP · Magenta = FN")
    st.caption(" | ".join(legend_parts))

    badge = compute_scene_reliability_badge(
        config_used=m_row["config"],
        cloud_pct=sc.cloud_pct,
        lag_days=res["lag_days"],
        uncertain_area_pct=conf["uncertain_area_pct"],
    )
    if badge["level"] == "high":
        st.success(f"**{badge['title']}** — {badge['detail']}")
    elif badge["level"] == "warning":
        st.warning(f"**{badge['title']}** — {badge['detail']}")
    else:
        st.info(f"**{badge['title']}** — {badge['detail']}")

    cloud_txt = (
        f"{sc.cloud_pct:.1f}% (polígono)"
        if sc.cloud_pct is not None
        else ("N/D (Sen1Floods11 offline)" if sc.source == "offline" else "N/D")
    )
    valid_ha = float(summary.get("valid_area_ha", summary["aoi_ha"]))
    utm_zone = summary.get("utm_zone") or "UTM local"

    configs_used = {str(m_row.get("config") or "")}
    if res2 is not None:
        configs_used.add(str(res2["model_row"].get("config") or ""))
    uses_s1 = any(c in ("A", "B", "S1_only") for c in configs_used)
    uses_s2 = any(c in ("B", "S2_only") for c in configs_used)

    meta_parts = [
        f"**Escena:** {sc.scene_id} ({sc.event_name})",
        f"**M1:** {m_row['name']} (Config {m_row['config']})",
    ]
    if uses_s1:
        meta_parts.append(f"**S1:** {sc.s1_date or 'N/D'} ({sc.orbit or 'N/D'})")
    if uses_s2:
        meta_parts.append(f"**S2:** {sc.s2_date or 'No disponible'}")
        meta_parts.append(f"**Nubes S2:** {cloud_txt}")
    meta_parts.append(f"**Área válida:** {valid_ha:,.1f} / {summary['aoi_ha']:,.1f} ha ({utm_zone})")
    if uses_s1 and uses_s2:
        lag_txt = f"{res['lag_days']}d" if res["lag_days"] is not None else "N/D"
        meta_parts.append(f"**Desfase S1-S2:** {lag_txt}")
    meta_parts.append(f"**Tiempo:** {res['elapsed_s']}s")
    st.caption(" · ".join(meta_parts))

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Agua detectada (ha)",
        f"{summary['flooded_ha']:,.1f}",
        delta=f"Prob. ≥ 0,8: {conf['high_conf_ha']:,.1f} ha ({conf['high_conf_pct']:.0f}%)",
        delta_color="off",
        help="Agua superficial detectada (no permanente) en la fecha de la escena; no implica crecida nueva sin imagen previa.",
    )
    k2.metric("Agua permanente (ha)", f"{summary['perm_water_ha']:,.1f}")
    k3.metric(
        "% Área válida",
        f"{summary['flooded_pct_of_valid']:.1f}%",
        delta=f"sobre {valid_ha:,.1f} ha válidas",
        delta_color="off",
        help=(
            f"Porcentaje sobre el área válida observada por el sensor ({valid_ha:,.1f} ha). "
            f"Encuadre total del chip/AOI: {summary['aoi_ha']:,.1f} ha."
        ),
    )
    k4.metric("Polígonos", f"{summary['flood_polygon_count']:,}")
    if live_m is not None:
        k5.metric(
            "IoU de este chip",
            f"{live_m['iou']:.4f}",
            delta=f"Rec {live_m['recall']:.3f} · F1 {live_m['f1']:.3f}",
            delta_color="off",
            help=(
                "Evaluación en modo demostración contra etiqueta manual (LabelHand, ignorando -1). "
                f"Precisión {live_m['precision']:.4f} · Recall {live_m['recall']:.4f}. "
                "Recall < Precisión indica tendencia a omitir agua bajo vegetación."
            ),
        )
    else:
        k5.metric("Área válida (ha)", f"{valid_ha:,.1f}", help=f"Encuadre total del AOI: {summary['aoi_ha']:,.1f} ha")

    if res2 is not None:
        m2_row = res2["model_row"]
        sum2 = res2["summary"]
        lm2 = res2["live_metrics"]
        st.markdown(f"**Comparación directa: `{m_row['name']}` vs `{m2_row['name']}`**")
        comp_rows = [
            {
                "Modelo": m_row["name"],
                "Config": m_row["config"],
                "Agua detectada (ha)": summary["flooded_ha"],
                "Prob. ≥ 0,8 (ha)": conf["high_conf_ha"],
                "Polígonos": summary["flood_polygon_count"],
                "IoU chip": round(live_m["iou"], 4) if live_m else None,
                "Recall": round(live_m["recall"], 4) if live_m else None,
                "F1": round(live_m["f1"], 4) if live_m else None,
                "Tiempo (s)": res["elapsed_s"],
            },
            {
                "Modelo": m2_row["name"],
                "Config": m2_row["config"],
                "Agua detectada (ha)": sum2["flooded_ha"],
                "Prob. ≥ 0,8 (ha)": sum2["confidence"]["high_conf_ha"],
                "Polígonos": sum2["flood_polygon_count"],
                "IoU chip": round(lm2["iou"], 4) if lm2 else None,
                "Recall": round(lm2["recall"], 4) if lm2 else None,
                "F1": round(lm2["f1"], 4) if lm2 else None,
                "Tiempo (s)": res2["elapsed_s"],
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)
        delta_ha = sum2["flooded_ha"] - summary["flooded_ha"]
        delta_txt = f"Delta Agua detectada (M2 - M1): `{delta_ha:+.1f} ha`"
        if live_m and lm2:
            delta_txt += f" | Delta IoU chip (M2 - M1): `{lm2['iou'] - live_m['iou']:+.4f}`"
        st.caption(delta_txt)

    col_left, col_exp = st.columns([2, 1])
    with col_left:
        st.markdown("#### 5 Mayores Cuerpos de Agua")
        hotspots = summary.get("hotspots", [])
        if hotspots:
            hs_df = pd.DataFrame(hotspots)
            st.dataframe(
                hs_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "area_ha": st.column_config.NumberColumn("Área (ha)", format="%.2f"),
                    "google_maps": st.column_config.LinkColumn("Ubicación", display_text="Abrir mapa"),
                },
            )
        else:
            st.caption("No se detectaron polígonos por encima del área mínima configurada.")

    with col_exp:
        st.markdown("#### Exportación")
        st.download_button(
            "Descargar GeoTIFF (Raster)",
            data=Path(res["tif_path"]).read_bytes(),
            file_name=Path(res["tif_path"]).name,
            mime="image/tiff",
            width="stretch",
        )
        st.download_button(
            "Descargar GeoJSON (Vector)",
            data=Path(res["geojson_path"]).read_bytes(),
            file_name=Path(res["geojson_path"]).name,
            mime="application/geo+json",
            width="stretch",
        )
        st.download_button(
            "Descargar GeoPackage (.gpkg)",
            data=Path(res["gpkg_path"]).read_bytes(),
            file_name=Path(res["gpkg_path"]).name,
            mime="application/geopackage+sqlite3",
            width="stretch",
        )

        if sc.source in ("gee", "gee_s2", "upload"):
            st.divider()
            save_name = st.text_input(
                "Nombre del stack offline (Split demo)",
                value=sc.scene_id,
                placeholder="ej. Zarate_2025-05-22 o BahiaBlanca_2025-03-10",
            )
            if st.button("Guardar recorte en data/stacks/", width="stretch"):
                saved_stem = save_scene_as_demo_stack(sc, stack_name=save_name)
                _cached_load_offline_scene.clear()
                st.success(f"Guardado como `{saved_stem}` (disponible en Offline -> Split `demo`).")

    zstats = summary.get("zonal_stats", {})
    if zstats or live_m is not None:
        exp_title = (
            "Detalle técnico — Estadísticas del relieve y validación del chip"
            if live_m is not None
            else "Detalle técnico — Estadísticas del relieve (dentro del agua detectada)"
        )
        with st.expander(exp_title, expanded=False):
            if zstats:
                st.markdown("**Estadísticas zonales del relieve (dentro del agua detectada)**")
                var_labels = {
                    "slope_deg": "Pendiente (°)",
                    "hand_m": "HAND (m sobre cauce)",
                    "dem_rel_m": "Elevación relativa (m)",
                }
                z_df = pd.DataFrame(zstats).T.reset_index().rename(
                    columns={
                        "index": "Variable",
                        "mean": "Media",
                        "median": "Mediana",
                        "p90": "Percentil 90",
                        "max": "Máximo",
                    }
                )
                z_df["Variable"] = z_df["Variable"].map(lambda k: var_labels.get(str(k), str(k)))
                st.dataframe(z_df, width="stretch", hide_index=True)
            else:
                st.caption("Sin datos de terreno o sin píxeles de agua detectados.")

            st.caption(
                f"Desglose de probabilidad del modelo: Prob. ≥ 0,8 = {conf['high_conf_ha']:,.1f} ha "
                f"({conf['high_conf_pct']:.0f}%) · Prob. < 0,8 (moderada) = {conf['moderate_conf_ha']:,.1f} ha."
            )

            if live_m is not None:
                st.caption(
                    f"**Validación vs. etiqueta manual (LabelHand, ignorando -1):** "
                    f"IoU {live_m['iou']:.4f} · Precisión {live_m['precision']:.4f} · "
                    f"Recall {live_m['recall']:.4f} · F1 {live_m['f1']:.4f} | "
                    f"TP {live_m['tp']:,} · FP {live_m['fp']:,} · FN {live_m['fn']:,} · TN {live_m['tn']:,}"
                )


def _find_matching_offline_chip(raster_path: str | None, model_name: str | None) -> str | None:
    """Safely extract an offline/demo chip stem from a stored raster filename if it still exists."""
    if not raster_path or not model_name:
        return None
    fname = Path(raster_path).stem
    marker = f"_{model_name}_"
    if marker not in fname:
        return None
    candidate_stem = fname.split(marker, 1)[0]
    for split_name in ("bolivia", "test", "valid", "demo"):
        if any(c["stem"] == candidate_stem for c in list_offline_chips(split_name)):
            return candidate_stem
    return None


def _load_saved_result_from_outputs(
    rec: dict[str, Any],
    model_row: dict[str, Any],
    tif_path: Path,
    gpkg_path: Path | None,
) -> dict[str, Any]:
    """Reconstruct a viewable map result directly from a saved 2-band GeoTIFF + GeoPackage."""
    import numpy as np
    import rasterio
    from rasterio.warp import transform_bounds

    from core.postproc import PostprocResult

    with rasterio.open(tif_path) as src:
        flood_mask = (src.read(1) > 0).astype(np.uint8)
        proba = src.read(2).astype(np.float32) if src.count >= 2 else flood_mask.astype(np.float32)
        profile = dict(src.profile)
        b = src.bounds
        wgs = transform_bounds(src.crs, "EPSG:4326", b.left, b.bottom, b.right, b.top)
        bounds_wgs84 = (float(wgs[0]), float(wgs[1]), float(wgs[2]), float(wgs[3]))

    valid_mask = np.isfinite(proba)
    if gpkg_path is not None and gpkg_path.is_file():
        flood_gdf = gpd.read_file(gpkg_path)
    else:
        flood_gdf = gpd.GeoDataFrame({"area_ha": []}, geometry=[], crs="EPSG:4326")
    empty_gdf = gpd.GeoDataFrame({"area_ha": []}, geometry=[], crs="EPSG:4326")

    h, w = flood_mask.shape
    dummy_s1 = np.full((2, h, w), np.nan, dtype=np.float32)
    scene_id = tif_path.stem.split(f"_{model_row['name']}_", 1)[0]
    sc = SceneBundle(
        scene_id=scene_id,
        source="history",
        s1=dummy_s1,
        profile=profile,
        bounds_wgs84=bounds_wgs84,
        event_name=rec.get("event") or "Historial",
        s1_date=rec.get("s1_date"),
        s2_date=rec.get("s2_date"),
        cloud_pct=rec.get("cloud_pct"),
    )
    post = PostprocResult(
        raw_water_mask=flood_mask,
        flood_mask=flood_mask,
        perm_water_mask=None,
        flood_gdf=flood_gdf,
        perm_water_gdf=empty_gdf,
    )
    summary = summarize_analysis(
        post,
        valid_mask=valid_mask,
        bounds=bounds_wgs84,
        crs="EPSG:4326",
        proba_map=proba,
    )
    gj_path = tif_path.with_suffix(".geojson")
    if not gj_path.is_file():
        gj_path = export_vector(flood_gdf, gj_path)

    return {
        "analysis_id": rec["id"],
        "scene": sc,
        "model_row": model_row,
        "post": post,
        "valid_mask": valid_mask,
        "proba": proba,
        "summary": summary,
        "live_metrics": None,
        "lag_days": compute_s1_s2_lag_days(rec.get("s1_date"), rec.get("s2_date")),
        "elapsed_s": 0.0,
        "tif_path": tif_path,
        "gpkg_path": gpkg_path or tif_path,
        "geojson_path": gj_path,
    }


def main() -> None:
    _init_database()
    models = list_models(db_path=DEFAULT_DB_PATH)
    gee_ok = gee_is_configured()

    st.markdown(_UNIFORM_POPOVER_CSS, unsafe_allow_html=True)

    if "top_active_view" not in st.session_state:
        st.session_state["top_active_view"] = "Mapa"
    if st.session_state.pop("_switch_to_map", False):
        st.session_state["top_active_view"] = "Mapa"

    if "show_data_panel" not in st.session_state:
        st.session_state["show_data_panel"] = True
    if "show_ai_panel" not in st.session_state:
        st.session_state["show_ai_panel"] = False

    if not models:
        st.error("No hay modelos registrados en `data/flood.db`. Ejecuta `training/train_trees.py` primero.")
        return

    res = st.session_state.get("last_result")
    res2 = st.session_state.get("last_result_2")

    # ---------------- Compact Top Desktop-GIS Menu Bar (Icon-Free, Uniform Popovers) ----------------
    with st.container(border=True):
        m_brand, m_view, m_data, m_tools, m_plug, m_help, m_ai = st.columns(
            [1.45, 2.0, 0.9, 1.15, 1.2, 0.8, 1.2],
            vertical_alignment="center",
        )
        m_brand.markdown(f"**Flood Mapper** `{APP_MODE}`")

        active_view = m_view.segmented_control(
            "Vista",
            options=["Mapa", "Modelos", "Historial"],
            label_visibility="collapsed",
            key="top_active_view",
        ) or "Mapa"

        data_open = st.session_state["show_data_panel"]
        if m_data.button(
            "Datos",
            type="primary" if data_open else "secondary",
            width="stretch",
            key="top_btn_data",
        ):
            st.session_state["show_data_panel"] = not data_open
            st.rerun()

        with m_tools.popover("Herramientas", width="stretch"):
            render_tools_popover_content(res=res, res2=res2)

        with m_plug.popover("Complementos", width="stretch"):
            render_plugins_popover_content(app_mode=APP_MODE)

        with m_help.popover("Ayuda", width="stretch"):
            _render_help_popover()

        ai_open = st.session_state["show_ai_panel"]
        if m_ai.button(
            "Asistente IA",
            type="primary" if ai_open else "secondary",
            width="stretch",
            key="top_btn_ai",
        ):
            st.session_state["show_ai_panel"] = not ai_open
            st.rerun()

    # ---------------- Main Workspace Views ----------------
    if active_view == "Modelos":
        st.subheader("Modelos Entrenados — Desempeño y Guía de Uso")
        st.caption(
            "Entrenados sobre **Sen1Floods11** (*Bonafilia et al., 2020 — Cloud to Street*): "
            "**446 escenas satelitales etiquetadas manualmente** de **11 inundaciones reales** "
            "(252 entrenamiento · 89 validación · 90 prueba · **15 escenas en Bolivia reservadas aparte**)."
        )

        family_labels = {
            "rf": "Random Forest",
            "lightgbm": "LightGBM",
            "deeplabv3plus": "Red Neuronal (CNN)",
        }
        config_data_labels = {
            "B": "S1 + S2 + Terreno",
            "S2_only": "S2 + Terreno",
            "A": "S1 + Terreno",
            "S1_only": "Solo S1 (sin relieve)",
        }
        use_case_map = {
            "rf_A": "Tormenta / cielo cubierto (árboles por píxel · 8,9 MB)",
            "rf_B": "Cielo despejado ≤35% nubes (máximo IoU en prueba)",
            "rf_S2_only": "Solo óptica S2 sin pasada radar (ej. Zárate)",
            "lightgbm_A": "Tormenta / cielo cubierto (alternativa compacta · 0,4 MB)",
            "lightgbm_B": "Cielo despejado ≤35% nubes (alternativa compacta · 0,4 MB)",
            "lightgbm_S2_only": "Solo óptica S2 sin radar (máx. en Bolivia · 0,4 MB)",
            "lightgbm_S1_only": "Control sin datos de relieve (prueba de ablación)",
            "deeplabv3plus_A": "Tormenta / cielo cubierto (mayor desempeño solo radar)",
            "deeplabv3plus_B": "Cielo despejado ≤35% nubes (segmentación espacial)",
        }
        family_order = {"rf": 0, "lightgbm": 1, "deeplabv3plus": 2}
        config_order = {"A": 0, "B": 1, "S2_only": 2, "S1_only": 3}

        trained_models = sorted(
            [m for m in models if m["name"] != OPTICAL_MODEL_NAME],
            key=lambda m: (
                family_order.get(str(m.get("family")), 99),
                config_order.get(str(m.get("config")), 99),
                str(m.get("name", "")),
            ),
        )
        summary_rows = []
        for m in trained_models:
            summary_rows.append(
                {
                    "Modelo": m["name"],
                    "Tipo": family_labels.get(str(m.get("family")), str(m.get("family"))),
                    "Datos": config_data_labels.get(str(m.get("config")), str(m.get("config"))),
                    "Cuándo usarlo": use_case_map.get(str(m["name"]), "Uso general"),
                    "IoU Test": round(float(m.get("test_iou") or 0.0) * 100.0, 1),
                    "IoU Bolivia": round(float(m.get("bolivia_iou") or 0.0) * 100.0, 1),
                    "Recall": round(float(m.get("test_recall") or 0.0) * 100.0, 1),
                    "Precisión": round(float(m.get("test_precision") or 0.0) * 100.0, 1),
                    "Peso": round(float(m.get("size_mb") or 0.0), 1),
                }
            )

        st.dataframe(
            pd.DataFrame(summary_rows),
            width="stretch",
            hide_index=True,
            alt="Tabla comparativa de desempeño de los 9 modelos entrenados agrupados por familia de A hacia B",
            column_config={
                "Modelo": st.column_config.TextColumn("Modelo", width=132, alignment="center"),
                "Tipo": st.column_config.TextColumn("Tipo", width=132, alignment="center"),
                "Datos": st.column_config.TextColumn("Datos", width=132, alignment="center"),
                "Cuándo usarlo": st.column_config.TextColumn("Cuándo usarlo", width=375, alignment="left"),
                "IoU Test": st.column_config.ProgressColumn(
                    "IoU Test",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                    width=112,
                    help="IoU de la clase agua (Intersección sobre Unión): superposición espacial entre la máscara de agua predicha y la referencia manual (ground truth) en 90 escenas de prueba.",
                ),
                "IoU Bolivia": st.column_config.ProgressColumn(
                    "IoU Bolivia",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                    width=112,
                    help="Evento no visto: desempeño sobre las 15 escenas de Bolivia reservadas fuera del entrenamiento.",
                ),
                "Recall": st.column_config.ProgressColumn(
                    "Recall",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                    width=108,
                    help="Agua detectada: porcentaje del agua real que el modelo logró identificar.",
                ),
                "Precisión": st.column_config.ProgressColumn(
                    "Precisión",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                    width=108,
                    help="Porcentaje del área segmentada como agua que corresponde efectivamente a agua real.",
                ),
                "Peso": st.column_config.NumberColumn(
                    "Peso",
                    format="%.1f MB",
                    width=76,
                    alignment="center",
                ),
            },
        )

        with st.expander("Variables de entrada por configuración (8 / 11 / 13 / 21 variables)", expanded=False):
            st.caption(
                "Resumen de configuraciones: **`S1_only` (8)** = Radar S1 · "
                "**`Config A` (11)** = Radar S1 + Terreno · "
                "**`S2_only` (13)** = Terreno + Óptico S2 · "
                "**`Config B` (21)** = Radar S1 + Terreno + Óptico S2."
            )
            f1, f2, f3 = st.columns(3, gap="small")
            with f1, st.container(border=True):
                st.markdown(
                    "<div style='text-align:center;font-weight:700;margin-bottom:8px'>"
                    "Radar Sentinel-1 (8 variables)</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "- **`vv`** y **`vh`:** intensidad de eco radar (en dB) con filtro de ruido (*speckle*). En agua calma el eco rebota como en un espejo (valores oscuros).\n"
                    "- **`vv_minus_vh`** y **`vv_vh_ratio`:** diferencia y cociente entre polarizaciones; ayudan a distinguir agua libre de suelo húmedo o vegetación inundada.\n"
                    "- **`vv_mean_5`**, **`vv_std_5`**, **`vh_mean_5`**, **`vh_std_5`:** media y desvío estándar en ventana local 5×5 (50×50 m) para captar textura lisa del agua."
                )
            with f2, st.container(border=True):
                st.markdown(
                    "<div style='text-align:center;font-weight:700;margin-bottom:8px'>"
                    "Terreno MDT / MERIT (3 variables)</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "- **`slope`:** pendiente local del terreno en grados (el agua se acumula en superficies planas).\n"
                    "- **`hand`:** altura vertical sobre el cauce más cercano (*Height Above Nearest Drainage*, en metros, obtenida de MERIT Hydro).\n"
                    "- **`dem_rel`:** elevación relativa respecto de su entorno inmediato (radio ~510 m); detecta depresiones locales."
                )
            with f3, st.container(border=True):
                st.markdown(
                    "<div style='text-align:center;font-weight:700;margin-bottom:8px'>"
                    "Óptico Sentinel-2 (10 variables)</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "- **6 bandas espectrales:** `B2` (Azul), `B3` (Verde), `B4` (Rojo), `B8` (Infrarrojo cercano NIR), `B11` y `B12` (Infrarrojo onda corta SWIR).\n"
                    "- **`ndwi`** (Verde vs. NIR): resalta cuerpos de agua abierta.\n"
                    "- **`mndwi`** (Verde vs. SWIR): separa agua de suelo y zonas urbanas.\n"
                    "- **`ndvi`** (NIR vs. Rojo): identifica vegetación para evitar falsos positivos.\n"
                    "- **`awei_nsh`:** índice especializado para separar agua de sombras."
                )

        with st.expander("Guía de lectura — Datos, métricas y validación en Bolivia", expanded=False):
            g1, g2, g3 = st.columns(3, gap="small")
            with g1, st.container(border=True):
                st.markdown(
                    "<div style='text-align:center;font-weight:700;margin-bottom:8px'>"
                    "1. ¿Qué datos combinan los modelos?</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "- **Radar (Sentinel-1):** atraviesa nubes y opera de día o de noche; es el sensor clave durante tormentas, aunque la imagen presenta más ruido.\n"
                    "- **Óptico (Sentinel-2):** imagen en color e infrarrojo donde el agua se distingue, pero necesita cielo despejado (≤35% de nubes).\n"
                    "- **Terreno (DEM / Relieve):** modelo digital de elevación del suelo del que se derivan la pendiente y **HAND** (*altura vertical de cada punto sobre el cauce o arroyo más cercano*). Le indica al modelo dónde es físicamente esperable que el agua llegue o se estanque."
                )
            with g2, st.container(border=True):
                st.markdown(
                    "<div style='text-align:center;font-weight:700;margin-bottom:8px'>"
                    "2. ¿Cómo leer los porcentajes?</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "- **IoU de la clase agua (Intersección sobre Unión):** métrica de evaluación espacial y de superposición que mide cuánto coincide la máscara de píxeles de agua predicha por el modelo con la referencia manual (*ground truth*), evaluando exclusivamente la superficie con agua (*píxeles de agua compartidos ÷ unión total de agua predicha y real*, sin verse sesgada por la extensión del terreno seco). Valores de 83%–89% indican un ajuste muy alto.\n"
                    "- **Agua detectada (Recall):** porcentaje del agua real que el modelo logró identificar. Como *Recall < Precisión*, una zona sin marcar no garantiza terreno seco: los sensores ópticos no atraviesan las copas de los árboles ni techos, y la señal radar en banda C se atenúa bajo vegetación densa, pudiendo quedar agua oculta sin detectar.\n"
                    "- **Precisión:** porcentaje del área segmentada como agua que correspondía efectivamente a agua real (baja tasa de falsas alarmas)."
                )
            with g3, st.container(border=True):
                st.markdown(
                    "<div style='text-align:center;font-weight:700;margin-bottom:8px'>"
                    "3. ¿Bolivia se usó para entrenar?</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "- **No.** Las 15 escenas de **Bolivia** quedaron **100% fuera del entrenamiento y del ajuste**: sirven como prueba independiente ante una inundación y un país nunca vistos (como Zárate o Bahía Blanca).\n"
                    "- **Cielo despejado (con Sentinel-2):** los modelos de árboles (`rf_B`, `rf_S2_only`, `lightgbm_S2_only`) alcanzan **83,4%–83,6%** en Bolivia con archivos livianos (<8 MB). Cuando solo existe imagen óptica S2 (sin pasada radar S1), la app habilita únicamente `rf_S2_only` y `lightgbm_S2_only`.\n"
                    "- **Tormenta / cielo cubierto (solo radar S1, sin S2):** cuando las nubes bloquean el sensor óptico, el radar permite mapear igual; en este escenario la red neuronal **`deeplabv3plus_A`** obtiene el mayor rendimiento (**69,5% frente a 56,6% de `rf_A`**) porque interpreta la forma completa de los cuerpos de agua y su contexto espacial, mientras los árboles clasifican cada píxel por separado."
                )

        with st.expander("Ver detalle técnico completo (umbral, validación, F1 y baselines físicos)", expanded=False):
            df_raw = pd.DataFrame(trained_models)[
                [
                    "name",
                    "family",
                    "config",
                    "threshold",
                    "val_iou",
                    "test_iou",
                    "test_f1",
                    "test_precision",
                    "test_recall",
                    "bolivia_iou",
                    "size_mb",
                ]
            ]
            st.dataframe(
                df_raw,
                width="stretch",
                hide_index=True,
                alt="Métricas técnicas completas registradas en base de datos para todos los modelos",
            )
            st.caption(
                "Baselines físicos de referencia (ignorando píxeles sin etiqueta -1): "
                "S1 Otsu (Valid 0.5056 | Test 0.5458 | Bolivia 0.6972) · "
                "S2 MNDWI+Terreno (Bolivia 0.7050)."
            )
        return

    if active_view == "Historial":
        st.subheader("Últimos análisis ejecutados (SQLite)")
        recent = _list_recent_analyses(25)
        if not recent:
            st.info("Todavía no se ejecutó ningún análisis en esta sesión.")
            return

        st.caption(
            "Haz clic en cualquier fila de la tabla para seleccionarla y pulsa **Cargar en el Mapa** "
            "para visualizar esa ejecución nuevamente (sin duplicar registros en SQLite)."
        )
        display_cols = [
            "id",
            "created_at",
            "event",
            "model_name",
            "config",
            "flooded_ha",
            "perm_water_ha",
            "live_iou",
            "s1_date",
            "s2_date",
            "cloud_pct",
        ]
        sel_event = st.dataframe(
            pd.DataFrame(recent)[display_cols],
            width="stretch",
            hide_index=True,
            height=300,
            on_select="rerun",
            selection_mode="single-row",
            key="hist_table_select",
        )
        selected_rows = (
            sel_event.selection.rows
            if sel_event is not None and hasattr(sel_event, "selection") and sel_event.selection.rows
            else []
        )
        selected_idx = selected_rows[0] if selected_rows else 0
        rec = recent[selected_idx]

        tif_safe = _safe_output_file(rec.get("raster_path"))
        gpkg_safe = _safe_output_file(rec.get("vector_path"))
        matched_stem = _find_matching_offline_chip(rec.get("raster_path"), rec.get("model_name"))
        matched_model = next((m for m in models if m["name"] == rec.get("model_name")), models[0])

        with st.container(border=True):
            st.markdown(
                f"**Ejecución seleccionada:** `#{rec['id']}` · "
                f"{rec['event'] or 'Escena'} · `{rec['model_name']}` (Config {rec['config']}) · "
                f"`{rec['flooded_ha']:.1f} ha` · `{rec['created_at']}`"
            )
            h1, h2, h3 = st.columns(3)
            can_load = bool(matched_stem) or (tif_safe is not None)
            if h1.button(
                "Cargar en el Mapa",
                type="primary",
                width="stretch",
                disabled=not can_load,
                key="hist_reopen_btn",
            ):
                with st.spinner(f"Cargando análisis #{rec['id']} en el mapa..."):
                    if matched_stem:
                        sc_reload = _cached_load_offline_scene(matched_stem)
                        st.session_state["last_result"] = _run_analysis_pipeline(
                            sc_reload,
                            matched_model,
                            3,
                            0.1,
                            True,
                            save_to_db=False,
                            existing_analysis_id=rec["id"],
                            existing_tif=tif_safe,
                            existing_gpkg=gpkg_safe,
                        )
                    elif tif_safe is not None:
                        st.session_state["last_result"] = _load_saved_result_from_outputs(
                            rec, matched_model, tif_safe, gpkg_safe
                        )
                    st.session_state["last_result_2"] = None
                    st.session_state["geo_target"] = None
                    st.session_state["_switch_to_map"] = True
                st.rerun()

            if tif_safe is not None:
                h2.download_button(
                    "Descargar GeoTIFF",
                    data=tif_safe.read_bytes(),
                    file_name=tif_safe.name,
                    mime="image/tiff",
                    width="stretch",
                    key=f"hist_dl_tif_{rec['id']}",
                )
            else:
                h2.caption("GeoTIFF ya rotado de `data/outputs/`.")

            if gpkg_safe is not None:
                h3.download_button(
                    "Descargar GeoPackage (.gpkg)",
                    data=gpkg_safe.read_bytes(),
                    file_name=gpkg_safe.name,
                    mime="application/geopackage+sqlite3",
                    width="stretch",
                    key=f"hist_dl_gpkg_{rec['id']}",
                )
            else:
                h3.caption("GeoPackage ya rotado de `data/outputs/`.")
        return

    # --- Active view: Mapa (Map is the primary actor: 82% width with Data open, 100% when closed) ---
    show_data = st.session_state["show_data_panel"]
    show_ai = st.session_state["show_ai_panel"]

    cfg_state: dict[str, Any] = st.session_state.get(
        "last_cfg_state",
        {
            "source_mode": "Offline (Sen1Floods11)",
            "chosen_model": models[0],
            "chosen_model_2": None,
            "remove_perm": True,
            "median_size": 3,
            "min_area_ha": 0.1,
            "run_btn": False,
        },
    )

    if show_data and show_ai:
        col_data, col_map, col_ai = st.columns([0.66, 2.38, 0.96], gap="small")
        with col_data, st.container(border=True):
            cfg_state = _render_data_panel(models, gee_ok=gee_ok)
        with col_map:
            if not cfg_state.get("error"):
                _render_map_workspace(cfg=cfg_state, models=models)
        with col_ai, st.container(border=True):
            render_assistant_dock(
                res=st.session_state.get("last_result"),
                res2=st.session_state.get("last_result_2"),
                app_mode=APP_MODE,
                db_path=DEFAULT_DB_PATH,
            )
    elif show_data:
        col_data, col_map = st.columns([0.66, 3.34], gap="small")
        with col_data, st.container(border=True):
            cfg_state = _render_data_panel(models, gee_ok=gee_ok)
        with col_map:
            if not cfg_state.get("error"):
                _render_map_workspace(cfg=cfg_state, models=models)
    elif show_ai:
        col_map, col_ai = st.columns([2.75, 1.05], gap="small")
        with col_map:
            _render_map_workspace(cfg=cfg_state, models=models)
        with col_ai, st.container(border=True):
            render_assistant_dock(
                res=st.session_state.get("last_result"),
                res2=st.session_state.get("last_result_2"),
                app_mode=APP_MODE,
                db_path=DEFAULT_DB_PATH,
            )
    else:
        _render_map_workspace(cfg=cfg_state, models=models)

    st.caption(
        "Detección de agua superficial presente en escenas Sentinel-1/2 + terreno relativo "
        "(Slope, HAND, DEM). No predice riesgo futuro ni reemplaza estudios hidrológicos."
    )


if __name__ == "__main__":
    main()
