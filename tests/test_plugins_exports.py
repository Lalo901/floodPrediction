"""Unit and security tests for GIS exports (`core/exports_gis.py`), Plugin Manager (`plugins/manager.py`),
and AI vision fallback (`ai/agent.py`)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import geopandas as gpd
import pytest
from shapely.geometry import box

from ai.agent import FloodAssistant
from ai.providers import BaseLLMProvider, LLMResponse, ProviderConfig
from ai.tools import AnalysisContext, build_default_tool_registry
from core.exports_gis import (
    build_executive_report_md,
    build_maplibre_style_layer,
    build_qgis_qml_style,
    build_safety_buffer_geojson,
)
from plugins.manager import (
    PLUGIN_CATALOG,
    install_whitelisted_plugin,
    list_plugins,
)


def _sample_flood_gdf() -> gpd.GeoDataFrame:
    # ~1 km x 1 km box near Bolivia
    poly = box(-64.91, -14.81, -64.90, -14.80)
    return gpd.GeoDataFrame({"area_ha": [110.0]}, geometry=[poly], crs="EPSG:4326")


def test_qgis_qml_style_contains_copernicus_cyan() -> None:
    qml = build_qgis_qml_style()
    assert "<qgis " in qml
    assert "0,180,255,166" in qml
    assert "SimpleFill" in qml


def test_maplibre_style_layer_valid_json() -> None:
    raw = build_maplibre_style_layer("bolivia_flood.geojson", (-64.91, -14.81, -64.90, -14.80))
    parsed = json.loads(raw)
    assert parsed["schema"] == "maplibre-gl-style-snippet/v1"
    assert parsed["sources"]["flood-mask-source"]["data"] == "./bolivia_flood.geojson"
    assert len(parsed["layers"]) == 2
    assert parsed["layers"][0]["paint"]["fill-color"] == "#00B4FF"


def test_safety_buffer_metric_utm_and_validation() -> None:
    gdf = _sample_flood_gdf()
    gj_bytes, area_ha = build_safety_buffer_geojson(gdf, buffer_m=100.0)
    parsed = json.loads(gj_bytes.decode("utf-8"))
    assert parsed["type"] == "FeatureCollection"
    assert len(parsed["features"]) == 1
    assert area_ha > 110.0  # buffered area must exceed original box

    # Empty GDF handled cleanly
    empty_gdf = gpd.GeoDataFrame({"area_ha": []}, geometry=[], crs="EPSG:4326")
    empty_bytes, empty_ha = build_safety_buffer_geojson(empty_gdf, buffer_m=50.0)
    assert empty_ha == 0.0
    assert json.loads(empty_bytes.decode("utf-8"))["features"] == []

    # Invalid radii rejected
    with pytest.raises(ValueError):
        build_safety_buffer_geojson(gdf, buffer_m=0.0)
    with pytest.raises(ValueError):
        build_safety_buffer_geojson(gdf, buffer_m=9999.0)


def test_executive_report_md_structure() -> None:
    res = {
        "scene": SimpleNamespace(
            scene_id="Bolivia_103757",
            event_name="Bolivia",
            source="offline",
            s1_date="2018-02-15",
            s2_date="2018-02-16",
            orbit="DESCENDING",
            cloud_pct=2.0,
        ),
        "model_row": {"name": "rf_B", "config": "B"},
        "lag_days": 1,
        "summary": {
            "aoi_ha": 2621.4,
            "flooded_ha": 412.5,
            "perm_water_ha": 38.2,
            "flood_polygon_count": 12,
            "largest_polygon_ha": 180.0,
            "flooded_pct_of_valid": 15.7,
            "confidence": {"high_conf_ha": 350.0, "high_conf_pct": 84.8, "moderate_conf_ha": 62.5},
            "hotspots": [
                {"foco": "#1", "area_ha": 180.0, "lat": -14.805, "lon": -64.905, "google_maps": "https://maps.google.com/?q=-14.805,-64.905"}
            ],
            "zonal_stats": {"HAND_m": {"median": 0.4, "mean": 0.8, "p90": 1.9}},
        },
        "live_metrics": {"iou": 0.8338, "f1": 0.9094, "precision": 0.91, "recall": 0.90},
    }
    md = build_executive_report_md(res)
    assert "Bolivia_103757" in md
    assert "412.50 ha" in md
    assert "0.8338" in md
    assert "agua superficial presente" in md


def test_plugin_manager_security_whitelist_and_space_block() -> None:
    # Cloud/Space mode strictly blocks any installation
    with pytest.raises(PermissionError):
        install_whitelisted_plugin("whitebox", app_mode="space")

    # Arbitrary/non-whitelisted packages are rejected even in local mode
    with pytest.raises(ValueError):
        install_whitelisted_plugin("malicious-package", app_mode="local")
    with pytest.raises(ValueError):
        install_whitelisted_plugin("https://evil.example.com/pkg.whl", app_mode="local")

    # Built-in plugins always report installed
    builtins = list_plugins(only_installed=True)
    builtin_ids = {entry["spec"].id for entry in builtins}
    assert {"qgis_connector", "maplibre_connector", "safety_buffer", "executive_report"}.issubset(builtin_ids)

    # Category & query filters work
    hydro = list_plugins(category="Hidrología")
    assert any(entry["spec"].id == "whitebox" for entry in hydro)
    assert len(PLUGIN_CATALOG) >= 9


class _VisionRejectingProvider(BaseLLMProvider):
    """Stub provider that rejects multimodal image inputs once, then succeeds on text-only retry."""

    def __init__(self) -> None:
        super().__init__(ProviderConfig(provider_id="ollama", model="text-only-stub", disable_thinking=True))
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append(messages)
        last_content = messages[-1]["content"]
        has_image_blocks = isinstance(last_content, list)
        if has_image_blocks:
            raise RuntimeError("400 model does not support image inputs")
        return LLMResponse(text="Respuesta en texto sin imagen tras reintento automático.")


def test_agent_single_turn_vision_fallback_retries_text_only(tmp_path) -> None:
    from core.db import init_db

    db_path = tmp_path / "test_vision.db"
    init_db(db_path)

    ctx = AnalysisContext(
        analysis_id=None,
        scene_id="Bolivia_103757",
        event_name="Bolivia",
        source="offline",
        s1_date="2018-02-15",
        s2_date="2018-02-16",
        orbit="DESCENDING",
        cloud_pct=2.0,
        lag_days=1,
        model_name="rf_B",
        model_config="B",
        elapsed_s=1.2,
        summary={
            "aoi_ha": 2600.0,
            "flooded_ha": 320.0,
            "perm_water_ha": 20.0,
            "flood_polygon_count": 5,
            "largest_polygon_ha": 120.0,
            "flooded_pct_of_valid": 12.3,
            "confidence": {"high_conf_ha": 280.0, "high_conf_pct": 87.5, "moderate_conf_ha": 40.0, "uncertain_area_pct": 2.0},
            "hotspots": [],
            "zonal_stats": {},
        },
        live_metrics=None,
        flood_gdf=_sample_flood_gdf(),
        export_files={},
        comparison=None,
        db_path=db_path,
    )
    provider = _VisionRejectingProvider()
    assistant = FloodAssistant(provider=provider, registry=build_default_tool_registry(ctx))
    fake_uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

    reply = assistant.ask(
        "Resume esta escena.",
        preview_image_data_url=fake_uri,
        force_single_turn=True,
    )
    assert reply.used_fallback is True
    assert "reintento automático" in reply.answer
    assert len(provider.calls) == 2  # 1st attempt with image, 2nd clean retry text-only


def test_geocoding_direct_coordinates_and_nominatim_mock(monkeypatch) -> None:
    from core import geocoding

    # Offline direct lat, lon parsing
    assert geocoding.parse_direct_coordinates("-14.8, -64.9") == (-14.8, -64.9)
    assert geocoding.parse_direct_coordinates("95.0, 10.0") is None  # invalid lat
    assert geocoding.parse_direct_coordinates("Salta, Argentina") is None

    direct = geocoding.geocode_place("-24.7821, -65.4232")
    assert len(direct) == 1
    assert direct[0]["lat"] == pytest.approx(-24.7821)
    assert direct[0]["lon"] == pytest.approx(-65.4232)
    assert direct[0]["place_type"] == "coordinates"

    # Mocked Nominatim response (boundingbox: [south, north, west, east])
    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict[str, Any]]:
            return [
                {
                    "display_name": "Salta, Argentina",
                    "lat": "-24.7892",
                    "lon": "-65.4103",
                    "boundingbox": ["-24.85", "-24.72", "-65.48", "-65.34"],
                    "type": "city",
                    "addresstype": "city",
                }
            ]

    monkeypatch.setattr(geocoding.requests, "get", lambda *a, **kw: _FakeResp())
    res = geocoding.geocode_place("Salta, Argentina")
    assert len(res) == 1
    assert res[0]["display_name"] == "Salta, Argentina"
    assert res[0]["bounds"] == [[-24.85, -65.48], [-24.72, -65.34]]
    assert res[0]["zoom"] == 12


def test_history_safe_output_file_blocks_path_traversal(tmp_path, monkeypatch) -> None:
    import app.main as app_main

    fake_outputs = tmp_path / "outputs"
    fake_outputs.mkdir()
    ok_file = fake_outputs / "valid.tif"
    ok_file.write_bytes(b"tif")
    secret_file = tmp_path / "secret.env"
    secret_file.write_text("SECRET=1")

    monkeypatch.setattr(app_main, "OUTPUTS_DIR", fake_outputs)
    assert app_main._safe_output_file(str(ok_file)) == ok_file.resolve()
    assert app_main._safe_output_file(str(secret_file)) is None
    assert app_main._safe_output_file("/etc/passwd") is None
    assert app_main._safe_output_file(str(fake_outputs / ".." / "secret.env")) is None


def test_enable_gee_false_disables_init_gee(monkeypatch) -> None:
    import core.data as core_data

    monkeypatch.setattr(core_data, "_EE_INITIALIZED", False)
    monkeypatch.setenv("ENABLE_GEE", "false")
    assert core_data.init_gee() is False
    assert core_data.gee_is_configured() is False


def test_gee_sliding_window_rate_limiter() -> None:
    from core.data import SlidingWindowRateLimiter

    limiter = SlidingWindowRateLimiter(max_calls=5, window_seconds=600.0)
    t0 = 1000.0
    for i in range(5):
        allowed, retry = limiter.try_acquire(now=t0 + i)
        assert allowed is True
        assert retry == 0
    assert limiter.remaining(now=t0 + 10) == 0

    # 6th call inside 10-minute window must be blocked with positive retry_after
    allowed, retry = limiter.try_acquire(now=t0 + 10)
    assert allowed is False
    assert 585 <= retry <= 595

    # After 600s elapse from first call, slot frees up cleanly
    allowed_after, retry_after = limiter.try_acquire(now=t0 + 601.0)
    assert allowed_after is True
    assert retry_after == 0


def test_build_bbox_polygon_around_point_metric_dimensions() -> None:
    from shapely.geometry import shape as shapely_shape

    from core.data import build_bbox_polygon_around_point

    for target_km in (10.0, 20.0):
        poly_gj = build_bbox_polygon_around_point(-37.3217, -59.1332, side_km=target_km)
        assert poly_gj["type"] == "Polygon"
        gdf = gpd.GeoDataFrame(geometry=[shapely_shape(poly_gj)], crs="EPSG:4326")
        bm = gdf.to_crs(gdf.estimate_utm_crs()).total_bounds
        w_km = (bm[2] - bm[0]) / 1000.0
        h_km = (bm[3] - bm[1]) / 1000.0
        assert abs(w_km - target_km) < 0.25
        assert abs(h_km - target_km) < 0.25


def test_terrain_layers_respect_valid_mask() -> None:
    import numpy as np

    from app.layers import render_hand_rgba, render_low_hand_rgba, render_slope_rgba

    h, w = 32, 32
    terrain = np.zeros((4, h, w), dtype=np.float32)
    terrain[0] = 5.0  # slope
    terrain[1] = 1.0  # hand < 2m everywhere
    vm = np.zeros((h, w), dtype=bool)
    vm[8:24, 8:24] = True

    for rgba in (
        render_hand_rgba(terrain, valid_mask=vm),
        render_low_hand_rgba(terrain, valid_mask=vm),
        render_slope_rgba(terrain, valid_mask=vm),
    ):
        assert np.all(rgba[~vm, 3] == 0), "Pixels outside AOI valid_mask must be fully transparent!"
        assert np.all(rgba[vm, 3] > 0), "Pixels inside AOI valid_mask must be visible!"


def test_build_geopdf_map_is_valid_iso32000_geopdf() -> None:
    import numpy as np

    from core.exports_gis import build_geopdf_map, format_model_display_name

    assert format_model_display_name({"name": "rf_A", "config": "A"}) == "Random Forest A (SAR + Terreno)"
    assert format_model_display_name({"name": "deeplabv3plus_B", "config": "B"}) == "DeepLabV3+ B (SAR + Óptico + Terreno)"
    assert format_model_display_name({"name": "lightgbm_S1_only", "config": "S1_only"}) == "LightGBM (Solo SAR S1)"

    h, w = 64, 64
    vm = np.zeros((h, w), dtype=bool)
    vm[6:58, 6:58] = True
    s1 = np.full((2, h, w), -12.0, dtype=np.float32)
    s1[:, ~vm] = np.nan
    terrain = np.full((4, h, w), 1.5, dtype=np.float32)
    terrain[:, ~vm] = np.nan
    flood_mask = np.zeros((h, w), dtype=np.uint8)
    flood_mask[20:40, 20:40] = 1
    proba = flood_mask.astype(np.float32) * 0.9

    res = {
        "analysis_id": 99,
        "scene": SimpleNamespace(
            scene_id="gee_2025-05-15",
            event_name="Polígono GEE en vivo",
            source="gee",
            s1=s1,
            s2=None,
            terrain=terrain,
            label=None,
            s1_date="2025-05-15",
            s2_date="2025-05-12",
            bounds_wgs84=(-59.012, -34.176, -58.957, -34.148),
            polygon_geojson=None,
        ),
        "model_row": {"name": "rf_A", "config": "A"},
        "valid_mask": vm,
        "proba": proba,
        "post": SimpleNamespace(flood_mask=flood_mask, perm_water_mask=None, raw_water_mask=flood_mask),
        "summary": {
            "aoi_ha": 813.0,
            "flooded_ha": 120.5,
            "perm_water_ha": 26.5,
            "flood_polygon_count": 3,
            "flooded_pct_of_valid": 14.8,
            "confidence": {"high_conf_ha": 110.0, "high_conf_pct": 91.3, "moderate_conf_ha": 10.5},
            "hotspots": [{"foco": "#1", "area_ha": 80.0, "lat": -34.160, "lon": -58.985}],
        },
        "live_metrics": None,
    }
    pdf_bytes = build_geopdf_map(
        res,
        active_layers=["s1_sar", "hand", "slope", "flood_m1", "hotspots"],
        mask_opacity=0.85,
        place_name="Zárate, Buenos Aires, Argentina",
        include_basemap=False,
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5_000
    assert b"/VP" in pdf_bytes and b"/Measure" in pdf_bytes and b"/GCS" in pdf_bytes


def test_reverse_geocode_place_strips_partido_prefix(monkeypatch) -> None:
    from core import geocoding

    class _FakeRev:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "address": {
                    "county": "Partido de Zárate",
                    "state": "Buenos Aires",
                    "country": "Argentina",
                }
            }

    monkeypatch.setattr(geocoding.requests, "get", lambda *a, **kw: _FakeRev())
    assert geocoding.reverse_geocode_place(-34.162, -58.984) == "Zárate, Buenos Aires, Argentina"


def test_load_uploaded_geotiff_rejects_output_mask_and_masks_nodata() -> None:
    import numpy as np
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds

    from core.data import load_uploaded_geotiff

    tf = from_bounds(-62.41, -38.72, -62.35, -38.69, 32, 32)
    prof = {"driver": "GTiff", "height": 32, "width": 32, "count": 2, "dtype": "float32", "crs": "EPSG:4326", "transform": tf}

    # 1. Exported output mask (proba [0..1] + binary mask {0, 1, 255}) must be rejected cleanly
    with MemoryFile() as mf:
        with mf.open(**prof) as dst:
            dst.write(np.full((32, 32), 0.25, dtype=np.float32), 1)
            dst.write(np.zeros((32, 32), dtype=np.float32), 2)
        out_bytes = mf.read()
    with pytest.raises(ValueError, match="máscara de salida"):
        load_uploaded_geotiff(out_bytes, filename="gee_2025-03-10_rf_A_20261205.tif")

    # 2. Real Sentinel-1 VV/VH dB GeoTIFF with numeric nodata & zero border must mask to NaN
    s1_raw = np.full((2, 32, 32), -14.5, dtype=np.float32)
    s1_raw[:, :4, :] = -9999.0
    s1_raw[:, -4:, :] = 0.0
    with MemoryFile() as mf:
        with mf.open(**{**prof, "nodata": -9999.0}) as dst:
            dst.write(s1_raw)
        s1_bytes = mf.read()

    sc = load_uploaded_geotiff(s1_bytes, filename="S1_bahia_2025-03-10.tif")
    assert sc.s1_date == "2025-03-10"
    assert np.all(np.isnan(sc.s1[:, :4, :]))
    assert np.all(np.isnan(sc.s1[:, -4:, :]))
    assert np.all(np.isfinite(sc.s1[:, 8:24, 8:24]))
    assert rasterio.crs.CRS.from_user_input(sc.profile["crs"]).to_epsg() == 4326


def test_config_b_cloud_override_35_to_50_and_hard_cap() -> None:
    from core.analytics import check_config_b_eligibility, compute_scene_reliability_badge

    # Standard threshold: <= 35% allowed, > 35% blocked
    ok_35, _ = check_config_b_eligibility(True, cloud_pct=34.9, s1_s2_lag_days=1)
    assert ok_35
    ok_42_std, msg_42_std = check_config_b_eligibility(True, cloud_pct=42.0, s1_s2_lag_days=1)
    assert not ok_42_std and "35%" in msg_42_std

    # With override: 35% < cloud <= 50% allowed with explicit warning
    ok_42_ov, msg_42_ov = check_config_b_eligibility(
        True, cloud_pct=42.0, s1_s2_lag_days=1, allow_cloudy_override=True
    )
    assert ok_42_ov and "advertencia" in msg_42_ov.lower()
    ok_50_ov, _ = check_config_b_eligibility(
        True, cloud_pct=50.0, s1_s2_lag_days=1, allow_cloudy_override=True
    )
    assert ok_50_ov

    # Hard cap: > 50% ALWAYS blocked even with override=True
    ok_51_ov, msg_51_ov = check_config_b_eligibility(
        True, cloud_pct=50.1, s1_s2_lag_days=1, allow_cloudy_override=True
    )
    assert not ok_51_ov and "50%" in msg_51_ov

    # Reliability badge warns explicitly on cloudy Config B
    badge = compute_scene_reliability_badge("B", cloud_pct=42.0, lag_days=1)
    assert badge["level"] == "warning" and "42.0%" in badge["title"]


def test_argenmap_basemap_and_curtain_control() -> None:
    import folium

    import app.main as app_main

    assert "Argenmap" in app_main.BASEMAP_SPECS
    assert "wms.ign.gob.ar" in app_main.BASEMAP_SPECS["Argenmap"]["tiles"]

    m = folium.Map(location=[-34.16, -58.98], zoom_start=12, tiles=None)
    app_main._add_basemap_layers(m, active_basemap="Argenmap")
    app_main._add_vertical_curtain(m, start_ratio=0.55)
    html = m.get_root().render()
    assert "capabaseargenmap" in html
    assert "fm-curtain-slider" in html
    assert "overlayPane" in html
    assert "clipPath" in html


