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

    # Reliability badge warns explicitly on cloudy Config B and adapts layer hints by sensor
    badge = compute_scene_reliability_badge("B", cloud_pct=42.0, lag_days=1)
    assert badge["level"] == "warning" and "42.0%" in badge["title"]
    badge_unc_a = compute_scene_reliability_badge("A", cloud_pct=None, lag_days=None, uncertain_area_pct=15.0)
    assert badge_unc_a["level"] == "warning"
    assert "S1 SAR" in badge_unc_a["detail"]
    assert "MNDWI" not in badge_unc_a["detail"]
    badge_unc_b = compute_scene_reliability_badge("B", cloud_pct=20.0, lag_days=1, uncertain_area_pct=15.0)
    assert badge_unc_b["level"] == "warning" and "MNDWI" in badge_unc_b["detail"]


def test_argenmap_basemap_and_curtain_control() -> None:
    import folium

    import app.main as app_main

    assert "Argenmap" in app_main.BASEMAP_SPECS
    assert "wms.ign.gob.ar" in app_main.BASEMAP_SPECS["Argenmap"]["tiles"]

    m = folium.Map(location=[-34.16, -58.98], zoom_start=12, tiles=None)
    app_main._add_basemap_layers(m, active_basemap="Argenmap")
    folium.map.CustomPane("fm_event_pane", z_index=350).add_to(m)
    app_main._add_vertical_curtain(m, start_ratio=0.55)
    html = m.get_root().render()
    assert "capabaseargenmap" in html
    assert "fm-curtain-slider" in html
    assert "fm_event_pane" in html
    assert "fm-curtain-tag-right" in html
    assert "overlayadd" in html
    assert "overlayPane" in html
    assert "clipPath" in html


def test_s2_mndwi_terrain_detector_and_s2_only_geopdf(tmp_path) -> None:
    import numpy as np

    from core.analytics import compute_scene_reliability_badge
    from core.exports_gis import build_geopdf_map, format_model_display_name
    from core.optical import ensure_optical_model_registered, predict_s2_mndwi_terrain

    # 6-band Sentinel-2 synthetic chip: [B2, B3, B4, B8, B11, B12]
    h, w = 48, 48
    s2 = np.full((6, h, w), 2500.0, dtype=np.float32)  # dry soil default
    s2[1] = 1200.0  # B3 green
    s2[3] = 2800.0  # B8 NIR (vegetation/dry high)
    s2[4] = 2600.0  # B11 SWIR1 (dry high)

    # Low-HAND flooded zone: high B3, very low B8/B11 -> strong positive MNDWI & NDWI
    s2[1, 10:22, 10:22] = 1600.0
    s2[3, 10:22, 10:22] = 400.0
    s2[4, 10:22, 10:22] = 300.0

    # Cloud-masked pixels (NaN) -> must be excluded from valid_mask
    s2[:, 0:6, 0:6] = np.nan

    # High-elevation shadow zone (same optical signature as water, but HAND=40m -> must be suppressed!)
    s2[1, 30:40, 30:40] = 1600.0
    s2[3, 30:40, 30:40] = 400.0
    s2[4, 30:40, 30:40] = 300.0

    terrain = np.zeros((4, h, w), dtype=np.float32)
    terrain[0] = 1.5  # flat slope
    terrain[1] = 1.0  # low HAND
    terrain[1, 30:40, 30:40] = 40.0  # elevated hill -> shadow suppression

    proba, mask, vm = predict_s2_mndwi_terrain(s2, terrain=terrain)
    assert np.all(~vm[0:6, 0:6])
    assert np.all(mask[10:22, 10:22] == 1)
    assert np.all(proba[10:22, 10:22] >= 0.80)
    assert np.all(mask[30:40, 30:40] == 0), "High-HAND shadow false positives must be blocked!"
    assert np.all(mask[24:28, 10:20] == 0), "Dry pixels must remain 0!"

    # SQLite registration & reliability badge
    reg_row = ensure_optical_model_registered(tmp_path / "opt.db")
    assert reg_row["name"] == "s2_mndwi_terrain"
    assert reg_row["config"] == "S2_only"
    assert format_model_display_name(reg_row) == "Sentinel-2 Óptico (MNDWI + Terreno · Físico)"
    assert format_model_display_name({"name": "rf_S2_only", "config": "S2_only"}) == "Random Forest S2 (Óptico + Terreno)"
    assert format_model_display_name({"name": "lightgbm_S2_only", "config": "S2_only"}) == "LightGBM S2 (Óptico + Terreno)"
    assert compute_scene_reliability_badge("S2_only", cloud_pct=0.5)["level"] == "high"
    assert compute_scene_reliability_badge("S2_only", cloud_pct=42.0)["level"] == "warning"

    # Verify build_feature_stack("S2_only") works with s1=None (13 features: 3 terrain + 10 S2)
    from core.features import build_feature_stack

    s2_stack, s2_names, s2_vm = build_feature_stack("S2_only", None, terrain=terrain, s2=s2)
    assert s2_stack.shape == (13, h, w)
    assert len(s2_names) == 13 and "mndwi" in s2_names and "hand" in s2_names
    assert np.all(np.isfinite(s2_stack))
    assert np.all(~s2_vm[0:6, 0:6])

    # GeoPDF works cleanly with s1=None (optical-only scene)
    res_s2 = {
        "analysis_id": 102,
        "scene": SimpleNamespace(
            scene_id="gee_s2_2025-05-22",
            event_name="Polígono GEE (Sentinel-2)",
            source="gee_s2",
            s1=None,
            s2=s2,
            terrain=terrain,
            label=None,
            s1_date=None,
            s2_date="2025-05-22",
            bounds_wgs84=(-59.012, -34.176, -58.957, -34.148),
            polygon_geojson=None,
        ),
        "model_row": reg_row,
        "valid_mask": vm,
        "proba": proba,
        "post": SimpleNamespace(flood_mask=mask, perm_water_mask=None, raw_water_mask=mask),
        "summary": {
            "aoi_ha": 813.0,
            "flooded_ha": 45.2,
            "perm_water_ha": 20.0,
            "flood_polygon_count": 2,
            "flooded_pct_of_valid": 5.6,
            "confidence": {"high_conf_ha": 42.0, "high_conf_pct": 92.9, "moderate_conf_ha": 3.2},
            "hotspots": [{"foco": "#1", "area_ha": 35.0, "lat": -34.160, "lon": -58.985}],
        },
        "live_metrics": None,
    }
    pdf_bytes = build_geopdf_map(
        res_s2,
        active_layers=["s2_rgb", "flood_m1", "hotspots"],
        place_name="Zárate, Buenos Aires, Argentina",
        include_basemap=False,
    )
    assert pdf_bytes.startswith(b"%PDF-") and b"/VP" in pdf_bytes


def test_p1_uploaded_geotiff_crs_validation_utm_and_s2_reprojection(monkeypatch) -> None:
    import numpy as np
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds

    import core.data as core_data

    # 1. GeoTIFF without CRS must be rejected clearly
    tf_raw = from_bounds(-59.01, -34.18, -58.95, -34.14, 16, 16)
    with MemoryFile() as mf:
        with mf.open(
            driver="GTiff", height=16, width=16, count=2, dtype="float32", crs=None, transform=tf_raw
        ) as dst:
            dst.write(np.full((2, 16, 16), -14.0, dtype=np.float32))
        no_crs_bytes = mf.read()
    with pytest.raises(ValueError, match="CRS"):
        core_data.load_uploaded_geotiff(no_crs_bytes, filename="no_crs.tif")

    # 2. S1 in UTM Zone 21S (EPSG:32721, ~20 m/px) + S2 in EPSG:4326 at different shape/res -> auto-aligned!
    # Approximate UTM 21S box near Zárate, Buenos Aires (~640 m × 640 m -> 32×32 @ 20 m/px)
    utm_crs = rasterio.crs.CRS.from_epsg(32721)
    tf_utm = from_bounds(315_000.0, 6_218_000.0, 315_640.0, 6_218_640.0, 32, 32)
    with MemoryFile() as mf:
        with mf.open(
            driver="GTiff", height=32, width=32, count=2, dtype="float32", crs=utm_crs, transform=tf_utm
        ) as dst:
            dst.write(np.full((2, 32, 32), -13.5, dtype=np.float32))
        s1_utm_bytes = mf.read()

    # Build matching S2 6-band GeoTIFF in EPSG:4326 covering slightly wider WGS84 bounds at 24×24
    wgs_bounds = rasterio.warp.transform_bounds(utm_crs, "EPSG:4326", 314_900.0, 6_217_900.0, 315_740.0, 6_218_740.0)
    tf_s2 = from_bounds(*wgs_bounds, 24, 24)
    with MemoryFile() as mf:
        with mf.open(
            driver="GTiff", height=24, width=24, count=6, dtype="float32", crs="EPSG:4326", transform=tf_s2
        ) as dst:
            dst.write(np.full((6, 24, 24), 1500.0, dtype=np.float32))
        s2_wgs_bytes = mf.read()

    captured_res: list[float] = []

    def _fake_terrain(prof: dict[str, Any], pixel_res_m: float = 10.0) -> np.ndarray:
        captured_res.append(pixel_res_m)
        return np.ones((4, int(prof["height"]), int(prof["width"])), dtype=np.float32)

    monkeypatch.setattr(core_data, "gee_is_configured", lambda: True)
    monkeypatch.setattr(core_data, "fetch_gee_terrain_for_profile", _fake_terrain)

    bundle = core_data.load_uploaded_geotiff(
        s1_utm_bytes,
        filename="zarate_utm_2025-05-15.tif",
        s2_bytes=s2_wgs_bytes,
        fetch_terrain_from_gee=True,
    )
    assert rasterio.crs.CRS.from_user_input(bundle.profile["crs"]).to_epsg() == 4326
    assert bundle.s2 is not None
    assert bundle.s2.shape[1:] == bundle.s1.shape[1:]
    assert np.any(np.isfinite(bundle.s2))
    assert captured_res and abs(captured_res[0] - 20.0) < 0.5

    # 3. Non-overlapping S2 must raise a helpful geographic mismatch error
    tf_far = from_bounds(10.0, 10.0, 10.1, 10.1, 16, 16)
    with MemoryFile() as mf:
        with mf.open(
            driver="GTiff", height=16, width=16, count=6, dtype="float32", crs="EPSG:4326", transform=tf_far
        ) as dst:
            dst.write(np.full((6, 16, 16), 1200.0, dtype=np.float32))
        s2_far_bytes = mf.read()
    with pytest.raises(ValueError, match="no se superpone"):
        core_data.load_uploaded_geotiff(s1_utm_bytes, filename="zarate.tif", s2_bytes=s2_far_bytes)


def test_p2_polygon_confidence_topographic_lowland_buffer_and_colormaps() -> None:
    import numpy as np
    from rasterio.transform import from_bounds
    from shapely.geometry import shape as shapely_shape

    from app.layers import cmap_css_gradient, cmap_hex_stops, render_preview_composite_data_url
    from core.exports_gis import build_lowland_buffer_geojson
    from core.postproc import run_postprocessing

    # 64×64 grid (~1 km × 1 km): flood in center [24:40, 24:40]
    h, w = 64, 64
    tf = from_bounds(-59.01, -34.16, -59.00, -34.15, w, h)
    crs = "EPSG:4326"
    valid = np.ones((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[24:40, 24:40] = 1
    proba = np.full((h, w), 0.1, dtype=np.float32)
    proba[24:40, 24:40] = 0.92

    post = run_postprocessing(mask, valid, tf, crs, median_size=1, min_area_ha=0.05, proba_map=proba)
    assert len(post.flood_gdf) == 1
    assert post.flood_gdf["conf_pct"].iloc[0] == pytest.approx(92.0, abs=0.5)
    assert post.flood_gdf["conf_level"].iloc[0] == "Alta"
    assert "centroid_lat" in post.flood_gdf.columns and "centroid_lon" in post.flood_gdf.columns

    # Terrain: WEST half (cols < 32) is a steep cliff (HAND=18 m, Slope=14°); EAST half (cols >= 32) is flat lowland (HAND=0.5 m, Slope=1°)
    terrain = np.zeros((4, h, w), dtype=np.float32)
    terrain[0, :, :32] = 14.0
    terrain[1, :, :32] = 18.0
    terrain[0, :, 32:] = 1.0
    terrain[1, :, 32:] = 0.5
    profile = {"crs": crs, "transform": tf, "width": w, "height": h}

    buf_bytes, buf_ha, is_topo = build_lowland_buffer_geojson(
        post.flood_gdf,
        buffer_m=150.0,
        terrain=terrain,
        profile=profile,
        valid_mask=valid,
        flood_mask=post.flood_mask,
        perm_water_mask=post.perm_water_mask,
    )
    assert is_topo is True
    assert buf_ha > 0.0
    fc = json.loads(buf_bytes.decode("utf-8"))
    assert len(fc["features"]) == 1
    geom = shapely_shape(fc["features"][0]["geometry"])
    # Buffer must NOT climb onto the steep west cliff (lon < -59.0052)
    assert geom.bounds[0] >= -59.0055

    # Geometric fallback when terrain=None
    fb_bytes, fb_ha, fb_topo = build_lowland_buffer_geojson(post.flood_gdf, buffer_m=150.0, terrain=None)
    assert fb_topo is False and fb_ha > buf_ha
    assert json.loads(fb_bytes.decode("utf-8"))["features"][0]["properties"]["mode"] == "geometric_utm"

    # Scientific matplotlib colormaps & safe preview when s1=None and s2=None
    assert len(cmap_hex_stops("water_index")) == 5
    assert cmap_css_gradient("hand").startswith("linear-gradient(90deg,#")
    uri = render_preview_composite_data_url(None, mask, s2=None)
    assert uri.startswith("data:image/png;base64,")


def test_p3_geopdf_300dpi_exact_scale_bar_graticule_and_lowland_buffer() -> None:
    import math

    import numpy as np
    from rasterio.transform import from_bounds

    from core.exports_gis import _compute_scale_bar, build_geopdf_map
    from core.postproc import run_postprocessing

    # Verify _compute_scale_bar NEVER distorts bar length relative to its printed label
    for span_deg in (0.03, 0.055, 0.12, 0.35):
        frac, lbl = _compute_scale_bar(-59.0, -59.0 + span_deg, -34.16, 760)
        total_m = span_deg * 111_320.0 * math.cos(math.radians(-34.16))
        val_m = float(lbl.replace(" km", "")) * 1000.0 if "km" in lbl else float(lbl.replace(" m", ""))
        assert frac == pytest.approx(val_m / total_m, rel=1e-4)

    # Generate 150 DPI vs 300 DPI GeoPDF with optional lowland_buffer enabled
    h, w = 64, 64
    bounds = (-59.012, -34.176, -58.957, -34.148)
    tf = from_bounds(*bounds, w, h)
    vm = np.ones((h, w), dtype=bool)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:42, 20:42] = 1
    proba = np.where(mask > 0, 0.91, 0.05).astype(np.float32)
    terrain = np.full((4, h, w), 0.8, dtype=np.float32)
    post = run_postprocessing(mask, vm, tf, "EPSG:4326", median_size=1, min_area_ha=0.05, proba_map=proba)

    res = {
        "analysis_id": 201,
        "scene": SimpleNamespace(
            scene_id="zarate_p3_test",
            event_name="Zárate",
            source="gee",
            s1=np.full((2, h, w), -13.0, dtype=np.float32),
            s2=None,
            terrain=terrain,
            label=None,
            s1_date="2025-05-15",
            s2_date="2025-05-16",
            bounds_wgs84=bounds,
            profile={"crs": "EPSG:4326", "transform": tf, "width": w, "height": h},
            polygon_geojson=None,
        ),
        "model_row": {"name": "rf_A", "config": "A"},
        "valid_mask": vm,
        "proba": proba,
        "post": post,
        "summary": {
            "aoi_ha": 1500.0,
            "flooded_ha": float(post.flood_gdf["area_ha"].sum()),
            "perm_water_ha": 0.0,
            "flood_polygon_count": len(post.flood_gdf),
            "flooded_pct_of_valid": 12.0,
            "confidence": {"high_conf_ha": 100.0, "high_conf_pct": 95.0, "moderate_conf_ha": 5.0},
            "hotspots": [{"foco": "#1", "area_ha": 105.0, "lat": -34.162, "lon": -58.985}],
        },
        "live_metrics": None,
    }
    pdf_150 = build_geopdf_map(
        res,
        active_layers=["flood_m1", "lowland_buffer", "hotspots"],
        place_name="Zárate, Buenos Aires, Argentina",
        include_basemap=False,
        dpi=150,
        buffer_m=100,
    )
    pdf_300 = build_geopdf_map(
        res,
        active_layers=["flood_m1", "lowland_buffer", "hotspots"],
        place_name="Zárate, Buenos Aires, Argentina",
        include_basemap=False,
        dpi=300,
        buffer_m=100,
    )
    for blob in (pdf_150, pdf_300):
        assert blob.startswith(b"%PDF-")
        assert b"/VP" in blob and b"/Measure" in blob and b"/GCS" in blob
    assert len(pdf_300) > len(pdf_150)


def test_geopdf_audit_fixes_representative_point_utm_and_demo_validation_block() -> None:
    import inspect

    import numpy as np
    from rasterio.transform import from_bounds
    from shapely.geometry import Point, Polygon

    from core.analytics import (
        compute_scene_reliability_badge,
        extract_top_hotspots,
        summarize_analysis,
    )
    from core.exports_gis import build_geopdf_map
    from core.postproc import run_postprocessing

    # 1. C-shaped concave polygon: centroid lies OUTSIDE, representative_point() MUST lie strictly INSIDE
    c_poly = Polygon(
        [
            (-65.24, -14.25),
            (-65.21, -14.25),
            (-65.21, -14.244),
            (-65.232, -14.244),
            (-65.232, -14.226),
            (-65.21, -14.226),
            (-65.21, -14.22),
            (-65.24, -14.22),
            (-65.24, -14.25),
        ]
    )
    assert not c_poly.contains(c_poly.centroid)
    gdf_c = gpd.GeoDataFrame({"area_ha": [120.0]}, geometry=[c_poly], crs="EPSG:4326")
    hs = extract_top_hotspots(gdf_c, top_n=5)
    assert len(hs) == 1
    assert c_poly.contains(Point(hs[0]["lon"], hs[0]["lat"]))

    # 2. Neutral reliability badges (no promotional "Alta confiabilidad" / "Máxima precisión")
    for cfg in ("B", "S2_only", "A"):
        b = compute_scene_reliability_badge(cfg, cloud_pct=2.0, lag_days=0)
        combined = f"{b['title']} {b['detail']}".lower()
        assert "máxima precisión" not in combined
        assert "alta confiabilidad" not in combined

    # 3. Partial-swath valid_area_ha + UTM 20S metadata + default 300 DPI GeoPDF (demo vs non-demo)
    assert inspect.signature(build_geopdf_map).parameters["dpi"].default == 300

    h, w = 48, 48
    bounds = (-65.266, -14.258, -65.219, -14.212)
    tf = from_bounds(*bounds, w, h)
    vm = np.zeros((h, w), dtype=bool)
    vm[:, w // 2 :] = True  # exactly 50% valid swath coverage (partial footprint)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[10:34, w // 2 + 4 : w - 4] = 1
    proba = np.where(mask > 0, 0.92, 0.08).astype(np.float32)
    post = run_postprocessing(mask, vm, tf, "EPSG:4326", median_size=1, min_area_ha=0.05, proba_map=proba)
    summary = summarize_analysis(post, valid_mask=vm, bounds=bounds, crs="EPSG:4326", proba_map=proba)

    assert summary["utm_crs"] == "EPSG:32720"
    assert summary["utm_zone"] == "UTM 20S"
    assert summary["valid_pixel_pct"] == pytest.approx(50.0, abs=0.5)
    assert summary["valid_area_ha"] == pytest.approx(summary["bbox_ha"] * 0.5, rel=0.02)
    assert summary["flooded_pct_of_valid"] == pytest.approx(
        100.0 * summary["flooded_ha"] / summary["valid_area_ha"], abs=0.2
    )

    live_m = {
        "iou": 0.8879,
        "precision": 0.9493,
        "recall": 0.9321,
        "f1": 0.9406,
        "tp": 32900,
        "fp": 1756,
        "fn": 2398,
        "tn": 50959,
        "valid_pixels": 88013,
    }
    res_demo = {
        "analysis_id": 301,
        "scene": SimpleNamespace(
            scene_id="Bolivia_103757",
            event_name="Bolivia",
            source="offline",
            s1=np.full((2, h, w), -14.0, dtype=np.float32),
            s2=None,
            terrain=None,
            label=mask.astype(np.int16),
            s1_date="2018-02-15",
            s2_date="2018-02-15",
            bounds_wgs84=bounds,
            profile={"crs": "EPSG:4326", "transform": tf, "width": w, "height": h},
            polygon_geojson=None,
        ),
        "model_row": {"name": "rf_B", "config": "B", "threshold": 0.70, "bolivia_iou": 0.8338, "bolivia_f1": 0.9094},
        "valid_mask": vm,
        "proba": proba,
        "post": post,
        "summary": summary,
        "live_metrics": live_m,
    }
    pdf_demo = build_geopdf_map(
        res_demo,
        active_layers=["flood_m1", "error_map", "hotspots"],
        place_name="Trinidad, Beni, Bolivia",
        include_basemap=False,
        dpi=150,
    )
    pdf_real = build_geopdf_map(
        dict(res_demo, live_metrics=None),
        active_layers=["flood_m1", "hotspots"],
        place_name="Trinidad, Beni, Bolivia",
        include_basemap=False,
        dpi=150,
    )
    for blob in (pdf_demo, pdf_real):
        assert blob.startswith(b"%PDF-") and b"/VP" in blob and b"/GCS" in blob and b"/GPTS" in blob
        assert b"/OCGs" in blob and b"/UserProperties" in blob
        assert b"OGR_STYLE" not in blob
        assert b"area_ha" in blob and b"prob_media_pct" in blob
    assert pdf_demo != pdf_real

    # 4. True sexagesimal DMS graticule ticks & formatting (Spanish N/S/E/O, no decimal-degree confusion)
    from core.exports_gis import _blend_swatch_hex, _format_coord_label, _nice_graticule_ticks

    lat_ticks, lat_step = _nice_graticule_ticks(-14.270, -14.200)
    assert len(lat_ticks) >= 3
    assert _format_coord_label(-14.0 - 14.0 / 60.0, is_lat=True, step=1.0 / 60.0) == "14°14'S"
    assert _format_coord_label(-65.0 - 15.0 / 60.0, is_lat=False, step=1.0 / 60.0) == "65°15'O"
    assert _format_coord_label(-14.24, is_lat=True, step=30.0 / 3600.0) == "14°14'24\"S"
    assert all("'" in _format_coord_label(t, is_lat=True, step=lat_step) for t in lat_ticks)
    assert _blend_swatch_hex((0, 180, 255), 0.72, (42, 72, 38)).startswith("#")


def test_reverse_geocode_guards_oversized_rural_municipality(monkeypatch) -> None:
    from core import geocoding

    class _HugeAdminResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "boundingbox": ["-16.05", "-13.77", "-66.65", "-64.86"],  # >2 deg giant rural municipality
                "address": {"city": "San Ignacio de Moxos", "state": "Beni", "country": "Bolivia"},
            }

    monkeypatch.setattr(geocoding.requests, "get", lambda *a, **kw: _HugeAdminResp())
    lbl = geocoding.reverse_geocode_place(-14.2351, -65.2421)
    assert lbl == "Beni, Bolivia (≈14,24°S, 65,24°O)"
    assert "San Ignacio" not in lbl

    class _NormalCityResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "boundingbox": ["-34.25", "-33.93", "-59.20", "-58.88"],  # ~0.32 deg urban locality
                "address": {"city": "Zárate", "state": "Buenos Aires", "country": "Argentina"},
            }

    monkeypatch.setattr(geocoding.requests, "get", lambda *a, **kw: _NormalCityResp())
    assert geocoding.reverse_geocode_place(-34.10, -59.02) == "Zárate, Buenos Aires, Argentina"


def test_save_and_reload_s2_only_demo_stack_roundtrip(tmp_path, monkeypatch) -> None:
    import numpy as np
    from rasterio.transform import from_bounds

    import core.data as core_data

    monkeypatch.setattr(core_data, "DEMO_STACKS_DIR", tmp_path / "stacks")
    h, w = 24, 24
    bounds = (-59.05, -34.15, -58.95, -34.08)
    tf = from_bounds(*bounds, w, h)
    prof = {"crs": "EPSG:4326", "transform": tf, "width": w, "height": h}
    s2 = np.full((6, h, w), 1400.0, dtype=np.float32)
    terrain = np.ones((4, h, w), dtype=np.float32)
    perm = np.zeros((h, w), dtype=np.uint8)
    perm[0:4, 0:4] = 1

    bundle = core_data.SceneBundle(
        scene_id="gee_s2_2025-05-22",
        source="gee_s2",
        event_name="Zárate",
        s1=None,
        s2=s2,
        terrain=terrain,
        perm_water=perm,
        profile=prof,
        bounds_wgs84=bounds,
        s2_date="2025-05-22",
        cloud_pct=0.0,
    )
    saved = core_data.save_scene_as_demo_stack(bundle, stack_name="Zarate_2025-05-22")
    assert saved == "Zarate_2025-05-22"

    chips = core_data.list_offline_chips("demo")
    assert any(c["stem"] == "Zarate_2025-05-22" for c in chips)

    reloaded = core_data.load_offline_scene("Zarate_2025-05-22")
    assert reloaded.s1 is None
    assert reloaded.s2 is not None and reloaded.s2.shape == (6, h, w)
    assert reloaded.s2_date == "2025-05-22"
    assert reloaded.cloud_pct == 0.0
    assert reloaded.perm_water is not None and int(reloaded.perm_water.sum()) > 0





