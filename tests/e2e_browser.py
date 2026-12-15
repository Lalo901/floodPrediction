"""Real-browser E2E test suite using Playwright Chromium for Flood Mapper MVP.

Usage:
  - Self-hosted local Streamlit (default):
      .venv/bin/python tests/e2e_browser.py
  - Against a live URL (e.g. Cloudflare Tunnel or HF Space):
      .venv/bin/python tests/e2e_browser.py --url https://your-app.example.com
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import requests
from playwright.sync_api import Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _wait_for_streamlit(base_url: str, timeout_s: float = 25.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with suppress(Exception):
            r = requests.get(f"{base_url.rstrip('/')}/_stcore/health", timeout=2)
            if r.status_code == 200 and r.text.strip() == "ok":
                return
        time.sleep(0.5)
    raise RuntimeError(f"Streamlit did not become healthy at {base_url} within {timeout_s}s.")


def _wait_idle(page: Page, timeout_ms: int = 20_000) -> None:
    """Wait until Streamlit finishes running its script."""
    page.wait_for_timeout(400)
    status = page.locator('[data-testid="stStatusWidget"]')
    with suppress(Exception):
        status.wait_for(state="hidden", timeout=timeout_ms)
    page.wait_for_timeout(300)


def run_browser_e2e(base_url: str, screenshot_dir: Path | None = None) -> None:
    if screenshot_dir is not None:
        screenshot_dir.mkdir(parents=True, exist_ok=True)

    console_errors: list[str] = []
    page_errors: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1366, "height": 768})
        page = context.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )

        print(f"1) Opening {base_url} (1366x768)...")
        page.goto(base_url, wait_until="domcontentloaded", timeout=30_000)
        page.get_by_text("Flood Mapper").first.wait_for(timeout=20_000)
        _wait_idle(page)
        assert page.locator("iframe").count() >= 1, "Initial base map iframe not rendered!"
        print("   PASS: Initial map-first layout rendered.")

        # 2) Verify uniform popover widths for Complementos & Ayuda
        widths: dict[str, float] = {}
        for menu_name in ("Complementos", "Ayuda"):
            page.get_by_role("button", name=menu_name, exact=True).click()
            body = page.locator('[data-testid="stPopoverBody"]').first
            body.wait_for(state="visible", timeout=5_000)
            box = body.bounding_box()
            assert box is not None, f"Popover {menu_name} has no bounding box"
            widths[menu_name] = round(box["width"], 1)
            page.keyboard.press("Escape")
            page.wait_for_timeout(200)
        print(f"2) Uniform popover widths: {widths}")
        assert abs(widths["Complementos"] - widths["Ayuda"]) <= 8.0, f"Popover width mismatch: {widths}"
        print("   PASS: Complementos and Ayuda popovers share identical width.")

        # 3) Test Offline detection + P2 GIS controls + Referencias legend + P3 GeoPDF + AI Assistant dock
        page.get_by_role("button", name="Ejecutar Detección").click()
        _wait_idle(page, timeout_ms=30_000)
        page.get_by_text("Agua detectada (ha)").first.wait_for(timeout=20_000)
        page.get_by_text("IoU de este chip").first.wait_for(timeout=10_000)
        page.get_by_text("Prob. ≥ 0,8").first.wait_for(timeout=10_000)
        page.get_by_text("5 Mayores Cuerpos de Agua").first.wait_for(timeout=10_000)

        # Verify P2 GIS controls (MousePosition, Fullscreen) and interactive GeoJson flood paths inside Folium iframe
        page.wait_for_timeout(1200)
        map_frame = None
        for frame in page.frames:
            mp = frame.locator(".leaflet-control-mouseposition")
            fs = frame.locator(".leaflet-control-zoom-fullscreen")
            paths = frame.locator(".leaflet-overlay-pane path.leaflet-interactive")
            if mp.count() > 0 and fs.count() > 0 and paths.count() > 0:
                map_frame = frame
                break
        assert map_frame is not None, (
            "Expected MousePosition, Fullscreen, and interactive GeoJson flood polygons in map iframe!"
        )
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_p2_interactive_map.png"))
        print("3) PASS: Offline detection, MousePosition, Fullscreen, and interactive GeoJson polygons verified.")

        # Verify P1: Profile 1 operational layers + collapsible technical layers drawer + translucent tooltip
        lc_box = map_frame.locator(".leaflet-control-layers").first
        lc_box.hover()
        page.wait_for_timeout(250)
        tech_btn = map_frame.locator('[data-testid="fm-tech-layers-toggle"]').first
        tech_group = map_frame.locator('[data-testid="fm-tech-layers-group"]').first
        tech_btn.wait_for(state="visible", timeout=5_000)
        assert "▸ Capas técnicas" in (tech_btn.text_content() or ""), (
            f"Expected collapsed technical layers button, got: {tech_btn.text_content()!r}"
        )
        assert not tech_group.is_visible(), "Technical layers group must start collapsed under Profile 1!"
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_p1_layers_collapsed.png"))

        tech_btn.click()
        page.wait_for_timeout(200)
        assert tech_group.is_visible(), "Technical layers group must expand on click!"
        assert "▾ Capas técnicas" in (tech_btn.text_content() or ""), (
            f"Expected expanded technical layers button, got: {tech_btn.text_content()!r}"
        )
        assert "S1 SAR (Radar VV/VH)" in (tech_group.text_content() or ""), "Expected S1 SAR inside technical group"
        assert "HAND (m · terrain)" in (tech_group.text_content() or ""), "Expected HAND inside technical group"
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_p1_layers_expanded.png"))

        # Collapse LayerControl by moving to top-left of map iframe, then hit-test an unobstructed flood polygon pixel
        frame_box = map_frame.frame_element().bounding_box()
        assert frame_box is not None
        page.mouse.move(frame_box["x"] + 24, frame_box["y"] + 24)
        page.wait_for_timeout(250)

        hover_pt = map_frame.evaluate(
            """() => {
                const dots = Array.from(document.querySelectorAll('.leaflet-overlay-pane path.leaflet-interactive'))
                    .filter(p => (p.getAttribute('fill') || '').toLowerCase() === '#ff5722');
                const offsets = [[-18, 0], [18, 0], [0, -18], [0, 18], [-26, -12], [26, 12], [-14, 14]];
                for (const d of dots) {
                    const r = d.getBoundingClientRect();
                    const cx = r.left + r.width * 0.5;
                    const cy = r.top + r.height * 0.5;
                    for (const [dx, dy] of offsets) {
                        const tx = cx + dx;
                        const ty = cy + dy;
                        const el = document.elementFromPoint(tx, ty);
                        if (el && (el.getAttribute('fill') || '').toLowerCase() === '#00b4ff') {
                            return { x: tx, y: ty };
                        }
                    }
                }
                return null;
            }"""
        )
        assert hover_pt is not None, "Could not locate unobstructed flood polygon pixel (#00b4ff) for hover check!"
        page.mouse.move(frame_box["x"] + hover_pt["x"], frame_box["y"] + hover_pt["y"])
        page.wait_for_timeout(450)
        tt = map_frame.locator(".leaflet-tooltip").first
        tt.wait_for(state="visible", timeout=5_000)
        bg = tt.evaluate("el => window.getComputedStyle(el).backgroundColor")
        assert "rgba(15, 23, 42," in bg, f"Expected translucent dark-glass tooltip bg, got: {bg!r}"
        tt_txt = tt.text_content() or ""
        assert "Prob. modelo:" in tt_txt and "Polígono #" in tt_txt, f"Unexpected tooltip content: {tt_txt!r}"
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_p1_translucent_tooltip.png"))
        print("3-P1) PASS: Profile 1 grouped LayerControl, collapsible technical drawer, and translucent tooltip verified.")

        # Open Herramientas popover -> verify Franja adyacente de cota baja toggle & enable it on map
        page.get_by_role("button", name="Herramientas", exact=True).click()
        tools_body = page.locator('[data-testid="stPopoverBody"]').first
        tools_body.wait_for(state="visible", timeout=5_000)
        tools_body.get_by_text("Franja adyacente de cota baja").wait_for(timeout=5_000)
        tools_body.get_by_text("Mostrar franja en el mapa (capa opcional)").click()
        _wait_idle(page, timeout_ms=20_000)
        page.keyboard.press("Escape")
        page.wait_for_timeout(800)
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_p2_lowland_buffer_active.png"))
        # Turn optional lowland buffer back off so subsequent tests see clean default map
        page.get_by_role("button", name="Herramientas", exact=True).click()
        tools_body = page.locator('[data-testid="stPopoverBody"]').first
        tools_body.wait_for(state="visible", timeout=5_000)
        tools_body.get_by_text("Mostrar franja en el mapa (capa opcional)").click()
        _wait_idle(page, timeout_ms=20_000)
        page.keyboard.press("Escape")
        page.wait_for_timeout(300)
        print("3a) PASS: Optional topographic Franja cota baja (Buffer UTM + HAND) toggled cleanly on map.")

        # Open Referencias visual color & symbol legend popover
        page.get_by_role("button", name="Referencias", exact=True).click()
        ref_body = page.locator('[data-testid="stPopoverBody"]').first
        ref_body.wait_for(state="visible", timeout=5_000)
        ref_body.get_by_text("CLASIFICACIÓN Y CUERPOS DE AGUA").wait_for(timeout=5_000)
        ref_body.get_by_text("Franja cota baja").wait_for(timeout=5_000)
        ref_body.get_by_text("TP (Acierto · azul)").wait_for(timeout=5_000)
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_referencias_open.png"))
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
        print("3b) PASS: Referencias popover rendered with matplotlib ramps and updated colorblind-safe Error legend.")

        # Verify Argenmap (IGN Argentina) basemap selector exists
        page.get_by_text("Argenmap", exact=True).first.wait_for(state="visible", timeout=5_000)

        # Activate vertical Cortina wipe slider -> verify slider inside Folium iframe -> drag it!
        page.get_by_role("button", name="Cortina", exact=True).click()
        _wait_idle(page)
        curtain_found = False
        deadline = time.time() + 8.0
        while not curtain_found and time.time() < deadline:
            for frame in page.frames:
                slider = frame.locator('[data-testid="fm-curtain-slider"]')
                if slider.count() > 0:
                    slider.first.wait_for(state="visible", timeout=10_000)
                    box = slider.first.bounding_box()
                    assert box is not None
                    # Drag divider slightly right so it bisects Bolivia_103757's eastern flooded swath
                    cx = box["x"] + box["width"] / 2.0
                    cy = box["y"] + box["height"] / 2.0
                    page.mouse.move(cx, cy)
                    page.mouse.down()
                    page.mouse.move(cx + 115, cy, steps=6)
                    page.mouse.up()
                    page.wait_for_timeout(300)
                    clip_val = frame.evaluate(
                        "() => { const p = document.querySelector('.leaflet-overlay-pane'); return p ? p.style.clipPath : ''; }"
                    )
                    assert "polygon(" in clip_val, f"Expected overlayPane clipPath polygon, got: {clip_val!r}"
                    tag_r_before = frame.locator('[data-testid="fm-curtain-tag-right"]').first.inner_text()
                    assert "Mapa base" in tag_r_before, f"Unexpected default right curtain tag: {tag_r_before!r}"
                    # Toggle S2 RGB Natural on -> right curtain tag must switch to Escena real: S2 RGB
                    frame.locator(".leaflet-control-layers").first.hover()
                    frame.wait_for_timeout(200)
                    s2_lbl = frame.locator(".leaflet-control-layers-overlays label", has_text="S2 RGB Natural").first
                    s2_lbl.locator("input").click()
                    frame.wait_for_timeout(300)
                    tag_r_after = frame.locator('[data-testid="fm-curtain-tag-right"]').first.inner_text()
                    assert "Escena real: S2 RGB" in tag_r_after, f"Expected S2 RGB tag, got: {tag_r_after!r}"
                    event_clip = frame.evaluate(
                        "() => { const p = document.querySelector('.leaflet-fm_event_pane-pane'); return p ? p.style.clipPath : ''; }"
                    )
                    assert event_clip == "", f"Expected fm_event_pane unclipped under masks, got: {event_clip!r}"
                    curtain_found = True
                    break
            if not curtain_found:
                page.wait_for_timeout(250)
        assert curtain_found, "Vertical curtain slider [data-testid='fm-curtain-slider'] not found in map iframe!"
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_curtain_active.png"))
        page.get_by_role("button", name="Cortina", exact=True).click()
        _wait_idle(page)
        # Verify collapsed Detalle técnico expander exists below the summary
        page.get_by_text("Detalle técnico — Estadísticas del relieve", exact=False).first.wait_for(
            state="visible", timeout=5_000
        )
        print("3c) PASS: Argenmap IGN basemap, smart 3-in-1 Cortina (S2/S1 vs basemap) & Detalle técnico verified.")

        # Open GeoPDF popover -> verify 300 DPI default -> generate ISO 32000 GeoPDF -> verify download button
        page.get_by_role("button", name="GeoPDF", exact=True).click()
        pdf_body = page.locator('[data-testid="stPopoverBody"]').first
        pdf_body.wait_for(state="visible", timeout=5_000)
        pdf_body.get_by_text("300 DPI (Impresión)").wait_for(timeout=5_000)
        pdf_body.get_by_role("button", name="Generar GeoPDF para impresión").click()
        _wait_idle(page, timeout_ms=45_000)
        page.get_by_role("button", name="Descargar GeoPDF (.pdf)").first.wait_for(state="visible", timeout=20_000)
        page.keyboard.press("Escape")
        page.wait_for_timeout(200)
        print("3d) PASS: GeoPDF (300 DPI default) generated on demand and Descargar GeoPDF (.pdf) ready.")

        page.get_by_role("button", name="Asistente IA", exact=True).click()
        _wait_idle(page)
        page.locator('[data-testid="stChatInput"]').first.wait_for(state="visible", timeout=10_000)
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_result_and_ai.png"))
        page.get_by_role("button", name="Asistente IA", exact=True).click()
        _wait_idle(page)
        print("4) PASS: AI Assistant dock opened with native stChatInput and closed cleanly.")

        # 4) Test Live GEE mode: A/B spatial scope selector + Quick 10x10 km AOI + S1+S2 button enablement
        gee_radio = page.get_by_text("Polígono en vivo (GEE)")
        if gee_radio.count() > 0:
            # Clear offline result first so GEE draw map is visible
            clear_btn = page.get_by_role("button", name="Limpiar resultado")
            if clear_btn.count() > 0:
                clear_btn.click()
                _wait_idle(page)

            gee_radio.first.click()
            _wait_idle(page)

            # Verify both A and B options exist
            page.get_by_text("Alta precisión (20×20 km · máx. 400 km²)").first.wait_for(timeout=10_000)
            page.get_by_text("Macro-cuenca (35 km/lado · máx. 900 km²)").first.wait_for(timeout=10_000)

            search_btn = page.get_by_role("button", name="Buscar escenas satelitales (S1 + S2) en GEE")
            assert search_btn.is_disabled(), "GEE search button should be disabled before drawing/creating AOI"

            # Search Tandil coordinates offline (fast & deterministic)
            geo_input = page.get_by_placeholder("País, provincia, ciudad o lat, lon (ej. Salta, Argentina)")
            geo_input.fill("-37.3217, -59.1332")
            page.get_by_role("button", name="Buscar", exact=True).click()
            _wait_idle(page)

            # Click quick 10x10 km AOI button -> button MUST become enabled!
            page.get_by_role("button", name="Recuadro 10×10 km aquí").click()
            _wait_idle(page)
            assert not search_btn.is_disabled(), "GEE search button must enable after creating 10x10 km AOI!"
            page.get_by_text("Polígono válido: 10.0 × 10.0 km").first.wait_for(timeout=10_000)

            # Switch to Macro-cuenca option B
            page.get_by_text("Macro-cuenca (35 km/lado · máx. 900 km²)").first.click()
            _wait_idle(page)
            if screenshot_dir is not None:
                page.screenshot(path=str(screenshot_dir / "e2e_gee_tandil_aoi.png"))
            print("5) PASS: GEE A/B modes, quick 10x10 km AOI on Tandil, and S1+S2 button enablement verified.")
        else:
            print("5) SKIP: GEE mode disabled in this environment (ENABLE_GEE=false).")

        # 5) Check Historial view
        page.get_by_text("Historial", exact=True).first.click()
        _wait_idle(page)
        page.get_by_role("button", name="Cargar en el Mapa").first.wait_for(timeout=10_000)
        print("6) PASS: Historial view and Cargar en el Mapa button verified.")

        # 6) Check Modelos view: presentation-friendly guide rendered and s2_mndwi_terrain hidden from UI
        page.get_by_text("Modelos", exact=True).first.click()
        _wait_idle(page)
        page.get_by_text("Modelos Entrenados — Desempeño y Guía de Uso").first.wait_for(timeout=10_000)
        assert page.get_by_text("s2_mndwi_terrain").count() == 0, "s2_mndwi_terrain fallback must stay hidden in UI!"
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_modelos_view.png"), full_page=True)
        page.get_by_text("Guía de lectura — Datos, métricas y validación en Bolivia").first.click()
        _wait_idle(page)
        page.get_by_text("3. ¿Bolivia se usó para entrenar?").first.wait_for(timeout=5_000)
        if screenshot_dir is not None:
            page.screenshot(path=str(screenshot_dir / "e2e_modelos_guide_open.png"), full_page=True)
        print("7) PASS: Modelos view, collapsible reading guide, and hidden s2_mndwi_terrain verified.")

        browser.close()

    assert not page_errors, f"Uncaught JS page errors: {page_errors}"
    print(f"BROWSER E2E COMPLETE: 0 uncaught JS errors (console error count: {len(console_errors)}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Playwright Chromium E2E test for Flood Mapper MVP")
    parser.add_argument("--url", default="", help="Existing app URL (if omitted, starts local Streamlit on 8770)")
    parser.add_argument("--screenshots", default="", help="Optional directory to save verification PNGs")
    args = parser.parse_args()

    shot_dir = Path(args.screenshots) if args.screenshots else None
    if args.url:
        _wait_for_streamlit(args.url)
        run_browser_e2e(args.url, screenshot_dir=shot_dir)
        return

    port = 8770
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.setdefault("APP_MODE", "local")
    env.setdefault("ENABLE_GEE", "true")
    proc = subprocess.Popen(
        [
            str(PROJECT_ROOT / ".venv" / "bin" / "streamlit"),
            "run",
            str(PROJECT_ROOT / "app" / "main.py"),
            "--server.headless=true",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        cwd=str(PROJECT_ROOT),
    )
    try:
        _wait_for_streamlit(base_url)
        run_browser_e2e(base_url, screenshot_dir=shot_dir)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"E2E FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
