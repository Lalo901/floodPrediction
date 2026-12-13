"""Streamlit UI for uniform top-bar popovers (`Herramientas`, `Complementos`) and
cartographic `Referencias` legend + GeoPDF print/export.

Clean, icon-free desktop-GIS styling. UTM buffer exports are cached per
`(analysis_id, buffer_m)` and GeoPDF generation is strictly on-demand so normal
reruns remain instant (<5 ms).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.layers import cmap_css_gradient
from core.analytics import compute_scene_reliability_badge
from core.exports_gis import (
    build_executive_report_md,
    build_geopdf_map,
    build_lowland_buffer_geojson,
    build_maplibre_style_layer,
    build_qgis_qml_style,
)
from plugins.manager import (
    install_whitelisted_plugin,
    list_local_plugin_scripts,
    list_plugins,
)

CATEGORIES = ["Todas", "Exportación", "Cartografía", "Vector", "Hidrología", "Análisis", "Imágenes"]
_MAX_BUFFER_CACHE_ENTRIES = 12


def get_cached_lowland_buffer(res: dict[str, Any], buf_m: int) -> tuple[bytes, float, bool]:
    """Memoize topographic lowland buffer (`UTM + HAND <= 2 m`) per `(analysis_id, scene_id, buf_m)`."""
    cache: dict[tuple[Any, Any, int], tuple[bytes, float, bool]] = st.session_state.setdefault(
        "_lowland_buffer_cache", {}
    )
    sc = res["scene"]
    key = (res.get("analysis_id"), getattr(sc, "scene_id", ""), int(buf_m))
    if key not in cache:
        if len(cache) >= _MAX_BUFFER_CACHE_ENTRIES:
            cache.clear()
        cache[key] = build_lowland_buffer_geojson(
            res["post"].flood_gdf,
            buffer_m=float(buf_m),
            terrain=getattr(sc, "terrain", None),
            profile=getattr(sc, "profile", None),
            valid_mask=res.get("valid_mask"),
            flood_mask=res["post"].flood_mask,
            perm_water_mask=res["post"].perm_water_mask,
        )
    return cache[key]


def _swatch_row(symbol_html: str, title: str, detail: str = "") -> str:
    detail_html = (
        f"<div style='color:#94A3B8;font-size:11px;line-height:1.25'>{detail}</div>"
        if detail
        else ""
    )
    return (
        "<div style='display:flex;align-items:center;gap:10px;margin:6px 0'>"
        f"<div style='flex:0 0 34px;display:flex;justify-content:center;align-items:center'>{symbol_html}</div>"
        f"<div style='flex:1'><div style='color:#F1F5F9;font-size:12.5px;font-weight:500;line-height:1.2'>{title}</div>{detail_html}</div>"
        "</div>"
    )


def _box_sym(bg: str, border: str = "#CBD5E1", dashed: bool = False) -> str:
    style = "dashed" if dashed else "solid"
    return (
        f"<span style='display:inline-block;width:22px;height:14px;background:{bg};"
        f"border:1.5px {style} {border};border-radius:2px'></span>"
    )


def _circle_sym(bg: str, border: str = "#FFFFFF") -> str:
    return (
        f"<span style='display:inline-block;width:13px;height:13px;background:{bg};"
        f"border:2px solid {border};border-radius:50%'></span>"
    )


def _grad_sym(css_gradient: str) -> str:
    return (
        f"<span style='display:inline-block;width:30px;height:12px;background:{css_gradient};"
        "border:1px solid #64748B;border-radius:2px'></span>"
    )


def render_references_popover_content(
    *,
    res: dict[str, Any] | None = None,
    res2: dict[str, Any] | None = None,
) -> None:
    """Render full cartographic legend synced 1:1 with matplotlib colormaps and interactive map layers."""
    m1_name = res["model_row"]["name"] if res else "Modelo 1"
    m2_name = res2["model_row"]["name"] if res2 else "Modelo 2"

    sections = [
        "<div style='font-size:11px;font-weight:700;letter-spacing:0.05em;color:#00B4FF;margin-bottom:4px'>CLASIFICACIÓN Y CUERPOS DE AGUA</div>",
        _swatch_row(_box_sym("rgba(0,180,255,0.75)", "#0284C7"), f"Agua detectada ({m1_name})", "Polígonos interactivos (pasar el mouse o clic para ha y probabilidad)"),
        _swatch_row(_box_sym("rgba(15,61,145,0.92)", "#60A5FA"), "Agua permanente (JRC 30m + MERIT 90m)", "Ríos, lagos y cuerpos de agua permanentes"),
        _swatch_row(_box_sym("rgba(245,158,11,0.38)", "#D97706", dashed=True), "Franja cota baja (Buffer UTM + HAND <= 2 m)", "Terreno seco adyacente sin barrera topográfica (opcional; no es simulación hidráulica)"),
        _swatch_row(_box_sym("rgba(168,85,247,0.82)", "#D8B4FE"), f"Agua secundaria ({m2_name})", "Capa individual al comparar 2 modelos"),
        _swatch_row(_circle_sym("#FF5722", "#FFFFFF"), "5 mayores cuerpos de agua", "Polígonos de mayor área (punto interior; borde amarillo = enfocado)"),
        _swatch_row(_box_sym("rgba(0,180,255,0.14)", "#00B4FF", dashed=True), "Huella de datos válidos / AOI", "Encuadre analizado o polígono de datos S1 válidos"),
        "<hr style='border:0;border-top:1px solid #334155;margin:8px 0'>",
        "<div style='font-size:11px;font-weight:700;letter-spacing:0.05em;color:#00B4FF;margin-bottom:4px'>COMPARACIÓN Y VALIDACIÓN</div>",
        _swatch_row(_box_sym("#008CFF", "#93C5FD"), "Consenso M1 y M2", "Ambos modelos detectan agua superficial"),
        _swatch_row(_box_sym("#F97316", "#FDBA74"), f"Solo {m1_name}", "Detectado únicamente por el modelo principal"),
        _swatch_row(_box_sym("#D946EF", "#F0ABFC"), f"Solo {m2_name}", "Detectado únicamente por el modelo secundario"),
        _swatch_row(_box_sym("#22C55E", "#86EFAC"), "Ground Truth (LabelHand)", "Referencia manual de agua (Sen1Floods11)"),
        _swatch_row(_box_sym("#008CFF", "#93C5FD"), "TP (Acierto · azul)", "Agua real correctamente detectada contra LabelHand"),
        _swatch_row(_box_sym("#F97316", "#FDBA74"), "FP (Falso positivo · naranja)", "Predicho como agua, etiquetado seco"),
        _swatch_row(_box_sym("#D946EF", "#F0ABFC"), "FN (Falso negativo · magenta)", "Agua real omitida por el modelo"),
        "<hr style='border:0;border-top:1px solid #334155;margin:8px 0'>",
        "<div style='font-size:11px;font-weight:700;letter-spacing:0.05em;color:#00B4FF;margin-bottom:4px'>TERRENO, ÍNDICES Y PROBABILIDAD (MATPLOTLIB)</div>",
        _swatch_row(_grad_sym(cmap_css_gradient("proba")), "Probabilidad del modelo (YlGnBu)", "Agua clara Prob. = 0,25 → Azul profundo Prob. ≥ 0,80"),
        _swatch_row(_grad_sym(cmap_css_gradient("water_index")), "MNDWI / NDWI (BrBG · Sentinel-2)", "Marrón seco (-0,5) → Blanco (0) → Turquesa/agua (+0,5)"),
        _swatch_row(_grad_sym(cmap_css_gradient("hand")), "HAND — Altura sobre drenaje (terrain)", "Azul 0 m (drenaje) → Verde → Tierra ≥ 25 m"),
        _swatch_row(_box_sym("rgba(99,102,241,0.65)", "#818CF8"), "Zonas bajas (HAND <= 2 m)", "Depresiones topográficas próximas al cauce"),
        _swatch_row(_grad_sym(cmap_css_gradient("slope")), "Pendiente — Slope ° (RdYlGn_r)", "Verde 0° (plano) → Amarillo → Rojo ≥ 20°"),
        _swatch_row(_grad_sym("linear-gradient(90deg,#111827,#6B7280,#F9FAFB)"), "S1 SAR (Radar VV/VH)", "Oscuro = agua / superficie lisa → Claro = vegetación / urbano (atraviesa nubes)"),
    ]
    st.markdown("".join(sections), unsafe_allow_html=True)


def _resolve_scene_place_name(sc: Any) -> str | None:
    """Resolve and cache a concise place name for the scene centroid via Nominatim."""
    from core.geocoding import reverse_geocode_place

    west, south, east, north = sc.bounds_wgs84
    lat_c = (south + north) / 2.0
    lon_c = (west + east) / 2.0
    cache: dict[tuple[float, float], str | None] = st.session_state.setdefault("_place_name_cache", {})
    key = (round(lat_c, 3), round(lon_c, 3))
    if key not in cache:
        cache[key] = reverse_geocode_place(lat_c, lon_c, timeout_s=4.5)
    return cache[key]


def render_geopdf_export_section(
    *,
    res: dict[str, Any],
    res2: dict[str, Any] | None,
    key_prefix: str = "tools",
) -> None:
    """Interactive layer picker + on-demand print-ready ISO 32000 Georeferenced GeoPDF generator (300/150 DPI)."""
    sc = res["scene"]
    m1_name = res["model_row"]["name"]
    stem = f"{sc.scene_id}_{m1_name}"

    custom_title = st.text_input(
        "Título del mapa (opcional)",
        value="",
        placeholder="Automático según ubicación (ej. Agua superficial detectada — Zárate, Argentina)",
        key=f"{key_prefix}_geopdf_title",
    )
    include_basemap = st.checkbox(
        "Incluir base satelital de contexto (Esri)",
        value=True,
        key=f"{key_prefix}_geopdf_basemap",
    )
    dpi_pick = st.segmented_control(
        "Resolución de impresión",
        options=["300 DPI (Impresión)", "150 DPI (Rápido)"],
        default="300 DPI (Impresión)",
        key=f"{key_prefix}_geopdf_dpi",
    ) or "300 DPI (Impresión)"
    dpi_val = 300 if "300" in dpi_pick else 150

    available: dict[str, str] = {}
    if res["post"].perm_water_mask is not None and res["post"].perm_water_mask.any():
        available["Agua permanente"] = "perm_water"
    available[f"Agua detectada ({m1_name})"] = "flood_m1"
    available["5 mayores cuerpos de agua"] = "hotspots"
    if len(res["post"].flood_gdf) > 0:
        available["Franja cota baja (Buffer UTM + HAND)"] = "lowland_buffer"
    if sc.s2 is not None:
        available["Sentinel-2 RGB Natural"] = "s2_rgb"
    if sc.s1 is not None and bool((sc.s1 == sc.s1).any()):
        available["S1 SAR (Radar VV/VH)"] = "s1_sar"
    available["Probabilidad del modelo"] = "proba"
    if res2 is not None:
        available[f"Agua detectada ({res2['model_row']['name']})"] = "flood_m2"
        available["Comparación M1 vs M2"] = "comparison"
    if sc.s2 is not None:
        available["MNDWI (Agua S2)"] = "mndwi"
        available["NDWI (Agua S2)"] = "ndwi"
    if sc.terrain is not None:
        available["HAND (m)"] = "hand"
        available["Zonas bajas (HAND <= 2 m)"] = "low_hand"
        available["Pendiente (Slope °)"] = "slope"
    if sc.label is not None:
        available["Errores (TP/FP/FN)"] = "error_map"

    # Clean operational defaults: Esri satellite base + valid footprint + permanent water + water + top 5
    # (lowland_buffer stays OFF by default per Option A)
    defaults = [
        lbl
        for lbl, k in available.items()
        if k in ("perm_water", "flood_m1", "hotspots")
    ]
    if res2 is not None:
        defaults = [lbl for lbl in defaults if available[lbl] != "flood_m1"]
        defaults.append("Comparación M1 vs M2")

    picked_labels = st.multiselect(
        "Capas a incluir sobre la escena",
        options=list(available.keys()),
        default=defaults,
        key=f"{key_prefix}_geopdf_layers",
    )
    active_keys = [available[lbl] for lbl in picked_labels]

    pdf_buf_m: int | None = None
    if "lowland_buffer" in active_keys:
        pdf_buf_m = int(
            st.select_slider(
                "Radio franja cota baja (m)",
                options=[50, 100, 250, 500],
                value=int(st.session_state.get("tool_buffer_m", 100)),
                key=f"{key_prefix}_geopdf_buf_m",
            )
        )

    op_label = st.session_state.get("mask_opacity_label", "85%")
    op_val = {"40%": 0.40, "65%": 0.65, "85%": 0.85, "100%": 1.00}.get(op_label, 0.85)
    cache_sig = (
        res.get("analysis_id"),
        res2.get("analysis_id") if res2 else None,
        tuple(active_keys),
        op_val,
        custom_title.strip(),
        include_basemap,
        dpi_val,
        pdf_buf_m,
    )

    if st.button("Generar GeoPDF para impresión", type="primary", width="stretch", key=f"{key_prefix}_gen_geopdf"):
        if not active_keys:
            st.warning("Selecciona al menos una capa.")
        else:
            with st.spinner(f"Generando GeoPDF cartográfico ISO 32000 ({dpi_val} DPI)..."):
                place_name = None if custom_title.strip() else _resolve_scene_place_name(sc)
                pdf_bytes = build_geopdf_map(
                    res,
                    active_layers=active_keys,
                    res2=res2,
                    mask_opacity=op_val,
                    place_name=place_name,
                    custom_title=custom_title.strip() or None,
                    include_basemap=include_basemap,
                    dpi=dpi_val,
                    buffer_m=pdf_buf_m,
                )
            st.session_state[f"{key_prefix}_geopdf_bytes"] = pdf_bytes
            st.session_state[f"{key_prefix}_geopdf_sig"] = cache_sig

    if (
        st.session_state.get(f"{key_prefix}_geopdf_sig") == cache_sig
        and st.session_state.get(f"{key_prefix}_geopdf_bytes")
    ):
        st.download_button(
            "Descargar GeoPDF (.pdf)",
            data=st.session_state[f"{key_prefix}_geopdf_bytes"],
            file_name=f"{stem}_mapa_{dpi_val}dpi_geopdf.pdf",
            mime="application/pdf",
            width="stretch",
            key=f"{key_prefix}_dl_geopdf",
        )


def render_tools_popover_content(
    *,
    res: dict[str, Any] | None,
    res2: dict[str, Any] | None,
) -> None:
    """Render operational GIS tools inside the top-bar `Herramientas` popover."""
    st.markdown("**Herramientas sobre la escena**")
    if res is None:
        st.caption("Ejecuta primero una detección para habilitar GeoPDF, franja topográfica UTM y conectores GIS.")
        return

    sc = res["scene"]
    m_row = res["model_row"]
    stem = f"{sc.scene_id}_{m_row['name']}"

    st.markdown("**Franja adyacente de cota baja (Buffer UTM + HAND)**")
    buf_m = st.select_slider(
        "Radio de proximidad (m)",
        options=[50, 100, 250, 500],
        value=100,
        key="tool_buffer_m",
    )
    st.checkbox(
        "Mostrar franja en el mapa (capa opcional)",
        value=bool(st.session_state.get("map_show_lowland_buffer", False)),
        key="map_show_lowland_buffer",
        help=(
            "Resalta en ámbar punteado el terreno seco contiguo al agua detectada que cumple "
            "HAND <= 2 m y Pendiente <= 5°. No es una simulación hidráulica de crecida futura."
        ),
    )
    buf_bytes, buf_ha, is_topo = get_cached_lowland_buffer(res, int(buf_m))
    if is_topo:
        st.caption(
            f"Terreno seco adyacente (+{buf_m} m · HAND <= 2 m, Pendiente <= 5°): **{buf_ha:,.2f} ha** "
            "*(no es simulación hidráulica)*."
        )
    else:
        st.caption(
            f"Perímetro geométrico exterior UTM (+{buf_m} m · sin terreno HAND): **{buf_ha:,.2f} ha**."
        )
    st.download_button(
        f"Descargar Franja +{buf_m} m (.geojson)",
        data=buf_bytes,
        file_name=f"{stem}_franja_cota_baja_{buf_m}m.geojson",
        mime="application/geo+json",
        width="stretch",
        key="dl_safety_buffer",
    )

    st.divider()

    st.markdown("**Imprimir / Exportar GeoPDF multicapa (EPSG:4326)**")
    render_geopdf_export_section(res=res, res2=res2, key_prefix="tools")

    st.divider()

    st.markdown("**Conectores GIS y Reportes**")
    qml_str = build_qgis_qml_style()
    st.download_button(
        "Estilo QGIS (.qml)",
        data=qml_str.encode("utf-8"),
        file_name=f"{stem}.qml",
        mime="application/xml",
        width="stretch",
        key="dl_qgis_qml",
    )

    geojson_name = Path(res["geojson_path"]).name
    ml_json = build_maplibre_style_layer(geojson_name, sc.bounds_wgs84)
    st.download_button(
        "Capa MapLibre / GeoLibre (.json)",
        data=ml_json.encode("utf-8"),
        file_name=f"{stem}_maplibre_style.json",
        mime="application/json",
        width="stretch",
        key="dl_maplibre_json",
    )

    badge = compute_scene_reliability_badge(
        config_used=m_row["config"],
        cloud_pct=sc.cloud_pct,
        lag_days=res["lag_days"],
        uncertain_area_pct=res["summary"]["confidence"]["uncertain_area_pct"],
    )
    report_md = build_executive_report_md(res, res2=res2, badge=badge)
    st.download_button(
        "Reporte Ejecutivo (.md)",
        data=report_md.encode("utf-8"),
        file_name=f"{stem}_reporte.md",
        mime="text/markdown",
        width="stretch",
        key="dl_exec_report",
    )


def _render_plugin_card(entry: dict[str, Any], *, app_mode: str, allow_install: bool) -> None:
    spec = entry["spec"]
    installed = bool(entry["installed"])

    with st.container(border=True):
        top_l, top_r = st.columns([2.6, 1.1], vertical_alignment="center")
        status_txt = (
            "Integrado"
            if spec.source_type == "builtin"
            else ("Instalado" if installed else "Disponible")
        )
        top_l.markdown(f"**{spec.name}**  \n`{spec.category}` · {status_txt}")

        if allow_install and not installed:
            if app_mode == "local":
                confirm_key = f"confirm_install_{spec.id}"
                if top_r.button("Instalar", key=f"btn_inst_{spec.id}", width="stretch"):
                    st.session_state[confirm_key] = True
                if st.session_state.get(confirm_key):
                    st.warning(f"Instalar `{spec.pip_package}` en el entorno local?")
                    c_ok, c_cancel = st.columns(2)
                    if c_ok.button("Confirmar", key=f"ok_inst_{spec.id}", type="primary", width="stretch"):
                        with st.spinner(f"Instalando {spec.pip_package}..."):
                            ok, msg = install_whitelisted_plugin(spec.id, app_mode=app_mode)
                        st.session_state[confirm_key] = False
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
                    if c_cancel.button("Cancelar", key=f"cancel_inst_{spec.id}", width="stretch"):
                        st.session_state[confirm_key] = False
                        st.rerun()
            else:
                top_r.button("Solo local", key=f"btn_dis_{spec.id}", disabled=True, width="stretch")

        st.caption(f"{spec.summary} {spec.value_for_flood_image} ([Web]({spec.homepage_url}))")


def render_plugins_popover_content(*, app_mode: str) -> None:
    """Render the Plugin Manager directly inside the top-bar `Complementos` dropdown popover."""
    st.markdown("**Administrador de complementos**")
    st.caption("Conectores integrados y paquetes open-source en lista blanca.")

    tab_inst, tab_explore, tab_cfg = st.tabs(["Instalados", "Explorar", "Seguridad"])

    with tab_inst:
        s1, c1 = st.columns([1.7, 1.2])
        q_inst = s1.text_input(
            "Buscar instalados",
            key="pm_q_inst",
            label_visibility="collapsed",
            placeholder="Buscar...",
        )
        cat_inst = c1.selectbox("Categoría", CATEGORIES, key="pm_cat_inst", label_visibility="collapsed")
        items = list_plugins(category=cat_inst, query=q_inst, only_installed=True)
        with st.container(height=260, border=False):
            if not items:
                st.caption("Sin coincidencias.")
            else:
                for entry in items:
                    _render_plugin_card(entry, app_mode=app_mode, allow_install=False)

    with tab_explore:
        if app_mode != "local":
            st.caption(f"Modo público (`APP_MODE={app_mode}`): instalación bloqueada por seguridad.")
        s2, c2 = st.columns([1.7, 1.2])
        q_exp = s2.text_input(
            "Buscar en catálogo",
            key="pm_q_exp",
            label_visibility="collapsed",
            placeholder="Buscar...",
        )
        cat_exp = c2.selectbox("Categoría", CATEGORIES, key="pm_cat_exp", label_visibility="collapsed")
        items_exp = list_plugins(category=cat_exp, query=q_exp, only_installed=None)
        with st.container(height=260, border=False):
            if not items_exp:
                st.caption("Sin coincidencias.")
            else:
                for entry in items_exp:
                    _render_plugin_card(entry, app_mode=app_mode, allow_install=True)

    with tab_cfg:
        st.caption(
            f"Modo actual: `{app_mode}`. Solo se permiten paquetes verificados de PyPI "
            "(lista blanca, sin URLs arbitrarias ni `shell=True`)."
        )
        local_scripts = list_local_plugin_scripts()
        st.markdown("**Scripts locales en `plugins/`**")
        if local_scripts:
            for fname in local_scripts:
                st.code(f"plugins/{fname}", language="text")
        else:
            st.caption("No hay scripts personalizados en `plugins/`.")
