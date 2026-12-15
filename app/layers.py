"""Raster-to-RGBA image renderers for Folium ImageOverlay and AI preview thumbnails.

Standard disaster-response water palette (Copernicus EMS inspired):
  - Permanent water : Deep navy blue  (15, 61, 145)
  - Detected flood  : Bright cyan/blue (0, 180, 255)
  - Error map       : TP blue, FP orange, FN magenta (colorblind-safe)
  - Model comparison: Consensus blue, Only M1 orange, Only M2 magenta
"""

from __future__ import annotations

import base64
import io
from functools import lru_cache

import matplotlib
import numpy as np
from PIL import Image

PERM_WATER_RGB = (15, 61, 145)      # #0F3D91 Deep navy
FLOOD_WATER_RGB = (0, 180, 255)     # #00B4FF Electric cyan-blue
MODEL2_WATER_RGB = (168, 85, 247)   # #A855F7 Purple (secondary model overlay)
LOWLAND_BUFFER_RGB = (245, 158, 11)  # #F59E0B Amber (topographic lowland buffer)

# Single source of truth for scientific matplotlib colormaps shared by Web UI, Referencias & GeoPDF
LAYER_CMAP_SPECS: dict[str, tuple[str, float, float]] = {
    "water_index": ("BrBG", 0.0, 1.0),       # Brown (dry) -> off-white (0) -> teal-blue (water)
    "hand": ("terrain", 0.0, 0.82),          # Blue (0 m drainage) -> green -> earth tan (>=25 m)
    "slope": ("RdYlGn_r", 0.0, 1.0),         # Green (0° flat) -> yellow -> crimson (>=20° steep)
    "proba": ("YlGnBu", 0.30, 0.96),         # Aqua (P=0.25) -> cobalt -> deep navy (P>=0.80)
}


@lru_cache(maxsize=16)
def _get_cmap_lut(layer_key: str) -> np.ndarray:
    """Build and cache a 256×3 uint8 RGB lookup table from `matplotlib.colormaps`."""
    cmap_name, lo, hi = LAYER_CMAP_SPECS[layer_key]
    cmap = matplotlib.colormaps[cmap_name]
    samples = np.linspace(lo, hi, 256, dtype=np.float64)
    rgba = cmap(samples)
    return np.clip(np.round(rgba[:, :3] * 255.0), 0, 255).astype(np.uint8)


def cmap_hex_stops(layer_key: str, n_stops: int = 5) -> list[str]:
    """Return hex color stops matching the exact scientific colormap used by `layer_key`."""
    lut = _get_cmap_lut(layer_key)
    idxs = np.linspace(0, 255, max(2, int(n_stops))).round().astype(int)
    return [f"#{int(lut[i, 0]):02X}{int(lut[i, 1]):02X}{int(lut[i, 2]):02X}" for i in idxs]


def cmap_css_gradient(layer_key: str, n_stops: int = 6) -> str:
    """Return a CSS `linear-gradient(90deg, ...)` string synced 1:1 with the rendered raster."""
    return f"linear-gradient(90deg,{','.join(cmap_hex_stops(layer_key, n_stops=n_stops))})"


def _apply_cmap_lut(norm_0_1: np.ndarray, layer_key: str) -> np.ndarray:
    """Map normalized `[0, 1]` array to `(H, W, 3)` uint8 RGB via cached matplotlib LUT."""
    lut = _get_cmap_lut(layer_key)
    idx = np.clip(np.rint(norm_0_1 * 255.0), 0, 255).astype(np.int32)
    return lut[idx]


def _stretch_channel(arr: np.ndarray, p_low: float = 2.0, p_high: float = 98.0) -> np.ndarray:
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(arr[finite], [p_low, p_high])
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    norm = np.where(finite, norm, 0.0)
    return (norm * 255.0).astype(np.uint8)


def _extract_s2_b3_b8_b11(s2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if s2.shape[0] == 13:
        b3, b8, b11 = s2[2], s2[7], s2[11]
    else:
        # 6-band order: B2, B3, B4, B8, B11, B12
        b3, b8, b11 = s2[1], s2[3], s2[4]
    return b3.astype(np.float32), b8.astype(np.float32), b11.astype(np.float32)


def render_s1_rgba(s1: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """High-contrast radar grayscale composite (VV/VH backscatter dB) with transparent NaN pixels.

    Grayscale ensures water/flood blue overlays remain unmistakable without false-color blue clutter:
    dark = smooth water/calm surface, light/white = vegetation and urban structures.
    """
    vv, vh = s1[0].astype(np.float32), s1[1].astype(np.float32)
    valid = np.isfinite(vv) & np.isfinite(vh)
    if valid_mask is not None:
        valid = valid & valid_mask
    combined = np.where(valid, 0.65 * vv + 0.35 * vh, np.nan)
    gray = _stretch_channel(combined)
    a = np.where(valid, 255, 0).astype(np.uint8)
    return np.stack([gray, gray, gray, a], axis=-1)


def render_s2_rgb_rgba(s2: np.ndarray, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Natural True-Color Sentinel-2 RGB (B4, B3, B2) with DOS1 haze removal and joint gamma scaling.

    Removes L1C Rayleigh atmospheric blue haze via Dark-Object Subtraction (excluding bright clouds
    when estimating scene contrast) and applies a shared RGB upper bound + gamma curve so vegetation,
    muddy soil, dark water, and clouds preserve realistic natural color balance with 100% opacity.
    """
    if s2.shape[0] == 13:
        r_raw = s2[3].astype(np.float32)
        g_raw = s2[2].astype(np.float32)
        b_raw = s2[1].astype(np.float32)
    else:
        r_raw = s2[2].astype(np.float32)
        g_raw = s2[1].astype(np.float32)
        b_raw = s2[0].astype(np.float32)

    valid = (
        np.isfinite(r_raw)
        & np.isfinite(g_raw)
        & np.isfinite(b_raw)
        & (r_raw > 0)
        & (g_raw > 0)
        & (b_raw > 0)
    )
    if valid_mask is not None:
        valid = valid & valid_mask
    if not np.any(valid):
        return np.zeros((r_raw.shape[0], r_raw.shape[1], 4), dtype=np.uint8)

    # Exclude bright clouds (>2600 DN in all visible bands) when estimating atmospheric floor & contrast
    non_cloud = valid & ~((r_raw > 2600.0) & (g_raw > 2600.0) & (b_raw > 2600.0))
    ref_mask = non_cloud if np.count_nonzero(non_cloud) >= 100 else valid

    r_lo = float(np.percentile(r_raw[ref_mask], 1.0)) * 0.92
    g_lo = float(np.percentile(g_raw[ref_mask], 1.0)) * 0.92
    b_lo = float(np.percentile(b_raw[ref_mask], 1.0)) * 0.92

    r_dos = np.maximum(r_raw - r_lo, 0.0)
    g_dos = np.maximum(g_raw - g_lo, 0.0)
    b_dos = np.maximum(b_raw - b_lo, 0.0)

    hi = max(
        float(np.percentile(r_dos[ref_mask], 98.0)),
        float(np.percentile(g_dos[ref_mask], 98.0)),
        float(np.percentile(b_dos[ref_mask], 98.0)),
        400.0,
    )
    gamma = 0.78
    r_u8 = np.where(valid, np.round((np.clip(r_dos / hi, 0.0, 1.0) ** gamma) * 255.0), 0).astype(np.uint8)
    g_u8 = np.where(valid, np.round((np.clip(g_dos / hi, 0.0, 1.0) ** gamma) * 255.0), 0).astype(np.uint8)
    b_u8 = np.where(valid, np.round((np.clip(b_dos / hi, 0.0, 1.0) ** gamma) * 255.0), 0).astype(np.uint8)
    a_u8 = np.where(valid, 255, 0).astype(np.uint8)
    return np.stack([r_u8, g_u8, b_u8, a_u8], axis=-1)


def render_water_index_rgba(
    s2: np.ndarray,
    index: str = "mndwi",
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render NDWI or MNDWI using ColorBrewer `BrBG` (dry brown -> white -> teal-blue water)."""
    b3, b8, b11 = _extract_s2_b3_b8_b11(s2)
    second = b11 if index.lower() == "mndwi" else b8
    valid = np.isfinite(b3) & np.isfinite(second) & ((b3 + second) > 1e-4)
    if valid_mask is not None:
        valid = valid & valid_mask
    idx = np.where(valid, (b3 - second) / (b3 + second + 1e-6), 0.0)
    t = np.clip((idx + 0.5) / 1.0, 0.0, 1.0)
    rgb = _apply_cmap_lut(t, "water_index")
    a = np.where(valid, 215, 0).astype(np.uint8)
    return np.concatenate([rgb, a[..., None]], axis=-1)


def render_hand_rgba(
    terrain: np.ndarray,
    max_m: float = 25.0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render HAND (m) using `matplotlib` `terrain` colormap (blue 0 m drainage -> green -> earth >= max_m)."""
    hand = terrain[1]
    valid = np.isfinite(hand)
    if valid_mask is not None:
        valid = valid & valid_mask
    norm = np.clip(np.where(valid, hand, 0.0) / max_m, 0.0, 1.0)
    rgb = _apply_cmap_lut(norm, "hand")
    a = np.where(valid, 195, 0).astype(np.uint8)
    return np.concatenate([rgb, a[..., None]], axis=-1)


def render_low_hand_rgba(
    terrain: np.ndarray,
    threshold_m: float = 2.0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Highlight topographically low terrain (`HAND <= threshold_m`) as static context."""
    hand = terrain[1]
    low_zone = np.isfinite(hand) & (hand <= threshold_m)
    if valid_mask is not None:
        low_zone = low_zone & valid_mask
    return render_mask_rgba(low_zone.astype(np.uint8), rgb=(99, 102, 241), alpha=125)


def render_slope_rgba(
    terrain: np.ndarray,
    max_deg: float = 20.0,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render terrain slope (deg) using `RdYlGn_r`: green/flat -> yellow -> dark red/steep."""
    slope = terrain[0]
    valid = np.isfinite(slope)
    if valid_mask is not None:
        valid = valid & valid_mask
    norm = np.clip(np.where(valid, slope, 0.0) / max_deg, 0.0, 1.0)
    rgb = _apply_cmap_lut(norm, "slope")
    a = np.where(valid, 185, 0).astype(np.uint8)
    return np.concatenate([rgb, a[..., None]], axis=-1)


def render_probability_rgba(
    proba: np.ndarray,
    valid_mask: np.ndarray,
    min_prob: float = 0.25,
) -> np.ndarray:
    """Continuous model confidence heatmap using `YlGnBu` (aqua P=0.25 -> cobalt -> deep navy P>=0.80)."""
    h, w = proba.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    show = valid_mask & np.isfinite(proba) & (proba >= min_prob)
    if not np.any(show):
        return out
    t = np.clip((np.where(show, proba, min_prob) - min_prob) / max(1.0 - min_prob, 1e-6), 0.0, 1.0)
    rgb = _apply_cmap_lut(t, "proba")
    a = (100 + 140 * t).astype(np.uint8)
    out[show, :3] = rgb[show]
    out[show, 3] = a[show]
    return out


def render_mask_rgba(
    mask: np.ndarray,
    rgb: tuple[int, int, int] = FLOOD_WATER_RGB,
    alpha: int = 195,
) -> np.ndarray:
    """Render a binary mask as a colored RGBA overlay."""
    h, w = mask.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    on = mask > 0
    out[on, 0] = rgb[0]
    out[on, 1] = rgb[1]
    out[on, 2] = rgb[2]
    out[on, 3] = alpha
    return out


def render_error_map_rgba(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: np.ndarray,
    alpha: int = 195,
) -> np.ndarray:
    """Render TP (blue), FP (orange), FN (magenta) validation overlay (colorblind-safe); TN and -1 stay transparent."""
    h, w = y_true.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    usable = valid_mask & (y_true != -1)
    yt = (y_true == 1) & usable
    yp = (y_pred > 0) & usable

    tp = yt & yp
    fp = (~yt) & yp & usable
    fn = yt & (~yp)

    out[tp] = (0, 140, 255, alpha)     # Blue (#008CFF): True Positive
    out[fp] = (249, 115, 22, alpha)    # Orange (#F97316): False Positive
    out[fn] = (217, 70, 239, alpha)    # Magenta (#D946EF): False Negative
    return out


def render_comparison_rgba(
    mask1: np.ndarray,
    mask2: np.ndarray,
    valid_mask: np.ndarray,
    alpha: int = 200,
) -> np.ndarray:
    """Render 2-model consensus & disagreement: Both=blue, Only M1=orange, Only M2=magenta."""
    h, w = mask1.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    m1 = (mask1 > 0) & valid_mask
    m2 = (mask2 > 0) & valid_mask

    both = m1 & m2
    only1 = m1 & (~m2)
    only2 = (~m1) & m2

    out[both] = (0, 140, 255, alpha)     # Blue: Consensus
    out[only1] = (249, 115, 22, alpha)   # Orange: Only Model 1
    out[only2] = (217, 70, 239, alpha)   # Magenta: Only Model 2
    return out


def _safe_base_rgb(
    s1: np.ndarray | None,
    s2: np.ndarray | None,
    fallback_shape: tuple[int, int],
) -> np.ndarray:
    """Build a safe RGB backdrop for AI thumbnails even when `s1` is None or all-NaN (S2-only / History)."""
    if s2 is not None and np.any(np.isfinite(s2)):
        return render_s2_rgb_rgba(s2)[:, :, :3]
    if s1 is not None and np.any(np.isfinite(s1)):
        return render_s1_rgba(s1)[:, :, :3]
    h, w = fallback_shape
    return np.full((h, w, 3), (30, 41, 59), dtype=np.uint8)


def render_preview_composite_data_url(
    s1: np.ndarray | None,
    flood_mask: np.ndarray,
    *,
    s2: np.ndarray | None = None,
    perm_water_mask: np.ndarray | None = None,
    max_side: int = 512,
) -> str:
    """Create a lightweight RGB+mask PNG data URI (<=512px) for LLM vision — never raw rasters."""
    comp = _safe_base_rgb(s1, s2, flood_mask.shape).astype(np.float32)

    if perm_water_mask is not None:
        pm = perm_water_mask > 0
        comp[pm] = 0.45 * comp[pm] + 0.55 * np.array(PERM_WATER_RGB, dtype=np.float32)

    fm = flood_mask > 0
    comp[fm] = 0.35 * comp[fm] + 0.65 * np.array(FLOOD_WATER_RGB, dtype=np.float32)

    img = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8), mode="RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def rgba_to_data_url(rgba: np.ndarray) -> str:
    """Encode an `(H, W, 4)` uint8 array as a base64 PNG data URI for Folium."""
    img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _blend_rgba_on_rgb(base_rgb: np.ndarray, overlay_rgba: np.ndarray) -> np.ndarray:
    alpha = (overlay_rgba[:, :, 3:4].astype(np.float32)) / 255.0
    ov_rgb = overlay_rgba[:, :, :3].astype(np.float32)
    out = base_rgb.astype(np.float32) * (1.0 - alpha) + ov_rgb * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def render_layer_preview_bytes_and_url(
    res: dict,
    layer_key: str,
    *,
    res2: dict | None = None,
    max_side: int = 512,
) -> tuple[bytes, str]:
    """Render a chosen processed layer as compact PNG bytes + data URI (<=512px) for AI vision."""
    sc = res["scene"]
    comp = _safe_base_rgb(sc.s1, sc.s2, res["post"].flood_mask.shape).copy()

    if layer_key == "model1":
        if res["post"].perm_water_mask is not None:
            comp = _blend_rgba_on_rgb(comp, render_mask_rgba(res["post"].perm_water_mask, rgb=PERM_WATER_RGB, alpha=160))
        comp = _blend_rgba_on_rgb(comp, render_mask_rgba(res["post"].flood_mask, rgb=FLOOD_WATER_RGB, alpha=185))
    elif layer_key == "model2" and res2 is not None:
        if res2["post"].perm_water_mask is not None:
            comp = _blend_rgba_on_rgb(comp, render_mask_rgba(res2["post"].perm_water_mask, rgb=PERM_WATER_RGB, alpha=160))
        comp = _blend_rgba_on_rgb(comp, render_mask_rgba(res2["post"].flood_mask, rgb=MODEL2_WATER_RGB, alpha=185))
    elif layer_key == "comparison" and res2 is not None:
        comp = _blend_rgba_on_rgb(
            comp,
            render_comparison_rgba(res["post"].flood_mask, res2["post"].flood_mask, res["valid_mask"], alpha=205),
        )
    elif layer_key == "error_map" and sc.label is not None:
        comp = _blend_rgba_on_rgb(
            comp,
            render_error_map_rgba(sc.label, res["post"].raw_water_mask, res["valid_mask"], alpha=200),
        )
    elif layer_key == "mndwi" and sc.s2 is not None:
        comp = render_water_index_rgba(sc.s2, index="mndwi")[:, :, :3]
    elif layer_key == "hand" and sc.terrain is not None:
        comp = render_hand_rgba(sc.terrain)[:, :, :3]

    img = Image.fromarray(comp, mode="RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return png_bytes, f"data:image/png;base64,{b64}"
