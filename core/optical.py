"""Physical-statistical optical water detector (`s2_mndwi_terrain`) for Sentinel-2-only scenes.

Used when an event has a clear or partially cloudy Sentinel-2 acquisition (`<= 50%` cloud cover)
without a matching Sentinel-1 SAR pass within ±3 days.

Algorithm:
  1. Compute MNDWI = (B3 - B11) / (B3 + B11) and NDWI = (B3 - B8) / (B3 + B8).
     MNDWI strongly suppresses urban built-up concrete/asphalt compared to NDWI alone.
  2. Combine into an optical water score: `0.70 * MNDWI + 0.30 * NDWI`.
  3. Apply physical terrain guardrails (HAND + Slope from Copernicus GLO-30 / MERIT):
     suppresses cloud/hill/building shadows on high or steep terrain (`HAND > 20 m` or `Slope > 12°`).
  4. Map to calibrated continuous probability `[0, 1]` via logistic transform so downstream
     confidence breakdowns (`Alta confianza P >= 0.80` vs `Moderada`), postprocessing,
     UTM hectares, hotspots, GeoPDF, and AI tools work identically to ML models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from core.db import DEFAULT_DB_PATH, get_connection, init_db

OPTICAL_MODEL_NAME = "s2_mndwi_terrain"


def _extract_b3_b8_b11(s2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if s2.ndim != 3:
        raise ValueError(f"Expected 3D Sentinel-2 array (C, H, W), got shape {s2.shape}")
    if s2.shape[0] == 13:
        return s2[2].astype(np.float32), s2[7].astype(np.float32), s2[11].astype(np.float32)
    if s2.shape[0] == 6:
        # Order: B2, B3, B4, B8, B11, B12
        return s2[1].astype(np.float32), s2[3].astype(np.float32), s2[4].astype(np.float32)
    raise ValueError(f"Expected Sentinel-2 with 6 or 13 bands, got {s2.shape[0]}")


def predict_s2_mndwi_terrain(
    s2: np.ndarray,
    terrain: np.ndarray | None = None,
    *,
    threshold: float = 0.50,
    hand_soft_m: float = 15.0,
    hand_hard_m: float = 25.0,
    slope_soft_deg: float = 10.0,
    slope_hard_deg: float = 18.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict open surface water from Sentinel-2 (MNDWI + NDWI) constrained by HAND & Slope.

    Returns `(proba, binary_mask, valid_mask)` matching `FloodModel.predict` contract.
    """
    b3, b8, b11 = _extract_b3_b8_b11(s2)
    valid_mask = (
        np.isfinite(b3)
        & np.isfinite(b8)
        & np.isfinite(b11)
        & ((b3 + b11) > 1e-4)
        & ((b3 + b8) > 1e-4)
    )

    mndwi = np.where(valid_mask, (b3 - b11) / (b3 + b11 + 1e-6), 0.0)
    ndwi = np.where(valid_mask, (b3 - b8) / (b3 + b8 + 1e-6), 0.0)
    opt_score = 0.70 * mndwi + 0.30 * ndwi

    # Physical terrain penalty to suppress building/cloud/hill shadows on elevated or steep land
    terrain_penalty = np.zeros_like(opt_score, dtype=np.float32)
    hard_block = np.zeros(opt_score.shape, dtype=bool)
    if terrain is not None and terrain.ndim == 3 and terrain.shape[0] >= 2:
        slope = terrain[0].astype(np.float32)
        hand = terrain[1].astype(np.float32)
        hand_ok = np.isfinite(hand)
        slope_ok = np.isfinite(slope)

        # Smooth penalty above soft thresholds
        hand_excess = np.where(hand_ok, np.clip((hand - hand_soft_m) / max(hand_hard_m - hand_soft_m, 1.0), 0.0, 1.5), 0.0)
        slope_excess = np.where(
            slope_ok, np.clip((slope - slope_soft_deg) / max(slope_hard_deg - slope_soft_deg, 1.0), 0.0, 1.5), 0.0
        )
        terrain_penalty = 2.5 * hand_excess + 2.5 * slope_excess
        hard_block = (hand_ok & (hand > hand_hard_m)) | (slope_ok & (slope > slope_hard_deg))

    # Logistic calibration: opt_score == 0.04 -> P ~ 0.50; opt_score >= 0.18 -> P >= 0.80
    logits = np.clip(10.0 * (opt_score - 0.04) - terrain_penalty, -12.0, 12.0)
    proba = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
    proba = np.where(valid_mask & (~hard_block), proba, 0.0).astype(np.float32)
    raw_mask = ((proba >= float(threshold)) & valid_mask).astype(np.uint8)
    return proba, raw_mask, valid_mask


def ensure_optical_model_registered(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Ensure the built-in `s2_mndwi_terrain` detector has a SQLite `models` row for History/FK integrity."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM models WHERE name = ?", (OPTICAL_MODEL_NAME,)).fetchone()
        if row is not None:
            return dict(row)
        conn.execute(
            """
            INSERT INTO models (
                name, family, config, artifact_path, feature_names_json, threshold,
                hyperparams_json, size_mb, data_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                OPTICAL_MODEL_NAME,
                "optical_index",
                "S2_only",
                "builtin://s2_mndwi_terrain",
                '["MNDWI","NDWI","slope","hand"]',
                0.50,
                '{"weights":{"mndwi":0.7,"ndwi":0.3},"hand_hard_m":25.0,"slope_hard_deg":18.0}',
                0.0,
                "physical_statistical_s2",
            ),
        )
        conn.commit()
        created = conn.execute("SELECT * FROM models WHERE name = ?", (OPTICAL_MODEL_NAME,)).fetchone()
        return dict(created)
