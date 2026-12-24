"""Numpy port of the Timestral-5M ONNX pre/post-processing.

Mirrors upstream mistralai/timestral (Apache-2.0) and the export reference
onnx-community/Timestral-5M-ONNX (reference/core.py): causal per-patch statistics
in float64, asinh squash, two-stream masks, quantile denormalization, capping,
symmetric averaging and non-negative clipping.
"""

import numpy as np
from onnx.reference import ReferenceEvaluator

PS, CTX, NP, H = 32, 512, 16, 1
MINIMUM_SCALE = 1e-6
CAP_K = 1e4
QUANTILE_LEVELS = [
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
]
FP32_EPS = np.finfo(np.float32).eps

INPUT_SPECS = [
    {"name": "scaled", "datatype": "FP32", "shape": ["R", CTX]},
    {"name": "missing", "datatype": "FP32", "shape": ["R", CTX]},
    {"name": "time_mask", "datatype": "BOOL", "shape": ["R", 1, NP + H, NP + H]},
    {"name": "variate_mask", "datatype": "BOOL", "shape": [NP + H, 1, "R", "R"]},
    {"name": "positions", "datatype": "INT64", "shape": ["R", NP + H]},
]
OUTPUT_SPECS = [
    {"name": "preds", "datatype": "FP32", "shape": ["R", PS, len(QUANTILE_LEVELS)]},
]


def causal_patch_loc_scale(rows: np.ndarray, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch (loc, scale) from causal Welford statistics in float64, returned as float32."""
    x = rows.astype(np.float64)
    w = obs.astype(np.float64)
    cum_w = np.cumsum(w, axis=-1)
    cum_x = np.cumsum(w * x, axis=-1)
    den = np.maximum(cum_w, 1.0)
    means = cum_x / den
    shifted = np.zeros_like(means)
    shifted[..., 1:] = means[..., :-1]
    m2 = np.cumsum((x - shifted) * (x - means) * w, axis=-1)
    variance = m2 / np.maximum(den - 1.0, 1.0)
    scales = np.maximum(np.sqrt(variance), MINIMUM_SCALE)
    r = rows.shape[0]
    loc = np.repeat(means.reshape(r, NP, PS)[:, :, -1], PS, axis=-1)
    scale = np.repeat(scales.reshape(r, NP, PS)[:, :, -1], PS, axis=-1)
    return loc.astype(np.float32), scale.astype(np.float32)


def ffill(rows: np.ndarray, obs: np.ndarray) -> np.ndarray:
    idx = np.where(obs, np.arange(rows.shape[-1]), 0)
    idx = np.maximum.accumulate(idx, axis=-1)
    return np.nan_to_num(np.take_along_axis(rows, idx, axis=-1), nan=0.0)


def build_tensors(rows: np.ndarray, obs: np.ndarray) -> dict:
    """rows/obs: (R, 512) float32 values (0 where unobserved) and bool observation mask."""
    r = rows.shape[0]
    rows_ff = ffill(rows, obs)
    loc, scale = causal_patch_loc_scale(rows_ff, obs)
    scaled = (rows_ff - loc) / np.maximum(scale, FP32_EPS)
    scaled = np.where(obs, np.arcsinh(np.where(obs, scaled, 0.0)), 0.0).astype(np.float32)
    missing = (~obs).astype(np.float32)

    obs_per_patch = obs.reshape(r, NP, PS).any(axis=-1)
    started = np.maximum.accumulate(obs_per_patch, axis=-1)
    key_valid = obs_per_patch | started

    causal = np.tril(np.ones((NP, NP), dtype=bool))
    eye_enc = np.eye(NP, dtype=bool)
    enc = (causal[None] & key_valid[:, None, :]) | eye_enc[None]
    enc_dec = np.zeros((r, NP, H), dtype=bool)
    dec_enc = np.broadcast_to(key_valid[:, None, :], (r, H, NP))
    dec_dec = np.broadcast_to(np.tril(np.ones((H, H), dtype=bool)), (r, H, H))
    top = np.concatenate([enc, enc_dec], axis=2)
    bottom = np.concatenate([dec_enc, dec_dec], axis=2)
    time_mask = np.concatenate([top, bottom], axis=1)[:, None]

    slot_valid = np.concatenate([key_valid, np.ones((r, H), dtype=bool)], axis=1)
    row_eq = np.eye(r, dtype=bool)
    variate_mask = row_eq[None, None] & slot_valid.T[:, None, None, :]
    variate_mask = variate_mask | np.eye(r, dtype=bool)[None, None]

    first_obs = obs_per_patch.argmax(axis=-1)
    positions = (np.arange(NP + H)[None, :] - first_obs[:, None]).astype(np.int64)

    return {
        "scaled": scaled,
        "missing": missing,
        "time_mask": time_mask,
        "variate_mask": variate_mask,
        "positions": positions,
    }


def clamp_nonfinite(vals: np.ndarray) -> np.ndarray:
    finite = np.isfinite(vals)
    out = np.where(vals == np.inf, np.where(finite, vals, -np.inf).max(axis=-1, keepdims=True), vals)
    out = np.where(vals == -np.inf, np.where(finite, vals, np.inf).min(axis=-1, keepdims=True), out)
    return np.where(np.isinf(out), 0.0, out)


class TimestralModel:
    def __init__(self, path: str):
        import onnx

        self.sess = ReferenceEvaluator(onnx.load(path))

    def run(self, feeds: dict) -> np.ndarray:
        return self.sess.run(None, feeds)[0]

    def forecast(self, context: np.ndarray) -> np.ndarray:
        """Full upstream pipeline for one series: (512,) context -> (32, 21) real-space quantiles."""
        ctx = np.asarray(context, dtype=np.float32).reshape(CTX)
        obs = np.isfinite(ctx)
        x = np.where(obs, ctx, 0.0)
        rows = np.stack([x, -x])
        obs2 = np.stack([obs, obs])
        rows_ff = ffill(rows, obs2)
        loc, scale = causal_patch_loc_scale(rows_ff, obs2)

        preds = self.run(build_tensors(rows, obs2))

        loc_last = loc[:, -1:].astype(np.float32)
        scale_last = scale[:, -1:].astype(np.float32)
        raw = clamp_nonfinite(np.sinh(preds.astype(np.float32)) * scale_last[:, None, :] + loc_last[:, None, :])

        ctx_max = np.nan_to_num(np.where(obs2, rows_ff, -np.inf).max(axis=-1), neginf=0.0)
        ctx_min = np.nan_to_num(np.where(obs2, rows_ff, np.inf).min(axis=-1), posinf=0.0)
        anchor = scale_last[:, 0] * CAP_K
        raw = np.clip(raw, (ctx_min - anchor)[:, None, None], (ctx_max + anchor)[:, None, None])

        q = 0.5 * (raw[0] + (-raw[1])[..., ::-1])
        observed = rows_ff[0][obs2[0]]
        if observed.size > 0 and bool((observed >= 0).all()):
            q = np.maximum(q, 0.0)
        return clamp_nonfinite(q)
