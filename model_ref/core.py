"""The exported subgraph (Core) and its inputs, built exactly as upstream's _predict_context_only does.

Upstream (timestral a534bdb) computes causal per-patch statistics in float64, which ONNX on WebGPU cannot do, so
everything before patch embedding and after the quantile head stays outside the graph and is ported to TypeScript.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from timestral import TimestralForecaster
from timestral.masks import (
    build_forecast_positions,
    build_forecast_time_mask,
    build_two_stream_variate_mask,
    compute_enc_key_validity,
    group_first_observed_patch,
)
from timestral.scaler import clamp_nonfinite, denormalize_quantiles

REVS = {"5m": ("mistralai/Timestral-5M", "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"),
        "28m": ("mistralai/Timestral-28M", "49b26409ac87b5935539a5d8ffe7f397b720db47")}
CACHE = Path(__file__).resolve().parent / ".cache"
PS, CTX, NP, H = 32, 512, 16, 1


def load(size: str) -> TimestralForecaster:
    repo, rev = REVS[size]
    return TimestralForecaster.from_pretrained(repo, revision=rev, cache_dir=CACHE)


class Core(nn.Module):
    """[scaled, missing, time_mask, variate_mask, positions] -> normalized quantiles (R, 32, 21)."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, scaled, missing, time_mask, variate_mask, positions):
        m = self.m
        r = scaled.shape[0]
        x = torch.cat([scaled.reshape(r, NP, PS), missing.reshape(r, NP, PS)], dim=-1)
        x_enc = m.representation.patch_proj(x)
        x_dec = m.representation.forecast_tokens(r, H)
        return m._run_two_stream(x_enc, x_dec, time_mask, variate_mask, positions)


def build_inputs(fc: TimestralForecaster, ctx: np.ndarray) -> dict:
    """Rows [x, -x] as separate series (group_ids [0, 1]); masks and positions from upstream's own functions."""
    x = torch.as_tensor(ctx, dtype=torch.float32)[None, None]
    inputs, mask = fc._as_context(x, None)
    rows, obs = [], []
    for sign in (1.0, -1.0):
        r, m, *_ = fc._assemble_rows(sign * inputs, mask, 32, None, None)
        rows.append(r.reshape(1, -1))
        obs.append(m.reshape(1, -1))
    rows_t, obs_t = torch.cat(rows), torch.cat(obs)
    assert rows_t.shape == (2, CTX), rows_t.shape
    scaled, loc, scale = fc.model.scale(rows_t, obs_t)
    obs_per_patch = obs_t.unflatten(-1, (NP, PS)).any(dim=-1)
    key_valid = compute_enc_key_validity(obs_per_patch, fc.config.attend_missing_patches)
    time_mask = build_forecast_time_mask(NP, H, key_valid, rows_t.device)
    group_ids = torch.arange(2)
    variate_mask = build_two_stream_variate_mask(group_ids, key_valid, H)
    first_obs = group_first_observed_patch(obs_per_patch, group_ids, 2)
    positions = build_forecast_positions(NP, H, first_obs)
    missing = (~obs_t).to(torch.float32)
    return {
        "tensors": (scaled.to(torch.float32), missing, time_mask, variate_mask, positions.to(torch.int64)),
        "rows": rows_t, "obs": obs_t, "loc": loc, "scale": scale,
    }


def denormalize(fc: TimestralForecaster, preds: torch.Tensor, inputs: dict) -> np.ndarray:
    """Upstream's post-processing for one series: denormalize, cap, symmetric average, clip non-negative."""
    loc, scale = inputs["loc"], inputs["scale"]
    raw = denormalize_quantiles(preds, loc[:, -1:].unsqueeze(-1), scale[:, -1:].unsqueeze(-1), fc.config.use_asinh)
    raw = fc._cap_quantiles(raw[:, None], inputs["rows"][:, None], inputs["obs"][:, None])[:, 0]
    q = 0.5 * (raw[0] + (-raw[1]).flip(-1))
    observed = inputs["rows"][0][inputs["obs"][0]]
    if observed.numel() > 0 and bool((observed >= 0).all()):
        q = q.clamp_min(0)
    return clamp_nonfinite(q).numpy()
