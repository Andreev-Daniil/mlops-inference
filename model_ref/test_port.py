import sys
import time

import numpy as np

sys.path.insert(0, ".")
from app.forecast import TimestralModel, QUANTILE_LEVELS

m = TimestralModel("model_ref/model.onnx")

t = np.arange(512 + 32)
sine = 10.0 * np.sin(2 * np.pi * t / 64) + 50.0
ctx = sine[:512].astype(np.float32)

t0 = time.perf_counter()
q = m.forecast(ctx)
dt = time.perf_counter() - t0
med = q[:, QUANTILE_LEVELS.index(0.5)]
truth = sine[512:]
err = np.abs(med - truth)
print(f"sine: {dt:.2f}s, median MAE={err.mean():.3f}, max={err.max():.3f} (amplitude 10)")
print("median first 8:", np.round(med[:8], 2))
print("truth  first 8:", np.round(truth[:8], 2))
assert err.mean() < 2.0, "sine continuation too far off"

rng = np.random.default_rng(1)
trend = np.cumsum(rng.normal(0.5, 1.0, 512 + 32)) + 100.0
q2 = m.forecast(trend[:512].astype(np.float32))
med2 = q2[:, QUANTILE_LEVELS.index(0.5)]
print("trend: last ctx=%.2f, forecast mean=%.2f, truth mean=%.2f" % (trend[511], med2.mean(), trend[512:].mean()))

with_nan = ctx.copy()
with_nan[100:120] = np.nan
q3 = m.forecast(with_nan)
print("with NaN block: finite =", bool(np.isfinite(q3).all()), ", shape =", q3.shape)

const = np.full(512, 7.0, dtype=np.float32)
q4 = m.forecast(const)
print("constant series: median range [%.3f, %.3f]" % (q4[:, 10].min(), q4[:, 10].max()))

print("OK")
