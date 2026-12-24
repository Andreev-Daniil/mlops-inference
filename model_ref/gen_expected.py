import math
import sys

import numpy as np

sys.path.insert(0, ".")
from app.forecast import TimestralModel, CTX

m = TimestralModel("model_ref/model.onnx")


def expected(level):
    ctx = np.asarray([round(10 * math.sin(2 * math.pi * i / 64) + level, 4) for i in range(CTX)], dtype=np.float32)
    q = m.forecast(ctx)
    preds = np.tile(q, (1, 1, 1))
    preds = np.nan_to_num(preds.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return preds.flatten().tolist()


before = expected(50.0)
after = expected(80.0)
assert before != after


def fmt(vals):
    return "[" + ", ".join(repr(v) for v in vals) + "]"


lines = open("check.yaml").read().splitlines()
out = []
for line in lines:
    if line.startswith("  before:") or line.startswith("  after:"):
        continue
    out.append(line)
    if line.startswith("  keys:"):
        pass
idx = out.index("  mutate:")
out.insert(idx, "  after: " + fmt(after))
out.insert(idx, "  before: " + fmt(before))
open("check.yaml", "w").write("\n".join(out) + "\n")
print("before[0:3]:", before[:3])
print("after[0:3]:", after[:3])
print("check.yaml updated with expected outputs")
