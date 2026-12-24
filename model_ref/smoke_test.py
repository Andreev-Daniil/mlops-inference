import time

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

model = onnx.load("model_ref/model.onnx")
print("opset:", model.opset_import[0].version)
print("inputs:")
for i in model.graph.input:
    print(" ", i.name, i.type.tensor_type.elem_type,
          [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim])
print("outputs:")
for o in model.graph.output:
    print(" ", o.name, o.type.tensor_type.elem_type,
          [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim])

sess = ReferenceEvaluator(model)
R = 2
rng = np.random.default_rng(0)
feeds = {
    "scaled": rng.normal(size=(R, 512)).astype(np.float32),
    "missing": np.zeros((R, 512), dtype=np.float32),
    "time_mask": np.ones((R, 1, 17, 17), dtype=bool),
    "variate_mask": np.broadcast_to(np.eye(R, dtype=bool), (17, 1, R, R)).copy(),
    "positions": np.tile(np.arange(17, dtype=np.int64), (R, 1)),
}
t0 = time.perf_counter()
out = sess.run(None, feeds)
dt = time.perf_counter() - t0
print(f"first run: {dt:.2f}s, output shapes: {[o.shape for o in out]}")

t0 = time.perf_counter()
out = sess.run(None, feeds)
dt = time.perf_counter() - t0
print(f"second run: {dt:.2f}s")
print("preds sample:", out[0][0, 0, :5])
