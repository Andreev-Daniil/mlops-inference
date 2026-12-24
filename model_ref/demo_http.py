import json
import math
import subprocess
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8090"
EVIDENCE = {}


def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            out = json.loads(resp.read())
            return resp.status, out, round((time.perf_counter() - t0) * 1000, 1)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), round((time.perf_counter() - t0) * 1000, 1)


def psql(sql_file):
    with open(sql_file, "rb") as f:
        p = subprocess.run(
            ["kubectl", "exec", "-i", "-n", "hw2", "deploy/feature-db", "--",
             "psql", "-U", "inference", "-d", "features"],
            stdin=f, capture_output=True, text=True)
    return p.stdout.strip()


s, b, ms = req("GET", "/metadata")
EVIDENCE["metadata"] = {"status": s, "ms": ms, "body": b}
print("1. /metadata:", s, f"{ms}ms", json.dumps(b, ensure_ascii=False))

s, b, ms = req("GET", "/v2/models/timestral-5m")
EVIDENCE["model_metadata"] = {"status": s, "ms": ms, "body": b}
print("2. model signature:", s, f"{ms}ms", [(i["name"], i["datatype"], i["shape"]) for i in b["inputs"]])

infer_body = json.load(open("k8s/examples/infer.json"))
s, b, ms = req("POST", "/v2/models/timestral-5m/infer", infer_body)
out = b["outputs"][0]
EVIDENCE["infer"] = {"status": s, "ms": ms, "request": infer_body,
                     "output_shape": out["shape"], "output_sample": out["data"][:5],
                     "model_name": b.get("model_name"), "id": b.get("id")}
print("3. OIP infer:", s, f"{ms}ms", "shape", out["shape"], "sample", [round(v, 3) for v in out["data"][:5]])

t = [10 * math.sin(2 * math.pi * i / 64) + 50 for i in range(512)]
s, b, ms = req("POST", "/forecast", {"context": t})
truth = [10 * math.sin(2 * math.pi * i / 64) + 50 for i in range(512, 544)]
mae = sum(abs(a - c) for a, c in zip(b["median"], truth)) / 32
EVIDENCE["forecast_context"] = {"status": s, "ms": ms, "median_first8": b["median"][:8],
                                "truth_first8": truth[:8], "mae": round(mae, 3)}
print("4. forecast sine:", s, f"{ms}ms", "MAE", round(mae, 3), "median[:4]", [round(v, 2) for v in b["median"][:4]])

for entity in ("series-sine", "series-trend"):
    s, b, ms = req("POST", "/forecast", {"entity_id": entity})
    EVIDENCE["forecast_" + entity] = {"status": s, "ms": ms, "source": b["source"],
                                      "median_first5": [round(v, 2) for v in b["median"][:5]]}
    print(f"5. forecast {entity}:", s, f"{ms}ms", b["source"], [round(v, 2) for v in b["median"][:5]])

orig = [round(10 * math.sin(2 * math.pi * i / 64) + 50, 4) for i in range(512)]
shifted = [round(v + 30, 4) for v in orig]
with open("model_ref/demo_restore.sql", "w") as f:
    f.write("UPDATE features SET context='" + ",".join(map(str, orig)) + "' WHERE entity_id='series-sine';")
with open("model_ref/demo_shift.sql", "w") as f:
    f.write("UPDATE features SET context='" + ",".join(map(str, shifted)) + "' WHERE entity_id='series-sine';")

s, b, ms = req("POST", "/forecast", {"entity_id": "series-sine"})
before = b["median"]
print("6. DB shift demo:", psql("model_ref/demo_shift.sql"))
s, b, ms = req("POST", "/forecast", {"entity_id": "series-sine"})
after = b["median"]
shift = sum(after[i] - before[i] for i in range(32)) / 32
print("   before median[:3]:", [round(v, 2) for v in before[:3]])
print("   after  median[:3]:", [round(v, 2) for v in after[:3]])
print("   mean shift:", round(shift, 2))
print("   restore:", psql("model_ref/demo_restore.sql"))
EVIDENCE["db_shift"] = {"before_first3": [round(v, 2) for v in before[:3]],
                        "after_first3": [round(v, 2) for v in after[:3]],
                        "mean_shift": round(shift, 2)}

bad_cases = [
    ("missing input", {"inputs": infer_body["inputs"][:-1]}),
    ("wrong datatype", {"inputs": [dict(i, datatype="FP64") if i["name"] == "scaled" else i for i in infer_body["inputs"]]}),
    ("NaN in data", {"inputs": [dict(i, data=[float("nan")] + i["data"][1:]) if i["name"] == "scaled" else i for i in infer_body["inputs"]]}),
]
EVIDENCE["fuzz_samples"] = []
for name, body in bad_cases:
    s, b, ms = req("POST", "/v2/models/timestral-5m/infer", body)
    EVIDENCE["fuzz_samples"].append({"case": name, "status": s, "error": b.get("error", "")[:120]})
    print("7. fuzz", name, "->", s, b.get("error", "")[:80])

with open("model_ref/demo_evidence.json", "w") as f:
    json.dump(EVIDENCE, f, indent=2, ensure_ascii=False)
print("evidence saved")
