import json
import math
import os
import time
import urllib.error
import urllib.request

BASE = os.environ.get("TARGET_BASE", "http://127.0.0.1:8091")


def req(method, path, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait_ready():
    for _ in range(60):
        s, _b = req("GET", "/v2/health/ready")
        if s == 200:
            return
        time.sleep(1)
    raise SystemExit("service never became ready")


def feeds(r=2):
    return {
        "inputs": [
            {"name": "scaled", "datatype": "FP32", "shape": [r, 512], "data": [0.1] * (r * 512)},
            {"name": "missing", "datatype": "FP32", "shape": [r, 512], "data": [0.0] * (r * 512)},
            {"name": "time_mask", "datatype": "BOOL", "shape": [r, 1, 17, 17], "data": [True] * (r * 289)},
            {"name": "variate_mask", "datatype": "BOOL", "shape": [17, 1, r, r],
             "data": [i % (r + 1) == 0 for i in range(17 * r * r)]},
            {"name": "positions", "datatype": "INT64", "shape": [r, 17], "data": list(range(17)) * r},
        ]
    }


wait_ready()
checks = []


def check(name, status, body, expect):
    ok = status == expect
    checks.append(ok)
    print(("PASS" if ok else "FAIL"), name, "->", status, ("" if ok else body))


s, b = req("GET", "/v2/health/live"); check("live", s, b, 200)
s, b = req("GET", "/v2"); check("server metadata", s, b, 200)
s, b = req("GET", "/v2/models/timestral-5m"); check("model metadata", s, b, 200)
assert b["inputs"][0]["name"] == "scaled"
s, b = req("GET", "/v2/models/timestral-5m/ready"); check("model ready", s, b, 200)
s, b = req("GET", "/v2/models/nope"); check("unknown model 404", s, b, 404)
s, b = req("GET", "/v2/models/nope/ready"); check("unknown model ready 404", s, b, 404)
s, b = req("GET", "/metadata"); check("hw2 metadata", s, b, 200)

s, b = req("POST", "/v2/models/timestral-5m/infer", feeds(2))
check("infer R=2", s, b, 200)
if s == 200:
    assert b["outputs"][0]["shape"] == [2, 32, 21], b["outputs"][0]["shape"]
    assert len(b["outputs"][0]["data"]) == 2 * 32 * 21
s, b = req("POST", "/v2/models/timestral-5m/infer", feeds(1))
check("infer R=1", s, b, 200)
s, b = req("POST", "/v2/models/timestral-5m/infer", feeds(2) | {"id": "req-42"})
check("infer with id", s, b, 200)
if s == 200:
    assert b.get("id") == "req-42"

bad = []
f = feeds(); f["inputs"] = f["inputs"][:-1]; bad.append(("missing input", f))
f = feeds(); f["inputs"][0]["datatype"] = "FP64"; bad.append(("wrong datatype", f))
f = feeds(); f["inputs"][0]["shape"] = [2, 511]; bad.append(("wrong fixed dim", f))
f = feeds(); f["inputs"][0]["data"] = [0.1] * 10; bad.append(("data length mismatch", f))
f = feeds(); f["inputs"][0]["data"][0] = "abc"; bad.append(("non-numeric data", f))
f = feeds(); f["inputs"][0]["data"][0] = float("nan"); bad.append(("NaN data", f))
f = feeds(); f["inputs"][1]["shape"] = [3, 512]; f["inputs"][1]["data"] = [0.0] * (3 * 512); bad.append(("inconsistent R", f))
f = feeds(); f["inputs"].append({"name": "extra", "datatype": "FP32", "shape": [1], "data": [0]}); bad.append(("unknown input", f))
f = feeds(); f["inputs"].append(dict(f["inputs"][0])); bad.append(("duplicate input", f))
f = feeds(); f["inputs"] = []; bad.append(("empty inputs", f))
f = feeds(); f["inputs"][4]["data"] = [1.5] * 34; bad.append(("non-int INT64", f))
f = feeds(); f["inputs"][2]["data"] = [2] * 289; bad.append(("bad BOOL values", f))
f = feeds(); f["inputs"][0]["shape"] = [2, -512]; bad.append(("negative dim", f))
f = feeds(65); bad.append(("R over limit", f))
for name, body in bad:
    s, b = req("POST", "/v2/models/timestral-5m/infer", body)
    check(name + " 400", s, b, 400)
s, b = req("POST", "/v2/models/timestral-5m/infer", raw=b"{not json")
check("invalid JSON 400", s, b, 400)
s, b = req("POST", "/v2/models/nope/infer", feeds())
check("infer unknown model 404", s, b, 404)

t = [10 * math.sin(2 * math.pi * i / 64) + 50 for i in range(512)]
s, b = req("POST", "/forecast", {"context": t})
check("forecast context", s, b, 200)
if s == 200:
    med = b["median"]
    truth = [10 * math.sin(2 * math.pi * i / 64) + 50 for i in range(512, 544)]
    mae = sum(abs(a - c) for a, c in zip(med, truth)) / 32
    print("  forecast sine MAE:", round(mae, 3))
    assert mae < 2.0
s, b = req("POST", "/forecast", {"context": [1.0] * 10})
check("forecast wrong length 400", s, b, 400)
s, b = req("POST", "/forecast", {})
check("forecast empty 422", s, b, 422)
s, b = req("GET", "/metadata")
db_enabled = b.get("feature_store_enabled", False)
s, b = req("POST", "/forecast", {"entity_id": "x"})
check("forecast unknown entity (404 with db / 503 without)", s, b, 404 if db_enabled else 503)

print(f"\n{sum(checks)}/{len(checks)} passed")
raise SystemExit(0 if all(checks) else 1)
