import argparse
import json
import os
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("TARGET_BASE", "http://127.0.0.1:8090")
INFER_BODY = json.dumps({
    "id": "loadtest",
    "inputs": [
        {"name": "scaled", "datatype": "FP32", "shape": [1, 512], "data": [0.1] * 512},
        {"name": "missing", "datatype": "FP32", "shape": [1, 512], "data": [0.0] * 512},
        {"name": "time_mask", "datatype": "BOOL", "shape": [1, 1, 17, 17],
         "data": [(row >= col) if col < 16 else (row == 16 or col == 16)
                  for row in range(17) for col in range(17)]},
        {"name": "variate_mask", "datatype": "BOOL", "shape": [17, 1, 1, 1], "data": [True] * 17},
        {"name": "positions", "datatype": "INT64", "shape": [1, 17], "data": list(range(17))},
    ],
}).encode()
FORECAST_BODY = json.dumps({"entity_id": "series-sine"}).encode()


def one_request(endpoint):
    if endpoint == "infer":
        req = urllib.request.Request(
            BASE + "/v2/models/timestral-5m/infer", data=INFER_BODY,
            headers={"Content-Type": "application/json"}, method="POST")
    else:
        req = urllib.request.Request(
            BASE + "/forecast", data=FORECAST_BODY,
            headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            resp.read()
            return time.perf_counter() - t0, resp.status
    except urllib.error.HTTPError as e:
        return time.perf_counter() - t0, e.code
    except Exception:
        return time.perf_counter() - t0, 0


def run_phase(endpoint, concurrency, duration):
    latencies, errors, total = [], 0, 0
    status_counts = {}
    stop = time.perf_counter() + duration
    lock = threading.Lock()

    def worker():
        nonlocal errors, total
        while time.perf_counter() < stop:
            dt, status = one_request(endpoint)
            with lock:
                total += 1
                status_counts[status] = status_counts.get(status, 0) + 1
                if status == 200:
                    latencies.append(dt)
                else:
                    errors += 1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for _ in range(concurrency):
            pool.submit(worker)
    elapsed = time.perf_counter() - t0
    latencies.sort()

    def pct(p):
        return latencies[min(len(latencies) - 1, int(len(latencies) * p))] if latencies else None

    return {
        "endpoint": endpoint,
        "concurrency": concurrency,
        "duration_s": round(elapsed, 1),
        "requests": total,
        "errors": errors,
        "status_counts": status_counts,
        "rps": round(total / elapsed, 1),
        "p50_ms": round(pct(0.50) * 1000, 1) if latencies else None,
        "p95_ms": round(pct(0.95) * 1000, 1) if latencies else None,
        "p99_ms": round(pct(0.99) * 1000, 1) if latencies else None,
        "mean_ms": round(statistics.mean(latencies) * 1000, 1) if latencies else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    parser.add_argument("--duration", type=int, default=15)
    args = parser.parse_args()

    print("target:", BASE)
    results = []
    for endpoint in ("infer", "forecast"):
        for c in (1, 4, 8):
            r = run_phase(endpoint, c, args.duration)
            results.append(r)
            print(json.dumps(r), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
