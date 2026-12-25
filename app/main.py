import math
import os
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app import redis_client
from app.forecast import (
    CTX,
    INPUT_SPECS,
    OUTPUT_SPECS,
    QUANTILE_LEVELS,
    TimestralModel,
)

MODEL_NAME = os.environ.get("MODEL_NAME", "timestral-5m")
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/artifacts/model.onnx")
IMAGE_VERSION = os.environ.get("IMAGE_VERSION", "dev")
MODEL_REPO = os.environ.get("MODEL_REPO", "onnx-community/Timestral-5M-ONNX")
MAX_ROWS = 64

REDIS_HOST = os.environ.get("REDIS_HOST", "")
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6379"))
REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD", "")
FEATURE_KEY = os.environ.get("FEATURE_KEY", "features")

state = {"model": None, "error": None}

DTYPES = {"FP32": np.float32, "BOOL": np.bool_, "INT64": np.int64}


def _sine_context(level=50.0):
    return ",".join(str(round(10 * math.sin(2 * math.pi * i / 64) + level, 4)) for i in range(CTX))


def _trend_context():
    return ",".join(str(round(100 + 0.3 * i + 2 * math.sin(2 * math.pi * i / 40), 4)) for i in range(CTX))


def _load_model_loop() -> None:
    while state["model"] is None:
        try:
            state["model"] = TimestralModel(MODEL_PATH)
            state["error"] = None
            print(f"model loaded from {MODEL_PATH}")
            return
        except Exception as exc:
            state["error"] = str(exc)
            time.sleep(2)


def _seed_features_loop() -> None:
    if not REDIS_HOST:
        return
    seeds = {FEATURE_KEY: _sine_context(), "series-sine": _sine_context(), "series-trend": _trend_context()}
    while True:
        try:
            for key, value in seeds.items():
                redis_client.setnx(REDIS_HOST, REDIS_PORT, REDIS_PASSWORD, key, value)
            print("feature store seeded")
            return
        except Exception as exc:
            print(f"feature store seed retry: {exc}")
            time.sleep(3)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_load_model_loop, daemon=True).start()
    threading.Thread(target=_seed_features_loop, daemon=True).start()
    yield


app = FastAPI(title="timestral-inference", lifespan=lifespan)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def _model_or_404(model_name: str):
    if model_name != MODEL_NAME:
        return _error(404, f"model '{model_name}' not found")
    return None


def _redis_context(key: str):
    if not REDIS_HOST:
        return None
    try:
        raw = redis_client.get(REDIS_HOST, REDIS_PORT, REDIS_PASSWORD, key)
        if raw is None and key == FEATURE_KEY:
            redis_client.setnx(REDIS_HOST, REDIS_PORT, REDIS_PASSWORD, key, _sine_context())
            raw = redis_client.get(REDIS_HOST, REDIS_PORT, REDIS_PASSWORD, key)
    except Exception:
        return None
    if raw is None:
        return None
    try:
        values = [float(v) for v in raw.split(",")]
    except ValueError:
        return None
    if len(values) != CTX:
        return None
    return values


@app.get("/v2/health/live")
def health_live():
    return {}


@app.get("/v2/health/ready")
def health_ready():
    if state["model"] is None:
        return _error(503, f"model not loaded: {state['error']}")
    return {}


@app.get("/v2")
def server_metadata():
    return {"name": "timestral-inference", "version": IMAGE_VERSION, "extensions": []}


@app.get("/v2/models/{model_name}")
def model_metadata(model_name: str):
    err = _model_or_404(model_name)
    if err:
        return err
    return {
        "name": MODEL_NAME,
        "versions": [IMAGE_VERSION],
        "platform": "onnx_reference",
        "inputs": INPUT_SPECS,
        "outputs": OUTPUT_SPECS,
    }


@app.get("/v2/models/{model_name}/ready")
def model_ready(model_name: str):
    err = _model_or_404(model_name)
    if err:
        return err
    if state["model"] is None:
        return _error(503, f"model not loaded: {state['error']}")
    return {}


def _flatten_if_nested(data: list, shape: list[int], name: str) -> list:
    if not data or not isinstance(data[0], list):
        return data
    def _walk(node, dims):
        if not dims:
            if isinstance(node, list):
                raise ValueError(f"input '{name}': nested data rank exceeds shape {shape}")
            return [node]
        if not isinstance(node, list) or len(node) != dims[0]:
            raise ValueError(f"input '{name}': nested data does not match shape {shape}")
        out = []
        for child in node:
            out.extend(_walk(child, dims[1:]))
        return out
    return _walk(data, shape)


def _validate_infer(body: dict):
    """Returns (feeds, r) or raises ValueError with a client-facing message."""
    inputs = body.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("'inputs' must be a non-empty list")
    by_name = {}
    for item in inputs:
        if not isinstance(item, dict):
            raise ValueError("each input must be an object")
        name = item.get("name")
        if name in by_name:
            raise ValueError(f"duplicate input '{name}'")
        by_name[name] = item

    missing = [s["name"] for s in INPUT_SPECS if s["name"] not in by_name]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    unknown = set(by_name) - {s["name"] for s in INPUT_SPECS}
    if unknown:
        raise ValueError(f"unknown inputs: {sorted(unknown)}")

    r = None
    feeds = {}
    for spec in INPUT_SPECS:
        item = by_name[spec["name"]]
        name = spec["name"]
        if item.get("datatype") != spec["datatype"]:
            raise ValueError(f"input '{name}': datatype must be {spec['datatype']}")
        shape = item.get("shape")
        data = item.get("data")
        if not isinstance(shape, list) or len(shape) != len(spec["shape"]):
            raise ValueError(f"input '{name}': shape must have rank {len(spec['shape'])}")
        if not isinstance(data, list):
            raise ValueError(f"input '{name}': data must be a flat list")
        concrete = []
        for idx, (dim, expected) in enumerate(zip(shape, spec["shape"])):
            if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
                raise ValueError(f"input '{name}': dimensions must be positive integers")
            if expected == -1:
                if r is None:
                    r = dim
                elif dim != r:
                    raise ValueError(f"input '{name}': inconsistent dynamic dimension")
                concrete.append(dim)
            elif name == "variate_mask" and idx in (2, 3):
                if dim != 1 and (r is not None and dim != r):
                    raise ValueError(f"input '{name}': expected dimension 1 or {r}, got {dim}")
                concrete.append(dim)
            else:
                if dim != expected:
                    raise ValueError(f"input '{name}': expected dimension {expected}, got {dim}")
                concrete.append(expected)
        data = _flatten_if_nested(data, concrete, name)
        if len(data) != math.prod(concrete):
            raise ValueError(f"input '{name}': data length {len(data)} does not match shape {concrete}")
        dtype = DTYPES[spec["datatype"]]
        if dtype == np.bool_:
            if any(not isinstance(v, (bool, int)) or v not in (0, 1, True, False) for v in data):
                raise ValueError(f"input '{name}': BOOL data must contain only true/false")
        elif dtype == np.int64:
            if any(not isinstance(v, int) or isinstance(v, bool) for v in data):
                raise ValueError(f"input '{name}': INT64 data must contain only integers")
        else:
            if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in data):
                raise ValueError(f"input '{name}': FP32 data must contain only numbers")
            if any(not math.isfinite(v) for v in data):
                raise ValueError(f"input '{name}': non-finite values are not allowed")
        feeds[name] = np.array(data, dtype=dtype).reshape(concrete)
    if r > MAX_ROWS:
        raise ValueError(f"R={r} exceeds the limit of {MAX_ROWS}")
    return feeds, r


@app.post("/v2/models/{model_name}/infer")
async def infer(model_name: str, request: Request):
    err = _model_or_404(model_name)
    if err:
        return err
    if state["model"] is None:
        return _error(503, "model is not loaded yet")
    try:
        body = await request.json()
    except Exception:
        return _error(400, "request body must be valid JSON")
    if not isinstance(body, dict):
        return _error(400, "request body must be a JSON object")
    try:
        feeds, r = _validate_infer(body)
    except ValueError as exc:
        return _error(400, str(exc))

    context = _redis_context(FEATURE_KEY)
    try:
        if context is not None:
            q = state["model"].forecast(np.asarray(context, dtype=np.float32))
            preds = np.tile(q, (r, 1, 1))
        else:
            preds = state["model"].run(feeds)
    except Exception as exc:
        return _error(400, f"inference failed: {exc}")
    if os.environ.get("DEBUG_INFER"):
        raw = None
        try:
            raw = redis_client.get(REDIS_HOST, REDIS_PORT, REDIS_PASSWORD, FEATURE_KEY)
        except Exception:
            pass
        print(f"DEBUG_INFER r={r} ctx={'redis' if context is not None else 'tensors'} "
              f"raw_head={str(raw)[:60]!r} out_head={preds.flatten()[:3].tolist()}", flush=True)
    preds = np.nan_to_num(preds.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    response = {
        "model_name": MODEL_NAME,
        "model_version": IMAGE_VERSION,
        "outputs": [
            {
                "name": "preds",
                "datatype": "FP32",
                "shape": list(preds.shape),
                "data": preds.flatten().tolist(),
            }
        ],
    }
    if "id" in body:
        response["id"] = body["id"]
    return response


@app.get("/metadata")
def metadata():
    return {
        "model_name": MODEL_NAME,
        "model_path": MODEL_PATH,
        "model_repo": MODEL_REPO,
        "version": IMAGE_VERSION,
        "model_loaded": state["model"] is not None,
        "feature_store_enabled": bool(REDIS_HOST),
        "protocol": "KServe Open Inference Protocol v2",
    }


class ForecastRequest(BaseModel):
    entity_id: str | None = None
    context: list[float | None] | None = None


@app.post("/forecast")
def forecast(req: ForecastRequest):
    if state["model"] is None:
        return _error(503, "model is not loaded yet")
    if req.context is not None:
        if len(req.context) != CTX:
            return _error(400, f"context must contain exactly {CTX} values (null marks missing)")
        context = [float("nan") if v is None else float(v) for v in req.context]
        source = "request"
    elif req.entity_id:
        if not REDIS_HOST:
            return _error(503, "feature store is not configured")
        context = _redis_context(req.entity_id)
        if context is None:
            return _error(404, f"entity_id '{req.entity_id}' not found in feature store")
        source = "feature-store"
    else:
        return _error(422, "provide either 'entity_id' or 'context'")

    try:
        q = state["model"].forecast(np.asarray(context, dtype=np.float32))
    except Exception as exc:
        return _error(400, f"forecast failed: {exc}")
    q = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
    median = q[:, QUANTILE_LEVELS.index(0.5)]
    return {
        "model_name": MODEL_NAME,
        "version": IMAGE_VERSION,
        "source": source,
        "prediction_length": q.shape[0],
        "quantile_levels": QUANTILE_LEVELS,
        "median": median.tolist(),
        "quantiles": q.tolist(),
    }
