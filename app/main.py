import math
import os
import threading
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app import pg
from app.forecast import (
    CTX,
    INPUT_SPECS,
    OUTPUT_SPECS,
    QUANTILE_LEVELS,
    TimestralModel,
)

MODEL_NAME = os.environ.get("MODEL_NAME", "timestral-5m")
MODEL_PATH = os.environ.get("MODEL_PATH", "/data/model.onnx")
IMAGE_VERSION = os.environ.get("IMAGE_VERSION", "dev")
MODEL_REPO = os.environ.get("MODEL_REPO", "onnx-community/Timestral-5M-ONNX")
MAX_ROWS = 64

DB_HOST = os.environ.get("DB_HOST", "")
DB_PORT = int(os.environ.get("DB_PORT", "5432"))
DB_NAME = os.environ.get("DB_NAME", "features")
DB_USER = os.environ.get("DB_USER", "")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "")

state = {"model": None, "error": None}

DTYPES = {"FP32": np.float32, "BOOL": np.bool_, "INT64": np.int64}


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_load_model_loop, daemon=True).start()
    yield


app = FastAPI(title="timestral-inference", lifespan=lifespan)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": message})


def _model_or_404(model_name: str):
    if model_name != MODEL_NAME:
        return _error(404, f"model '{model_name}' not found")
    return None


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
        for dim, expected in zip(shape, spec["shape"]):
            if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
                raise ValueError(f"input '{name}': dimensions must be positive integers")
            if expected == "R":
                if r is None:
                    r = dim
                elif dim != r:
                    raise ValueError(f"input '{name}': inconsistent dynamic dimension R")
                concrete.append(dim)
            else:
                if dim != expected:
                    raise ValueError(f"input '{name}': expected dimension {expected}, got {dim}")
                concrete.append(expected)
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
    try:
        preds = state["model"].run(feeds)
    except Exception as exc:
        return _error(400, f"inference failed: {exc}")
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
        "feature_store_enabled": bool(DB_HOST),
        "protocol": "KServe Open Inference Protocol v2",
    }


class ForecastRequest(BaseModel):
    entity_id: str | None = None
    context: list[float | None] | None = None


def _fetch_context(entity_id: str) -> list[float]:
    try:
        rows = pg.query(
            DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME,
            "SELECT context FROM features WHERE entity_id = '" + entity_id.replace("'", "''") + "'",
        )
    except Exception as exc:
        raise ValueError(f"feature store unavailable: {exc}")
    if not rows:
        raise LookupError(f"entity_id '{entity_id}' not found in feature store")
    return [float(v) for v in rows[0][0].split(",")]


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
        if not DB_HOST:
            return _error(503, "feature store is not configured")
        try:
            context = _fetch_context(req.entity_id)
        except LookupError as exc:
            return _error(404, str(exc))
        except ValueError as exc:
            return _error(503, str(exc))
        if len(context) != CTX:
            return _error(503, f"stored context has length {len(context)}, expected {CTX}")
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
