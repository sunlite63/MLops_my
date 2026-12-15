"""HTTP-инференс; загружается только лёгкое окружение serve."""

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field, FiniteFloat

from mlops_my.bundle import resolve_model_path
from mlops_my.runtime import create_session, load_metadata, predict_logits


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    model = resolve_model_path(Path(os.getenv("MODEL_PATH", "artifacts/export/current.json")))
    metadata = Path(os.getenv("MODEL_METADATA_PATH", str(model.with_suffix(".json"))))
    if metadata.resolve() != model.with_suffix(".json").resolve():
        raise ValueError("MODEL_METADATA_PATH должен указывать на metadata выбранной версии")
    app.state.metadata = load_metadata(model, metadata)
    app.state.session = create_session(model)
    app.state.api_key = os.getenv("MODEL_API_KEY", "").encode()
    app.state.deployment_label = os.getenv("DEPLOYMENT_LABEL", "local")
    yield


app = FastAPI(title="Synthetic classifier", version="2.0.0", lifespan=lifespan)


class Sample(BaseModel):
    # Размерность проверяется по входу ONNX в predict_logits, включая модели шире 1024.
    features: list[FiniteFloat] = Field(min_length=1)


@app.get("/health")
def health(request: Request) -> dict:
    metadata = request.app.state.metadata
    return {
        "status": "ok",
        "model_version": metadata["model_version"],
        "model_sha256": metadata["onnx_sha256"],
        "deployment_label": request.app.state.deployment_label,
    }


@app.post("/predict")
def predict(sample: Sample, request: Request, response: Response) -> dict:
    key = request.app.state.api_key
    if key and not compare_digest(request.headers.get("x-api-key", "").encode(), key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    try:
        logits = predict_logits(request.app.state.session, np.asarray([sample.features]))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    exp = np.exp(logits[0].astype(np.float64) - np.max(logits[0]))
    probabilities = (exp / exp.sum()).tolist()
    response.headers["X-Model-Version"] = request.app.state.metadata["model_version"]
    response.headers["X-Deployment-Label"] = request.app.state.deployment_label
    return {"class_id": int(logits.argmax(1)[0]), "probabilities": probabilities}
