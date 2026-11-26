"""FastAPI service that scores single BETH-style events with the trained Isolation Forest."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from beth_anomaly.features import build_features
from beth_anomaly.train import MODEL_PATH, load_bundle


class EventIn(BaseModel):
    process_id: int
    thread_id: int
    parent_process_id: int
    user_id: int
    mount_namespace: int
    event_id: int
    args_num: int = Field(ge=0)
    return_value: int
    event_name: str = Field(min_length=1)


class ScoreOut(BaseModel):
    anomaly_score: float
    is_anomaly: bool
    threshold: float


def create_app(model_path: Path = MODEL_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        bundle: dict[str, Any] = load_bundle(model_path)
        app.state.model = bundle["model"]
        app.state.encoder = bundle["encoder"]
        app.state.threshold = float(bundle["threshold"])
        yield

    app = FastAPI(title="BETH log anomaly detection", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/score", response_model=ScoreOut)
    def score(event: EventIn, request: Request) -> ScoreOut:
        state = request.app.state
        X = build_features(pd.DataFrame([event.model_dump()]), state.encoder)
        anomaly_score = float(-state.model.score_samples(X)[0])
        return ScoreOut(
            anomaly_score=anomaly_score,
            is_anomaly=anomaly_score >= state.threshold,
            threshold=state.threshold,
        )

    return app


app = create_app()
