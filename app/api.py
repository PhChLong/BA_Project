"""API that assigns learners to segments (Module 6).

Run from the repository root:  uvicorn app.api:app --reload      Swagger: http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.schemas import Health, LearnerActivity, LearnerSegment, Prediction
from app.service import KEYS, PredictionLogger, SegmentService, load_learners, row_to_activity

logger: logging.Logger = logging.getLogger("uvicorn.error")


#@ Load the model, personas and learner table once at server start-up
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.service = SegmentService()
    app.state.learners = load_learners()
    app.state.prediction_logger = PredictionLogger()
    yield


app: FastAPI = FastAPI(
    title="Learner Segmentation API",
    version="1.0.0",
    description=(
        "Assigns a learner to one of 4 personas from their learning activity. The model was trained on data from whole courses, "
        "so results for learners in the middle of a course are only indicative."
    ),
    lifespan=lifespan,
)


#@ The root page redirects to Swagger
@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


#@ Confirm that the model and data are loaded
@app.get("/health")
def health(request: Request) -> Health:
    return Health(
        status="ok",
        n_clusters=request.app.state.service.n_clusters,
        n_learners=len(request.app.state.learners),
    )


#@ Return all personas (description, figures, recommendations)
@app.get("/personas")
def personas(request: Request) -> dict[int, dict[str, Any]]:
    return request.app.state.service.personas


#@ Assign one new learner and log the request for monitoring
@app.post("/predict")
def predict(activity: LearnerActivity, request: Request) -> Prediction:
    payload: dict[str, Any] = activity.model_dump()
    result: dict[str, Any] = request.app.state.service.predict_one(payload)
    try:
        request.app.state.prediction_logger.write(payload, result)
    except OSError:  #?: the user must still get a result if the disk is read-only or full
        logger.exception("Could not write the prediction log")
    return Prediction(**result)


#@ Look up an existing learner; one id_student can take several courses, so the result is a list
@app.get("/learners/{id_student}")
def learner(id_student: int, request: Request) -> list[LearnerSegment]:
    table: pd.DataFrame = request.app.state.learners
    rows: pd.DataFrame = table[table["id_student"] == id_student]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"id_student {id_student} not found")
    segments: list[LearnerSegment] = []
    for _, row in rows.iterrows():
        prediction: dict[str, Any] = request.app.state.service.predict_one(row_to_activity(row))
        segments.append(LearnerSegment(**{key: row[key] for key in KEYS}, **prediction))
    return segments
