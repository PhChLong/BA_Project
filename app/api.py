"""API gán learner vào segment (Module 6).

Chạy từ thư mục gốc repo:  uvicorn app.api:app --reload      Swagger: http://localhost:8000/docs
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


#@ Load model, persona và bảng learner một lần khi server khởi động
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
        "Gán learner vào 1 trong 4 persona theo hoạt động học tập. Model được train trên dữ liệu của cả khóa, "
        "nên kết quả cho learner đang học dở chỉ mang tính tham khảo."
    ),
    lifespan=lifespan,
)


#@ Trang gốc chuyển sang Swagger
@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/docs")


#@ Kiểm tra server đã load xong model và dữ liệu
@app.get("/health")
def health(request: Request) -> Health:
    return Health(
        status="ok",
        n_clusters=request.app.state.service.n_clusters,
        n_learners=len(request.app.state.learners),
    )


#@ Trả về toàn bộ persona (mô tả, số liệu, khuyến nghị)
@app.get("/personas")
def personas(request: Request) -> dict[int, dict[str, Any]]:
    return request.app.state.service.personas


#@ Gán segment cho 1 learner mới và ghi log cho monitoring
@app.post("/predict")
def predict(activity: LearnerActivity, request: Request) -> Prediction:
    payload: dict[str, Any] = activity.model_dump()
    result: dict[str, Any] = request.app.state.service.predict_one(payload)
    try:
        request.app.state.prediction_logger.write(payload, result)
    except OSError:  #?: ổ đĩa chỉ đọc hoặc đầy thì vẫn phải trả kết quả cho người dùng
        logger.exception("Không ghi được log dự đoán")
    return Prediction(**result)


#@ Tra segment của learner có sẵn; 1 id_student có thể học nhiều khóa nên trả về danh sách
@app.get("/learners/{id_student}")
def learner(id_student: int, request: Request) -> list[LearnerSegment]:
    table: pd.DataFrame = request.app.state.learners
    rows: pd.DataFrame = table[table["id_student"] == id_student]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy id_student {id_student}")
    segments: list[LearnerSegment] = []
    for _, row in rows.iterrows():
        prediction: dict[str, Any] = request.app.state.service.predict_one(row_to_activity(row))
        segments.append(LearnerSegment(**{key: row[key] for key in KEYS}, **prediction))
    return segments
