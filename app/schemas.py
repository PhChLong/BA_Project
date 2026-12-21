"""Schema vào/ra của API (Module 6). Tên trường khớp models/feature_list.json."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LearnerActivity(BaseModel):
    """Hoạt động thô của 1 learner trong 1 course presentation."""

    model_config = ConfigDict(
        extra="forbid",  #?: gõ sai tên trường thì báo 422, không âm thầm bỏ qua
        json_schema_extra={
            "example": {
                "active_days": 40,
                "total_clicks": 934,
                "last_activity_date": 253,
                "module_presentation_length": 268,
                "days_to_first_activity_since_open": 4,
                "clicks_second_half": 224,
                "video_completion_rate": 0.43,
                "forum_posts": 0,
                "forum_replies": 0,
                "n_missed_assessments": 0,
                "pct_on_time": 100,
            }
        },
    )

    active_days: int = Field(ge=0, description="Số ngày có hoạt động trên VLE")
    total_clicks: int = Field(ge=0, description="Tổng số click")
    last_activity_date: float | None = Field(
        default=None, ge=-60, description="Ngày hoạt động cuối, tính từ ngày khai giảng (âm = trước khai giảng)"
    )
    module_presentation_length: int = Field(gt=0, le=400, description="Độ dài khóa học (ngày)")
    days_to_first_activity_since_open: float | None = Field(
        default=None, ge=0, le=600, description="Số ngày từ khi mở lớp đến hoạt động đầu tiên"
    )
    clicks_second_half: int = Field(ge=0, description="Số click ở nửa sau khóa")
    video_completion_rate: float = Field(ge=0, le=1, description="Tỷ lệ xem hết video (0-1)")
    forum_posts: int = Field(ge=0, le=500, description="Số bài đăng forum")
    forum_replies: int = Field(ge=0, le=500, description="Số lượt trả lời forum")
    n_missed_assessments: int = Field(ge=0, le=50, description="Số bài đã đến hạn mà không nộp")
    pct_on_time: float | None = Field(
        default=None, ge=0, le=100, description="% bài nộp đúng hạn; để trống nếu chưa nộp bài nào"
    )

    #@ Kiểm tra các trường có mâu thuẫn nhau không; các luật này đúng với toàn bộ clean.csv
    @model_validator(mode="after")
    def check_consistency(self) -> LearnerActivity:
        if self.clicks_second_half > self.total_clicks:
            raise ValueError("clicks_second_half không được lớn hơn total_clicks")
        if self.active_days > self.module_presentation_length + 30:  #?: VLE mở trước khai giảng khoảng 25 ngày
            raise ValueError("active_days vượt quá độ dài khóa học")
        if self.total_clicks < self.active_days:
            raise ValueError("total_clicks không được nhỏ hơn active_days (mỗi ngày active có ít nhất 1 click)")
        if self.active_days == 0 and self.total_clicks > 0:
            raise ValueError("active_days = 0 thì total_clicks phải bằng 0")
        if self.active_days > 0 and self.last_activity_date is None:
            raise ValueError("cần last_activity_date khi active_days > 0")
        if self.last_activity_date is not None and self.last_activity_date > self.module_presentation_length:
            raise ValueError("last_activity_date vượt quá độ dài khóa học")
        return self


class Recommendations(BaseModel):
    content: str
    pacing: str
    support: str


class Prediction(BaseModel):
    cluster_id: int
    persona_name: str
    persona_name_vi: str
    risk_level: str
    recommendations: Recommendations
    fade_alert: bool = Field(description="Chỉ dùng cho cụm 1: learner có dấu hiệu ngừng hoạt động")
    segment_margin: float = Field(description="0 = nằm ngay ranh giới 2 cụm, gần 1 = nằm sát tâm cụm")


class LearnerSegment(Prediction):
    code_module: str
    code_presentation: str
    id_student: int


class Health(BaseModel):
    status: str
    n_clusters: int
    n_learners: int
