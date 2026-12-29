"""Input and output schemas of the API (Module 6). Field names match models/feature_list.json."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LearnerActivity(BaseModel):
    """Raw activity of one learner in one course presentation."""

    model_config = ConfigDict(
        extra="forbid",  #?: a misspelled field returns 422 instead of being silently ignored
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

    active_days: int = Field(ge=0, description="Number of days with activity on the VLE")
    total_clicks: int = Field(ge=0, description="Total clicks")
    last_activity_date: float | None = Field(
        default=None, ge=-60, description="Day of the last activity, counted from the course start (negative = before the start)"
    )
    module_presentation_length: int = Field(gt=0, le=400, description="Course length (days)")
    days_to_first_activity_since_open: float | None = Field(
        default=None, ge=0, le=600, description="Days from the opening of the learning site to the first activity"
    )
    clicks_second_half: int = Field(ge=0, description="Clicks in the second half of the course")
    video_completion_rate: float = Field(ge=0, le=1, description="Video completion rate (0-1)")
    forum_posts: int = Field(ge=0, le=500, description="Forum posts")
    forum_replies: int = Field(ge=0, le=500, description="Forum replies")
    n_missed_assessments: int = Field(ge=0, le=50, description="Assessments due but not submitted")
    pct_on_time: float | None = Field(
        default=None, ge=0, le=100, description="% of submissions made on time; leave empty if nothing was submitted"
    )

    #@ Check that the fields do not contradict each other; every row of clean.csv satisfies these rules
    @model_validator(mode="after")
    def check_consistency(self) -> LearnerActivity:
        if self.clicks_second_half > self.total_clicks:
            raise ValueError("clicks_second_half cannot exceed total_clicks")
        if self.active_days > self.module_presentation_length + 30:  #?: the VLE opens about 25 days before the course starts
            raise ValueError("active_days exceeds the course length")
        if self.total_clicks < self.active_days:
            raise ValueError("total_clicks cannot be lower than active_days (each active day has at least 1 click)")
        if self.active_days == 0 and self.total_clicks > 0:
            raise ValueError("total_clicks must be 0 when active_days = 0")
        if self.active_days > 0 and self.last_activity_date is None:
            raise ValueError("last_activity_date is required when active_days > 0")
        if self.last_activity_date is not None and self.last_activity_date > self.module_presentation_length:
            raise ValueError("last_activity_date exceeds the course length")
        return self


class Recommendations(BaseModel):
    content: str
    pacing: str
    support: str


class Prediction(BaseModel):
    cluster_id: int
    persona_name: str
    risk_level: str
    recommendations: Recommendations
    fade_alert: bool = Field(description="Cluster 1 only: the learner shows signs of stopping")
    segment_margin: float = Field(description="0 = on the border between 2 clusters, near 1 = close to the cluster center")


class LearnerSegment(Prediction):
    code_module: str
    code_presentation: str
    id_student: int


class Health(BaseModel):
    status: str
    n_clusters: int
    n_learners: int
