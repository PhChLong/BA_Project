"""Feature engineering (Module 4): turns raw learner activity columns into clustering features.

`FeatureBuilder` is a scikit-learn transformer so it can sit inside a Pipeline
(FeatureBuilder -> RobustScaler -> KMeans). The API in Module 6 can then send raw
activity values and get a cluster back, with no feature logic duplicated.

final_result and avg_score are NOT used here (see docs/features.md).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Raw columns the builder needs (all exist in data/processed/clean.csv).
RAW_COLUMNS = [
    "active_days", "total_clicks", "last_activity_date", "module_presentation_length",
    "days_to_first_activity_since_open", "clicks_second_half", "video_completion_rate",
    "forum_posts", "forum_replies", "n_missed_assessments", "pct_on_time",
]

# Engineered features, in the order they reach the scaler and the model.
FEATURE_NAMES = [
    "log_active_days",        # Frequency
    "log_clicks_per_day",     # Engagement intensity
    "recency_frac",           # Recency
    "first_activity_delay",   # Onset
    "activity_trend",         # Time pattern
    "video_completion_rate",  # Engagement intensity (content)
    "log_forum_activity",     # Social participation
    "n_missed_assessments",   # Performance behaviour
    "pct_on_time",            # Timeliness
]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw activity columns -> FEATURE_NAMES.

    `fit` learns only one number: the maximum first-activity delay, used to fill learners
    who never became active (so the value stays the same at predict time).
    """

    def fit(self, X, y=None):
        delay = np.log1p(pd.to_numeric(X["days_to_first_activity_since_open"], errors="coerce"))
        self.delay_fill_ = float(delay.max())
        self.feature_names_in_ = list(RAW_COLUMNS)
        return self

    def transform(self, X):
        X = X[RAW_COLUMNS].apply(pd.to_numeric, errors="coerce")
        length = X["module_presentation_length"]
        out = pd.DataFrame(index=X.index)

        active_days = X["active_days"].fillna(0)
        total_clicks = X["total_clicks"].fillna(0)
        never_active = active_days == 0

        out["log_active_days"] = np.log1p(active_days)
        out["log_clicks_per_day"] = np.log1p(total_clicks / active_days.where(~never_active, 1))
        # days between the last activity and the end of the course, as a share of course length;
        # a learner who never clicked is treated as maximally "silent" (1.0)
        recency = (length - X["last_activity_date"]) / length
        out["recency_frac"] = recency.clip(0, 1).where(~never_active, 1.0).fillna(1.0)
        out["first_activity_delay"] = np.log1p(X["days_to_first_activity_since_open"]).fillna(self.delay_fill_)
        out["activity_trend"] = (X["clicks_second_half"] / total_clicks.where(total_clicks > 0, np.nan)).fillna(0)
        out["video_completion_rate"] = X["video_completion_rate"].fillna(0)
        out["log_forum_activity"] = np.log1p(X["forum_posts"].fillna(0) + X["forum_replies"].fillna(0))
        out["n_missed_assessments"] = X["n_missed_assessments"].fillna(0)
        # no TMA/CMA submission at all -> nothing was on time -> 0
        out["pct_on_time"] = X["pct_on_time"].fillna(0) / 100.0
        return out[FEATURE_NAMES]

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)
