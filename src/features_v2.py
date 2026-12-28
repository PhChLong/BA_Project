"""Feature thử nghiệm: thay số bài bỏ lỡ bằng tỷ lệ trên số bài đến hạn. Model đang deploy không dùng file này."""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import FEATURE_NAMES, RAW_COLUMNS, FeatureBuilder

RAW_COLUMNS_V2: list[str] = RAW_COLUMNS + ["n_due"]
FEATURE_NAMES_V2: list[str] = ["missed_ratio" if name == "n_missed_assessments" else name for name in FEATURE_NAMES]


class FeatureBuilderV2(FeatureBuilder):
    """FeatureBuilder gốc, chỉ đổi `n_missed_assessments` thành `missed_ratio`."""

    #@ Tỷ lệ bài bỏ lỡ; 0 nếu chưa có bài nào đến hạn
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out: pd.DataFrame = super().transform(X)
        due: pd.Series = pd.to_numeric(X["n_due"], errors="coerce").fillna(0)
        ratio: pd.Series = out["n_missed_assessments"] / due.where(due > 0)
        out["n_missed_assessments"] = ratio.fillna(0).clip(0, 1)
        return out.rename(columns={"n_missed_assessments": "missed_ratio"})[FEATURE_NAMES_V2]

    #@ Tên cột sau transform
    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        return np.array(FEATURE_NAMES_V2)
