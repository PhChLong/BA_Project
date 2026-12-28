"""So sánh 3 cấu hình cho report: profile từng cụm, độ bền khi đổi seed synthetic và khi gặp môn mới.

Chạy từ thư mục gốc repo:
    python src/compare_configs.py
    python src/compare_configs.py --synthetic seed1.csv seed2.csv   # thêm phép thử đổi seed

Tạo file seed (cần data/interim/base_learner.csv từ src/build_base.py):
    python src/generate_synthetic.py --seed 1 --out seed1.csv --report seed1.md --params-out seed1.json
Phép thử so các file với nhau, file đầu tiên là gốc.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from features import FeatureBuilder

ROOT: Path = Path(__file__).resolve().parent.parent
OUT: Path = ROOT / "docs" / "experiments"
KEYS: list[str] = ["code_module", "code_presentation", "id_student"]
SEED: int = 42
#?: chỉ khác nhau ở scaler; robust là model đang deploy
CONFIGS: dict[str, type] = {"robust": RobustScaler, "standard": StandardScaler, "minmax": MinMaxScaler}


#@ Pipeline của 1 cấu hình, chưa fit
def build(config: str) -> Pipeline:
    #! giữ n_init=50: MinMax với n_init=10 đôi khi kẹt nghiệm kém và ra cách chia khác hẳn
    kmeans: KMeans = KMeans(4, n_init=50, random_state=SEED)
    return Pipeline([("features", FeatureBuilder()), ("scaler", CONFIGS[config]()), ("kmeans", kmeans)])


#@ Median hành vi và kết quả học tập của từng cụm
def profile(config: str, data: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    forum: pd.Series = data["forum_posts"] + data["forum_replies"]
    columns: list[str] = ["active_days", "total_clicks", "video_completion_rate", "n_missed_assessments", "pct_on_time"]
    table: pd.DataFrame = data.groupby(labels)[columns].median()
    table.insert(0, "size_pct", pd.Series(labels).value_counts(normalize=True) * 100)
    table["forum_poster_pct"] = (forum > 0).groupby(labels).mean() * 100
    table["fail_withdrawn_pct"] = data["final_result"].isin(["Fail", "Withdrawn"]).groupby(labels).mean() * 100
    table = table.sort_values("fail_withdrawn_pct").round(2)
    table.insert(0, "config", config)
    return table.rename_axis("cluster_id").reset_index()


#@ Bỏ từng môn khỏi tập train rồi gán nhãn cho môn đó; so với model train đủ môn
def unseen_module(config: str, data: pd.DataFrame, labels: np.ndarray) -> dict[str, float]:
    module: pd.Series = data["code_module"]
    scores: dict[str, float] = {}
    for name in sorted(module.unique()):
        held: np.ndarray = (module == name).to_numpy()
        scores[name] = adjusted_rand_score(labels[held], build(config).fit(data[~held]).predict(data[held]))
    return scores


#@ Train lại trên dữ liệu synthetic sinh bằng seed khác; trả về ARI và % learner đổi nhóm (thấp nhất / cao nhất)
def synthetic_seed(config: str, draws: list[pd.DataFrame]) -> dict[str, float]:
    model: Pipeline = build(config).fit(draws[0])
    base: np.ndarray = model.predict(draws[0])
    refit: list[float] = [adjusted_rand_score(base, build(config).fit(draw).predict(draw)) for draw in draws[1:]]
    #?: đếm learner đổi nhóm bằng cùng 1 model, để số thứ tự cụm không bị hoán đổi
    moved: list[float] = [float((model.predict(draw) != base).mean() * 100) for draw in draws[1:]]
    return {"seed_refit_ari_min": min(refit), "seed_moved_pct_max": max(moved)}


#@ Chạy 3 cấu hình, ghi config_profiles.csv và config_robustness.csv
def main(synthetic: list[Path]) -> None:
    data: pd.DataFrame = pd.read_csv(ROOT / "data" / "processed" / "clean.csv")
    order: pd.MultiIndex = pd.MultiIndex.from_frame(data[KEYS])
    draws: list[pd.DataFrame] = [pd.read_csv(path).set_index(KEYS).loc[order].reset_index() for path in synthetic]
    profiles: list[pd.DataFrame] = []
    robustness: list[dict[str, float | str]] = []
    for config in CONFIGS:
        labels: np.ndarray = build(config).fit(data).predict(data)
        profiles.append(profile(config, data, labels))
        modules: dict[str, float] = unseen_module(config, data, labels)
        row: dict[str, float | str] = {"config": config} | {f"unseen_{name}": score for name, score in modules.items()}
        robustness.append(row | (synthetic_seed(config, draws) if len(draws) > 1 else {}))
    pd.concat(profiles).to_csv(OUT / "config_profiles.csv", index=False)
    pd.DataFrame(robustness).round(3).to_csv(OUT / "config_robustness.csv", index=False)
    print(pd.concat(profiles).to_string(index=False))
    print(pd.DataFrame(robustness).round(3).to_string(index=False))


if __name__ == "__main__":
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, nargs="*", default=[])
    main(parser.parse_args().synthetic)
