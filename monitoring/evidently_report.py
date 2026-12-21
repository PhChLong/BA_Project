"""Tạo báo cáo Evidently (HTML) từ feature mà run_monitoring.py đã xuất.

Evidently 0.7.23 không import được với pandas 3 của project, nên chạy trong venv riêng:
    python -m venv .venv-evidently
    .venv-evidently/Scripts/python -m pip install -r monitoring/requirements-evidently.txt
    .venv-evidently/Scripts/python monitoring/evidently_report.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

REPORTS: Path = Path(__file__).resolve().parent / "reports"
PSI_DRIFT: float = 0.2  #?: giữ bằng ngưỡng trong monitoring/drift.py


#@ Mỗi cặp file reference/current thành 1 file HTML
def main() -> None:
    for current_path in sorted((REPORTS / "features").glob("*_current.csv")):
        name: str = current_path.stem.removesuffix("_current")
        reference: pd.DataFrame = pd.read_csv(current_path.with_name(f"{name}_reference.csv"))
        current: pd.DataFrame = pd.read_csv(current_path)
        report: Report = Report([DataDriftPreset(num_method="psi", num_threshold=PSI_DRIFT)])
        report.run(current_data=current, reference_data=reference).save_html(str(REPORTS / f"evidently_{name}.html"))
        print(f"evidently_{name}.html")


if __name__ == "__main__":
    main()
