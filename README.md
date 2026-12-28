# Learner Behavior Segmentation

**Unit of analysis:** 1 row = 1 learner × 1 course presentation.
Key: `code_module` + `code_presentation` + `id_student`.

Data pipeline: see `docs/data_dictionary.md`, section 1.

## Data cleaning (Module 3)

```
python src/clean.py
```

- Input: `data/raw/merged_raw.csv` and the OULAD tables in `data/` (used to recompute `pct_on_time`).
- Output: `data/processed/clean.csv` (32,593 rows × 49 columns), `docs/cleaning_log.md`, `docs/figures/cleaning_before_after.png`.
- The script runs the Gate 3 checks itself and stops with an error if one fails. A second run gives an identical file (SHA-256 in the log).
- Decisions, row counts, before/after tables and the response to the EDA issue list: `docs/cleaning_log.md`.
- New flag columns: `docs/data_dictionary.md`, section 7.

## Deployment and monitoring (Modules 6, 7)

- Live dashboard: https://baproject-hust20261.streamlit.app/
- Live API (Swagger): https://learner-segmentation-api-is81.onrender.com/docs

Both run on free tiers and sleep when idle, so the first load can be slow.

```
pip install -r requirements.txt
uvicorn app.api:app --reload             # API, Swagger at http://localhost:8000/docs
streamlit run app/dashboard.py           # dashboard at http://localhost:8501
python -m monitoring.run_monitoring      # drift report in monitoring/reports/
python -m pytest
```

- Deployment steps, endpoints and limits: `docs/deployment.md`.
- Drift metrics, re-clustering triggers and results: `docs/monitoring.md`.
