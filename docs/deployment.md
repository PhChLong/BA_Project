# Deployment (Module 6)

| Component | Main file | Host | Live link |
|---|---|---|---|
| API (FastAPI) | `app/api.py` | Render free tier (`render.yaml`), or Hugging Face Spaces (`Dockerfile`, not built yet) | https://learner-segmentation-api-is81.onrender.com/docs |
| Dashboard (Streamlit) | `app/dashboard.py` | Streamlit Community Cloud | https://baproject-hust20261.streamlit.app/ |

Both use `app/service.py` to assign segments. The dashboard does not call the API over the network, so it keeps working when the API is asleep.

## Run locally

```
pip install -r requirements.txt
uvicorn app.api:app --reload          # http://localhost:8000/docs
streamlit run app/dashboard.py        # http://localhost:8501
python -m pytest
```

Run every command from the repository root.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Confirms that the model is loaded |
| `POST /predict` | Takes 11 raw activity fields, returns `cluster_id`, persona, recommendations, `fade_alert` and `segment_margin` |
| `GET /learners/{id_student}` | Segment of an existing learner, one item per course |
| `GET /personas` | Description, figures and recommendations of the 4 personas |

Input that is out of range, contradictory or has unknown field names returns 422. Swagger contains an example input.

- `fade_alert`: a secondary rule for cluster 1, which mixes successful learners with learners who drop out. It fires when `recency_frac > 0.3` or `activity_trend <= 0.05`. In the historical data, 99.0% of flagged learners failed or withdrew, and the rule finds 74.2% of such learners in cluster 1. The thresholds were chosen and measured on the same whole-course data, so these figures describe the past and are not early-warning accuracy.
- `segment_margin`: 1 − (distance to the nearest center / distance to the second-nearest center). A value near 0 means that the learner lies between 2 clusters.

## Deploy the API on Render

1. Sign in to render.com with GitHub, choose **New → Blueprint** and select this repository. Render reads `render.yaml`.
2. Choose the branch `master` and press **Apply**.
3. Check that `https://<service-name>.onrender.com/health` returns `"status": "ok"`.

## Deploy the dashboard on Streamlit Community Cloud

1. Sign in to share.streamlit.io with GitHub and choose **Create app** from this repository.
2. Branch `master`, main file `app/dashboard.py`. Under **Advanced settings** choose Python 3.13.
3. Streamlit uses `app/requirements.txt`, because that file sits next to the main file.

## Limits

- **Cold start:** the free tiers of Render and Streamlit put idle apps to sleep. Open both links a few minutes before a demo, and record a backup video.
- **The log is lost at restart:** the disk of the free tier is temporary. `logs/predictions.jsonl` (path set by the variable `PREDICTION_LOG`) disappears after each deployment or sleep. Keeping it needs an external database.
- **No authentication on the API:** suitable only for a demo with the anonymized OULAD data.
- **Learners in the middle of a course:** `recency_frac`, `activity_trend` and `n_missed_assessments` were trained on whole courses. Mid-course data can give the wrong segment. Early warning needs a separate model trained on data cut by week.
- **Changing the scikit-learn version:** `pipeline.joblib` was saved with 1.8.0. After a version change, rerun `src/train_model.py`.
