# Monitoring (Module 7)

```
python -m monitoring.run_monitoring                               # simulated batches
python -m monitoring.run_monitoring --log logs/predictions.jsonl  # plus real API requests
python -m monitoring.sensitivity                                  # false alarms by batch size
```

Output: `monitoring/reports/summary.md`, the JSON files read by the Monitoring page of the dashboard, and the Evidently reports `monitoring/reports/evidently_*.html`.

## Batches

| Batch | Reference | Purpose |
|---|---|---|
| `control` | The remaining data | Random sample of 5,000 rows without drift. Checks that the system raises no false alarm |
| `cohort_2014J` | 2013B, 2013J, 2014B | The latest cohort plays the role of data that arrives after deployment |
| `synthetic_drift` | The remaining data | Same sample as `control`, but with less activity, an earlier stop and late submissions. Checks that the triggers fire |
| `api_log` | All training data | Real requests, only with `--log`. Needs at least 1,000 requests |

The deployed model was also trained on 2014J. The batch `cohort_2014J` therefore uses a copy of the model refitted on the earlier cohorts only, with clusters renumbered to match the personas. This copy is used for evaluation only and never overwrites `models/pipeline.joblib`.

## Measures

- **PSI** per feature, with bin edges at the deciles of the reference. Zero has its own bin, because several features contain many zeros.
- **KS** is reported for information only: with thousands of rows the p-value is small even when the difference is negligible.
- **Segment size**: difference in percentage points from the reference.
- **Center shift**: distance moved by a cluster center, divided by the distance to the nearest other center.
- **Silhouette** on a fixed sample of 5,000 rows.

## Re-clustering rules

| Rule | Threshold | Action |
|---|---:|---|
| Share of features with PSI > 0.2 | > 30% | Retrain |
| Change in the size of any segment | > 10 points | Retrain |
| Drop in silhouette | > 0.1 | Retrain |
| Change in the size of any segment (early warning) | > 5 points | Review |
| PSI of any feature | > 0.2 | Review |
| Shift of any cluster center | > 0.25 | Review |

The early warning at 5 points was added after 2014J changed by 9.69 points, just below the limit of 10, without any alert.

## Sensitivity of the triggers

Measured on random batches of the training data, without the silhouette rule (120 batches per size, reproducible with `python -m monitoring.sensitivity`):

| Rows in the batch | False alarms without drift |
|---:|---:|
| 200 | 20% |
| 300 | 11% |
| 500 | 1% |
| 1,000 | 0% |
| 2,000 | 0% |

The system therefore draws no conclusion from fewer than 1,000 rows. The triggers detect only large drift: in batches of 2,000 rows, no rule fires when 30% of the learners get worse, and a rule always fires at 50%.

## Results

- **Control: stable.** No rule fires.
- **2014J: review.** With decile PSI no feature drifts (largest value 0.096), but cluster 1 grows from 58.1% to 67.8% and cluster 2 shrinks from 14.9% to 7.1%. The mix of modules explains only about 2 of these almost 10 points. The mean number of assessments due is also lower in 2014J (5.4 against 6.6–9.4 in earlier cohorts), a suspected cause that still needs checking. No retraining is needed yet.
- **Deliberate drift: retrain.** 6 of 9 features drift. The silhouette barely drops (0.422 → 0.406), so monitoring the silhouette alone would miss this drift.

## When a trigger fires

1. Check the input data first: a pipeline error or a change in the mix of modules also causes drift.
2. If the drift is real, rerun `src/train_model.py` and `src/evaluate_model.py` on data that includes the new cohort.
3. Do not refit `RobustScaler` on the new cohort alone. The evaluation shows that doing so on 2014 lowers the ARI to 0.44, against 0.94 with the old scaler.
4. Review the personas before deployment, because cluster numbers can change after retraining.

## Evidently reports

Evidently 0.7.23 cannot be imported with the project's pandas 3, so it runs in its own venv. The commands are at the top of `monitoring/evidently_report.py`. The triggers do not depend on Evidently. Its PSI differs slightly, because it uses other bins and only a sample of 5,000 rows. There is one notable difference: for 2014J, Evidently marks `pct_on_time` as drifted (PSI 0.271), while decile bins give 0.087. This is a further reason to review the batch. The share of drifted features is then 1/9, still below the limit of 30%.
