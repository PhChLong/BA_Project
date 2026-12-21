# Kết quả monitoring

Tạo bởi `python -m monitoring.run_monitoring`. Định nghĩa ngưỡng: `docs/monitoring.md`.

| Kịch bản | Số learner | Kết luận | Feature drift | PSI lớn nhất | Cụm đổi nhiều nhất (điểm %) | Silhouette (ref → batch) | Dịch tâm cụm |
|---|---:|---|---:|---:|---:|---:|---:|
| Đối chứng: mẫu ngẫu nhiên, không drift | 5,000 | **ok** | 0/9 | 0.004 | 0.84 | 0.4222 → 0.4269 | 0.024 |
| Cohort mới 2014J so với các đợt trước | 11,260 | **investigate** | 0/9 | 0.096 | 9.69 | 0.4318 → 0.412 | 0.11 |
| Drift cố ý: giảm hoạt động, nộp muộn | 5,000 | **recluster** | 6/9 | 4.070 | 9.00 | 0.4222 → 0.4062 | 0.4162 |

## Tỷ lệ segment theo đợt học (model đang deploy)

| Đợt | C0 | C1 | C2 | C3 |
|---|---:|---:|---:|---:|
| 2013B | 8.16% | 51.77% | 19.00% | 21.07% |
| 2013J | 10.38% | 58.82% | 13.32% | 17.48% |
| 2014B | 12.34% | 59.96% | 15.31% | 12.39% |
| 2014J | 11.67% | 67.42% | 7.47% | 13.45% |
