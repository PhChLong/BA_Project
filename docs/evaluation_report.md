# Báo cáo Đánh giá Mô hình & Định nghĩa Persona (Module 5)

**Role:** ML Engineer – Evaluation · **Artifact đánh giá:** `models/pipeline.joblib` (`FeatureBuilder → RobustScaler → KMeans(k=4, n_init=20, random_state=42)`) · **Dữ liệu:** `data/processed/clean.csv` (32,593 dòng = learner × course presentation, 28,785 `id_student` duy nhất).

**Tái lập:** chạy `python src/evaluate_model.py` (tạo toàn bộ bảng `notebooks/02_ML_Evaluation/outputs/*.csv`, 9 hình `docs/figures/evaluation/*.png` và `models/persona_mapping.json`), sau đó chạy `notebooks/02_ML_Evaluation/ML_Evaluation.ipynb`.

---

## 0. Xác minh bàn giao từ ML Modeling (Gate 4)

| Kiểm tra | Kết quả | Chi tiết |
|---|---|---|
| Đủ 3 thuật toán so sánh (K-Means, Hierarchical, DBSCAN) | **PASS** | Có trong `docs/model_comparison.md`; đã kiểm tra lại công bằng trên cùng mẫu 6,000 |
| Elbow + Silhouette + `k = 2..10` | **PASS** | Đã tính lại độc lập kèm Davies-Bouldin, Calinski-Harabasz và Gap Statistic |
| Pipeline serialize & load lại khớp nhãn | **PASS** | Khớp **32,593 / 32,593** dòng với `cluster_labels.csv`; sai số `FeatureBuilder` tối đa `0.00e+00` (`delay_fill_ = 5.568345`) |
| Không leak `final_result` / `avg_score` | **PASS** | Không xuất hiện trong `raw_input_columns` (11) hay `engineered_features` (9) |
| Có reference data | **PASS** | `data/processed/train_features.csv` (9 feature đã engineer, chưa scale) |
| Ghi chú kỹ thuật cần lưu ý | **NOTE** | (1) `pipeline.joblib` pickle bằng `scikit-learn 1.8.0` với module `features.FeatureBuilder` → cần giữ `src/` trong `sys.path` khi load ở M6. (2) Cột `sizes_pct` trong `docs/model_comparison.md` thực chất in số lượng (count). (3) `train_model.py` dùng `n_init=10` khi sweep và `n_init=20` khi fit cuối (cùng cho `inertia = 73,966.088`). |

### Chẩn đoán phân bố phương sai sau `RobustScaler`

| Feature | Q25 | Median | Q75 | IQR | `scale_` | % phương sai sau scale | % giá trị = 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `n_missed_assessments` | 0.00 | 0.00 | 2.00 | 2.00 | 2.00 | **29.11%** | 60.40% |
| `log_clicks_per_day` | 2.34 | 2.77 | 3.18 | 0.84 | 0.84 | **21.23%** | 10.32% |
| `log_forum_activity` | 0.00 | 0.00 | 0.00 | **0.00** | **1.00** | **14.74%** | **78.77%** |
| `first_activity_delay` | 0.69 | 1.79 | 2.83 | 2.14 | 2.14 | 9.01% | 21.93% |
| `log_active_days` | 2.48 | 3.71 | 4.45 | 1.97 | 1.97 | 8.99% | 10.32% |
| `video_completion_rate` | 0.30 | 0.52 | 0.71 | 0.41 | 0.41 | 6.40% | 10.90% |
| `activity_trend` | 0.00 | 0.25 | 0.44 | 0.44 | 0.44 | 4.38% | 36.85% |
| `recency_frac` | 0.04 | 0.13 | 0.81 | 0.77 | 0.77 | 3.74% | 6.08% |
| `pct_on_time` | 0.00 | 0.55 | 1.00 | 1.00 | 1.00 | 2.40% | 28.30% |

Ba biến đầu chiếm **65.08%** tổng phương sai trong không gian K-Means (riêng `log_forum_activity` có `IQR = 0` nên sklearn fallback giữ `scale_ = 1.0`). Điều này giải thích trực tiếp cấu trúc 4 cụm và vấn đề nhảy bậc khi refit ở Mục B.

---

## A. Kiểm định chất lượng cluster

### A.1 Silhouette độc lập (toàn bộ 32,593 dòng & từng cụm, `k = 4`)

- **Silhouette chính xác toàn tập:** **`0.4230`**
- **Silhouette mẫu 10,000 (5 lần lặp):** trung bình `0.4236 ± 0.0035`; với `seed = 42` ra `0.4274` (khớp `0.427` trong báo cáo Modeling).
- **Davies-Bouldin (full):** `0.8368` · **Calinski-Harabasz (full):** `22,359.86`.

| Cụm | Số lượng | Tỷ lệ (%) | Silhouette mean | Silhouette median | Std | Q25 | Q75 | % điểm âm (số dòng) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,577 | 10.97% | **0.8023** | 0.9084 | 0.2284 | 0.9084 | 0.9084 | **0.00%** (0) |
| 1 | 19,898 | 61.05% | 0.3697 | 0.4021 | 0.1043 | 0.3440 | 0.4362 | 1.11% (220) |
| 2 | 4,104 | 12.59% | 0.3512 | 0.4143 | 0.1849 | 0.2215 | 0.5117 | **6.21%** (255) |
| 3 | 5,014 | 15.38% | 0.4229 | 0.4739 | 0.1427 | 0.3335 | 0.5382 | **0.00%** (0) |

Cả 4 cụm đều có chất lượng tách khá rõ; tổng tỷ lệ điểm có silhouette âm chỉ 475 / 32,593 (1.46%), tập trung ở biên giữa cụm 1 và cụm 2.

### A.2 Xác nhận số cụm tối ưu (`k = 2..10`)

| k | Inertia | Giảm inertia (%) | Silhouette (10k) | Davies-Bouldin | Calinski-Harabasz | Gap ± s_k (`n=6,000, B=15`) | Cụm lớn nhất (%) | Cụm nhỏ nhất (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 152,368.1 | — | 0.4143 | 1.3190 | 15,795.4 | 0.5673 ± 0.0031 | 74.49% | 25.51% |
| 3 | 102,983.7 | 32.41% | **0.4859** | **0.7834** | 19,498.6 | 0.8010 ± 0.0067 | 75.39% | 11.34% |
| **4** | **73,966.1** | **28.18%** | **0.4274** | **0.8368** | **22,359.9** | **1.0046 ± 0.0046** | **61.05%** | **10.97%** |
| 5 | 62,017.7 | 16.15% | 0.3504 | 1.1009 | 21,569.8 | **1.0755 ± 0.0042** | 39.76% | 10.37% |
| 6 | 56,325.0 | 9.18% | 0.3423 | 1.1468 | 19,658.0 | 1.0788 ± 0.0053 | 39.20% | 7.54% |
| 7 | 51,899.8 | 7.86% | 0.3509 | 1.1006 | 18,241.0 | 1.1040 ± 0.0033 | 39.04% | 1.51% |
| 8 | 48,225.0 | 7.08% | 0.2926 | 1.2380 | 17,180.8 | 1.1189 ± 0.0024 | 22.49% | 1.57% |
| 9 | 45,605.9 | 5.43% | 0.2953 | 1.2546 | 16,129.9 | 1.1438 ± 0.0052 | 21.04% | 1.57% |
| 10 | 43,338.9 | 4.97% | 0.2702 | 1.3434 | 15,276.6 | 1.1611 ± 0.0052 | 20.42% | 1.47% |

![Optimal k validation](figures/evaluation/01_k_selection_gap_stat.png)
![Silhouette diagrams k=3,4,5](figures/evaluation/02_silhouette_plot_k4.png)

**So sánh `k = 3`, `4`, `5` và kết luận:**
- **`k = 3`** thắng về Silhouette (`0.4859`) và DB (`0.7834`), nhưng dồn **75.39%** vào 1 cụm duy nhất — quá thô cho persona.
- **`k = 4`** đạt **Calinski-Harabasz cao nhất (`22,359.9`)**, điểm khuỷu tay Elbow rõ (mức giảm inertia rớt từ `28.18%` ở k=3→4 xuống `16.15%` ở k=4→5), cụm nhỏ nhất `10.97%`, và Silhouette/DB đứng thứ 2.
- **`k = 5`** được **Gap Statistic (quy tắc 1-SE)** chọn vì `Gap(5) = 1.0755 >= Gap(6) - s_6 = 1.0735`, đồng thời tách cụm 1 (61.05%) thành 2 nhóm nghiệp vụ có ý nghĩa: **39.76%** học ổn định (`82.3%` Pass+Distinction, median 67 ngày active) và **24.21%** rời sớm (`70.7%` Withdrawn + `22.1%` Fail = `92.8%`, median 15 ngày active). Đổi lại, Silhouette giảm xuống `0.3504` và cụm rời sớm mới chỉ có silhouette trung bình `0.13`.
- **Kết luận chọn `k`:** **Chấp nhận `k = 4`** (theo đúng artifact bàn giao) nhờ sự cân bằng tốt nhất giữa độ chặt hình học (CH max, Elbow, Silhouette `0.4230`) và độ gọn khi triển khai/báo cáo; đồng thời **ghi nhận đề xuất nâng cấp lên `k = 5` (hoặc đổi scaler)** trong phần phản hồi Modeling để giải quyết tính hỗn tạp của cụm 1.

### A.3 So sánh 3 thuật toán trên cùng mẫu 6,000 dòng

*(Kiểm tra lại công bằng vì báo cáo Modeling so K-Means trên 32,593 dòng với Hierarchical trên 6,000 dòng.)*

| Mô hình | Số cụm | Noise (%) | Silhouette | DB | CH (6k) | Min / Max cluster (%) | ARI vs K-Means full |
|---|---:|---:|---:|---:|---:|---:|---:|
| K-Means (k=4, fit full, eval 6k) | 4 | 0.00% | 0.4271 | 0.8299 | **4,174.3** | 11.03 / 60.73 | 1.0000 |
| K-Means (k=4, fit 6k) | 4 | 0.00% | 0.4276 | 0.8292 | **4,174.5** | 11.05 / 60.75 | 0.9954 |
| Hierarchical Ward (k=4) | 4 | 0.00% | 0.4066 | 0.8369 | 3,726.1 | 8.97 / 61.37 | **0.8377** |
| Hierarchical Average (k=4) | 4 | 0.00% | 0.4590 | 0.7447 | 2,350.5 | 1.47 / 78.38 | 0.4960 |
| Hierarchical Complete (k=4) | 4 | 0.00% | 0.2301 | 1.3661 | 2,044.9 | 9.07 / 44.58 | 0.4414 |
| DBSCAN (`eps=0.888, ms=30`) | 3 | 16.20% | 0.5355 | 0.3528 | 1,813.3 | 0.68 / 88.68 | 0.3743 |

K-Means (`k = 4`) vượt trội về CH, cân bằng kích thước cụm, **có sẵn `predict()` cho learner mới**, và khớp cao với Hierarchical Ward (`ARI = 0.8377`), trong khi Average và DBSCAN gom >78–88% vào 1 cụm.

---

## B. Kiểm tra độ ổn định (Stability) & Độ nhạy

### B.1 Resampling (Subsample 80% & Bootstrap OOB, 30 lần mỗi loại) và Đa seed

| Thử nghiệm | ARI (mean ± std / min) | NMI (mean ± std / min) | Ghi chú |
|---|---:|---:|---|
| Subsample 80% (refit full pipeline × 30) | **0.9978 ± 0.0008** (min 0.9957) | **0.9946 ± 0.0018** (min 0.9906) | Cực kỳ ổn định |
| Bootstrap 100% — đánh giá OOB (× 30) | **0.9961 ± 0.0017** (min 0.9918) | **0.9914 ± 0.0034** (min 0.9831) | Cực kỳ ổn định |
| Đa seed (`n_init=20`, 21 seeds vs seed=42) | **0.9998** (min 0.9995) | — | Dịch centroid L2 tối đa: **`0.0036`** |
| Đa seed (`n_init=10`, 10 seeds vs seed=42) | **0.9997** (min 0.9995) | — | Dịch centroid L2 tối đa: **`0.0040`** |

**Jaccard từng cụm** (sau khớp Hungarian; ngưỡng Hennig 2007: `≥ 0.85` = rất ổn định):
- C0: `0.9981` (subsample) / `0.9971` (bootstrap OOB)
- C1: `0.9988` / `0.9979`
- C2: `0.9975` / `0.9942` (thấp nhất nhẹ ở min `0.9844`, vẫn rất ổn định)
- C3: `0.9986` / `0.9982`

![Resampling and seed stability](figures/evaluation/03_stability_bootstrap_seeds.png)

### B.2 Ổn định theo cohort (thời gian) — phát hiện quan trọng

| Kịch bản | `n_train` | `n_eval` | ARI (refit **own** scaler) | ARI (refit **fixed** scaler) | ARI (train → eval vs full) | Silhouette (train model trên eval) |
|---|---:|---:|---:|---:|---:|---:|
| Train 2013 → Eval 2014 | 13,529 | 19,064 | **0.4395** (khớp 71.87%) | **0.9401** | **0.9699** | 0.4854 |
| Train 2013+2014B → Eval 2014J | 21,333 | 11,260 | **0.8973** (khớp 95.99%) | **0.9338** | **0.9872** | 0.4173 |

**Giải thích nguyên nhân `ARI = 0.4395` khi refit độc lập trên 2014:**
- Khi dùng **cùng mô hình 2013** để `predict` trên 2014, nhãn khớp tới **`ARI = 0.9699`** so với mô hình train trên toàn bộ dữ liệu — nghĩa là mô hình đang deploy **khái quát hóa tốt** sang năm 2014.
- Tuy nhiên, nếu **refit lại cả `RobustScaler`** trên riêng cohort 2014, `Q75` của hai biến rời rạc nhiều số 0 bị nhảy bậc:
  - `n_missed_assessments`: `Q75` giảm từ `2.0` (2013) → `1.0` (2014) ⇒ `scale_` giảm một nửa (phương sai tăng **4 lần**).
  - `log_forum_activity`: `Q75` giảm từ `0.693` (2013) → `0.0` (2014) ⇒ `IQR = 0`, fallback `scale_ = 1.0` (tỷ lệ `1.44×`, giảm trọng số forum).
  - Hệ quả: K-Means bỏ việc tách cụm forum và thay bằng tách `n_missed_assessments` thành 2 bậc. Khi giữ nguyên scaler 2013 rồi refit K-Means trên 2014, `ARI` quay lại **`0.9401`**.

**Tỷ lệ cụm theo đợt học (baseline drift cho M7):**

| Cohort | C0 (%) | C1 (%) | C2 (%) | C3 (%) |
|---|---:|---:|---:|---:|
| 2013B (n=4,684) | 8.16% | 51.77% | 19.00% | 21.07% |
| 2013J (n=8,845) | 10.38% | 58.82% | 13.32% | 17.48% |
| 2014B (n=7,804) | 12.34% | 59.96% | 15.31% | 12.39% |
| 2014J (n=11,260) | 11.67% | 67.42% | 7.47% | 13.45% |

*(Lưu ý: `2013B` chỉ có 3 môn BBB/DDD/FFF; môn `CCC` với 4,434 lượt học chỉ mở từ `2014B` — thay đổi cơ cấu môn góp phần tạo dịch chuyển tỷ lệ cụm theo thời gian.)*

### B.3 Kiểm tra độ nhạy (Sensitivity)

| Kịch bản | Số dòng giữ lại | ARI vs model gốc | Khớp nhãn (%) | Silhouette (10k) |
|---|---:|---:|---:|---:|
| Bỏ `is_bot_like = 1` (163 dòng) | 32,430 | **0.9976** | 99.92% | 0.4289 |
| Bỏ `video_completion_rate_imputed` (1,338 dòng) | 31,255 | **0.9973** | 99.91% | 0.4312 |
| Bỏ mọi dòng có cờ cleaning (`any_flag = 1`, 2,775 dòng) | 29,818 | **0.9961** | 99.87% | 0.4325 |
| Bỏ 189 dòng click sau unregister (`active > 0` & `delay` NaN) | 32,404 | **0.9984** | 99.95% | 0.4258 |
| *Chẩn đoán:* thay `RobustScaler` bằng `StandardScaler` (`k=4`) | 32,593 | **0.5296** | 78.47% | 0.3363 |

Kết quả khẳng định dữ liệu bot/impute không làm lệch cụm, nhưng mô hình **rất nhạy với lựa chọn scaler**.

![Cohort stability and sensitivity](figures/evaluation/04_cohort_and_sensitivity.png)

### B.4 Phản hồi cho ML Modeling & MLOps (đề xuất nếu cải tiến vòng sau)

1. **Thay `RobustScaler` bằng `StandardScaler` (hoặc cap/Quantile) cho các biến rời rạc nhiều số 0:** `RobustScaler` gây nhảy bậc IQR (`2.0 → 1.0`) và fallback `IQR = 0 → 1.0`, khiến refit trên cohort mới không ổn định. Với `StandardScaler` (`k = 4`), phân tách `final_result` sạch hơn rõ rệt (cụm 1 giảm từ 61.0% xuống 42.9% với chỉ 5.4% Withdrawn; cụm at-risk tăng lên 30.5% gồm 98.9% Fail+Withdrawn).
2. **Cân nhắc `k = 5`:** tách rõ nhóm `Quiet Early-Withdrawers` (24.2%, 92.8% Fail+Withdrawn) ra khỏi `Quiet Passers` (39.8%, 82.3% Pass+Distinction).
3. **Chuẩn hóa `pct_on_time` trong từng `code_module`** (theo gợi ý DA, ε² = 0.33–0.42) và cân nhắc dùng `n_missed_assessments` theo tỷ lệ hoặc tách nhóm đã `unregister` khi xây feature.
4. **Cập nhật nhỏ `docs/model_comparison.md`:** sửa tên cột `sizes_pct` → `sizes_count`, bổ sung bảng hyperparameter đầy đủ và lý do chọn K-Means.
5. **Quy tắc re-clustering ở M7:** tuyệt đối không tự động refit `RobustScaler` trên một cohort mới mà chưa kiểm tra nhảy bậc `Q75/IQR`.

---

## C. Profiling cluster

### C.1 Bảng chỉ số gốc (median) theo cụm & Kruskal–Wallis ε²

| Chỉ số | Toàn tập | C0 (11.0%) | C1 (61.0%) | C2 (12.6%) | C3 (15.4%) | ε² |
|---|---:|---:|---:|---:|---:|---:|
| `active_days` | 40.0 | **0.0** | 45.0 | 10.0 | **117.0** | 0.529 |
| `total_clicks` | 602.0 | **0.0** | 694.0 | 137.0 | **2,357.0** | 0.504 |
| `clicks_per_active_day` | 15.0 | **0.0** | 16.3 | 12.4 | **20.8** | 0.328 |
| `login_per_week` | 2.02 | **0.00** | 2.32 | 0.42 | **4.92** | 0.530 |
| `video_completion_rate` | 0.52 | **0.00** | 0.56 | 0.32 | **0.71** | 0.400 |
| `days_to_first_activity_since_open` | 3.0 | 11.0* | 3.0 | **8.0** | **1.0** | 0.050 |
| `recency_frac` | 0.13 | **1.00** | 0.10 | **0.75** | **0.03** | 0.451 |
| `activity_trend` (nửa sau) | 0.25 | **0.00** | 0.33 | **0.00** | **0.39** | 0.313 |
| `forum_total` (posts + replies) | 0.0 | 0.0 | 0.0 | 0.0 | **12.0** | **0.761** |
| `n_submitted` / `n_due` | 5 / 6 | 0 / 0 | 5 / 6 | 1 / 11 | 9 / 11 | 0.404 / 0.333 |
| `n_missed_assessments` | 0.0 | 0.0 | 0.0 | **8.0** | 0.0 | 0.445 |
| `pct_on_time` (raw, có nộp) | 80.0 | 100.0* | 77.8 | **60.0** | **90.9** | 0.013 |
| `avg_score` (có điểm) | 76.3 | 65.0* | 75.8 | **67.0** | **81.5** | 0.063 |
| `engagement_score` (DA, 0–100) | 50.1 | **12.9** | 52.9 | 28.3 | **82.5** | 0.589 |
| `studied_credits` | 60.0 | **90.0** | 60.0 | 60.0 | 60.0 | 0.019 |

*\*Lưu ý C0: 88.9% thiếu `days_to_first_activity_since_open`, **98.9%** chưa nộp bài (`avg_score` chỉ tính trên n = 38 dòng). Trong `FeatureBuilder`, giá trị thiếu của `pct_on_time` được điền `0`.*

![Z-score heatmap](figures/evaluation/05_profile_zscore_heatmap.png)
![Radar chart](figures/evaluation/06_profile_radar.png)

### C.2 Cross-tab kết quả học tập, môn học & nhân khẩu học

| Cụm | Số lượng | Distinction (%) | Pass (%) | Fail (%) | Withdrawn (%) | **Fail + Withdrawn (%)** |
|---:|---:|---:|---:|---:|---:|---:|
| **0** | 3,577 | 0.00% | 0.14% | 3.55% | **96.31%** | **99.86%** |
| **1** | 19,898 | 9.92% | 45.95% | 14.15% | 29.97% | **44.13%** |
| **2** | 4,104 | 0.07% | 1.17% | **89.55%** | 9.21% | **98.76%** |
| **3** | 5,014 | **20.88%** | **63.10%** | 8.66% | 7.36% | **16.02%** |

- **Liên hệ theo Cramér's V:** `final_result` (`0.4748`), `code_module` (`0.1316`), `code_presentation` (`0.0921`). Các biến nhân khẩu học đều rất yếu (`imd_band` `0.0785`, `highest_education` `0.0684`, `prev_attempts` `0.0673`, `age_band` `0.0591`, `gender` `0.0350`, `disability` `0.0219`, `device_type` `0.0000`) → cụm phân tách theo **hành vi**, không thiên lệch theo nhân khẩu học.
- `dominant_login_period` có `V = 0.5090` nhưng **chỉ vì nhãn `none` (0 login) trùng với C0**; sau khi loại `none` và `Unknown`, `V` giảm xuống **`0.0187`**.
- **Phân rã nội bộ Cụm 1 (19,898 dòng):** gồm 9,144 Pass (46.0%, median 66 active days, score 77.5), 1,974 Distinction (9.9%, 82 active days, score 88.9), **5,964 Withdrawn (30.0%, 16 active days, `activity_trend = 0.00`, `recency_frac = 0.79`, `n_missed = 1` vì `n_due` cắt khi rút)**, và 2,816 Fail (14.2%, 39 active days, score 65.1).

![Outcomes and modules](figures/evaluation/07_crosstab_outcomes_module.png)
![Demographics](figures/evaluation/08_crosstab_demographics.png)

### C.3 Trực quan hóa 2D (PCA & t-SNE)

PCA 2D giải thích `73.0%` phương sai (`PC1 = 45.1%`, `PC2 = 27.9%`); các dải sọc song song ở C2 phản ánh tính rời rạc của `n_missed_assessments`. Trên t-SNE 2D (5,999 mẫu phân tầng do làm tròn tỷ lệ từng cụm), có thể thấy rõ hai vùng con bên trong cụm C1 (trên-trái: `Withdrawn`, dưới-phải: `Pass`/`Distinction`).

![PCA and t-SNE](figures/evaluation/09_clusters_2d_pca_tsne.png)

---

## D. Định nghĩa Persona & Khuyến nghị sơ bộ

File chuẩn cho MLOps API/dashboard: **`models/persona_mapping.json`** (khóa `"0"`–`"3"` khớp `cluster_id`, đã pass toàn bộ assert Gate 5).

| ID | Persona | Quy mô | Rủi ro | Ưu tiên can thiệp | Tóm tắt khuyến nghị (Content / Pacing / Support) |
|---:|---|---:|---|---|---|
| **0** | **Inactive Early Dropouts**<br>*(Bỏ học sớm / Không kích hoạt)* | 3,577<br>(10.97%) | **Critical**<br>(99.86% F+W) | Onboarding trước/đầu khóa | **Content:** walkthrough 5 phút + micro-activity tuần đầu. **Pacing:** cảnh báo quá tải tín chỉ (median 90 vs 60) + checklist tuần 1 nhẹ. **Support:** nhắc tự động ngày 3 & ngày 7 nếu 0 login; tư vấn giảm tín chỉ/bảo lưu. |
| **1** | **Quiet Mainstream Learners**<br>*(Phổ thông ít tương tác diễn đàn)* | 19,898<br>(61.05%) | **Moderate**<br>(44.13% F+W) | Giám sát tín hiệu giảm nhịp | **Content:** học liệu tự học có cấu trúc, tóm tắt ngắn, checkpoint không ép đăng forum. **Pacing:** thanh tiến độ tuần + nhắc nhẹ trước hạn 48h. **Support:** áp dụng rule phụ trong cụm — chỉ leo thang hỗ trợ khi click tụt mạnh sau tuần 1–3 hoặc `recency_frac` tăng / `activity_trend → 0`. |
| **2** | **Disengaged Assessment-Missers**<br>*(Hụt hơi / Bỏ bài tập hàng loạt)* | 4,104<br>(12.59%) | **High**<br>(98.76% F+W) | **Can thiệp chủ động #1** | **Content:** hướng dẫn bắt kịp, ví dụ mẫu, ôn kiến thức nền trước TMA đầu. **Pacing:** mini-deadline + khung gia hạn phục hồi ngắn ngay sau bài bỏ đầu tiên. **Support:** hàng đợi tutor ưu tiên cao nhất — liên hệ cá nhân ngay khi miss 1 bài hoặc nghỉ 7–10 ngày liên tiếp (vì 93% vẫn đang ghi danh). |
| **3** | **Active Community Achievers**<br>*(Tích cực & gắn kết cộng đồng)* | 5,014<br>(15.38%) | **Low**<br>(16.02% F+W) | Duy trì & phát huy | **Content:** tài liệu mở rộng, bài tập thử thách, mở sớm chủ đề nâng cao. **Pacing:** cho phép học vượt tự do, tránh spam nhắc nhở. **Support:** hạn chế can thiệp; mời làm peer mentor / dẫn dắt thảo luận hỗ trợ cụm 1 & 2; chỉ hỗ trợ khi điểm bất ngờ giảm (8.7% Fail). |

---

## Checklist Gate 5 (ML Evaluation → MLOps)

| Tiêu chí | Trạng thái | Bằng chứng |
|---|---|---|
| Có stability check (ARI) | **PASS** | Subsample 80% (`0.9978`), Bootstrap OOB (`0.9961`), đa seed (`0.9998`), cohort 2013→2014 (`0.4395` own / `0.9401` fixed scaler) |
| Persona có tên + mô tả rõ, khớp số liệu profile | **PASS** | Mọi chỉ số trong `models/persona_mapping.json` được tính trực tiếp từ `clean.csv` + `cluster_labels.csv` kèm assert chống hoán vị nhãn |
| `persona_mapping.json` khớp đúng `cluster_id` của model | **PASS** | Khóa `"0"`, `"1"`, `"2"`, `"3"`, tổng `size = 32,593`, đủ `content`/`pacing`/`support` |
