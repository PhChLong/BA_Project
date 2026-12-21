# M5 – Evaluation (ML Engineer – Evaluation)

Đánh giá độc lập chất lượng phân cụm, kiểm tra độ ổn định (stability), profiling cụm và định nghĩa persona từ mô hình K-Means (`k = 4`) do ML Engineer – Modeling bàn giao.

## Nội dung

| Đường dẫn | Mô tả |
|---|---|
| `ML_Evaluation.ipynb` | Notebook đánh giá chạy từ đầu đến cuối, trình bày đủ 4 mục A–D kèm bảng, biểu đồ và nhận xét |
| `outputs/*.csv` | Các bảng số liệu chi tiết: chỉ số chọn `k` & Gap statistic, silhouette từng cụm, bootstrap/subsample/seed stability, cohort stability & bước nhảy `RobustScaler`, sensitivity, profile engineered/raw, z-score, cross-tab & Cramér's V |
| `../../src/evaluate_model.py` | Script tái lập toàn bộ phép tính, 9 biểu đồ và `models/persona_mapping.json` (seed = 42) |
| `../../docs/figures/evaluation/01…09_*.png` | 9 biểu đồ PNG độ phân giải cao (140 dpi) phục vụ báo cáo |
| `../../docs/evaluation_report.md` | Báo cáo tổng hợp đánh giá, stability, persona, khuyến nghị, kiểm tra Gate 5 và phản hồi cho Modeling / MLOps |
| `../../models/persona_mapping.json` | Ánh xạ `cluster_id` → tên persona, mức rủi ro, chỉ số, đặc điểm và khuyến nghị (dùng cho API/dashboard M6) |

## Cách chạy

Chạy từ thư mục gốc của repo (cần `scikit-learn==1.8.0` để khớp phiên bản đã pickle `models/pipeline.joblib`):

```bash
python src/evaluate_model.py
cd notebooks/02_ML_Evaluation
jupyter nbconvert --to notebook --execute --inplace ML_Evaluation.ipynb
```

`ML_Evaluation.ipynb` cũng tự động gọi `src/evaluate_model.py` nếu các file trong `outputs/` hoặc `models/persona_mapping.json` chưa tồn tại. Toàn bộ quá trình chạy mất khoảng 90 giây (chủ yếu do silhouette toàn tập 32,593 dòng và t-SNE 2D trên 6,000 mẫu).

## Ghi chú cho các bước tiếp theo

- **Gate 5:** Đã xác minh tự động trong cả script và notebook (`cluster_id` 0–3 khớp `models/pipeline.joblib`, tổng số lượng = 32,593, đủ trường mô tả & khuyến nghị).
- **Load model ở M6:** `models/pipeline.joblib` tham chiếu `features.FeatureBuilder`, nên cần thêm `src/` vào `sys.path` trước khi gọi `joblib.load`.
- **Phối hợp M8:** Cùng Data Analyst tinh chỉnh khuyến nghị sư phạm và thống nhất đơn vị chi phí can thiệp (`COST_PER_LEARNER`) khi viết báo cáo cuối.
