# M2 – EDA (Data Analyst)

Vai trò Data Analyst (Module 2)

README và notebook soạn với sự hỗ trợ của AI (Claude).

## Nội dung

| Đường dẫn | Mô tả |
|---|---|
| `DA_EDA.ipynb` | Notebook EDA chạy từ đầu đến cuối, gồm 10 mục, mỗi mục có nhận xét bằng số liệu |
| `figures/01…13_*.png` | 13 hình: thiếu dữ liệu, phân phối, outlier, tương quan, 2 quan hệ bắt buộc (06, 07), so sánh nhóm (08–11), click theo tuần (12), engagement (13) |
| `outputs/dq_issues_for_DE.csv` | 41 vấn đề chất lượng trên file thô, gửi Data Engineer làm đầu vào cho bước làm sạch (M3) |
| `outputs/feature_suggestions_for_ML.csv` | Gợi ý đặc trưng cho ML Modeling (M4) |
| `outputs/high_corr_pairs.csv` | Các cặp biến tương quan cao (đa cộng tuyến) |
| `outputs/group_tests.csv`, `group_medians.csv` | Kruskal–Wallis kèm ε², chi-square kèm Cramér's V, median theo môn / đợt học / thời điểm đăng ký / kết quả |
| `outputs/required_relationships.csv` | Spearman cho 2 quan hệ đề bắt buộc, tính chung và theo từng nhóm kết quả |
| `outputs/kpi_baseline.csv` | KPI baseline: engagement score, tỷ lệ at-risk, chi phí can thiệp ước lượng |
| `outputs/eda_findings_log.csv` | 10 phát hiện chính, có hình và số liệu kèm theo |
| `outputs/column_inventory.csv`, `numeric_summary.csv`, `correlation_*.csv`, `weekly_clicks_by_result.csv` | Bảng hỗ trợ |

## Cách chạy

Dữ liệu không nằm trong git (thư mục `data/` bị ignore). Chạy các lệnh sau từ thư mục gốc của repo:

```bash
python src/download_data.py            # 7 file OULAD vào data/
mkdir -p data/raw && git show origin/data-engineer:data/raw/merged_raw.csv > data/raw/merged_raw.csv
cd notebooks/01_DA_EDA
jupyter nbconvert --to notebook --execute --inplace DA_EDA.ipynb
```

Đường dẫn khai báo ở ô code đầu tiên của notebook, tính tương đối so với thư mục notebook:
- `RAW = ../../data`: OULAD gốc (cần `studentVle.csv` cho mục 8).
- `MERGED_PATH = ../../data/raw/merged_raw.csv`: dữ liệu Data Engineer giao (Gate 1).

Cần các thư viện: pandas, numpy, matplotlib, seaborn, scipy, jupyter, nbconvert. Notebook chạy hết trong khoảng 15 giây.

## Định nghĩa cần nhóm xác nhận

- **Final score** = `avg_score`, điểm trung bình các bài TMA + CMA (không tính thi, vì chỉ CCC và DDD có điểm thi).
- **Login frequency** = `login_per_week`. **Video completion** = `video_completion_rate`. **Submission timeliness** = `pct_on_time` và `avg_days_early_late`.
- **Enrollment period:** `date_registration` so với ngày khai giảng, chia 4 nhóm: ≤ −60, (−60, −30], (−30, 0], > 0 ngày. Nhóm > 0 chỉ có 234 learner.
- **Engagement score (0–100):** trung bình percentile rank, tính trong cùng môn × đợt học, của `active_days`, `total_clicks`, `login_per_week`, `video_completion_rate`, `forum_total`. Learner có engagement score < 25 được coi là at-risk theo hành vi.
- **Chi phí can thiệp:** `COST_PER_LEARNER = 10` là giả định, cần MLOps Lead xác nhận.

## Ghi chú

- Mục 2 kiểm tra trực tiếp trên file thô. Từ mục 3 trở đi, notebook dùng một bản nhìn tạm trong bộ nhớ: bỏ dòng trùng, chuẩn hóa nhãn, đặt NaN cho giá trị phi lý. Đây **không** phải bước làm sạch, vì làm sạch chính thức thuộc Data Engineer (M3).
- Tên notebook khác với quy ước `notebooks/02_eda.ipynb` trong `chia_task.md`. Có thể đổi tên nếu nhóm muốn.

## Việc còn lại

- Sau khi Data Engineer làm sạch (M3): chạy lại EDA rút gọn trên `data/processed/clean.csv` để có so sánh before/after.
- Cùng MLOps Lead chốt đơn vị chi phí can thiệp và ngưỡng at-risk.
- Viết mục EDA trong báo cáo cùng 3–4 slide, gợi ý dùng hình 06, 07, 11, 12.
