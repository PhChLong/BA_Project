# M2 – EDA (Data Analyst)

Vai trò Data Analyst (Module 2)

README và các notebook soạn với sự hỗ trợ của AI (Claude).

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
| `DA_EDA_clean_check.ipynb` | EDA xác nhận trên dữ liệu sạch (`data/processed/clean.csv`, Gate 3): kiểm tra độc lập file sạch, before/after, tính lại tương quan, 2 quan hệ bắt buộc, effect size, KPI và đối chiếu 10 phát hiện |
| `figures/14…17_clean_*.png` | Before/after phân phối (14), 2 quan hệ bắt buộc trên dữ liệu sạch (15), effect size trước và sau (16), engagement trên dữ liệu sạch (17) |
| `outputs/clean_*.csv` | Bảng đối chiếu EDA (file thô) với file sạch; `clean_kpi_compare.csv` cột `clean` là KPI baseline đề xuất chính thức |
| `persona_link.py` | Nối EDA với 4 persona của Module 5; chạy từ gốc repo, tạo hình 18 và 5 bảng `outputs/persona*.csv` |
| `figures/18_persona_weekly_clicks.png` | Click theo tuần của từng persona và bên trong persona 1 |
| `../../reports/02_DA_EDA.md` | Phần báo cáo của Data Analyst: EDA, KPI, khuyến nghị theo persona, hạn chế |

## Cách chạy

Dữ liệu không nằm trong git (thư mục `data/` bị ignore). Chạy các lệnh sau từ thư mục gốc của repo:

```bash
python src/download_data.py            # 7 file OULAD vào data/
python src/clean.py                    # data/processed/clean.csv (cần nhánh có src/clean.py)
cd notebooks/01_DA_EDA
jupyter nbconvert --to notebook --execute --inplace DA_EDA.ipynb
jupyter nbconvert --to notebook --execute --inplace DA_EDA_clean_check.ipynb
```

`data/raw/merged_raw.csv` đã có trên `master`. `src/clean.py` và `clean.csv` hiện nằm trên nhánh `data-engineer` (PR #3); trước khi PR đó được merge, có thể lấy file sạch bằng `mkdir -p data/processed && git show origin/data-engineer:data/processed/clean.csv > data/processed/clean.csv`. Bản đã kiểm tra có SHA-256 `eca4ac8a…` như trong `docs/cleaning_log.md`.

Đường dẫn khai báo ở ô code đầu tiên của notebook, tính tương đối so với thư mục notebook:
- `RAW = ../../data`: OULAD gốc (cần `studentVle.csv` cho mục 8).
- `MERGED_PATH = ../../data/raw/merged_raw.csv`: dữ liệu Data Engineer giao (Gate 1).
- `CLEAN_PATH = ../../data/processed/clean.csv` (notebook xác nhận): dữ liệu sạch (Gate 3).

Cần các thư viện: pandas, numpy, matplotlib, seaborn, scipy, jupyter, nbconvert. Mỗi notebook chạy hết trong khoảng 15 giây.

## Định nghĩa cần nhóm xác nhận

- **Final score** = `avg_score`, điểm trung bình các bài TMA + CMA (không tính thi, vì chỉ CCC và DDD có điểm thi).
- **Login frequency** = `login_per_week`. **Video completion** = `video_completion_rate`. **Submission timeliness** = `pct_on_time` và `avg_days_early_late`.
- **Enrollment period:** `date_registration` so với ngày khai giảng, chia 4 nhóm: ≤ −60, (−60, −30], (−30, 0], > 0 ngày. Nhóm > 0 chỉ có 234 learner.
- **Engagement score (0–100):** trung bình percentile rank, tính trong cùng môn × đợt học, của `active_days`, `total_clicks`, `login_per_week`, `video_completion_rate`, `forum_total`. Learner có engagement score < 25 được coi là at-risk theo hành vi.
- **Chi phí can thiệp:** `COST_PER_LEARNER = 10` là giả định, cần MLOps Lead xác nhận.

## Ghi chú

- Mục 2 kiểm tra trực tiếp trên file thô. Từ mục 3 trở đi, notebook dùng một bản nhìn tạm trong bộ nhớ: bỏ dòng trùng, chuẩn hóa nhãn, đặt NaN cho giá trị phi lý. Đây **không** phải bước làm sạch, vì làm sạch chính thức thuộc Data Engineer (M3).
- Notebook xác nhận so sánh với bảng trong `outputs/` do notebook chính tạo, nên cần chạy notebook chính trước.
- DQ39 (`n_submitted > n_due`): Data Engineer kết luận không phải lỗi (99,4% là Withdrawn, `n_due` chỉ đếm hạn trước khi rút); notebook xác nhận đồng ý. Gợi ý đặc trưng vì vậy chốt dùng `n_missed_assessments` thay cho `pct_submitted`.
- Tên notebook khác với quy ước `notebooks/02_eda.ipynb` trong `chia_task.md`. Có thể đổi tên nếu nhóm muốn.

## Việc còn lại

- ~~Chạy lại EDA rút gọn trên dữ liệu sạch~~: xong (`DA_EDA_clean_check.ipynb`). 9/10 phát hiện được xác nhận, phát hiện còn lại (lỗi dữ liệu thô) đã được xử lý; không đổi kết luận nào. Nếu `clean.csv` thay đổi khi PR #3 được review, chạy lại notebook này.
- Cùng MLOps Lead chốt đơn vị chi phí can thiệp và ngưỡng at-risk.
- Viết mục EDA trong báo cáo cùng 3–4 slide, gợi ý dùng hình 11, 12, 14, 15 (15 thay cho 06/07 vì tính trên dữ liệu sạch).
- Sau M5: cùng ML Evaluation viết khuyến nghị cho từng persona.
