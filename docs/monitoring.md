# Monitoring (Module 7)

```
python -m monitoring.run_monitoring                               # các batch mô phỏng
python -m monitoring.run_monitoring --log logs/predictions.jsonl  # thêm request thật của API
```

Kết quả: `monitoring/reports/summary.md`, các file JSON cho trang Monitoring của dashboard, và báo cáo Evidently `monitoring/reports/evidently_*.html`.

## Các batch

| Batch | Reference | Mục đích |
|---|---|---|
| `control` | Phần dữ liệu còn lại | Mẫu ngẫu nhiên 5,000 dòng, không drift. Kiểm tra hệ thống không báo động nhầm |
| `cohort_2014J` | 2013B, 2013J, 2014B | Đợt học mới nhất đóng vai dữ liệu đến sau khi deploy |
| `synthetic_drift` | Phần dữ liệu còn lại | Cùng mẫu với `control` nhưng bị giảm hoạt động, dừng sớm, nộp muộn. Kiểm tra trigger có bật |
| `api_log` | Toàn bộ dữ liệu train | Request thật, chỉ có khi truyền `--log`. Cần ít nhất 1,000 request |

Model đang deploy đã train trên cả 2014J. Vì vậy batch `cohort_2014J` dùng một bản model fit lại chỉ trên các đợt trước đó, rồi đánh số cụm lại cho khớp persona. Bản này chỉ dùng để đánh giá, không ghi đè `models/pipeline.joblib`.

## Phép đo

- **PSI** từng feature, mép bin là decile của reference. Giá trị 0 có bin riêng vì nhiều feature có rất nhiều số 0.
- **KS** chỉ để tham khảo: với hàng nghìn dòng, p-value nhỏ cả khi chênh lệch không đáng kể.
- **Kích thước segment**: chênh lệch điểm phần trăm so với reference.
- **Dịch tâm cụm**: quãng đường tâm cụm di chuyển, chia cho khoảng cách tới tâm cụm gần nhất.
- **Silhouette** trên mẫu 5,000 dòng cố định.

## Luật re-clustering

| Luật | Ngưỡng | Hành động |
|---|---:|---|
| Tỷ lệ feature có PSI > 0.2 | > 30% | Train lại |
| Một segment đổi kích thước | > 10 điểm % | Train lại |
| Silhouette giảm | > 0.1 | Train lại |
| Một segment đổi kích thước (cảnh báo sớm) | > 5 điểm % | Xem lại |
| PSI của một feature | > 0.2 | Xem lại |
| Dịch tâm cụm | > 0.25 | Xem lại |

Mức cảnh báo sớm 5 điểm được thêm sau khi thấy 2014J đổi 9.69 điểm, sát ngưỡng 10 mà không có cảnh báo nào.

## Độ nhạy của trigger

Đo trên batch lấy ngẫu nhiên từ dữ liệu train, chưa tính luật silhouette:

| Số dòng trong batch | Báo động nhầm khi không drift |
|---:|---:|
| 200 | 24% |
| 300 | 13% |
| 500 | 4% |
| 1,000 | 0% |
| 2,000 | 0% |

Vì vậy batch dưới 1,000 dòng không được kết luận. Trigger chỉ bắt được drift lớn: với batch 2,000 dòng, khi 30% learner trong batch xấu đi thì chưa luật nào bật, đến 50% thì luôn bật.

## Kết quả

- **Đối chứng: ổn định.** Không luật nào bật.
- **2014J: cần xem lại.** Theo PSI chia decile, không feature nào drift (lớn nhất 0.096), nhưng cụm 1 tăng từ 58.1% lên 67.8% và cụm 2 giảm từ 14.9% xuống 7.1%. Cơ cấu môn học chỉ giải thích khoảng 2 trong gần 10 điểm % này. Số bài đến hạn trung bình ở 2014J cũng thấp hơn (5.4 so với 6.6–9.4 ở các đợt trước), là nghi vấn cần kiểm tra thêm. Chưa cần train lại.
- **Drift cố ý: cần train lại.** 6/9 feature drift. Silhouette hầu như không giảm (0.422 → 0.406), nên chỉ theo dõi silhouette sẽ bỏ sót drift này.

## Khi trigger bật

1. Kiểm tra dữ liệu đầu vào trước: lỗi pipeline hoặc đổi cơ cấu môn học cũng gây drift.
2. Nếu drift là thật, chạy lại `src/train_model.py` và `src/evaluate_model.py` trên dữ liệu gồm cả đợt mới.
3. Không tự động refit `RobustScaler` trên riêng cohort mới. Evaluation cho thấy làm vậy trên 2014 kéo ARI xuống 0.44, còn giữ scaler cũ thì được 0.94.
4. Duyệt lại persona trước khi deploy, vì số thứ tự cụm có thể đổi sau khi train lại.

## Báo cáo Evidently

Evidently 0.7.23 không import được với pandas 3 của project, nên chạy trong venv riêng. Cách chạy ghi ở đầu file `monitoring/evidently_report.py`. Trigger không phụ thuộc Evidently. PSI của Evidently khác một chút vì cách chia bin khác và chỉ tính trên mẫu 5,000 dòng. Khác biệt đáng chú ý duy nhất: với 2014J, Evidently xếp `pct_on_time` là drift (PSI 0.271), còn cách chia theo decile cho 0.087. Đây là thêm một lý do để xem lại batch này; tỷ lệ feature drift khi đó là 1/9, vẫn dưới ngưỡng 30%.
