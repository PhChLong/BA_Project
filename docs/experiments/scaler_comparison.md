# Thí nghiệm: scaler, cách đo bài bỏ lỡ và k

Chạy: `python src/compare_scalers.py`. Đủ 18 cấu hình trong `scaler_comparison.csv`. Model đang deploy không bị thay đổi; ứng viên nằm ở `models/candidate/pipeline.joblib`.

So sánh 3 cấu hình cho report: `config_comparison.md`.

## Luật chọn (đặt trước khi chạy, không dùng `final_result`)

1. ARI nửa mẫu ≥ 0.95, ARI refit theo cohort ≥ 0.90 ở cả 2 cách chia, cụm nhỏ nhất ≥ 5%, k trong 4..5.
2. Trong số đạt, lấy cấu hình có ARI cohort thấp nhất (của 2 cách chia) cao nhất.

Số lần lấy nửa mẫu được tăng từ 5 lên 100 sau khi thấy kết quả lần đầu, vì một phép kiểm tra riêng phát hiện lỗi hiếm. Thay đổi này áp dụng cho mọi cấu hình; các ngưỡng giữ nguyên.

## Kết quả (rút gọn)

| Scaler | Bài bỏ lỡ | k | ARI nửa mẫu min (số lần < 0.95) | ARI 2013/2014 | ARI 2014J | Đổi segment 2014J (điểm %) | Cụm lớn nhất | ARI khi bỏ feature synthetic | AUC Fail/Withdrawn (chỉ kiểm tra) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| robust | count | 4 | 0.993 (0/100) | 0.441 | 0.897 | 9.7 | 61% | 0.355 | 0.773 |
| robust | count | 5 | 0.983 (0/100) | 0.541 | 0.542 | 7.4 | 40% | 0.589 | 0.900 |
| robust | ratio | 4 | 0.993 (0/100) | 0.909 | 0.715 | 8.7 | 53% | 0.488 | 0.827 |
| standard | count | 4 | 0.990 (0/100) | 0.964 | 0.956 | 4.5 | 43% | 0.594 | 0.899 |
| standard | count | 5 | 0.989 (0/100) | 0.954 | 0.953 | 6.9 | 42% | 0.526 | 0.906 |
| standard | ratio | 4 | 0.991 (0/100) | 0.977 | 0.966 | 4.3 | 43% | 0.572 | 0.897 |
| minmax | count | 4 | 0.992 (0/100) | 0.979 | 0.979 | 1.2 | 56% | 0.966 | 0.910 |
| minmax | count | 5 | 0.990 (0/100) | 0.939 | 0.956 | 9.1 | 33% | 0.962 | 0.920 |
| minmax | ratio | 4 | 0.468 (6/100) | 0.958 | 0.939 | 1.4 | 56% | 0.894 | 0.912 |

Silhouette không so được giữa các scaler vì thang khoảng cách khác nhau.

**Được chọn: MinMax, số bài bỏ lỡ (count), k = 4.** Standard k = 4 cũng đạt mọi điều kiện và chỉ kém nhẹ về ARI cohort. Feature tỷ lệ bài bỏ lỡ không cải thiện rõ rệt.

## Bốn cụm của ứng viên (median)

| Cụm | Quy mô | Số ngày active | Im lặng cuối khóa | Bài bỏ lỡ | % đúng hạn (người có nộp) | Pass + Distinction | Fail + Withdrawn |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 15.2% | 23 | 0.64 | 2 | 100.0 | 1.3% | 98.7% |
| 1 | 11.1% | 0 | 1.00 | 0 | 50.0 | 0.1% | 99.9% |
| 2 | 17.8% | 8 | 0.88 | 2 | 0.0 | 1.1% | 99.0% |
| 3 | 55.9% | 78 | 0.05 | 0 | 81.8 | 83.7% | 16.3% |

## Đánh đổi

- **Mất persona cộng đồng.** Nhóm "Active Community Achievers" nhập vào cụm 3. Nhóm này được định nghĩa bằng dữ liệu forum synthetic, nên việc bỏ nó giảm phụ thuộc vào dữ liệu mô phỏng.
- **Cụm 0 và 2 có kết quả giống nhau.** Khác biệt chính là cụm 0 hoạt động lâu hơn và nộp đúng hạn trước khi dừng. Cần khuyến nghị khác nhau thì mới đáng tách.
- **Dễ kẹt nghiệm kém.** Với `n_init=10`, 2/60 nửa mẫu cho ARI khoảng 0.47. Phải dùng `n_init=50` (0/60).
- MinMax dùng giá trị lớn nhất nên có thể nhạy với outlier. Cắt 0.1%–1% giá trị cao nhất vẫn cho ARI 0.97–0.99.

## Phát hiện sớm

Tỷ lệ Fail/Withdrawn bị bắt (recall) và độ chính xác khi chỉ dùng dữ liệu tới ngày t, tính trên learner còn học. Cụm "rủi ro" là cụm có trên 80% Fail/Withdrawn ở cuối khóa. Feature video, forum và độ trễ ban đầu vẫn lấy từ dữ liệu cả khóa, nên kết quả hơi lạc quan.

| Ngày | Đang deploy: recall / precision | MinMax | Standard |
|---:|---:|---:|---:|
| 28 | 9% / 80% | 38% / 64% | 26% / 68% |
| 56 | 8% / 88% | 37% / 77% | 30% / 81% |
| 126 | 14% / 97% | 44% / 93% | 40% / 95% |

Ứng viên tốt hơn nhưng vẫn bỏ sót hơn một nửa, nên chưa thay được một model cảnh báo sớm.

## Nếu nhóm chọn ứng viên

Cập nhật `src/train_model.py`, chạy lại `src/evaluate_model.py`, viết lại persona, sửa luật `fade_alert` (đang gắn với cụm 1 cũ), chạy lại monitoring và test, rồi deploy.
