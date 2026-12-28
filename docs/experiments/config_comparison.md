# So sánh 3 cấu hình phân cụm

Ba cấu hình dùng chung 9 feature, K-Means với k = 4, chỉ khác scaler. **Robust** là cấu hình đang deploy; **Standard** và **MinMax** là hai phương án thay thế.

Số liệu lấy từ `scaler_comparison.csv`, `config_profiles.csv`, `config_robustness.csv` và `early_detection.csv` (tạo bởi `src/compare_scalers.py`, `src/compare_configs.py`, `src/evaluate_early.py`).

## Bảng 1. Chất lượng và độ bền

| Tiêu chí | Robust | Standard | MinMax |
|---|---:|---:|---:|
| Silhouette (không so được giữa các cột) | 0.425 | 0.333 | 0.352 |
| Train trên nửa mẫu, ARI thấp nhất trong 100 lần | 0.993 | 0.990 | 0.992 |
| Train lại trên đợt học mới: 2013 so với 2014, ARI | **0.441** | 0.964 | 0.979 |
| Segment đổi nhiều nhất ở 2014J (điểm %) | 9.7 | 4.5 | **1.2** |
| Gặp môn chưa có trong tập train, ARI thấp nhất trong 7 môn | 0.951 | **0.964** | **0.564** (FFF) |
| Sinh lại dữ liệu synthetic bằng seed khác, ARI thấp nhất | 0.584 | 0.650 | **0.971** |
| Learner đổi nhóm khi chỉ đổi seed đó | 17% | 17% | **1%** |
| Bỏ hẳn 2 feature synthetic, ARI | 0.355 | 0.594 | **0.966** |
| Tách Fail/Withdrawn, AUC (chỉ để kiểm tra) | 0.773 | 0.899 | **0.910** |

ARI = 1 nghĩa là hai cách chia nhóm giống hệt nhau, gần 0 nghĩa là không liên quan. Mỗi scaler tạo ra một thang khoảng cách riêng, nên silhouette cao hơn của Robust không chứng minh nó tốt hơn.

## Bảng 2. Các nhóm mà mỗi cấu hình tìm ra

| Nhóm | Robust | Standard | MinMax |
|---|---|---|---|
| Tích cực, có tham gia forum | 15%, F+W 16% | 15%, F+W 16% | Không tách riêng |
| Học đều, ít tham gia forum | Lẫn trong nhóm 61%, F+W 44% | 43%, F+W 20% | 56%, F+W 16% (gồm cả nhóm forum) |
| Bỏ dở giữa chừng | 13%, F+W 99%, bỏ lỡ 8 bài | 30%, F+W 99%, bỏ lỡ 2 bài | Dừng rất sớm: 18%, 8 ngày active, F+W 99% |
| | | | Có học rồi dừng: 15%, 23 ngày active, F+W 99% |
| Không hoạt động | 11%, F+W 100% | 12%, F+W 100% | 11%, F+W 100% |

F+W = tỷ lệ Fail hoặc Withdrawn. Số ngày active và số bài bỏ lỡ là median.

## Bảng 3. Nhận ra learner rủi ro khi khóa học đang diễn ra

Mỗi ô là recall / precision, tính trên learner còn ghi danh ở ngày đó.

| Ngày | Robust | Standard | MinMax |
|---:|---:|---:|---:|
| 28 | 9% / 80% | 26% / 68% | 38% / 64% |
| 56 | 8% / 88% | 30% / 81% | 37% / 77% |
| 126 | 14% / 97% | 40% / 95% | 44% / 93% |
| 168 | 26% / 98% | 49% / 97% | 51% / 96% |

Video, forum và độ trễ ban đầu vẫn lấy từ dữ liệu cả khóa, nên kết quả hơi lạc quan.

## Vì sao đổi scaler lại đổi nhóm

K-Means gom theo khoảng cách, nên feature có phương sai lớn sau khi scale sẽ quyết định cách chia.

- **Robust** chia cho IQR. 79% learner không đăng forum nên IQR của `log_forum_activity` bằng 0, và sklearn thay bằng 1. Vì vậy forum, một feature synthetic, giữ trọng số lớn. IQR của `n_missed_assessments` đổi từ 2 (2013) sang 1 (2014), nên train lại trên đợt mới cho nhóm khác.
- **Standard** cho mọi feature phương sai bằng nhau. Độ ổn định theo thời gian tốt hơn, nhưng forum vẫn đủ nặng để tạo một nhóm riêng.
- **MinMax** đưa mọi feature về [0, 1]. Forum bị nén vì vài người đăng rất nhiều, nên các feature trải đều trong khoảng này như `pct_on_time`, `recency_frac` có ảnh hưởng lớn hơn.

## Bảng 4. Lợi, hại và khi nào dùng

| | Lợi | Hại | Dùng khi |
|---|---|---|---|
| **Robust** | Nhận ra nhóm forum và nhóm bỏ rất nhiều bài; đã deploy và có persona | Nhóm 61% quá lẫn; không ổn định khi train lại trên đợt mới; 17% learner đổi nhóm theo seed synthetic; bắt rủi ro sớm kém nhất | Chỉ phân tích dữ liệu lịch sử với model cố định, không train lại |
| **Standard** | Ổn định theo đợt học và theo môn; giữ được persona cộng đồng; tách rõ nhóm học đều với nhóm bỏ dở | Nhóm cộng đồng vẫn dựa vào forum synthetic, 17% learner đổi nhóm theo seed | Có dữ liệu forum **thật** và cần persona cộng đồng, hoặc hay mở môn mới |
| **MinMax** | Ít phụ thuộc dữ liệu synthetic nhất; ổn định nhất theo đợt học; bắt rủi ro sớm tốt nhất trong ba | Mất persona cộng đồng; đổi cách chia nếu tập train thiếu môn FFF; phải dùng `n_init=50`; hai nhóm bỏ dở có kết quả như nhau | Dữ liệu forum là **mô phỏng** như ở project này, và mục tiêu chính là tìm learner rủi ro |

## Kết luận đề xuất

- Với dữ liệu hiện tại, **MinMax đáng tin nhất** vì kết quả gần như không phụ thuộc vào dữ liệu nhóm tự sinh. Phải train trên đủ 7 môn.
- **Standard là lựa chọn an toàn hơn khi mở môn mới**, và nên xem lại đầu tiên nếu có dữ liệu forum thật.
- **Robust không nên train lại tự động.** App đang deploy vẫn dùng cấu hình này nên cần nêu hạn chế trên trong report.
- Không cấu hình nào thay được một model cảnh báo sớm: đến ngày 56, cấu hình tốt nhất vẫn bỏ sót 63% learner rủi ro.

## Đã thử nhưng không chọn

| Phương án | Kết quả |
|---|---|
| Tỷ lệ bài bỏ lỡ thay cho số bài | Gần như không đổi với Standard; MinMax kém ổn định hơn (6/100 nửa mẫu hỏng) |
| Forum dạng có/không | AUC giảm với Standard (0.90 → 0.88) và MinMax (0.91 → 0.86) |
| `pct_on_time` chuẩn hóa theo môn | Không cải thiện ARI theo đợt học ở cả ba cấu hình |
| Gaussian Mixture, 4 thành phần | Kém ổn định hơn: ARI 2013/2014 0.79 (full); ARI nửa mẫu thấp nhất 0.51 (diag) |
| k = 3 và k = 5 | Xem `scaler_comparison.csv` |

Ba dòng giữa được đo bằng script tạm, không nằm trong repo.

## Giới hạn

- Các cấu hình được so trên cùng một bộ dữ liệu, chưa có dữ liệu ngoài OULAD để kiểm chứng.
- Dữ liệu synthetic đổi seed được lấy trước bước làm bẩn và làm sạch, để chỉ đo ảnh hưởng của việc sinh ngẫu nhiên.
- `final_result` gắn với một số feature: learner rút khóa thì tất nhiên im lặng tới cuối khóa. Vì vậy AUC cao không phải khả năng dự báo.
