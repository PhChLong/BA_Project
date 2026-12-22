# Phân tích khám phá dữ liệu và khuyến nghị theo persona

Phần báo cáo của vai trò Data Analyst (Module 2, đóng góp cho Module 8). Soạn với sự hỗ trợ của AI (Claude).

Số liệu tính trên `data/processed/clean.csv` (32.593 lượt ghi danh; mỗi dòng là một người học trong một đợt của một môn), trừ khi ghi khác.

## Tóm tắt

- **Mức độ hoạt động là dấu hiệu gắn chặt nhất với kết quả học tập.** Số ngày hoạt động trung vị là 7 ở nhóm rút khóa, 22 ở nhóm trượt, 78 ở nhóm đạt và 103 ở nhóm xuất sắc.
- **52,8% lượt ghi danh kết thúc bằng trượt hoặc rút khóa.** Hơn một nửa số này (51,0%) nằm trong persona 1, nhóm trông có vẻ ổn định nhất nếu chỉ nhìn số trung bình.
- **Chỉ số cảnh báo theo engagement rất chính xác nhưng bỏ sót nhiều.** Trong số người bị cảnh báo, 98,7% trượt hoặc rút, nhưng họ chỉ chiếm 33,9% tổng số người trượt hoặc rút.
- **Với persona 0, can thiệp sau ngày khai giảng là quá muộn.** 68,3% người rút khóa trong nhóm này đã rút trước ngày khai giảng.

## 1. Dữ liệu và phương pháp

EDA chạy hai vòng:

1. **Trên dữ liệu thô** (`DA_EDA.ipynb`): tìm lỗi dữ liệu, mô tả phân phối, tương quan và khác biệt giữa các nhóm. Kết quả gồm 41 vấn đề gửi Data Engineer và danh sách gợi ý đặc trưng gửi ML Modeling.
2. **Trên dữ liệu sạch** (`DA_EDA_clean_check.ipynb`): tính lại các kết quả chính để kiểm tra việc làm sạch có làm đổi kết luận không.

Đa số biến hoạt động lệch phải mạnh (độ lệch của `total_clicks` là 3,03), nên báo cáo dùng trung vị và kiểm định phi tham số:

| Câu hỏi | Phương pháp | Độ lớn hiệu ứng |
|---|---|---|
| Hai biến số có đi cùng nhau không? | Tương quan hạng Spearman | ρ |
| Một biến số có khác nhau giữa các nhóm không? | Kruskal–Wallis | ε² |
| Hai biến phân loại có liên quan không? | Chi-square | Cramér's V |

Với hơn 32.000 dòng, gần như khác biệt nào cũng có ý nghĩa thống kê. Vì vậy báo cáo kết luận theo độ lớn hiệu ứng, không theo p-value.

**Engagement score (0–100)** là trung bình thứ hạng phần trăm của 5 biến: số ngày hoạt động, tổng click, số lần đăng nhập mỗi tuần, tỷ lệ xem hết video, số bài đăng và trả lời trên forum. Thứ hạng tính trong cùng môn và cùng đợt học, để không so người học ở môn nhiều học liệu với môn ít học liệu. Người có điểm dưới 25 được coi là có nguy cơ theo hành vi.

## 2. Chất lượng dữ liệu

| Vấn đề trên file thô | Quy mô |
|---|---:|
| Dòng trùng | 326 |
| Đăng nhập bất thường, giống bot (trên 50 lần/tuần) | 167 |
| Giá trị ngoài khoảng hợp lệ (gồm cả 167 dòng trên) | 331 |
| Cột phân loại có nhãn không nhất quán | 6 |

Phần lớn ô trống là **thiếu do cấu trúc**, không phải lỗi. Ví dụ, `date_unregistration` trống ở 69,1% dòng chủ yếu vì những người đó không rút khóa, và `avg_score` trống ở 21,7% dòng vì họ chưa nộp bài nào. Các ô này được giữ trống, vì điền giá trị sẽ tạo ra hành vi không có thật.

Vòng EDA thứ hai xác nhận việc làm sạch không đổi kết luận nào. Trong 43 phép đo độ lớn hiệu ứng, chênh lệch lớn nhất là 0,0038.

![So sánh trước và sau làm sạch](../notebooks/01_DA_EDA/figures/14_clean_before_after.png)
*Hình 1. Phân phối trước và sau khi làm sạch.*

## 3. Kết quả chính

### 3.1. Hoạt động càng nhiều, kết quả càng tốt

| Trung vị | Withdrawn | Fail | Pass | Distinction | ε² |
|---|---:|---:|---:|---:|---:|
| Số ngày hoạt động | 7 | 22 | 78 | 103 | 0,51 |
| Tổng click | 89 | 317 | 1.343 | 1.896 | 0,46 |
| Số bài bỏ lỡ | 0 | 5 | 0 | 0 | 0,35 |

Số bài bỏ lỡ của nhóm Withdrawn bằng 0 không có nghĩa là họ nộp đủ: biến này ngừng đếm khi người học rút khóa.

Quan hệ này một phần là tất yếu, vì người rút sớm có ít thời gian để hoạt động hơn. Nó cho biết ai cần chú ý, nhưng không chứng minh rằng tăng số click sẽ làm tăng kết quả.

![Hành vi theo kết quả](../notebooks/01_DA_EDA/figures/11_by_final_result.png)
*Hình 2. Hành vi theo kết quả học tập (vạch đen là trung vị; vẽ ở vòng EDA đầu).*

### 3.2. Hai quan hệ đề bài yêu cầu

- **Tần suất đăng nhập và điểm: liên hệ vừa phải (ρ = 0,31).** Điểm trung vị tăng đều từ 66,8 ở nhóm 10% đăng nhập ít nhất lên 83,1 ở nhóm 10% đăng nhập nhiều nhất.
- **Tỷ lệ xem video và nộp bài đúng hạn: liên hệ yếu (ρ = 0,10).** Xem nhiều video không đồng nghĩa với nộp đúng hạn, nên hai hành vi này cần được theo dõi riêng.

Điểm chỉ có ở 25.536 lượt ghi danh có bài được chấm. Tần suất đăng nhập và tỷ lệ xem video là biến mô phỏng (xem mục 6).

![Hai quan hệ bắt buộc](../notebooks/01_DA_EDA/figures/15_clean_required_relationships.png)
*Hình 3. Hai quan hệ đề bài yêu cầu, tính trên dữ liệu sạch. Khung thứ ba dùng số ngày nộp sớm hoặc muộn thay cho tỷ lệ đúng hạn.*

### 3.3. Khác biệt giữa môn, đợt học và thời điểm đăng ký

- **Môn học ảnh hưởng mạnh tới việc nộp bài đúng hạn** (ε² = 0,33). Tỷ lệ đúng hạn trung vị là 33,3% ở môn CCC nhưng 100% ở EEE, FFF và GGG. Nên so người học với bạn cùng môn thay vì với toàn trường.
- **Đợt học gần như không làm thay đổi mức độ hoạt động** (ε² dưới 0,01). Tuy vậy, tỷ lệ rút khóa ở hai đợt 2014 (33,5% và 34,0%) cao hơn hai đợt 2013 (28,8% và 26,8%).
- **Người đăng ký sớm rút khóa nhiều hơn.** Tỷ lệ rút là 35,8% khi đăng ký trước khai giảng từ 60 ngày trở lên, so với 25,3% khi đăng ký trong 30 ngày cuối trước khai giảng. Liên hệ chung vẫn yếu (Cramér's V = 0,06).

### 3.4. Khoảng cách xuất hiện ngay từ những tuần đầu

Ở tuần 1, người còn ghi danh có số click trung bình là 101 ở nhóm Distinction, 74 ở nhóm Pass, 48 ở nhóm Withdrawn và 39 ở nhóm Fail. Vì vậy có thể bắt đầu theo dõi từ tuần 1, không cần đợi bài kiểm tra đầu tiên.

![Click theo tuần](../notebooks/01_DA_EDA/figures/12_weekly_clicks_by_result.png)
*Hình 4. Click trung bình theo tuần. Hình này chia cho toàn bộ người học của nhóm, kể cả người đã rút, nên đường Withdrawn thấp hơn số liệu trong đoạn trên (tuần 1: 30 so với 48).*

### 3.5. Đóng góp cho bước mô hình hóa

| Phát hiện từ EDA | Mô hình đã dùng |
|---|---|
| Tổng click, số ngày hoạt động và số lần đăng nhập gần như trùng thông tin (ρ từ 0,86 đến 0,95) | Chỉ giữ số ngày hoạt động, thêm click mỗi ngày hoạt động |
| `n_missed_assessments` tốt hơn `pct_submitted`, vốn không xác định ở 4.689 dòng | Dùng `n_missed_assessments` |
| Không đưa kết quả và điểm vào phân cụm | `final_result` và `avg_score` chỉ dùng để kiểm tra cụm |
| Nên chuẩn hóa độ đúng hạn trong từng môn | Chưa áp dụng; ML Evaluation đề xuất cho vòng sau |

## 4. KPI cơ sở

| KPI | Giá trị |
|---|---:|
| Tỷ lệ trượt hoặc rút khóa | 52,8% |
| Tỷ lệ có nguy cơ theo hành vi (engagement dưới 25) | 18,16% (5.919 lượt) |
| Chi phí can thiệp ước tính, giả định 10 đơn vị mỗi lượt | 59.190 |

Có hai cách xác định người có nguy cơ, và chúng cho hai con số khác nhau:

| Cách xác định | Số lượt | Tỷ lệ trượt hoặc rút trong nhóm | Phần bắt được trên tổng số trượt hoặc rút |
|---|---:|---:|---:|
| Engagement dưới 25 | 5.919 (18,2%) | 98,7% | 33,9% |
| Thuộc persona 0 hoặc 2 | 7.681 (23,6%) | 99,3% | 44,3% |

Cách thứ nhất xếp hạng mức hoạt động trong từng môn. Cách thứ hai còn tính đến số bài bỏ lỡ, nên bắt thêm được những người vẫn vào học nhưng không nộp bài. **Cả hai đều bỏ sót hơn một nửa số người trượt hoặc rút**, chủ yếu vì những người đó nằm trong persona 1.

Hai cách đều dùng dữ liệu của cả khóa. Các tỷ lệ trên mô tả những gì đã xảy ra, không phải độ chính xác khi dự báo giữa khóa.

## 5. Khuyến nghị cho từng persona

Tên và mô tả persona do ML Evaluation xây dựng (`models/persona_mapping.json`). Phần này bổ sung bằng chứng từ EDA để chọn **thời điểm** và **thứ tự ưu tiên** can thiệp.

| Persona | Quy mô | Trượt hoặc rút | Phần trong tổng số trượt hoặc rút | Engagement dưới 25 |
|---|---:|---:|---:|---:|
| 0. Inactive Early Dropouts | 3.577 | 99,9% | 20,8% | 97,6% |
| 1. Quiet Mainstream Learners | 19.898 | 44,1% | **51,0%** | 4,8% |
| 2. Disengaged Assessment-Missers | 4.104 | 98,8% | 23,6% | 36,1% |
| 3. Active Community Achievers | 5.014 | 16,0% | 4,7% | 0,0% |

![Click theo tuần theo persona](../notebooks/01_DA_EDA/figures/18_persona_weekly_clicks.png)
*Hình 5. Click trung bình mỗi tuần của người còn ghi danh, trong 12 tuần đầu. Hai khung có thang đo khác nhau.*

### Persona 0: chuyển can thiệp lên trước ngày khai giảng

Trong số người rút khóa có ghi ngày rút (3.437 lượt), 68,3% rút trước ngày khai giảng và 77,2% rút trước hoặc trong ngày thứ 3. Lời nhắc vào ngày 3 và ngày 7 như đề xuất ban đầu sẽ không kịp với phần lớn nhóm này.

- **Nội dung:** gửi hướng dẫn làm quen ngắn ngay sau khi đăng ký.
- **Nhịp học:** hỏi lại về khối lượng tín chỉ trước khai giảng, vì nhóm này đăng ký nhiều hơn (trung vị 90 so với 60 tín chỉ).
- **Hỗ trợ:** liên hệ người chưa truy cập khi hệ thống đã mở. Giữ lời nhắc ngày 3 và ngày 7 cho người còn ghi danh.

### Persona 1: theo dõi sự sụt giảm, không chỉ mức hoạt động

Nhóm này có 8.780 lượt trượt hoặc rút, nhiều hơn persona 0 và 2 cộng lại (7.625). Dấu hiệu ban đầu khá mờ: ở tuần đầu, 19,9% số người về sau trượt hoặc rút không có click nào, so với 16,1% ở số người đạt. Đến tuần 5 (tính từ tuần 0), khoảng cách rõ hơn: 29,1% so với 19,2%.

- **Nội dung:** học liệu tự học ngắn, có điểm tự kiểm tra, không bắt buộc đăng forum.
- **Nhịp học:** hiển thị tiến độ hằng tuần và nhắc trước hạn nộp.
- **Hỗ trợ:** gửi lời nhắc tự động, chi phí thấp khi người học nghỉ hai tuần liên tiếp, và chỉ chuyển cho giảng viên khi họ còn bỏ lỡ bài nộp. Riêng việc nghỉ học là dấu hiệu yếu: trong 6 tuần đầu, 24,1% số người về sau trượt hoặc rút có hai tuần liền không click, nhưng ở số người đạt cũng có 17,0% (tính trên người còn ghi danh đủ 6 tuần).

### Persona 2: liên hệ trực tiếp từ những tuần đầu

Nhóm này vẫn ghi danh (chỉ 9,2% rút khóa) nên còn cơ hội liên hệ. Tỷ lệ không có click nào tăng từ 36,4% ở tuần 0 lên 52,4% ở tuần 4 và 70,6% ở tuần 8.

- **Nội dung:** hướng dẫn bắt kịp bài và ví dụ mẫu cho bài nộp đầu tiên.
- **Nhịp học:** chia hạn nộp thành các mốc nhỏ, cho phép nộp bù trong thời gian ngắn.
- **Hỗ trợ:** ưu tiên giảng viên liên hệ cá nhân ngay khi người học bỏ lỡ bài đầu tiên, và hoàn tất vòng liên hệ đầu trước tuần 4.

### Persona 3: duy trì, hạn chế nhắc nhở

- **Nội dung:** tài liệu nâng cao và bài tập thử thách tùy chọn.
- **Nhịp học:** cho phép học trước.
- **Hỗ trợ:** mời làm người hướng dẫn cùng khóa. Vẫn cần theo dõi điểm, vì 16,0% nhóm này trượt hoặc rút mà chỉ số engagement không cảnh báo trường hợp nào.

### Thứ tự ưu tiên

1. **Persona 2** cho nguồn lực giảng viên: nguy cơ rất cao và vẫn còn ghi danh.
2. **Persona 1** cho nhắc nhở tự động: số người trượt hoặc rút lớn nhất, nhưng cần cách làm rẻ vì nhóm rất đông.
3. **Persona 0** cho quy trình trước khai giảng.
4. **Persona 3** chỉ cần duy trì.

Con số chi phí 59.190 ở mục 4 chưa phản ánh thứ tự này: 59,0% số lượt được tính vào chi phí thuộc persona 0, trong khi phần lớn người rút của nhóm đó đã rời đi trước khai giảng. Khi lập ngân sách, nên tính riêng chi phí cho từng persona.

Các đề xuất trên dựa trên dữ liệu quan sát, chưa có thử nghiệm nào chứng minh hiệu quả. Nên thử trên một nhóm nhỏ có đối chứng trước khi áp dụng rộng.

## 6. Hạn chế và hướng cải thiện

| Hạn chế | Ảnh hưởng | Hướng cải thiện |
|---|---|---|
| Một số biến là mô phỏng: đăng nhập, video, forum, thiết bị, giờ học | Quan hệ liên quan tới các biến này phản ánh một phần cách sinh dữ liệu. Các kết quả về click, số ngày hoạt động và số bài bỏ lỡ dựa trên dữ liệu OULAD thật | Thay bằng log thật của nền tảng |
| Chỉ số và persona tính trên cả khóa | Chưa dùng được để dự báo sớm giữa khóa | Tính lại từ dữ liệu cắt theo tuần, ví dụ 4 tuần đầu |
| Người rút sớm có ít thời gian hoạt động hơn | Khoảng cách giữa các nhóm kết quả bị phóng đại một phần | So sánh trong cùng khoảng thời gian, như ở mục 3.4 |
| Ngưỡng engagement 25 và chi phí 10 đơn vị là giả định | Tỷ lệ nguy cơ và tổng chi phí thay đổi theo hai con số này | Nhóm và đơn vị vận hành cùng chốt |
| Một người có thể học nhiều môn hoặc nhiều đợt | Các dòng không hoàn toàn độc lập | Phân tích thêm ở cấp người học |
| Dữ liệu của một trường, năm 2013–2014 | Chưa chắc đúng với nền tảng khác | Kiểm tra lại trên dữ liệu mới |

## 7. Tái lập kết quả

- EDA: `notebooks/01_DA_EDA/DA_EDA.ipynb` và `DA_EDA_clean_check.ipynb`, cách chạy ghi trong `notebooks/01_DA_EDA/README.md`.
- Mục 3.4, 4 và 5: `python notebooks/01_DA_EDA/persona_link.py`, tạo Hình 5 và năm bảng `outputs/persona*.csv`.
