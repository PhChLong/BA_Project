# Deploy (Module 6)

| Thành phần | File chính | Nơi deploy | Live link |
|---|---|---|---|
| API (FastAPI) | `app/api.py` | Render free tier (`render.yaml`), hoặc Hugging Face Spaces (`Dockerfile`) | https://learner-segmentation-api-is81.onrender.com/docs |
| Dashboard (Streamlit) | `app/dashboard.py` | Streamlit Community Cloud | https://baproject-hust20261.streamlit.app/ |

Cả hai dùng chung `app/service.py` để gán segment. Dashboard không gọi API qua mạng, nên API ngủ đông thì dashboard vẫn chạy.

## Chạy trên máy

```
pip install -r requirements.txt
uvicorn app.api:app --reload          # http://localhost:8000/docs
streamlit run app/dashboard.py        # http://localhost:8501
python -m pytest
```

Chạy mọi lệnh từ thư mục gốc repo.

## Endpoint

| Endpoint | Tác dụng |
|---|---|
| `GET /health` | Server đã load xong model chưa |
| `POST /predict` | Nhận 11 trường hoạt động thô, trả `cluster_id`, persona, khuyến nghị, `fade_alert`, `segment_margin` |
| `GET /learners/{id_student}` | Segment của learner có sẵn, mỗi khóa học một phần tử |
| `GET /personas` | Mô tả, số liệu và khuyến nghị của 4 persona |

Input sai khoảng, mâu thuẫn hoặc sai tên trường trả về 422. Ví dụ input có sẵn trong Swagger.

- `fade_alert`: luật phụ cho cụm 1, vì cụm này lẫn cả người học tốt lẫn người bỏ học. Bật khi `recency_frac > 0.3` hoặc `activity_trend <= 0.05`. Trên dữ liệu lịch sử, 99.0% số learner bị cảnh báo có kết quả Fail/Withdrawn, và luật bắt được 74.2% số Fail/Withdrawn trong cụm 1. Ngưỡng được chọn và đo trên cùng một bộ dữ liệu cả khóa, nên đây là mô tả lịch sử, không phải độ chính xác dự báo sớm.
- `segment_margin`: 1 − (khoảng cách tới tâm gần nhất / tâm gần thứ hai). Gần 0 nghĩa là learner nằm giữa 2 cụm.

## Deploy API lên Render

1. Đăng nhập render.com bằng GitHub, chọn **New → Blueprint**, chọn repo này. Render tự đọc `render.yaml`.
2. Chọn nhánh `master` (sau khi merge) và bấm **Apply**.
3. Kiểm tra `https://<tên-service>.onrender.com/health` trả `"status": "ok"`.

## Deploy dashboard lên Streamlit Community Cloud

1. Đăng nhập share.streamlit.io bằng GitHub, chọn **Create app** từ repo này.
2. Nhánh `master`, main file `app/dashboard.py`. Trong **Advanced settings** chọn Python 3.13.
3. Streamlit dùng `app/requirements.txt` vì file này nằm cạnh main file.

## Giới hạn

- **Cold start:** gói free của Render và Streamlit cho app ngủ khi không có người dùng. Mở cả hai link vài phút trước khi demo, và quay sẵn video dự phòng.
- **Log mất khi restart:** ổ đĩa gói free là tạm thời. `logs/predictions.jsonl` (đường dẫn đổi bằng biến `PREDICTION_LOG`) không còn sau mỗi lần deploy hoặc ngủ. Muốn giữ lâu cần database ngoài.
- **API không có xác thực:** chỉ phù hợp để demo với dữ liệu OULAD đã ẩn danh.
- **Learner đang học dở:** `recency_frac`, `activity_trend` và `n_missed_assessments` được train trên cả khóa. Gửi dữ liệu giữa khóa có thể cho sai segment. Muốn dự báo sớm cần train model riêng trên dữ liệu cắt theo tuần.
- **Đổi phiên bản scikit-learn:** `pipeline.joblib` được lưu bằng 1.8.0. Đổi phiên bản thì phải chạy lại `src/train_model.py`.
