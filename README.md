# Fraud Detection 
#  Chạy trên máy (Windows PowerShell)

## 1. Tạo môi trường và cài thư viện
```powershell
cd "F:\Intro to BA\deploy"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
```
- Cần Python 3.12 trở lên cho `requirements.txt`. Nếu máy dùng Python 3.11 và pip báo lỗi `xgboost==3.4.1`,
  dùng bản nới lỏng `requirements-local.txt` (tạo file này với nội dung bên dưới) rồi cài bằng
  `python -m pip install -r requirements-local.txt -r requirements-dev.txt`:
```
xgboost>=3.0,<3.3
evidently>=0.7
scikit-learn>=1.5
joblib>=1.3
numpy>=1.26
pandas>=2.1
fastapi>=0.110
uvicorn>=0.29
pydantic>=2.6
streamlit>=1.35
httpx>=0.27
```

## 2. Kiểm tra
```powershell
python -m pytest -q tests      # kỳ vọng: 17 passed (gồm đối chiếu với điểm Test thật và test giám sát)
```

## 3. Chạy ứng dụng
**Cách nhanh (chỉ giao diện, tự chấm điểm bằng model):**
```powershell
streamlit run ui/streamlit_app.py      # mở http://localhost:8501
```
**Cách đầy đủ (giao diện gọi API):** mở 2 cửa sổ PowerShell, cả hai đều `cd` vào `deploy` và kích hoạt `.venv`.
```powershell
# Cửa sổ 1 - API (tài liệu tại http://localhost:8000/docs)
uvicorn app.main:app --port 8000

# Cửa sổ 2 - Giao diện
$env:API_URL = "http://127.0.0.1:8000"
streamlit run ui/streamlit_app.py
```
Thử API nhanh: vào http://localhost:8000/docs → `POST /score` → *Try it out* → *Execute*.

## 4. Dùng giao diện
Thanh bên trái: menu 4 màn hình (**Overview**, **Human review**, **Business cost**, **Monitoring**), đồng hồ luồng dữ liệu
(**+1 step**, **Run to end**; 1 step = 1 giờ) và mục **⚙️ Simulation settings** (nguồn dữ liệu, số giao dịch/step, số step, α, giới hạn review/step, Reset). **Overview** là trang tổng quan: KPI, cảnh báo theo loại giao dịch, xu hướng, ca cần chú ý, trạng thái ca và khối lượng việc của analyst (phân công mô phỏng). Mục **Data source**: *Synthetic stream* (giả lập) hoặc *Real PaySim test sample* (mẫu ~22 nghìn giao dịch Test thật, trải đều 118 step, nhãn gian lận thật; 5 trường rủi ro vốn là dữ liệu synthetic của dự án).

**🧑‍💼 Human review**
1. Bấm **▶ Start review session**. Các ca có điểm trong vùng review (0.010 – 0.340) hiện ra từng ca một.
2. Xem các khối thông tin (màu xanh = bình thường, vàng = đáng ngờ, đỏ = rủi ro cao) và lý do SHAP.
3. Bấm **✅ Approve** hoặc **🚫 Confirm fraud**. App báo ngay đúng hay sai.
4. **⏹ Stop session** để dừng. Phần *Analyst performance* bên dưới cho biết số ca đúng/sai, accuracy, tiền chặn được và để lọt.
5. Quyết định được ghi vào `logs/analyst_decisions.jsonl`. Mục *Demo tools* có nút mô phỏng analyst tự xử lý hàng đợi.

**💰 Business cost**
- Thẻ KPI: gian lận đã xảy ra, % giá trị chặn được, thiệt hại tránh được, block precision, FPR auto-block so với mức 1.51%.
- 8 biểu đồ: chi phí lũy kế, thiệt hại tránh được, tỷ lệ phát hiện, gian lận chặn/lọt mỗi step, thành phần chi phí, FPR,
  tải review, kết quả các ca bị chặn.
- Bật **Live updates** và chọn chu kỳ (10 phút / 1 phút / 10 giây demo): mỗi lần làm mới, đồng hồ tiến thêm 1 giờ và biểu đồ cập nhật.

## 5. Module 7 — Giám sát (Monitoring)
Trong giao diện chọn **📈 Monitoring** ở thanh bên.
- **Monitoring data:** *Synthetic stream* (luồng cân bằng, nên dùng để xem) hoặc *Real Test sample* (xem ghi chú bên dưới).
- **Inject drift (demo):** chèn drift từ một step nào đó rồi chấm lại bằng model thật.
  - *Amount inflation*: số tiền giao dịch hợp lệ tăng ×3 → drift đầu vào, FPR auto-block vượt 1.51% → khuyến nghị **re-threshold T_block**.
  - *Fraud evasion*: gian lận giống giao dịch bình thường → **không có drift đầu vào nhưng VDR tụt mạnh** → khuyến nghị **retrain**. Chỉ chỉ số hiệu năng (cần nhãn) bắt được.
- **Window size / Label delay / Replay up to step:** cỡ cửa sổ, độ trễ nhãn gian lận, và tua luồng dữ liệu.
- Biểu đồ drift (PSI từng feature, phân phối điểm), hiệu năng theo cửa sổ (VDR, FPR, precision/recall, PR-AUC, calibration, review load, chi phí), bảng trigger 🟢🟡🔴 và gợi ý T_block mới.
- Nút **Generate Evidently report** tạo `reports/drift_report.html` (có thể tải về hoặc xem ngay trong app).

Chạy dòng lệnh (không cần giao diện), kết quả vào thư mục `reports/`:
```powershell
python -m monitoring.run --scenario evasion --start 20 --window 4 --delay 1
python -m monitoring.run --source real --window 24
```
Luật trigger nằm ở `monitoring/triggers.json` (sửa được, không cần sửa code).

**Dữ liệu thật:** thư mục `data/` đã có mẫu phân tầng theo step của Valid (~21 nghìn dòng, làm tham chiếu) và Test (~22 nghìn dòng, làm luồng production). Khối lượng giao dịch mỗi step của PaySim rất lệch (nhiều step chỉ vài dòng, có step hàng nghìn dòng), nên chọn cửa sổ **24 step (1 ngày)**; app bỏ qua cửa sổ dưới 150 dòng. Muốn thay mẫu khác, ghi đè 4 file `*_sample.parquet` / `*_predictions_sample.parquet` (cùng tên) trong `data/`.

## 6. Ngưỡng quyết định
`app/engine.py → tier()` đọc `artifacts/model_config.json`:
`< 0.01001` tự duyệt · `0.01001 – 0.34` human review · `≥ 0.34` tự chặn. Muốn đổi ngưỡng chỉ cần sửa file config.

## 7. Lỗi thường gặp
| Triệu chứng | Cách xử lý |
|---|---|
| `No module named 'fastapi'` | Chưa kích hoạt `.venv` hoặc chưa `pip install` |
| `No matching distribution ... xgboost==3.4.1` | Python 3.11: dùng `requirements-local.txt` |
| Trang trống, biểu tượng đang chạy | Đang chấm điểm; chờ vài giây. Nếu đã đặt `API_URL`, kiểm tra cửa sổ API đang chạy |
| `APP_MODE=... ./start.sh` lỗi | Lệnh này chỉ cho Linux/Docker, không dùng trên Windows |
