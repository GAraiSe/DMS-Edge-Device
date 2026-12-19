# Bảng Checkpoint Triển khai DMS & Đối chiếu Đối thủ Thị trường 2026

- **Dự án:** `D:\Kì 5\BTL_HTN` (DMS Edge AI + STM32 + Android 2-Mode)
- **Cập nhật lần cuối:** 18/12/2026
- **Trạng thái hiện tại:** **Đạt CP-1 (`4.45 / 10`)** — Hoàn tất 6/16 issue lõi phần mềm (`DMS-01` → `DMS-05`, `DMS-07`, phần code `DMS-06`), 14/14 unit test sẵn sàng.
- **Hệ trọng số đánh giá (đồng bộ Báo cáo Thị trường DMS 2026):**
  - Chi phí & TCO: **25%** | App & Hỗ trợ UX: **25%** | Hiệu năng AI: **15%** | Chất lượng & Độ tin cậy: **15%** | Khả năng mở rộng: **10%** | Thị trường & Pháp lý: **10%**.

---

## 1. Bảng Tiến độ Điểm số qua từng Checkpoint vs. Đối thủ 2026

| Mốc / Đối thủ | Chi phí (25%) | App & UX (25%) | Hiệu năng (15%) | Chất lượng (15%) | Mở rộng (10%) | Thị trường (10%) | **Tổng điểm** | Vị thế so với thị trường |
|---|---|---|---|---|---|---|---|---|
| **CP-0 (Nguyên mẫu gốc BTL HTN)** | 6.0 | 2.0 | 4.5 | 3.0 | 4.0 | 2.0 | **3.73** | Thấp hơn toàn bộ đối thủ thương mại |
| **CP-1 (HIỆN TẠI — 18/12/2026)** | **6.5** | **2.5** | **5.5** | **4.5** | **4.5** | **2.5** | **4.45** | **+0.72 điểm**; vượt ngưỡng nguyên mẫu lab, hết lỗ hổng an toàn cơ bản |
| **CP-2 (Hoàn tất AI 4 lớp + Gaze/FaceID)** | 6.5 | 2.5 | 7.0 | 5.0 | 5.0 | 3.5 | **4.90** | Hiệu năng AI ban ngày ngang Viettel Cam10 AI & Jimi JC450 |
| **VietMap VM300 / Adsun / Navicom (VN)** | 8.0 | 4.0 | 3.0 | 7.0 | 6.0 | 8.0 | **5.90** | Đối thủ VN phổ thông (chủ yếu cam nghị định, AI yếu) |
| **Seeing Machines / Smart Eye AIS (Tier-1)** | 3.5 | 3.5 | 9.5 | 9.5 | 7.5 | 8.5 | **6.20** | Đỉnh cao AI & độ bền, nhưng quá đắt và thiếu App tài xế |
| **Driver Tech App / Nexar (Smartphone)** | 9.5 | 8.0 | 3.5 | 3.0 | 4.5 | 5.0 | **6.30** | Rẻ & App tốt nhưng mù đêm, nóng máy, không bền |
| **BA GPS BA-SmartCamera (VN)** | 7.5 | 4.5 | 5.5 | 7.5 | 7.0 | 9.0 | **6.55** | Mạnh pháp lý VN, yếu App & AI |
| **Streamax AD Plus 2.0 / Teltonika DSM** | 5.5 | 4.5 | 8.0 | 8.5 | 8.5 | 7.5 | **6.58** | Chuẩn B2B cứng cáp, App quản lý nghèo nàn |
| **Viettel Cam10 DASHCAM AI (VN)** | 7.5 | 5.0 | 7.0 | 7.5 | 7.5 | 9.0 | **6.95** | Đầu bảng nội địa VN, nhưng App trung bình & có phí duy trì |
| **Jimi IoT JC450 + Tracksolid Pro (ODM)** | 7.5 | 5.5 | 7.0 | 7.5 | 8.0 | 7.5 | **6.98** | ODM mạnh phần cứng, App Tracksolid UX cũ |
| **CP-3 (Hoàn tất App Android Mode A + B)** | **8.0** | **8.5** | **7.0** | **5.5** | **6.5** | **4.5** | **7.10** | **Bứt phá vượt toàn bộ đối thủ VN & ODM** (chỉ sau Samsara 0.15đ) |
| **Samsara CM34 / Motive AI (SaaS Mỹ)** | 2.0 | 9.0 | 9.0 | 9.0 | 9.5 | 8.5 | **7.25** | Đỉnh cao thị trường toàn cầu, nhưng bị trói phí SaaS đắt đỏ |
| **CP-4 (Camera 940nm NIR + CAN/Watchdog)** | **8.0** | **8.5** | **8.0** | **7.0** | **7.5** | **5.5** | **7.68** | **Vượt cả Samsara/Motive** nhờ Chi phí thấp + Zero-SIM + NIR |
| **CP-5 (Mục tiêu Thương mại: UPS + RK3576 + QCVN)** | **9.0** | **9.0** | **8.0** | **7.5** | **8.0** | **6.5** | **8.28** | **Dẫn đầu phân khúc SME & xe cá nhân tại Việt Nam 2027–2028** |

---

## 2. Chi tiết từng Checkpoint & Tiêu chí Đánh dấu Hoàn thành

### Checkpoint 1 (`CP-1`) — Ổn định Lõi Edge & Vá Lỗi An toàn Cơ bản
**Trạng thái:** `[x] ĐÃ HOÀN THÀNH (18/12/2026)` | **Điểm đạt:** `4.45 / 10`

- [x] **`DMS-01` — Vá lỗ hổng che/lệch camera:** Đã thêm `is_frame_occluded()` + `PERCLOSTemporalEngine.update_no_face()` trong `temporal_engine.py`, nối vào `main.py` và `web_server.py`. Che ống kính ≥5s hoặc mất mặt ≥10s kích hoạt `ALERT_LEVEL_2_CRITICAL`. *(Đạt yêu cầu che khuất ≤10s của Euro NCAP 2026, ngang ngưỡng phát hiện cơ bản của Streamax/Samsara).*
- [x] **`DMS-02` — Bật gục đầu mặc định & cảnh báo quay đầu (`yaw`):** `enable_pose_alert=True` mặc định, thêm hiệu chuẩn baseline `yaw` trong `face_stage.py`, cảnh báo `|yaw| ≥ 35°` (3s Warning / 5s Critical). *(Bắt kịp logic phát hiện quay đầu của Viettel Cam10 AI & Jimi JC450).*
- [x] **`DMS-03` — Chống tràn ổ đĩa, sửa rò rỉ thread & ưu tiên H.264:** Đổi sang `ThreadPoolExecutor(max_workers=2)`, thêm FIFO quota `max_events_storage_mb=500`, ưu tiên H.264 trên Linux/Jetson và `mp4v` trên Windows.
- [x] **`DMS-04` — Thống nhất giao thức UART STM32 & nối vào Web Dashboard:** Sửa bug ngược dấu servo ở `MockSTM32Worker`, đánh dấu `@deprecated` 2 bản giao thức lệch pha (`hal/dms_core.h`, `stm32_sim/dms_wire.c`), tích hợp `--serial-port`/`--mock-stm32` vào `web_app.py`.
- [x] **`DMS-05` — Dọn nợ kỹ thuật, HUD & script Jetson:** Vẽ `yaw` + `distraction` lên HUD, xóa biến chết `window_frames`, khóa `--int8` yêu cầu `--calib`, thêm `pyserial`/`Pillow` vào `setup_jetson.sh`, tạo `.gitignore`.
- [x] **`DMS-06` (Phần Code) — Tích hợp nhánh `drowsy_prob`:** Kết hợp `core_pred.drowsy_prob ≥ 0.70` liên tục ≥2.5s vào bộ lọc cảnh báo sớm.
- [x] **`DMS-07` — Gỡ phụ thuộc `torch` khỏi TensorRT:** Viết `_CudaRuntime` dùng `ctypes` gọi trực tiếp `libcudart.so` + ưu tiên `TensorrtExecutionProvider` trong `_OnnxRunner` (tiết kiệm ~2 GB RAM/đĩa trên Jetson).

**Khoảng cách còn thua đối thủ ở CP-1:** Chưa có App Android (thua Samsara/Motive 6.5đ, thua Viettel 2.5đ), chưa có NIR 940nm (mù ban đêm), chưa có CAN/OBD-II lọc báo giả và chưa có phần cứng ô tô.

---

### Checkpoint 2 (`CP-2`) — Hoàn thiện Bộ Model AI 2026
**Trạng thái:** `[/] ĐANG THỰC HIỆN (Đã xong code Eye Gaze & Face ID)` | **Điểm mục tiêu:** `4.90 / 10`

- [ ] **`DMS-06` (Phần Colab GPU):** Chạy xong NB02 RGB v5 & NB04 v5 (4 lớp `C0_safe_driving`, `C1_texting`, `C2_phone_calling`, `C3_other_distractions`), xuất `.onnx` mới vào `models/` và cập nhật `distraction_labels.json`.
- [/] **`DMS-08` — Bổ sung AI nâng cao:**
  - [x] Eye Gaze tracking (`EyeGazeEstimator` trong `src/dms/driver_analytics.py`, tích hợp vào `web_server.py` — hỗ trợ drop-in ONNX).
  - [x] Nhận diện khuôn mặt tài xế Face ID (`DriverFaceID` + `POST /api/driver/enroll`, hỗ trợ drop-in MobileFaceNet ONNX).
  - [ ] Phát hiện không thắt dây an toàn & hút thuốc (*cần tập dữ liệu cabin bổ sung trên Colab*).

---

### Checkpoint 3 (`CP-3`) — Hệ sinh thái App Android 2 Chế độ (Điểm Bứt phá Thị trường)
**Trạng thái:** `[/] ĐANG THỰC HIỆN (Đã dựng xong nền tảng Mode A, MediaMTX WebRTC & Mode B LiteRT)` | **Điểm mục tiêu:** `7.10 / 10` *(Vượt Viettel Cam10 AI, BA GPS, Jimi JC450, VietMap, Tier-1)*

- [/] **`DMS-09` — Android Companion App (Mode A — Zero-SIM, Kotlin + Jetpack Compose):**
  - [x] Khởi tạo dự án `android/` (Jetpack Compose Material 3, `WifiLock`, `EdgeApiClient` kết nối LAN/Wi-Fi Direct, 3 tab: Giám sát / Điểm an toàn + Face ID / Sự kiện).
  - [x] Cảnh báo giọng nói tiếng Việt tự nhiên (`VietnameseVoiceAlert.kt` dùng `TextToSpeech` có cooldown).
  - [x] Chấm điểm lái xe an toàn (`DriverSafetyScorer` 0–100 trên Edge + hiển thị realtime trên App).
  - [ ] Ghép nối tự động 1 chạm qua BLE GATT & lưu lịch sử SQLite ngoại tuyến trên Android.
- [x] **`DMS-10` — MediaMTX + WebRTC + Xác thực API:**
  - [x] Tạo `deploy/mediamtx.yml` & `scripts/start_webrtc_edge.sh` (GStreamer `x264enc tune=zerolatency` → MediaMTX WebRTC `:8889/dms`).
  - [x] Bổ sung Bearer Token Auth (`--api-token`), CORS và endpoint `/api/safety-score`, `/api/driver/enroll` trong `web_server.py`.
- [/] **`DMS-11` — Android Standalone App (Mode B — 0đ Hộp AI):**
  - [x] Khởi tạo `LiteRtDmsAnalyzer.kt` dùng Google LiteRT + điều tiết FPS theo nhiệt độ (`15 → 10 → 8 FPS`).
  - [ ] Chuyển đổi `dms_multitask_static.onnx` sang `.tflite`, copy vào `android/app/src/main/assets/` và test thực tế trên màn hình Android ô tô.

---

### Checkpoint 4 (`CP-4`) — Phần cứng Ô tô & Quang học Chuyên dụng
**Trạng thái:** `[ ] CHƯA LÀM` | **Điểm mục tiêu:** `7.68 / 10` *(Vượt luôn Samsara / Motive 7.25)*

- [ ] **`DMS-12` — Quang học 940nm NIR Global Shutter:**
  - [ ] Thay webcam RGB bằng module OV9281 / AR0234 940nm Global Shutter + lọc thông dải 940nm ±10nm + LED IR kích xung đồng bộ shutter.
  - [ ] Fine-tune model đa tác vụ trên dữ liệu ảnh NIR/Grayscale để hoạt động ổn định ban đêm, ngược đèn pha và xuyên kính râm (*khắc phục hoàn toàn điểm yếu chí mạng của Driver Tech / Nexar & các cam RGB giá rẻ*).
- [ ] **`DMS-13` — Nâng cấp MCU Ô tô (STM32G474 / ESP32-S3 + TJA1042 CAN):**
  - [ ] Đọc tốc độ xe (`>10–15 km/h`) & tín hiệu xi-nhan qua CAN/OBD-II để **chặn báo giả** khi dừng đèn đỏ hoặc rẽ (*ngang chuẩn Streamax / Smart Eye*).
  - [ ] Bật Hardware Watchdog (`IWDG`) + MOSFET power-cycle tự khởi động lại hộp AI nếu mất heartbeat >10s.
  - [ ] Nâng cấp giao thức UART sang **COBS + CRC16** (10 Hz), gắn IMU phát hiện va chạm, nút cứng Mute/SOS, **bỏ hoàn toàn Servo**.

---

### Checkpoint 5 (`CP-5`) — Thương mại hóa, Độ bền Công nghiệp & Pháp lý Việt Nam
**Trạng thái:** `[ ] CHƯA LÀM` | **Điểm mục tiêu:** `8.28 / 10` *(Dẫn đầu thị trường SME & cá nhân VN)*

- [ ] **`DMS-14` — Nguồn Ô tô ISO 16750-2 & Siêu tụ UPS:**
  - [ ] Mạch nguồn 9–32V chống xung Load Dump (`SM8S24A`) & sụt áp đề nổ 6V.
  - [ ] Cụm siêu tụ UPS duy trì 15–20s khi tắt khóa ACC để MCU ra lệnh hộp AI đóng file video và shutdown sạch.
- [ ] **`DMS-15` — OS Công nghiệp & Tối ưu BOM (RK3576):**
  - [ ] Read-only RootFS + OverlayFS (chống hỏng thẻ nhớ), `systemd` auto-start <20s, thermal daemon hạ FPS trước 95°C, OTA phân vùng A/B.
  - [ ] Benchmark & port sang **Rockchip RK3576** (có sẵn hardware H.264/H.265 encoder, hạ giá bán lẻ về 3.5–4.5 triệu VNĐ so với Jetson Orin Nano $399).
- [ ] **`DMS-16` — Bảo mật & Tuân thủ Pháp lý Việt Nam:**
  - [ ] Mã hóa clip AES-256-GCM + nút **Privacy Mode** (Edge-only, không lưu/tải mặt tài xế) tuân thủ **Luật 91/2025/QH15 & NĐ 356/2025**.
  - [ ] Module 4G tùy chọn cho gói doanh nghiệp (B2B Fleet): lưu trữ ảnh/hành trình ≥72h và truyền Cục CSGT chuẩn **QCVN 06:2024/BCA** & **Nghị định 319/2026/NĐ-CP** (hiệu lực 01/07/2027).

---

## 3. So sánh Nhanh Điểm Mạnh / Điểm Yếu với 3 Đối thủ Trọng điểm tại Việt Nam

| Tiêu chí | Dự án của bạn (mục tiêu CP-5) | Viettel Cam10 AI (6.95đ) | BA GPS SmartCamera (6.55đ) | Samsara CM34 (7.25đ) |
|---|---|---|---|---|
| **Giá phần cứng & Phí tháng** | ~3.5–4.5tr VNĐ, **0đ/tháng (Zero-SIM)** | ~4–6tr + phí SIM/server hàng năm | ~4–6tr + phí dịch vụ hàng năm | $350–500 + **$30–50/xe/tháng** (HĐ 3–5 năm) |
| **App cho tài xế & quản lý** | **2 chế độ (Mode A + Mode B)**, WebRTC, giọng nói VN, Safety Score | App quản lý cơ bản (5.0đ), ít tính năng cho tài xế | App nặng tính giám sát hành trình (4.5đ) | Rất mạnh (9.0đ) nhưng tách 2 app, thiết kế cho xe tải Mỹ |
| **Khả năng lọc báo giả & Ban đêm** | 940nm NIR + CAN tốc độ/xi-nhan (CP-4) | IR cơ bản, lọc theo GPS tốc độ | IR cơ bản, AI hạn chế | Rất tốt (IR + OBD-II/J1939) |
| **Lợi thế thắng trận (Winning Wedge)** | **TCO rẻ nhất + App tài xế tốt nhất + không trói thuê bao** | Thương hiệu & hạ tầng 4G/CSGT sẵn | Phủ sóng vận tải khách/tải truyền thống | Hệ sinh thái doanh nghiệp lớn toàn cầu |
