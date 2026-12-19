# Khung 8 bước thiết kế hệ thống DMS Edge AI + STM32 Blue Pill (PC / Jetson & Android)

Hệ thống giám sát tài xế (Driver Monitoring System — DMS): phát hiện buồn ngủ, mất tập trung theo thời gian thực tại biên (**PC Windows / NVIDIA Jetson**), kết nối **UART hai chiều tới vi điều khiển STM32 Blue Pill (F103C8)** để kích hoạt cảnh báo vật lý (**OLED SSD1306, LED, Buzzer, Servo**), và tùy chọn đồng bộ trạng thái lên **Firebase Realtime Database** qua hàng đợi SQLite offline.

| # | Bước | Nội dung chính |
|---|---|---|
| 1 | Xác định nhu cầu | Đối tượng dùng, bài toán lõi (buồn ngủ, ngáp, gục/quay đầu, 4 nhóm mất tập trung) & cảnh báo vật lý qua STM32 |
| 2 | Thông số kỹ thuật | FPS, độ trễ (< 10 ms CPU / TensorRT FP16), giao thức UART 115200 8N1 (CRC16, ACK), ngưỡng cảnh báo |
| 3 | Kế hoạch (3 tuần) | Hợp nhất AI Edge (`YuNet + MobileNetV4 Core RGB + Distraction 4 lớp`) + luồng phần cứng **STM32 Blue Pill** + Cloud Firebase |
| 4 | Sơ đồ khối tổng thể | Luồng `Camera → AI Edge (YuNet + MobileNetV4 Core + Distraction + PERCLOS) ⇄ UART CRC16 ⇄ STM32 (OLED/LED/Buzzer/Servo) + SQLite/Firebase` |
| 5 | Sơ đồ khối con | Chi tiết 4 khối: Face Align YuNet 5-landmark, MobileNetV4 Core RGB & Distraction 4 lớp, PERCLOS Temporal Engine, Cầu nối UART STM32 (`0x10/0x11`) |
| 6 | Phương án tối ưu | So sánh `MobileNetV4 RGB` vs `2d106det` vs `MediaPipe` vs `YOLO11n`, tối ưu đa luồng không chặn vòng AI |
| 7 | Kiểm thử mô phỏng | Unit/Integration tests (AI + PERCLOS + RingBuffer + STM32 wire vector + Mock STM32), stress test |
| 8 | Triển khai & nghiệm thu | Chạy thật trên PC Windows / Jetson + nối STM32 Blue Pill thật + Firebase & hồ sơ nghiệm thu |

---

## Bước 1: Xác định nhu cầu

- **Người dùng:** tài xế ô tô con, xe tải, xe khách đường dài và đơn vị quản lý đội xe. Vận hành trên **camera màu RGB ban ngày** và **camera IR/thiếu sáng ban đêm**.
- **Bài toán lõi (AI Edge):**
  1. **Nhắm mắt kéo dài / Microsleep / PERCLOS:** nhánh `eye_head` & `drowsy_head` trên **MobileNetV4 MultiTask Core** (train trên ~12.400 ảnh mặt **màu RGB thật** đã crop chuẩn YuNet `112×112`) kết hợp lọc mượt EMA chống báo giả chớp mắt tự nhiên (100–300 ms).
  2. **Ngáp (Yawning):** nhánh `yawn_head` trên MobileNetV4 Core theo dõi tích lũy trong cửa sổ trượt 30 giây.
  3. **Hướng đầu (Head Pose):** ước lượng `Yaw / Pitch / Roll` từ 5 landmarks YuNet (tự hiệu chuẩn mốc `0°` trong 15 frame đầu + phím `c`), bắt gục đầu `pitch < -25°`.
  4. **Hành vi mất tập trung trong cabin (4 lớp gộp):** `C0_safe_driving`, `C1_texting` (`c1+c3`), `C2_phone_calling` (`c2+c4`), `C3_other_distractions` (`c5–c9`).
- **Cảnh báo vật lý độc lập mạng (STM32 Blue Pill F103C8):**
  - Giao tiếp **UART hai chiều (115200 8N1, CRC-16/CCITT-FALSE, ACK/NACK)** điều khiển **OLED SSD1306 (I2C)**, **LED (PC13)**, **Buzzer (PB0)** và **Servo (PA8, giới hạn 45°–135°)**.
  - Giữ hoạt động cảnh báo cục bộ hoàn toàn khi mất mạng Internet; tự phục hồi khi ngắt/cắm lại dây UART; timeout an toàn sau `1.5s`.

---

## Bước 2: Thông số kỹ thuật

| Hạng mục | Edge AI (Windows PC / Jetson Orin) | Vi điều khiển STM32 Blue Pill (F103C8) |
|---|---|---|
| Đầu vào | Camera `640×480` (USB DSHOW / V4L2 / CSI GStreamer) | UART TTL **3.3 V**, `115200 baud, 8N1` (`PA9 TX`, `PA10 RX`, chung `GND`) |
| Mô hình AI | `face_detection_yunet_2023mar.onnx` (232 KB) + **`dms_multitask_static.onnx`** (11.28 MB FP32, `112×112`) + **`dms_distraction_static.onnx`** (10.0 MB FP32, `224×224`, 4 lớp) | Firmware STM32duino (`firmware/stm32_arduino/DMS_Node`) & HAL sim (`firmware/stm32_sim`) |
| Tốc độ thực đo | **Avg `9.7–12.7 ms` (`78–103 FPS`)** trên CPU Windows (đủ 3 model); ≥ 30 FPS TensorRT FP16 trên Jetson | Heartbeat `0.5s`, ACK timeout `0.3s` (tối đa 2 lần thử lại), watchdog mất kết nối `1.5s` |
| Giao thức dây | Frame `A5 5A | ver=01 | type | seq8 | len | payload | crc16-le` | Type `0x10` (AI→MCU, 19 B: state, level 0–3, EAR/MAR/Pose/dX); Type `0x11` (MCU→AI, 10 B: ACK, LED, Buzzer, Servo, OLED, Error) |
| Ngưỡng cảnh báo | Cửa sổ trượt thực `30s` (`dt_sec`): **Cấp 1** (`PERCLOS ≥ 15%`, ngáp, quay đầu/mất tập trung); **Cấp 2** (nhắm mắt `≥ 1.5s`, `PERCLOS ≥ 20%`, gục đầu `pitch < -25°`); **Cấp 3 SOS** (nhắm mắt `≥ 5.0s`) | Level 0: bình thường; Level 1: LED + OLED; Level 2–3: LED + Buzzer + OLED cảnh báo; Servo bám `delta_x` trong `45°–135°` |
| Lưu sự kiện & Cloud | `EventRingBuffer` (150 frame JPEG RAM → xuất MP4/JPG/JSON bất đồng bộ khi Cấp 2–3) | *(Mở rộng)* SQLite outbox → Firebase RTDB (`/devices/<id>/latest`, `events`, `system_status`) |

---

## Bước 3: Kế hoạch triển khai (3 tuần)

| Giai đoạn | Thời gian | Việc chính | Đầu ra (Deliverable) | Trạng thái |
|---|---|---|---|---|
| **1. Hoàn thiện AI Edge RGB & Cầu nối STM32** | **Tuần 1** (Ngày 1–7) | • Nâng cấp NB01 (v5): 3 bộ **màu RGB thật** (~12.4k ảnh, 83.3 MB), bắt buộc detect & crop mặt vuông 1:1 bằng YuNet (`margin=0.18`).<br>• Nâng cấp NB02 (ColorJitter RGB + chọn best checkpoint theo Mean F1 3 nhánh) & NB04 (gộp **4 lớp `C0–C3`** + `HorizontalFlip`).<br>• Chuẩn hóa cấu trúc `BTL_HTN` (`src/dms/`, `models/`, `firmware/`, venv `HTN`, `requirements.txt`).<br>• Tích hợp `src/dms/stm32_bridge.py` (`STM32UartWorker` + `MockSTM32Worker`) tương thích 100% firmware Blue Pill. | Pipeline AI + STM32 chạy mượt trên Windows (`~80–100 FPS` CPU), pass 10/10 unit/integration tests. | **Đã xong NB01 & code (~90%)** *(đang chạy NB02–NB04 RGB trên Colab để xuất model mới)* |
| **2. Kiểm thử tích hợp phần cứng STM32 & Bước 7** | **Tuần 2** (Ngày 8–14) | • Đồng bộ 2 model `.onnx` mới từ NB03 & NB04 về `models/`, hiệu chỉnh ngưỡng thực tế trên webcam màu.<br>• Nạp `firmware/stm32_arduino/DMS_Node` lên **STM32 Blue Pill** qua ST-Link; đấu nối USB–TTL 3.3 V, OLED SSD1306, LED, Buzzer, Servo (nguồn riêng).<br>• Chạy thật `python main.py --source 0 --serial-port COMx` xác minh ACK/NACK, độ trễ từ nhắm mắt → kêu còi, test rút/cắm lại dây UART.<br>• Chạy kiểm thử mô phỏng Bước 7 (Offline eval trên `manifest_test.csv`, stress test ánh sáng/kính cận). | Video/log kiểm chứng AI ↔ STM32 thật; báo cáo đánh giá Bước 7. | **Kế tiếp** |
| **3. Triển khai Jetson, Cloud Firebase & Nghiệm thu** | **Tuần 3** (Ngày 15–21) | • Copy `BTL_HTN/` lên **NVIDIA Jetson**, chạy `scripts/setup_jetson.sh` & `scripts/build_jetson_engine.sh models` biên dịch TensorRT FP16 (`dms_multitask_fp16.engine`, `dms_distraction_fp16.engine`).<br>• *(Tùy chọn)* Ghép luồng SQLite outbox + Firebase RTDB từ `edge_node` để giám sát từ xa.<br>• Chạy bền ngày/đêm, khóa ngưỡng cuối cùng và hoàn thiện báo cáo nghiệm thu. | Hệ thống hoàn chỉnh Jetson ↔ STM32 (+ Firebase); hồ sơ nghiệm thu. | **Chờ phần cứng** |

---

## Bước 4: Sơ đồ khối tổng thể (AI Edge ⇄ STM32 Blue Pill ⇄ Cloud)

```mermaid
flowchart LR
    Cam["Camera RGB / IR<br/>(640x480 USB/CSI)"] --> Cap["LatestFrameCamera<br/>(Drop stale frames)"]
    Cap --> RB["EventRingBuffer<br/>(150 frames JPEG RAM)"]
    Cap --> Face["FaceStage<br/>YuNet 320x320"]
    Cap -->|"3-5 FPS"| Dist["DistractionEngine<br/>MobileNetV4 4 lớp (C0-C3)"]
    Face --> Core["DMSCoreEngine<br/>MobileNetV4 MultiTask RGB (112x112)<br/>eye / yawn / drowsy"]
    Core --> Temp["PERCLOSTemporalEngine<br/>Cửa sổ thực 30s (dt_sec)"]
    Dist --> Temp
    Temp --> HUD["AlertManager<br/>HUD + Audio PC/Jetson"]
    Temp -->|"Cấp 2-3"| RB
    Temp -->|"Mailbox 1 mẫu<br/>(non-blocking)"| UART["STM32UartWorker<br/>115200 8N1, CRC16, ACK"]
    UART <-->|"Type 0x10 / 0x11"| MCU["STM32 Blue Pill F103C8<br/>OLED SSD1306 / LED / Buzzer / Servo"]
    Temp -.->|"Tùy chọn"| Cloud["SQLite Outbox → Firebase RTDB"]
```

---

## Bước 5: Sơ đồ khối con & Chi tiết kỹ thuật

### 5.1. Face Stage & Tiền xử lý (`face_stage.py`)
1. `LatestFrameCamera` luôn lấy khung `640×480` mới nhất (trên Windows dùng `CAP_DSHOW`, trên Jetson hỗ trợ V4L2 và CSI `nvarguscamerasrc`).
2. `FaceStage` chạy `face_detection_yunet_2023mar.onnx` (nạp từ byte buffer, không lỗi đường dẫn tiếng Việt trên Windows) mỗi 3 frame với làm mượt EMA.
3. Cắt vuông **1:1** quanh tâm mặt (`margin=0.18`), xoay thẳng theo trục 2 mắt khi nghiêng trong `3°–35°` ra `112×112` (khớp 100% tiền xử lý NB01 v5), đồng thời ước lượng `Yaw / Pitch / Roll` từ 5 landmarks YuNet (tự hiệu chuẩn mốc `0°` trong 15 frame đầu).

### 5.2. Nhánh Core MultiTask RGB (NB01–NB03) & Distraction 4 lớp (NB04)
- **Core MultiTask (`dms_multitask_static.onnx`, 11.28 MB FP32):** Backbone `MobileNetV4-Conv-Small` (`1×3×112×112`) → 4 đầu ra (`eye_logits`, `yawn_logits`, `drowsy_logits`, `pose_3d`), train trên **~12.400 ảnh màu RGB** đã bắt buộc detect & crop mặt bằng YuNet (`akahana`, `n7i5x9`, `c3rl/yawning-people` + 3% IR).
- **Distraction 4 lớp (`dms_distraction_static.onnx`, 10.0 MB FP32):** Gộp 10 lớp State Farm thành `C0_safe_driving` (`c0`), `C1_texting` (`c1+c3`), `C2_phone_calling` (`c2+c4`), `C3_other_distractions` (`c5–c9`), bật `HorizontalFlip(p=0.5)` khi train, làm mượt EMA xác suất + ngưỡng tin cậy `0.75`.

### 5.3. Máy trạng thái thời gian thực (`temporal_engine.py`)
- Tính toán theo **thời gian thực `dt_sec`** (chính xác ở mọi FPS: 15, 30, 60 FPS):
  - **Cấp 1 (Warning):** `PERCLOS ≥ 15%`, ngáp tích lũy `≥ 4.0s/30s`, quay đầu/mất tập trung liên tục `≥ 3.0s`.
  - **Cấp 2 (Critical):** nhắm mắt liên tục `≥ 1.5s`, `PERCLOS ≥ 20%`, gục đầu `pitch < -25°` → kích hoạt `EventRingBuffer` xuất clip MP4 + JPG + JSON.
  - **Cấp 3 (SOS gửi STM32):** nhắm mắt liên tục `≥ 5.0s`.

### 5.4. Cầu nối UART STM32 Blue Pill (`stm32_bridge.py` & `firmware/`)
- **Đấu dây Blue Pill F103C8 (TTL 3.3 V):**
  - `PA9 (TX)` ↔ USB–TTL `RX`, `PA10 (RX)` ↔ USB–TTL `TX`, `GND` chung.
  - `PB6/PB7` ↔ OLED SSD1306 I2C (`0x3c`), `PC13` ↔ LED, `PB0` ↔ transistor kích Buzzer, `PA8` ↔ Servo (nguồn servo riêng, chung GND).
- **Cơ chế chống nghẽn:** `STM32UartWorker` chạy luồng nền với mailbox 1 phần tử (luôn gửi trạng thái mới nhất, không bao giờ chặn vòng suy luận AI); hỗ trợ `--mock-stm32` để kiểm thử trọn bộ luồng mã hóa/giải mã không cần cắm board.

---

## Bước 6: Phương án tối ưu & Lý do chọn kiến trúc

| Kiến trúc | Ưu điểm thực tế | Nhược điểm | Kết luận |
|---|---|---|---|
| **YuNet + MobileNetV4 MultiTask RGB + Distraction 4 lớp + STM32** | 100% tự train trên 12.4k ảnh RGB đã crop mặt; chạy **~9.7 ms (103 FPS)** CPU & tối ưu tốt TensorRT FP16 trên Jetson; chịu kính/mờ tốt hơn landmark hình học | Cần dữ liệu train màu RGB sạch, đa dạng người (đã xử lý ở NB01 v5) | **CHỌN LÀM KIẾN TRÚC CHÍNH** |
| **YuNet + `2d106det.onnx` (106 landmarks EAR/MAR)** | Chạy nhanh, không cần train | Đã thử thực tế trên webcam nhưng predict chưa ổn định khi đeo kính / lệch góc | **Loại (đã gỡ khỏi pipeline)** |
| **MediaPipe Face Landmarker** | Ổn định trên Android/PC | Chạy CPU trên Jetson, không thuần ONNX/TensorRT | Chỉ tham khảo cho nhánh Android |
| **YOLO11n đơn tầng** | 1 pass gọn trên TensorRT | Cần dataset bbox đa lớp, tốn công chuẩn hóa nhãn lại từ đầu | Không chọn cho mốc 3 tuần |

---

## Bước 7 & Bước 8: Kiểm thử và Nghiệm thu

- **Kiểm thử tự động đã đạt (`tests/test_dms_pipeline.py`):** 10/10 PASS gồm YuNet, `dms_multitask_static.onnx`, `dms_distraction_static.onnx`, 5-landmark Head Pose, `PERCLOSTemporalEngine`, `EventRingBuffer`, và **giao thức dây STM32** (CRC-16/CCITT-FALSE, vector chuẩn `0x10`/`0x11`, `MockSTM32Worker`).
- **Kiểm thử phần cứng mục tiêu (Tuần 2–3):**
  1. Test trên PC Windows: `.\HTN\Scripts\python.exe main.py --source 0 --audio --enable-pose-alert --mock-stm32` (hoặc `--serial-port COM3`).
  2. Test trên NVIDIA Jetson + STM32 Blue Pill thật: biên dịch TensorRT FP16 (`scripts/build_jetson_engine.sh models`) → chạy `python3 main.py --source 0 --serial-port /dev/ttyUSB0 --enable-pose-alert`, đo độ trễ end-to-end và chạy bền nhiệt.
