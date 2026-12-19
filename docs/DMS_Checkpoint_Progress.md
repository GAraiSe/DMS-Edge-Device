# Checkpoint Tiến Độ Hệ Thống DMS Edge AI + STM32 (Theo Khung 8 Bước)

> **Cập nhật lần cuối:** 2026-12-15 (18:56 ICT)  
> **Tài liệu chuẩn:** `docs/DMS_8_buoc_thiet_ke.md`  
> **Thư mục dự án:** `d:\Kì 5\BTL_HTN\` (Môi trường ảo Python: `HTN\`)  
> **Quy ước trạng thái:** `[x]` Đã xong | `[-]` Đang chạy / Đang làm | `[ ]` Chưa làm

---

## Tổng Quan Tiến Độ Theo 8 Bước

| Bước | Tên bước | Trạng thái | Tỉ lệ | Ghi chú ngắn |
|---:|---|---|---:|---|
| 1 | Xác định nhu cầu | `[x]` Hoàn thành | 100% | Chốt 4 tính năng AI (Nhắm mắt/PERCLOS, Ngáp, Hướng đầu, Distraction 4 lớp) + cảnh báo vật lý STM32 |
| 2 | Thông số kỹ thuật | `[x]` Hoàn thành | 100% | Đồng bộ `configs/dms_config.yaml` (ngưỡng `0.45 / 0.50 / 0.40`) & UART STM32 `115200 8N1` (`0x10/0x11`, CRC16) |
| 3 | Kế hoạch (3 tuần) | `[x]` Hoàn thành | 100% | Đã hợp nhất lộ trình AI Edge + STM32 Blue Pill + Web Dashboard + Jetson/Cloud |
| 4 | Sơ đồ khối tổng thể | `[x]` Hoàn thành | 100% | `Camera → YuNet + MobileNetV4 Core RGB + Distraction 4 lớp → PERCLOS ⇄ UART STM32 (OLED/LED/Buzzer/Servo)` |
| 5 | Sơ đồ khối con | `[x]` Hoàn thành | 100% | Chi tiết 4 khối + bảng đấu dây Blue Pill F103C8 |
| 6 | Phương án tối ưu | `[x]` Hoàn thành | 100% | Chốt `YuNet + MobileNetV4 Core RGB + Distraction 4 lớp` (đã loại `2d106det`) |
| 7 | Kiểm thử mô phỏng | `[-]` Đang làm | 80% | Pass **10/10** unit/integration tests (`HTN` venv); còn kiểm chứng model RGB mới từ Colab & test phần cứng UART thật |
| 8 | Triển khai & nghiệm thu | `[-]` Đang làm | 60% | Đã chạy webcam Windows (`main.py` + `web_app.py`), tự động capture ảnh sự kiện, sẵn `firmware/` STM32; còn nạp board thật & Jetson |

---

## Trạng Thái Các Job Trên Google Drive (`DMS_Edge_AI/`)

| Job Colab | Trạng thái hiện tại (kiểm tra lúc 18:55 ICT) | Output mới nhất trên Drive | Việc cần làm |
|---|---|---|---|
| **NB01** (`01_Clone_and_Prepare_Data.ipynb` v5) | `[x]` **Đã chạy xong** (`18:03 ICT`) | `images_112.tar` (**83.3 MB**, ~12.4k ảnh màu RGB crop chuẩn YuNet) + `manifest_*.csv` | Không cần chạy lại |
| **NB02** (`02_Train_DMS_MultiTask_Core.ipynb` v5) | `[-]` **Mới chạy đến Cell 3** (`18:54 ICT`, đã giải nén `images_112.tar`); **Cell 4–7 chưa chạy xong** | `dms_student_fp32_best.pt` vẫn là bản cũ (`15:04 ICT`) | Chạy nốt **Cell 4–7** (hoặc **Run all**) trên Colab T4 GPU |
| **NB03** (`03_Distill_QAT_Compress_and_Export.ipynb`) | `[ ]` **Chưa chạy lại** sau NB02 RGB | `dms_multitask_static.onnx` & `android_litert/` vẫn là bản cũ (`15:24 ICT`) | Chạy **Run all** ngay sau khi NB02 xong |
| **NB04** (`04_Train_Distraction_Detector.ipynb` v5 — 4 lớp) | `[ ]` **Chưa chạy bản v5** (vừa upload lúc `17:40 ICT`) | `dms_distraction_static.onnx` & `distraction_labels.json` vẫn là bản 10 lớp cũ (`15:57 ICT`) | Chạy **Run all** trên Colab T4 GPU (có thể chạy song song) |

---

## Kiến Trúc Mã Nguồn Hiện Tại (`d:\Kì 5\BTL_HTN\`)
- [x] Chuẩn hóa thư mục sạch (không trùng lặp): `configs/`, `docs/`, `models/`, `src/dms/`, `scripts/`, `tests/`, `firmware/`, `web/`, `main.py`, `web_app.py`, `requirements.txt`.
- [x] Môi trường ảo Python **`HTN\`** + [requirements.txt](file:///d:/K%C3%AC%205/BTL_HTN/requirements.txt) (đầy đủ `numpy`, `opencv-python`, `onnxruntime`, `PyYAML`, `Pillow`, `pyserial`).
- [x] Ngưỡng cấu hình trong [dms_config.yaml](file:///d:/K%C3%AC%205/BTL_HTN/configs/dms_config.yaml): `eye_closed=0.45`, `yawn=0.50`, `distraction_conf=0.40`.
- [x] Tự động chụp ảnh sự kiện `events/dms_capture_*.jpg` + `.json` khi cảnh báo Cấp 1 & Cấp 2 (Cấp 2 xuất thêm `.mp4` từ `EventRingBuffer`).
- [x] Cầu nối **STM32 Blue Pill** (`src/dms/stm32_bridge.py` + `firmware/`) chạy song song với `main.py` (`--serial-port COMx` / `--mock-stm32`).
- [x] Giao diện chạy trên Windows: `scripts/run_webcam.bat` (OpenCV HUD) và `scripts/run_web_app.bat` (Web Dashboard `http://127.0.0.1:8080`).

---

## Việc Tiếp Theo
1. **Trên Colab (bắt buộc để có model RGB mới):** Chạy xong **NB02** (Cell 4–7) → **NB03**, và chạy **NB04 v5** (4 lớp `C0–C3`).
2. **Đồng bộ về máy:** Tải `dms_multitask_static.onnx`, `dms_distraction_static.onnx`, `distraction_labels.json` mới về `d:\Kì 5\BTL_HTN\models\` và test lại trên webcam Windows.
3. **Kiểm thử phần cứng STM32 & Jetson:** Nạp `firmware/stm32_arduino/DMS_Node` lên Blue Pill, nối USB–TTL chạy `--serial-port COMx`, rồi triển khai lên NVIDIA Jetson (`scripts/build_jetson_engine.sh models`).
