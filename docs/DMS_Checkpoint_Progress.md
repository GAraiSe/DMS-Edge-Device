# Checkpoint Tiến Độ Hệ Thống DMS Edge AI (Theo Khung 8 Bước)

> **Cập nhật lần cuối:** 2026-12-15 (16:25 ICT)  
> **Tài liệu chuẩn:** `DMS_8_buoc_thiet_ke.md`  
> **Thư mục dự án:** `DMS_Edge_AI/`  
> **Quy ước trạng thái:** `[x]` Đã xong | `[-]` Đang làm / Đã có code, chưa chạy trên thiết bị | `[ ]` Chưa làm

---

## Tổng Quan Tiến Độ Theo 8 Bước

| Bước | Tên bước | Trạng thái | Tỉ lệ ước tính | Ghi chú ngắn |
|---:|---|---|---:|---|
| 1 | Xác định nhu cầu | `[x]` Hoàn thành | 100% | Đã chốt đối tượng, bài toán lõi/mở rộng, giấy phép MIT/Apache 2.0 |
| 2 | Thông số kỹ thuật | `[x]` Hoàn thành | 100% | Đã chốt trong `DMS_8_buoc_thiet_ke.md` và `06_configs/dms_config.yaml` |
| 3 | Kế hoạch (10 tuần) | `[x]` Hoàn thành | 100% | Đã chia 5 giai đoạn, đang ở GĐ 4–5 (Jetson code ready) |
| 4 | Sơ đồ khối tổng thể | `[x]` Hoàn thành | 100% | Luồng Camera -> YuNet -> Core + Distraction -> Temporal Engine -> Alert |
| 5 | Sơ đồ khối con | `[x]` Hoàn thành | 100% | Chi tiết 3 khối: Face Align, Multi-Task Core & Export, PERCLOS State Machine |
| 6 | Phương án tối ưu | `[x]` Hoàn thành | 100% | Đa tầng 320/112, ONNX trung gian, FP16 mặc định / INT8 chọn lọc, chống nghẽn |
| 7 | Kiểm thử mô phỏng | `[-]` Đang làm | 55% | Đã pass 7/7 test unit/integration (PERCLOS, YuNet, ONNX Core, RingBuffer); còn stress test IR/lóa & so sánh INT8 |
| 8 | Triển khai & nghiệm thu | `[-]` Đang làm | 40% | Đã hoàn thiện gói code Jetson (`07_deploy_jetson/`, pass test local); chưa chạy thật trên board Jetson & chưa làm app Android |

---

## Chi Tiết Hiện Trạng Thực Thi

### Giai đoạn 1: Dữ liệu & Tiền xử lý (Tuần 1–2) — ~85%
- [x] Thiết lập `DMS_Edge_AI/` và `06_configs/dms_config.yaml`
- [x] Tải `05_exports_onnx_trt_litert/face_detection_yunet_2023mar.onnx` (227.1 KB, MIT)
- [x] Chạy `01_Clone_and_Prepare_Data.ipynb`: `images_112.tar` (17.4 MB) + `manifest_train/val/test.csv` (2.750 mẫu)
- [ ] *(Tùy chọn)* Bổ sung dữ liệu hướng đầu **300W-LP / AFLW2000** (`yaw, pitch, roll`) để kích hoạt `enable_pose_alert=True`

### Giai đoạn 2: Huấn luyện Model Core & Nhánh Mất Tập Trung (Tuần 3–4) — 100%
- [x] Chạy xong `02_Train_DMS_MultiTask_Core.ipynb` -> `04_checkpoints/dms_student_fp32_best.pt` (11.0 MB)
- [x] Chạy xong `04_Train_Distraction_Detector.ipynb` -> đã xuất và đồng bộ `05_exports_onnx_trt_litert/dms_distraction_static.onnx` (9.5 MB) & `distraction_labels.json` (10 lớp State Farm, Test Macro-F1 = 0.9885)

### Giai đoạn 3: Nén & Chuẩn hóa Đồ thị (Tuần 5) — ~90%
- [x] Chạy xong `03_Distill_QAT_Compress_and_Export.ipynb`:
  - [x] `05_exports_onnx_trt_litert/dms_multitask_static.onnx` (10.8 MB, Static `1x3x112x112`)
  - [x] `05_exports_onnx_trt_litert/android_litert/dms_multitask_static_float16.tflite` (5.4 MB) & `float32.tflite` (10.8 MB)
  - [x] `05_exports_onnx_trt_litert/build_jetson_engine.sh`
- [ ] *(Tùy chọn)* Kiểm tra lại bản INT8 (`_integer_quant.tflite`) nếu cần chạy NPU INT8 trên Android

### Giai đoạn 4: Kiểm thử Mô phỏng — Bước 7 (Tuần 6–7) — ~55%
- [x] Kiểm thử tích hợp `07_deploy_jetson/tests/test_jetson_pipeline.py`: **7/7 PASS** (config, YuNet ONNX, DMS Core ONNX thực tế, `PERCLOSTemporalEngine` chớp mắt 200ms không báo giả / nhắm mắt >= 1.5s báo Cấp 2 / ngáp >= 4s báo Cấp 1, `EventRingBuffer` xuất MP4 + JPG + JSON)
- [ ] Offline eval so sánh `PyTorch FP32` vs `ONNX` vs `TFLite FP16/INT8` trên `manifest_test.csv` (tiêu chí sụt giảm `< 1.5%`)
- [ ] Augmentation stress test (IR/lóa/blur/xoay) và benchmark FPS/RAM trên phần cứng đích

### Giai đoạn 5: Triển khai Thực tế & Nghiệm thu — Bước 8 (Tuần 8–10) — ~40%
- **Nền tảng NVIDIA Jetson (Orin Nano Super / NX):**
  - [x] Clone model & config về workspace cục bộ (không kèm data/colab)
  - [x] Hoàn thiện gói triển khai `07_deploy_jetson/` (`camera.py` USB+CSI GStreamer, `face_stage.py` YuNet+EMA+5-landmark align, `inference.py` TensorRT 10.x + ONNXRuntime fallback, `temporal_engine.py`, `ring_buffer.py` JPEG->MP4 async, `alert_manager.py`, `main.py`, `scripts/build_jetson_engine.sh`, `scripts/setup_jetson.sh`)
  - [ ] Copy lên board Jetson thật -> chạy `build_jetson_engine.sh` biên dịch `dms_multitask_fp16.engine`
  - [ ] Chạy kiểm thử thực tế với camera trên Jetson (đo FPS >= 25–30 ở 15W/25W, chạy bền nhiệt)
- **Nền tảng Android (6–8 GB RAM):**
  - [ ] Tạo project Android (Kotlin + CameraX `KEEP_ONLY_LATEST` + LiteRT `dms_multitask_static_float16.tflite` + `PERCLOSTemporalEngine` + Thermal Monitor)
- **Nghiệm thu & Hồ sơ:**
  - [ ] Tổng hợp kết quả chạy bền ngày/đêm & hoàn thiện báo cáo nghiệm thu

---

## Việc Tiếp Theo
1. **Trên board Jetson:** chạy `scripts/setup_jetson.sh` -> `scripts/build_jetson_engine.sh` -> `python3 main.py --source 0 --audio`.
2. **Trên Colab (tùy chọn bổ sung nhánh 10 hành vi):** chạy `04_Train_Distraction_Detector.ipynb`.
3. **Bước tiếp theo sau Jetson:** xây dựng app **Android (CameraX + LiteRT)**.

---

## Nhật Ký Cập Nhật (Changelog)
- **2026-12-15 (v3):** Đồng bộ model NB04 (`dms_distraction_static.onnx`, `distraction_labels.json`) về `BTL_HTN`, sửa `camera.py` cho live webcam Windows (`CAP_DSHOW`), bổ sung ước lượng góc đầu từ 5 landmarks YuNet, tự động nạp nhánh Distraction trong `main.py` và bổ sung test tích hợp.
- **2026-12-15 (v2):** Cập nhật kết quả chạy xong NB03 (`dms_multitask_static.onnx`, `float16.tflite`), clone gọn workspace triển khai, hoàn thiện code `07_deploy_jetson/` (7/7 unit/integration tests PASS) và đóng gói lên Drive.
- **2026-12-15 (v1):** Khởi tạo file checkpoint đối chiếu `DMS_8_buoc_thiet_ke.md` sau khi hoàn tất NB01 & NB02.
