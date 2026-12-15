# DMS Edge AI — Hệ Thống Giám Sát Tài Xế (PC Windows & NVIDIA Jetson)

Hệ thống phát hiện buồn ngủ (nhắm mắt, ngáp, PERCLOS, gục đầu) và phân loại 10 hành vi mất tập trung trong cabin theo thời gian thực bằng ONNX Runtime / TensorRT.

## Cấu trúc thư mục
```text
BTL_HTN/
├── HTN/                          # Môi trường ảo Python (venv)
├── configs/
│   └── dms_config.yaml           # Cấu hình ngưỡng & thông số hệ thống
├── docs/
│   ├── DMS_8_buoc_thiet_ke.md    # Tài liệu thiết kế 8 bước
│   └── DMS_Checkpoint_Progress.md
├── models/                       # Các model ONNX FP32 & nhãn lớp
│   ├── face_detection_yunet_2023mar.onnx
│   ├── dms_multitask_static.onnx
│   ├── dms_distraction_static.onnx
│   └── distraction_labels.json
├── src/dms/                      # Mã nguồn lõi
│   ├── config.py                 # Đọc cấu hình YAML
│   ├── camera.py                 # Đọc camera độ trễ thấp (Windows DSHOW / Jetson CSI)
│   ├── face_stage.py             # YuNet + căn chỉnh 112x112 + ước lượng góc đầu 5 landmarks
│   ├── inference.py              # Engine suy luận ONNXRuntime / TensorRT (Core & Distraction)
│   ├── temporal_engine.py        # PERCLOS & cảnh báo đa cấp theo thời gian thực
│   ├── ring_buffer.py            # Bộ đệm vòng lưu clip sự kiện Cấp 2 (MP4/JPG/JSON)
│   └── alert_manager.py          # Hiển thị HUD & cảnh báo âm thanh
├── scripts/
│   ├── run_webcam.bat            # Chạy nhanh demo webcam Windows bằng môi trường HTN
│   ├── setup_jetson.sh           # Chuẩn bị môi trường trên Jetson
│   └── build_jetson_engine.sh    # Biên dịch TensorRT FP16/INT8 trên Jetson
├── tests/
│   └── test_dms_pipeline.py      # Kiểm thử tự động (9 unit & integration tests)
├── main.py                       # Entrypoint chính
└── requirements.txt              # Thư viện Python cần thiết
```

## Cài đặt môi trường `HTN` (Windows)
```powershell
python -m venv HTN
.\HTN\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Chạy thử trên Webcam Windows
```powershell
# Cách 1: Chạy trực tiếp bằng môi trường HTN
.\HTN\Scripts\python.exe main.py --source 0 --audio --enable-pose-alert

# Cách 2: Chạy nhanh bằng file .bat
.\scripts\run_webcam.bat
```
- **Tùy chỉnh ngưỡng nhanh:** `--eye-thresh 0.65 --yawn-thresh 0.70 --distraction-conf 0.75 --pitch-thresh -25`
- **Phím nóng trên cửa sổ camera:** `c` (calibrate góc đầu thẳng), `d` (bật/tắt nhánh Distraction), `r` (reset PERCLOS), `q`/`ESC` (thoát).

## Chạy kiểm thử tự động
```powershell
.\HTN\Scripts\python.exe -m unittest tests/test_dms_pipeline.py -v
```

## Triển khai trên NVIDIA Jetson (JetPack 6.2.3+ / TensorRT 10.3+)
```bash
bash scripts/setup_jetson.sh
bash scripts/build_jetson_engine.sh models
python3 main.py --source 0 --audio --enable-pose-alert
```
