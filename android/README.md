# DMS Edge Companion — Android App (Mode A + Mode B)

Thư mục này chứa mã nguồn Android (Kotlin + Jetpack Compose) cho **Checkpoint 3 (`DMS-09`, `DMS-10`, `DMS-11`)**:

1. **Mode A — Zero-SIM Companion (`EdgeApiClient` + `VietnameseVoiceAlert` + `WifiLock`):**
   - Kết nối trực tiếp tới hộp Edge (Jetson / RK3576) qua Wi-Fi Direct / Hotspot (`http://<edge-ip>:8080`), hỗ trợ Bearer Token Auth.
   - Phát cảnh báo giọng nói tiếng Việt tự nhiên (`TextToSpeech`), hiển thị hướng nhìn (`Eye Gaze`), đăng ký khuôn mặt tài xế (`Face ID`), theo dõi **Điểm lái xe an toàn (0–100)** và xem danh sách clip sự kiện.
   - Hỗ trợ luồng video độ trễ thấp qua **MediaMTX WebRTC** (`deploy/mediamtx.yml`).

2. **Mode B — Standalone Android Head Unit (`LiteRtDmsAnalyzer`):**
   - Dùng **Google LiteRT** + **MediaPipe Tasks Vision** chạy trực tiếp trên màn hình Android ô tô (UIS7862 / Snapdragon 665–685) không cần hộp AI rời.
   - Tự động hạ nhịp suy luận (15 → 10 → 8 FPS) theo nhiệt độ thiết bị.

## Cách mở & chạy trên Android Studio
1. Mở thư mục `D:\Kì 5\BTL_HTN\android` bằng **Android Studio Ladybug / Meerkat** (JDK 17, Android SDK 35).
2. Khởi chạy Edge server trên PC/Jetson cho phép truy cập LAN:
   ```bash
   python web_app.py --host 0.0.0.0 --port 8080 --api-token mysecret --webrtc-url http://<IP_EDGE>:8889/dms
   ```
3. Nhập địa chỉ `http://<IP_EDGE>:8080` và token trong tab **Giám sát** trên ứng dụng Android.
4. Để chạy **Mode B**, copy file `dms_multitask_static.tflite` (chuyển từ `models/dms_multitask_static.onnx` bằng `ai-edge-torch` hoặc `onnx2tf`) vào `android/app/src/main/assets/`.
