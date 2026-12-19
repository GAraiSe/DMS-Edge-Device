# Kiến trúc Kỹ thuật Hệ thống — DMS Edge AI

Tài liệu đặc tả thuần kỹ thuật cho toàn bộ hệ thống **Driver Monitoring System (DMS Edge AI)** trên nền tảng PC (Windows/Linux), Jetson Edge và vi điều khiển STM32. Phản ánh đúng trạng thái mã nguồn hiện hành tại `src/dms/`, `web_app.py`, `main.py`, `web/`, `deploy/` và pipeline huấn luyện/xuất mô hình (không còn module phân loại hành vi cabin/distraction trên runtime PC/Linux).

## 1. Sơ đồ khối tổng thể hệ thống (System-Level Block Diagram)

> Các sơ đồ được xuất sẵn thành ảnh PNG trong `diagrams/` nên xem được ở mọi trình preview (không cần plugin Mermaid). Muốn sửa sơ đồ: chỉnh khối mã nguồn Mermaid trong phần `<details>` rồi render lại bằng `mmdc -i d01.mmd -o d01.png -s 2 -b white`.

![Sơ đồ 1](diagrams/d01.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 1)</summary>

```mermaid
flowchart LR
    classDef input fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#0D47A1
    classDef vision fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#1B5E20
    classDef ai fill:#FFF3E0,stroke:#EF6C00,stroke-width:2px,color:#E65100
    classDef logic fill:#F3E5F5,stroke:#7B1FA2,stroke-width:2px,color:#4A148C
    classDef out fill:#FFEBEE,stroke:#C62828,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#455A64,stroke-width:2px,color:#263238

    CAM(["<b>LatestFrameCamera</b><br/>USB / V4L2 / DShow / CSI / File<br/><i>Zero-lag: luôn lấy frame mới nhất</i>"]):::input

    subgraph S1["TẦNG 1 — TIỀN XỬ LÝ"]
        OCC["<b>Occlusion Check</b><br/>Luma Std 64x48 &lt; 18.0"]:::vision
        FACE["<b>FaceStage</b><br/>YuNet 320x320 + Tracking N=3<br/>Align 5-landmark → 112x112<br/>Head Pose (Yaw/Pitch/Roll)"]:::vision
    end

    subgraph S2["TẦNG 2 — SUY LUẬN AI"]
        CORE["<b>DMSCoreEngine</b><br/>MobileNetV4-Conv-Small<br/>ONNXRuntime / TensorRT<br/>→ eye · yawn · drowsy"]:::ai
        GAZE["<b>EyeGazeEstimator</b><br/>Iris Centroid / ONNX<br/>→ looking_away"]:::ai
        FID["<b>DriverFaceID</b><br/>MobileFaceNet 128D<br/>→ verified driver"]:::ai
    end

    subgraph S3["TẦNG 3 — HỢP NHẤT THỜI GIAN"]
        TEMP["<b>PERCLOSTemporalEngine</b><br/>Cửa sổ trượt 30s + Hysteresis<br/>PERCLOS · Microsleep · Yawn<br/>Pose · No-Face"]:::logic
        SCORE["<b>DriverSafetyScorer</b><br/>Điểm 0-100 (A/B/C/D)"]:::logic
    end

    subgraph S4["TẦNG 4 — ĐẦU RA & GIAO TIẾP"]
        ALERT["<b>AlertManager</b><br/>HUD + winsound / paplay"]:::out
        RING["<b>EventRingBuffer</b><br/>150 JPEG RAM → MP4/JPG/JSON<br/>Quota 500MB"]:::out
        STM["<b>STM32UartWorker</b><br/>UART 115200 · Wire v1 + CRC16"]:::out
        WEB["<b>DMSWebController</b><br/>REST + MJPEG + Auth/CORS<br/>SPA · WebRTC (MediaMTX)"]:::out
    end

    MCU[("<b>STM32F103C8</b><br/>LED · Buzzer · Servo · OLED")]:::hw
    USER(["<b>Trình duyệt /<br/>Companion App</b>"]):::hw

    CAM ==>|frame| FACE
    CAM --> OCC
    CAM -.->|push| RING

    FACE ==>|tensor| CORE
    FACE -->|aligned| GAZE
    FACE -->|aligned| FID
    FACE -->|yaw/pitch/roll| TEMP
    OCC -->|is_occluded| TEMP

    CORE ==>|probs| TEMP
    GAZE -->|looking_away| SCORE
    TEMP ==>|TemporalState| SCORE

    TEMP -->|level| ALERT
    TEMP -->|dump/snapshot| RING
    TEMP -->|state| STM
    TEMP --> WEB
    SCORE --> WEB
    FID --> WEB

    STM <-->|UART| MCU
    MCU -.->|status| WEB
    WEB <-->|HTTP/MJPEG/WebRTC| USER

    style S1 fill:#F1F8E9,stroke:#2E7D32,stroke-dasharray: 5 5
    style S2 fill:#FFF8E1,stroke:#EF6C00,stroke-dasharray: 5 5
    style S3 fill:#FAF0FB,stroke:#7B1FA2,stroke-dasharray: 5 5
    style S4 fill:#FFF5F5,stroke:#C62828,stroke-dasharray: 5 5
```

</details>

> **Chú giải:** 🟦 Đầu vào · 🟩 Thị giác · 🟧 AI · 🟪 Logic thời gian · 🟥 Đầu ra · ⬜ Phần cứng/Client. Mũi tên đậm (`==>`) là luồng dữ liệu chính; nét đứt là luồng phụ/bất đồng bộ.

## 2. Kiến trúc Mô hình & Pipeline Huấn luyện / Xuất mô hình

### 2.1 Sơ đồ khối pipeline Mô hình (Training → Quantization → Edge Runtime)

![Sơ đồ 2](diagrams/d02.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 2)</summary>

```mermaid
flowchart TB
    subgraph DATA["Chuẩn bị Dữ liệu (NB01 / NB01b)"]
        HF["Hugging Face Datasets\nRGB Drowsy + Yawn + Hard Negatives + Eye-State"]
        YN_DATA["YuNet 320x320 + Eye-Line Roll Align\nmargin=0.18 -> Crop 112x112 JPEG"]
        MAN["Manifest CSV (Train / Val / Test)\nfilepath, source, eye, yawn, drowsy, pose"]
        HF --> YN_DATA --> MAN
    end

    subgraph TRAIN["Huấn luyện Multi-Task (NB02)"]
        BB["Backbone: mobilenetv4_conv_small.e2400_r224_in1k\nGlobal Avg Pool -> feat_dim = 1280"]
        DROP["Dropout (p=0.2)"]
        H1["eye_logits: Linear(1280, 2)"]
        H2["yawn_logits: Linear(1280, 2)"]
        H3["drowsy_logits: Linear(1280, 2)"]
        H4["pose_3d: Linear(1280, 3)"]
        LOSS["MaskedFocalLoss (gamma=2.0, ignore_index=-1)\nL = w_drowsy*L_d + w_eye*L_e + w_yawn*L_y + w_pose*L_p"]
        MAN --> BB --> DROP
        DROP --> H1 & H2 & H3 & H4
        H1 & H2 & H3 & H4 --> LOSS
    end

    subgraph EXPORT["Đóng gói & Tối ưu hóa (NB03)"]
        CKPT["dms_student_fp32_best.pt"]
        ONNX["torch.onnx.export (Opset 17, dynamo=False)\nStatic Shape: face_rgb (1,3,112,112)\ndms_multitask_static.onnx"]
        TRT["TensorRT trtexec (Jetson / GPU)\ndms_multitask_fp16.engine / int8.engine"]
        LITERT["onnx2tf + 200-image Calibration\nTFLite / LiteRT FP16 & INT8 per-channel"]
        LOSS --> CKPT --> ONNX
        ONNX --> TRT
        ONNX --> LITERT
    end

    classDef data fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#0D47A1
    classDef train fill:#FFF3E0,stroke:#EF6C00,stroke-width:2px,color:#E65100
    classDef exp fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#1B5E20
    class HF,YN_DATA,MAN data
    class BB,DROP,H1,H2,H3,H4,LOSS train
    class CKPT,ONNX,TRT,LITERT exp
    style DATA fill:#F5FAFF,stroke:#1565C0,stroke-dasharray: 5 5
    style TRAIN fill:#FFFAF2,stroke:#EF6C00,stroke-dasharray: 5 5
    style EXPORT fill:#F4FBF5,stroke:#2E7D32,stroke-dasharray: 5 5
```

</details>

### 2.2 Đặc tả kỹ thuật các mô hình đang sử dụng

| Mô hình | File Artifact | Input Tensor | Output Tensor | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- | :--- |
| **Face Detector** | `models/face_detection_yunet_2023mar.onnx` | `1×3×320×320` (BGR resize) | `N×15` (`x, y, w, h`, 5 landmarks `(x,y)`, `score`) | Nạp từ `bytes` buffer (`FaceDetectorYN.create`) để tránh lỗi đường dẫn Unicode trên Windows. |
| **DMS Multi-Task Core** | `models/dms_multitask_static.onnx` (hoặc `.engine` FP16/INT8) | `face_rgb`: `1×3×112×112` `float32` RGB chuẩn hóa ImageNet | `eye_logits` `[1,2]`, `yawn_logits` `[1,2]`, `drowsy_logits` `[1,2]`, `pose_3d` `[1,3]` | Backbone `mobilenetv4_conv_small.e2400_r224_in1k` (`feat_dim=1280`). Thứ tự ưu tiên nạp tự động: `fp16.engine → int8.engine → static.onnx`. |
| **Driver Face ID (tùy chọn)** | `models/mobilefacenet.onnx` | `1×3×112×112` `float32` `(RGB-127.5)/128.0` | Vector embedding chuẩn hóa L2 | Nếu thiếu file ONNX, tự fallback sang vector 128 chiều (Grayscale 8×8 + Sobel magnitude 8×8). |
| **Eye Gaze (tùy chọn)** | Drop-in ONNX hoặc hình học mặc định | ROI 2 mắt trên ảnh `112×112` | `(gaze_x, gaze_y, direction)` | Mặc định dùng tâm đồng tử (22nd percentile luma), độ trễ `<0.2 ms` CPU. |

### 2.3 Cơ chế Multi-Task Masking & 6 Class của bài toán Core
- Mô hình Core phân loại đồng thời **3 tác vụ nhị phân (6 Class)**:
  - `drowsy_label`: `0 = Alert` | `1 = Drowsy`
  - `eye_label`: `0 = Eye Open` | `1 = Eye Closed`
  - `yawn_label`: `0 = No Yawn` | `1 = Yawn`
  - `pose_3d`: hồi quy 3 góc `(yaw, pitch, roll)` — hiện không có nhãn ground-truth (`NaN`) nên runtime dùng góc đầu hình học từ 5 landmarks YuNet.
- Các nguồn dữ liệu chỉ gán nhãn cho một phần tác vụ sẽ mang giá trị `-1` ở các cột còn lại; `MaskedFocalLoss(gamma=2.0, ignore_index=-1)` lọc `mask = (targets != -1)` để không lan truyền gradient sai sang các nhánh không có nhãn.

## 3. Sơ đồ khối con & Cơ chế kỹ thuật từng Module

### 3.1 Module 1: Camera Capture (`src/dms/camera.py`)

![Sơ đồ 3](diagrams/d03.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 3)</summary>

```mermaid
flowchart LR
    SRC["Nguồn đầu vào\nindex (0,1..) / RTSP / HTTP / File"] --> MODE{"use_csi?"}
    MODE -->|"True (Jetson)"| GST["GStreamer Pipeline\nnvarguscamerasrc (NVMM NV12)\n-> nvvidconv (BGRx) -> videoconvert (BGR)\n-> appsink (max-buffers=1, drop=true)"]
    MODE -->|"False (PC/Linux)"| OS{"Windows & int?"}
    OS -->|"Yes"| DSHOW["cv2.VideoCapture(idx, CAP_DSHOW)\nFallback -> default backend"]
    OS -->|"No"| V4L["cv2.VideoCapture(src)\nCAP_PROP_BUFFERSIZE = 1"]
    GST & DSHOW & V4L --> LIVE{"is_live?"}
    LIVE -->|"True"| THR["Daemon Thread: _reader_loop()\nGhi đè _latest_frame + _latest_ts\n(Mutex _lock, hủy frame cũ)"]
    LIVE -->|"False (Offline File)"| SEQ["Đọc tuần tự cap.read()\nReplay tất định, không drop frame"]
    THR --> READ["read(timeout_sec=2.0)\nTrả (ok, frame_bgr, ts) & xóa cache"]
    SEQ --> READ
```

</details>

- **Cơ chế chống trễ hàng đợi (Zero-Lag)**: Với camera trực tiếp, luồng nền `_reader_loop()` liên tục rút frame khỏi driver và ghi đè vào `_latest_frame`, đảm bảo pipeline AI luôn xử lý khung hình mới nhất thay vì bị trễ theo buffer OpenCV.

### 3.2 Module 2: Face Detection, Alignment & Head Pose (`src/dms/face_stage.py`)

![Sơ đồ 4](diagrams/d04.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 4)</summary>

```mermaid
flowchart TD
    F_IN["frame_bgr (HxWx3)"] --> SCHED{"_last_bbox is None\nhoặc frame_idx % 3 == 0?"}
    SCHED -->|"Yes"| YUNET["YuNet _run_yunet()\nResize 320x320 -> FaceDetectorYN\nscore_thresh=0.65, nms=0.3"]
    YUNET --> FOUND{"Phát hiện mặt?"}
    FOUND -->|"No"| RESET["Xóa _last_bbox & _last_landmarks\nTrả None"]
    FOUND -->|"Yes"| LARGEST["Chọn mặt diện tích lớn nhất\nQuy đổi bbox & 5 landmarks về ảnh gốc"]
    LARGEST --> EMA["EMA Smoothing (alpha=0.7)\nGiảm rung khung & landmarks"]
    SCHED -->|"No (Skip frame)"| CACHE["Dùng lại _last_bbox & _last_landmarks\nfrom_detector = False"]
    EMA & CACHE --> ALIGN["_align_and_crop()\nTính roll từ (right_eye, left_eye)\nXoay nếu 3° <= |roll| <= 35°\nside = max(bw,bh)*(1 + 2*0.18)\n1 phép warpAffine -> 112x112 BGR"]
    ALIGN --> PREP["preprocess_bgr()\nBGR->RGB / 255 -> (x - MEAN)/STD\nTranspose -> (1, 3, 112, 112) float32"]
    EMA & CACHE --> POSE["estimate_head_pose_from_landmarks()\nKhử góc roll (-roll_rad)\nyaw = clip((nose_dx/iod)*70, -60, 60)\npitch = clip((0.55 - nose_dy/mouth_dy)*100, -60, 60)"]
    POSE --> CALIB["Auto-Calibration (15 frame đầu)\nLấy median làm _pitch_baseline & _yaw_baseline\nTrả góc tương đối (raw - baseline)"]
    PREP & CALIB --> F_OUT["FaceResult\n(bbox, score, landmarks, aligned_bgr, tensor_nchw, yaw, pitch, roll)"]
```

</details>

- **Đồng bộ tuyệt đối Train–Deploy**: Tham số `face_margin = 0.18`, góc xoay mắt `3°–35°`, `borderMode = BORDER_REPLICATE` và chuẩn hóa ImageNet khớp 100% với pipeline cắt ảnh của Notebook 01/01b.
- **Tối ưu hiệu năng**: Chỉ chạy YuNet mỗi `detect_every_n = 3` frame; các frame xen kẽ tái sử dụng tọa độ đã làm mượt EMA (`α = 0.7`), giảm ~66% chi phí phát hiện khuôn mặt.

### 3.3 Module 3: Dual-Backend Inference Engine (`src/dms/inference.py`)

![Sơ đồ 5](diagrams/d05.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 5)</summary>

```mermaid
flowchart LR
    PATH["model_path"] --> EXT{"Đuôi file?"}
    EXT -->|".engine / .trt / .plan"| TRT_INIT["_TensorRTRunner\nNạp libcudart qua ctypes (Zero PyTorch)\nDeserialize engine -> cudaMalloc I/O\nTạo CUDA Stream"]
    EXT -->|".onnx"| ORT_INIT["_OnnxRunner\nORT_ENABLE_ALL\nƯu tiên: TensorrtEP -> CUDAEP -> CPUEP"]
    TRT_INIT --> TRT_RUN["infer(face_rgb)\ncudaMemcpyAsync (H2D)\ncontext.execute_async_v3(stream)\ncudaMemcpyAsync (D2H) + Synchronize"]
    ORT_INIT --> ORT_RUN["session.run(output_names, feeds)"]
    TRT_RUN & ORT_RUN --> POST["Softmax ổn định số học\neye_closed_prob = softmax(eye_logits)[1]\nyawn_prob = softmax(yawn_logits)[1]\ndrowsy_prob = softmax(drowsy_logits)[1]"]
    POST --> OUT["CorePrediction"]
```

</details>

- **Zero-PyTorch TensorRT (DMS-07)**: `_CudaRuntime` gọi trực tiếp `cudaMalloc`, `cudaFree`, `cudaStreamCreate`, `cudaMemcpyAsync`, `cudaStreamSynchronize` từ `libcudart.so` / `cudart64_*.dll` qua `ctypes`, giúp chạy TensorRT 10.x `execute_async_v3` trên Jetson mà không cần cài PyTorch hay PyCUDA (tiết kiệm hàng GB RAM/lưu trữ).

### 3.4 Module 4: Driver Analytics (`src/dms/driver_analytics.py`)

![Sơ đồ 6](diagrams/d06.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 6)</summary>

```mermaid
flowchart TB
    subgraph GAZE_MOD["EyeGazeEstimator"]
        G_IN["aligned_bgr (112x112)"] --> ROI["Cắt 2 ROI mắt (Grayscale)\ny: 28%-46% | R: 18%-46%, L: 54%-82%"]
        ROI --> PUPIL["GaussianBlur(3x3) -> Ngưỡng 22nd percentile\nTính trọng tâm đồng tử (nx, ny) ∈ [-1, 1]"]
        PUPIL --> G_DIR["Trung bình 2 mắt (gx, gy)\n|gx| >= 0.36 -> LEFT/RIGHT\n|gy| >= 0.40 -> UP/DOWN, else CENTER"]
    end

    subgraph ID_MOD["DriverFaceID (QCVN 06:2024)"]
        I_IN["aligned_bgr (112x112)"] --> HAS_ONNX{"Có mobilefacenet.onnx?"}
        HAS_ONNX -->|"Yes"| MFN["ONNX Inference -> L2-Norm Embedding"]
        HAS_ONNX -->|"No"| FB["EqualizeHist 32x32 + Sobel(gx,gy)\nResize 8x8 -> 128D L2-Norm Vector"]
        MFN & FB --> COS["Cosine Similarity với configs/drivers_db.json\nverified = (best_sim >= 0.72)"]
    end

    subgraph SCORE_MOD["DriverSafetyScorer (0-100)"]
        S_IN["TemporalState + gaze.looking_away"] --> COOL{"Hết cooldown 8.0s\ntheo từng loại lỗi?"}
        COOL -->|"Yes"| PEN["Trừ điểm tích lũy:\nOcclusion/No-Face: -10\nCritical khác: -8\nWarning: -2 | Gaze Away: -1"]
        PEN --> GRADE["Xếp hạng:\n>=90: A | >=75: B | >=60: C | <60: D"]
    end
```

</details>

### 3.5 Module 5: Temporal Logic Engine (`src/dms/temporal_engine.py`)

![Sơ đồ 7](diagrams/d07.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 7)</summary>

```mermaid
flowchart TD
    START["Cập nhật mỗi frame (dt ∈ [0.001s, 0.5s])"] --> HAS_FACE{"Có FaceResult?"}
    HAS_FACE -->|"No"| NF["update_no_face(dt, is_occluded)\nconsec_no_face_sec += dt\nReset consec_closed / yaw / drowsy"]
    NF --> NF_C{"no_face >= 10s\nhoặc (occluded & >= 5s)?"}
    NF_C -->|"Yes"| CRIT["ALERT_LEVEL_2_CRITICAL"]
    NF_C -->|"No"| NF_W{"no_face >= 5s?"}
    NF_W -->|"Yes"| WARN["ALERT_LEVEL_1_WARNING"]
    NF_W -->|"No"| NORM["NORMAL"]

    HAS_FACE -->|"Yes"| WIN["Cập nhật Sliding Window 30s (deque)\nis_closed = eye_prob >= 0.45\nis_yawn = yawn_prob >= 0.50\nTính PERCLOS (warmup >= 2.0s)"]
    WIN --> CNT["Cập nhật bộ đếm liên tục:\nconsec_closed_sec (reset khi mở mắt)\nconsec_yaw_away_sec (|yaw| >= 35°)\nconsec_drowsy_sec (+dt nếu >=0.70, decay -2*dt)"]
    CNT --> C2{"Ngưỡng Cấp 2 (CRITICAL)?\n1. consec_closed >= 1.5s\n2. PERCLOS >= 20%\n3. pitch < -25° (gục đầu)\n4. yaw_away >= 5.0s"}
    C2 -->|"Yes"| CRIT
    C2 -->|"No"| C1{"Ngưỡng Cấp 1 (WARNING)?\n1. PERCLOS >= 15%\n2. consec_drowsy >= 2.5s\n3. yawn_sec/30s >= 4.0s\n4. yaw_away >= 3.0s"}
    C1 -->|"Yes"| WARN
    C1 -->|"No"| NORM
```

</details>

- **Chống nhiễu & che camera (DMS-01)**: Khi không thấy khuôn mặt, hệ thống đo độ lệch chuẩn độ sáng `std(gray)` trên ảnh thu nhỏ `64×48`. Nếu `< 18.0` (ống kính bị che tay/vật cản), thời gian leo thang lên **CRITICAL** rút ngắn từ `10.0s` xuống `5.0s`.
- **Giảm phân rã bất đối xứng (`consec_drowsy_sec`)**: Khi `drowsy_prob < 0.70`, bộ đếm giảm theo tốc độ `2 × dt` (thay vì xóa về 0 tức thì), giúp ổn định tín hiệu khi xác suất dao động quanh ngưỡng.

### 3.6 Module 6: Event Ring Buffer & Storage Quota (`src/dms/ring_buffer.py`)

![Sơ đồ 8](diagrams/d08.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 8)</summary>

```mermaid
flowchart LR
    PUSH["push(frame_bgr)\nNén JPEG Q=80 -> RAM deque(maxlen=150)\n(~10s ở 15 FPS, Mutex _lock)"] --> EVT{"Loại sự kiện?"}
    EVT -->|"CRITICAL -> trigger_dump()"| CD1{"Hết cooldown 10s?"}
    CD1 -->|"Yes"| POOL["ThreadPoolExecutor (max_workers=2)\nĐặt tên: dms_event_YYYYMMDD_HHMMSS_mmm"]
    POOL --> WRITE["Ghi đồng thời 3 file cùng stem:\n1. .jpg (frame cuối)\n2. .mp4 (Win: mp4v | Linux: avc1->H264->mp4v)\n3. .json (metadata + num_frames + clip_path)"]
    EVT -->|"WARNING -> capture_image()"| CD2{"Hết cooldown 5s?"}
    CD2 -->|"Yes"| SNAP["Đặt tên: dms_capture_YYYYMMDD_HHMMSS_mmm\nGhi .jpg + .json (Unicode-safe write_bytes)"]
    WRITE & SNAP --> QUOTA["_enforce_storage_quota() (_quota_lock)\nGom nhóm file theo stem\nNếu tổng > 500MB: xóa nguyên nhóm cũ nhất (min mtime)\n-> Không để lại file mồ côi .json/.jpg"]
```

</details>

### 3.7 Module 7: Cầu nối phần cứng STM32 (`src/dms/stm32_bridge.py` & `firmware/`)

![Sơ đồ 9](diagrams/d09.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 9)</summary>

```mermaid
flowchart LR
    subgraph HOST["PC / Jetson (STM32UartWorker)"]
        MAP["temporal_to_stm32_payload()\nÁnh xạ state -> UNKNOWN/NORMAL/YAWN/\nDISTRACTED/DROWSY/SOS (closed>=5s)"]
        ENC["encode_ai() — Type 0x10 (19 bytes)\nStruct: <IBBBHHhhhh\n(seq, state, level, flags, ear*1000,\nmar*1000, pitch*100, yaw*100, roll*100, dx)"]
        WIRE_TX["Frame Wire v1:\nA5 5A | ver=0x01 | type | seq8 | len | payload | CRC16-CCITT"]
        RETRY["Heartbeat: 0.5s\nACK Timeout: 0.3s (Max 2 retries)\nMCU Offline Timeout: 1.5s"]
        PARSE["FrameParser\nĐồng bộ Magic A5 5A, Gap Timeout 250ms\nKiểm tra CRC-16/CCITT-FALSE (poly 0x1021)"]
        DEC["decode_status() — Type 0x11 (10 bytes)\nStruct: <IBBBBBB\n(seq, ack, led, buzzer, servo_angle, oled, err)"]
        MAP --> ENC --> WIRE_TX --> RETRY
        PARSE --> DEC
    end

    subgraph MCU["STM32F103C8 (Blue Pill) / MockSTM32Worker"]
        UART["UART 115200 8N1"]
        ACT["Điều khiển ngoại vi:\nLED cảnh báo + Buzzer\nServo quay/gật + Màn hình OLED I2C"]
        UART --> ACT --> UART
    end

    RETRY <-->|"TX 0x10 / RX 0x11"| UART
    UART --> PARSE
```

</details>

### 3.8 Module 8: Web Server, Telemetry API, Auth/CORS & HUD (`src/dms/web_server.py`, `src/dms/alert_manager.py`, `web/`)

![Sơ đồ 10](diagrams/d10.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 10)</summary>

```mermaid
flowchart TB
    subgraph CTRL["DMSWebController (Background Pipeline Thread)"]
        LOOP["Vòng lặp chính:\nCamera -> FaceStage -> DMSCoreEngine -> Gaze/FaceID\n-> EMA (eye, yawn) -> TemporalEngine -> Scorer\n-> RingBuffer & AlertManager & STM32"]
        OVERLAY["_draw_adas_overlay()\nKhung góc ADAS + 5 landmarks -> Nén JPEG\nNotify Condition _frame_cond"]
        STATE["_latest_state (Mutex _state_lock)\nJSON Telemetry + alert_history + settings"]
        LOOP --> OVERLAY
        LOOP --> STATE
    end

    subgraph HTTP["ThreadingHTTPServer (host:port)"]
        CORS["do_OPTIONS() -> 204 No Content\nAccess-Control-Allow-Origin: *\nMethods: GET, POST, OPTIONS\nHeaders: Authorization, Content-Type"]
        AUTH["_check_auth(query)\nHỗ trợ: Authorization: Bearer <token>\nhoặc ?token=<token> (nếu bật --api-token)"]
        GET_API["GET Endpoints:\n/ & /static/* (Web SPA)\n/api/state | /api/events | /api/safety-score\n/events/<file> (.jpg/.mp4/.json)\n/video_feed (MJPEG multipart/x-mixed-replace)"]
        POST_API["POST Endpoints:\n/api/control (thresholds, audio, calibrate, reset, capture)\n/api/driver/enroll (đăng ký Face ID)"]
        AUTH --> GET_API & POST_API
    end

    subgraph CLIENT["Client (Trình duyệt / Companion App)"]
        SPA["web/index.html + web/app.js\nPolling /api/state, nhận token qua ?token= / localStorage\n401 prompt + Auto refreshVideoSrc()\nHiển thị MJPEG hoặc WebRTC (WHEP)"]
    end

    OVERLAY --> GET_API
    STATE --> GET_API
    POST_API -->|"Cập nhật runtime"| CTRL
    HTTP <--> SPA
```

</details>

- **Quản lý sự kiện (`list_events()`)**: Quét cả `dms_event_*.json` (Critical MP4+JPG) và `dms_capture_*.json` (Warning snapshot JPG), phân tích timestamp hỗ trợ cả định dạng có mili-giây (`%Y%m%d_%H%M%S_%f`) và không mili-giây (`%Y%m%d_%H%M%S`), sắp xếp mới nhất lên đầu.
- **Cảnh báo âm thanh (`AlertManager`)**: Có cooldown chống spam (`alert_cooldown_sec = 5.0` mặc định theo `DMSConfig`), chạy không chặn luồng chính qua `winsound.Beep` (luồng daemon trên Windows) hoặc `subprocess.Popen(["paplay", ...])` trên Linux.

## 4. Kiến trúc Triển khai (Deployment Architecture)

### 4.1 Sơ đồ triển khai đa nền tảng (PC Windows / Linux-Jetson / Edge LAN)

![Sơ đồ 11](diagrams/d11.png)

<details>
<summary>Mã nguồn Mermaid (sơ đồ 11)</summary>

```mermaid
flowchart LR
    subgraph WIN["Môi trường PC / Windows"]
        W_APP["web_app.py (Web UI) hoặc main.py (OpenCV HUD)"]
        W_CAM["DirectShow (CAP_DSHOW)"]
        W_ORT["ONNXRuntime (CUDA / CPU)"]
        W_VID["VideoWriter: mp4v"]
        W_SND["winsound.Beep (Daemon Thread)"]
        W_CAM --> W_APP --> W_ORT
        W_APP --> W_VID & W_SND
    end

    subgraph LIN["Môi trường Linux / NVIDIA Jetson"]
        L_APP["web_app.py / main.py"]
        L_CAM["V4L2 hoặc CSI GStreamer (nvarguscamerasrc)"]
        L_TRT["TensorRT FP16/INT8 (libcudart ctypes)\nhoặc ONNXRuntime (TensorrtEP/CUDAEP)"]
        L_VID["VideoWriter: avc1 / H264 -> mp4v"]
        L_SND["PulseAudio (paplay)"]
        MTX["MediaMTX (deploy/mediamtx.yml)\nRTSP :8554 -> WebRTC WHEP :8889 (UDP :8189)\nmaxReaders: 2"]
        L_CAM --> L_APP --> L_TRT
        L_APP --> L_VID & L_SND
        L_APP -.->|"RTSP Publish"| MTX
    end

    subgraph HW["Thiết bị Ngoại vi & Client LAN"]
        MCU_HW["STM32F103C8 (COM / /dev/ttyUSB0)\n115200 8N1"]
        BROWSER["Trình duyệt PC / Tablet / Android\nHTTP :8080 (Bearer / ?token=) + WebRTC :8889"]
    end

    W_APP <-->|"UART v1"| MCU_HW
    L_APP <-->|"UART v1"| MCU_HW
    W_APP <-->|"HTTP / MJPEG"| BROWSER
    L_APP <-->|"HTTP / MJPEG"| BROWSER
    MTX -.->|"WebRTC <300ms"| BROWSER
```

</details>

### 4.2 Cấu hình hệ thống & Thứ tự ưu tiên nạp tài nguyên (`src/dms/config.py`)

| Nhóm cấu hình | Tham số chính (`DMSConfig`) | Giá trị mặc định |
| :--- | :--- | :--- |
| **Model Resolution** | `resolve_default_models()` | Core: `dms_multitask_fp16.engine` → `dms_multitask_int8.engine` → `dms_multitask_static.onnx`; Face: `face_detection_yunet_2023mar.onnx` |
| **Face Stage** | `detector_input_size` / `img_size` / `face_margin` / `detect_every_n_frames` / `face_score_threshold` | `320` / `112` / `0.18` / `3` / `0.65` |
| **Temporal Thresholds** | `window_seconds` / `perclos_warning` / `perclos_critical` / `consec_closed_sec_critical` | `30s` / `0.15` / `0.20` / `1.5s` |
| **Probabilities & Pose** | `eye_closed_prob` / `yawn_prob` / `drowsy_prob` / `head_drop_pitch_deg` / `yaw_distraction_deg` | `0.45` / `0.50` / `0.70` / `-25.0°` / `35.0°` (`3.0s` Warn, `5.0s` Crit) |
| **Occlusion & No-Face** | `occlusion_luma_std_threshold` / `no_face_sec_warning` / `no_face_sec_critical` | `18.0` / `5.0s` / `10.0s` |
| **Storage & Alerts** | `ring_buffer_frames` / `max_events_storage_mb` / `alert_cooldown_sec` | `150` / `500.0 MB` / `5.0s` |
| **CLI Entrypoints** | `web_app.py` (HTTP + SPA) / `main.py` (OpenCV Window) | Hỗ trợ `--source`, `--csi`, `--host`, `--port`, `--api-token`, `--serial-port`, `--mock-stm32`, `--webrtc-url` |
