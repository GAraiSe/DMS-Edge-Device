# Khung 8 bước thiết kế hệ thống DMS (Jetson & Android)

Hệ thống giám sát tài xế (Driver Monitoring System — DMS): phát hiện buồn ngủ và hành vi mất tập trung theo thời gian thực, suy luận cục bộ trên thiết bị biên, bám sát **kiến trúc hiện có trong `DMS_Edge_AI/` trên Google Drive** và tối ưu triển khai qua **ONNX / TensorRT / LiteRT** trong **3 tuần**.

| # | Bước | Nội dung chính |
|---|---|---|
| 1 | Xác định nhu cầu | Đối tượng dùng, bài toán lõi, 10 hành vi mở rộng (không đặt nặng ràng buộc giấy phép) |
| 2 | Thông số kỹ thuật | FPS, độ trễ, kích thước 3 model, độ chính xác, ngưỡng cảnh báo |
| 3 | Kế hoạch | 3 tuần (21 ngày), kế thừa toàn bộ kết quả NB01–NB04 đã chạy trên Drive |
| 4 | Sơ đồ khối | Luồng Camera → YuNet + Tracker → MobileNetV4 Core & Distraction → PERCLOS → Cảnh báo |
| 5 | Sơ đồ khối con | Chi tiết 3 khối, hiện trạng artifact Drive & cách xử lý lỗi tồn đọng |
| 6 | Phương án tối ưu | Tối ưu hóa trực tiếp trên kiến trúc YuNet + MobileNetV4 (ONNX), so sánh model khác |
| 7 | Kiểm thử mô phỏng | 4 bài test kiểm chứng trước khi lên thiết bị |
| 8 | Triển khai & nghiệm thu | Chạy thật trên Jetson / Android trong Tuần 3 |

---

## Bước 1: Xác định nhu cầu

- **Người dùng:** tài xế ô tô con, xe tải, xe khách đường dài, đơn vị quản lý đội xe tại Việt Nam. Vận hành cả ngày lẫn đêm trong điều kiện ánh sáng thay đổi (chói nắng, lóa đèn pha, camera IR ban đêm, rung lắc).
- **Bài toán lõi:** phát hiện sớm buồn ngủ (trạng thái mắt mở/nhắm, ngáp, trạng thái buồn ngủ tổng thể, PERCLOS cao) và phát cảnh báo đa cấp (âm thanh / hình ảnh / rung).
- **Mở rộng đã tích hợp trong pipeline:**
  - Nhận diện **10 hành vi mất tập trung trong cabin** (`c0_safe_driving` đến `c9_talking_passenger`: nhắn tin/gọi điện tay trái-phải, chỉnh radio, uống nước, với ra sau, trang điểm, nói chuyện hành khách).
  - Ước lượng hướng đầu (Yaw, Pitch, Roll) để bắt gục đầu / quay đầu.
  - Suy luận cục bộ tại biên để đảm bảo độ trễ thấp và không gửi dữ liệu sinh trắc nhạy cảm lên cloud.
- **Ràng buộc:** đã bỏ ràng buộc giấy phép cứng; kiến trúc hiện tại trên Drive vốn đã đạt chuẩn mở (`MIT` cho YuNet và `Apache 2.0` cho MobileNetV4) nên thuận lợi cả cho học thuật lẫn thương mại hóa.

---

## Bước 2: Thông số kỹ thuật

Đồng bộ với `06_configs/dms_config.yaml` trên Google Drive và mục tiêu triển khai thực tế:

| Hạng mục | Jetson (Orin Nano Super / NX) | Android (6–8 GB RAM) |
|---|---|---|
| Đầu vào | Camera 640×480; YuNet 320×320; Core crop mặt `112×112`; Distraction `224×224` | CameraX 640×480 (`KEEP_ONLY_LATEST`); Core `112×112`; Distraction `224×224` |
| Tốc độ | Cả vòng lặp ≥ 25–30 FPS (15 W / 25 W) | Nhánh lõi < 20 ms/frame; 15–30 FPS, tự giảm xuống 15 FPS khi nóng |
| Model & RAM | Tổng 3 ONNX ~21 MB FP32 (< 12 MB khi dùng TensorRT FP16) | Tổng 3 model < 20–22 MB FP32 (~11–13 MB nếu dùng FP16) |
| Độ chính xác | F1 buồn ngủ / mắt / ngáp / mất tập trung ≥ 92–94%; báo động giả < 2% | Sụt giảm sau nén FP16/INT8 < 1,5% |
| Ngưỡng cảnh báo | Cửa sổ trượt 30 s (`target_fps=15`): Cấp 1 khi PERCLOS ≥ 15% hoặc ngáp liên tiếp; Cấp 2 khi nhắm liên tục ≥ 1,5 s, PERCLOS ≥ 20% hoặc gục đầu `pitch ≤ -25°` | Đồng bộ `PERCLOSTemporalEngine` trên thiết bị |
| Công suất / nhiệt | Ổn định ở 15 W / 25 W; dùng Ring Buffer, không mã hóa video liên tục bằng CPU | Tản nhiệt thụ động ~4–8 W; chạy bất đồng bộ nhánh Distraction 3–5 FPS |

---

## Bước 3: Kế hoạch (3 tuần — Kế thừa kết quả trên Drive)

Hiện trạng trên Google Drive (`DMS_Edge_AI/`) **đã hoàn thành** chuẩn bị dữ liệu (`NB01`), huấn luyện và xuất ONNX cho cả nhánh lõi (`NB02`, `NB03`) lẫn nhánh mất tập trung (`NB04`). Kế hoạch 3 tuần tập trung vào **vá điểm tồn đọng, tối ưu lịch chạy, kiểm thử Bước 7 và triển khai thật Bước 8**:

| Giai đoạn | Thời gian | Việc chính | Đầu ra (Deliverable) |
|---|---|---|---|
| **1. Vá tồn đọng & Chuẩn hóa ONNX / LiteRT** | **Tuần 1** (Ngày 1–7) | • Bổ sung ước lượng hướng đầu từ 5 landmarks YuNet (`solvePnP` / hình học) hoặc nạp 300W-LP nếu muốn train `pose_head` (hiện đang 0 mẫu).<br>• Mở rộng `build_jetson_engine.sh` để build TensorRT FP16 cho cả **3 ONNX** (`yunet`, `multitask`, `distraction`).<br>• Chuẩn hóa Android runtime: xuất thêm `dms_distraction_static_float16.tflite` (hoặc dùng thẳng **ONNX Runtime Mobile** cho cả 3 `.onnx` để tránh lỗi `onnx2tf` INT8). | Bộ 3 model ONNX/FP16 đồng bộ cho cả Jetson và Android; logic góc đầu hoạt động. |
| **2. Tối ưu luồng & Kiểm thử mô phỏng (Bước 7)** | **Tuần 2** (Ngày 8–14) | • Cài đặt **Tracker + Duty-Cycling**: YuNet chạy định kỳ (mỗi 5–10 frame), Core `112×112` chạy mọi chu kỳ, Distraction `224×224` chạy 3–5 FPS bất đồng bộ.<br>• Hoàn thiện `PERCLOSTemporalEngine` ghép đầu ra 2 nhánh.<br>• Chạy đủ 4 bài test Bước 7: Offline Eval (PyTorch vs ONNX vs TFLite FP16 trên `manifest_test.csv`), Stress Test IR/lóa/mờ, Temporal Replay, Latency/RAM benchmark. | Bộ script & báo cáo Bước 7 đạt chuẩn (< 20 ms/frame trung bình, sụt giảm < 1,5%, báo giả < 2%). |
| **3. Tích hợp thiết bị & Nghiệm thu (Bước 8)** | **Tuần 3** (Ngày 15–21) | • **Jetson:** tích hợp OpenCV/V4L2 + TensorRT FP16 + Ring Buffer (`150 frames`) + còi/UI cảnh báo.<br>• **Android:** tích hợp CameraX `KEEP_ONLY_LATEST` + ORT Mobile/LiteRT FP16 + cơ chế hạ FPS khi nóng (`thermal_throttle_fps=15`).<br>• Chạy bền ngày/đêm trên xe thực tế hoặc video cabin thật, khóa ngưỡng và lập hồ sơ nghiệm thu. | Ứng dụng chạy thật ổn định trên Jetson & Android; hồ sơ nghiệm thu. |

---

## Bước 4: Sơ đồ khối (Kiến trúc đang dùng trên Drive — Tối ưu tần suất)

```
[Camera RGB/IR Jetson]  hoặc  [CameraX Android (640×480)]
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│ TIỀN XỬ LÝ & ĐIỀU PHỐI LUỒNG                             │
│ Lấy frame mới nhất (KEEP_ONLY_LATEST) → Ring Buffer      │
│ → Điều phối FPS & theo dõi nhiệt                         │
└──────────┬───────────────────────────────────┬───────────┘
           │ mỗi 5–10 frame / mất dấu          │ 3–5 FPS (luồng phụ)
           ▼                                   ▼
┌─────────────────────────────┐   ┌────────────────────────┐
│ FACE STAGE                  │   │ HÀNH VI CABIN          │
│ YuNet 320×320 + Tracker     │   │ MobileNetV4-Conv-Small │
│ + 5 Landmarks (Pose PnP)    │   │ (224×224, 10 lớp       │
│ → Cắt & xoay thẳng 112×112  │   │  State Farm)           │
└──────────────┬──────────────┘   └────────────┬───────────┘
               │ mỗi chu kỳ (15–30 FPS)        │
               ▼                               │
┌─────────────────────────────┐                │
│ ĐA NHIỆM CORE               │                │
│ MobileNetV4-Conv-Small      │                │
│ (112×112, feat_dim=1280)    │                │
│ → eye, yawn, drowsy, pose   │                │
└──────────────┬──────────────┘                │
               └──────────────┬────────────────┘
                              ▼
┌──────────────────────────────────────────────────────────┐
│ TEMPORAL LOGIC ENGINE (Cửa sổ trượt 30 s)                │
│ PERCLOS, nhắm liên tục ≥ 1,5 s, ngáp, gục đầu,           │
│ hành vi điện thoại/mất tập trung kéo dài → chống báo giả │
└─────────────────────────────┬────────────────────────────┘
                              ▼
┌──────────────────────────────────────────────────────────┐
│ CẢNH BÁO & LƯU SỰ KIỆN                                   │
│ Cấp 1 (nhắc nhở) / Cấp 2 (còi, giọng nói, rung)          │
│ + Trích xuất clip sự kiện từ Ring Buffer                 │
└──────────────────────────────────────────────────────────┘
```

---

## Bước 5: Sơ đồ khối con & Hiện trạng triển khai trên Drive

### 5.1. Tiền xử lý & Căn chỉnh mặt (Đã hoàn tất trong NB01)
1. Lấy khung `640×480` mới nhất (`KEEP_ONLY_LATEST`), đẩy vào Ring Buffer (`150` frame).
2. **YuNet (`face_detection_yunet_2023mar.onnx`, 227.1 KB):** chạy định kỳ mỗi 5–10 frame (hoặc khi mất dấu), các frame xen kẽ dùng bounding box từ tracker để giảm tải detector.
3. Dùng tọa độ 2 mắt từ 5 điểm mốc YuNet để xoay thẳng (khi góc nghiêng trong khoảng `3°–35°`), thêm lề `18%`, crop và resize về `112×112`, chuẩn hóa ImageNet (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
4. **Dữ liệu đã đóng gói trên Drive:** `02_datasets_processed/images_112.tar` (18.2 MB) và bộ phân tầng `manifest_train.csv` (2.200) / `manifest_val.csv` (275) / `manifest_test.csv` (275) — tổng **2.750 mẫu** từ `hf_cnn_drowsy` (2.376 mẫu) và `hf_safety` (374 mẫu).
   - *Lưu ý tồn đọng từ log NB01:* Nguồn streaming `MichalMlodawski/closed-open-eyes` chưa kéo được mẫu (`Open=0, Closed=0`) và cột `yaw, pitch, roll` đang trống `100%`.

### 5.2. Suy luận Core Đa nhiệm & Nhánh Hành vi Cabin (Đã train & export trên Drive)
- **Nhánh Core (`DMSMultiTaskNet`, NB02 & NB03):**
  - Backbone `mobilenetv4_conv_small.e2400_r224_in1k` (`feat_dim=1280`, `2.82M` tham số) → `shared_neck` (`1280→256`, BN, ReLU, Dropout `0.2`) → 4 đầu ra `eye_logits` (2), `yawn_logits` (2), `drowsy_logits` (2), `pose_3d` (3).
  - Checkpoint: `04_checkpoints/dms_student_fp32_best.pt` (11.0 MB, Best Epoch 8, Val Drowsy Macro-F1 = `0.9817`).
  - **Kết quả đo trên `manifest_test.csv` (NB02):** Drowsy Macro-F1 = **`0.9634`** (`n=275`), Eye Macro-F1 = **`0.9944`** (`n=224`), Yawn Macro-F1 = **`0.9917`** (`n=205`).
  - **File export đã có:**
    - `dms_multitask_static.onnx` (10.8–11.28 MB, `1×3×112×112`, Opset 17, sai số tối đa vs PyTorch ≤ `1e-6`, CPU latency đo trên Colab = **`1.55 ms`**).
    - `android_litert/dms_multitask_static_float16.tflite` (5.4 MB) và `float32.tflite` (10.8 MB). *(Lưu ý: bản INT8 trên Colab gặp lỗi `onnx2tf` `quantized_dimension must be in range [0, 1). Was 3`, chưa xuất được).*
    - `build_jetson_engine.sh`: hiện mới viết lệnh `trtexec` cho `dms_multitask_static.onnx`.
- **Nhánh Hành vi Cabin (`Distraction`, NB04):**
  - Backbone `mobilenetv4_conv_small.e2400_r224_in1k` (`2.51M` tham số, `1×3×224×224`, 10 lớp State Farm trong `distraction_labels.json`, không flip ngang).
  - Checkpoint: `04_checkpoints/dms_distraction_best.pt` (9.8 MB, Best Epoch 13, Val Macro-F1 = `0.9914`).
  - **Kết quả đo trên Test (NB04, `n=350`):** Accuracy = **`0.9886`**, Macro-F1 = **`0.9885`**.
  - **File export đã có:** `dms_distraction_static.onnx` (9.5–10.0 MB, Opset 17, sai số vs PyTorch = `0.000010`, CPU latency đo trên Colab = **`13.20 ms`**). *(Chưa export sang `.tflite` FP16).*

### 5.3. Máy trạng thái thời gian (`PERCLOSTemporalEngine`)
- Đã có code mẫu hoạt động trong NB03: cửa sổ trượt 30 s (`450` frame ở 15 FPS), ngưỡng cảnh báo Cấp 1 (`PERCLOS ≥ 15%`), Cấp 2 (`PERCLOS ≥ 20%` hoặc `consec_closed ≥ 1,5 s`), kết hợp `head_drop_pitch_deg = -25°` và bộ đếm duy trì hành vi mất tập trung từ nhánh Distraction (ví dụ giữ trạng thái dùng điện thoại ≥ 1,5–2,0 s mới báo).

---

## Bước 6: Phương án tối ưu trên kiến trúc hiện tại & So sánh

### 6.1. Phương án tối ưu hóa trực tiếp trên kiến trúc Drive (`YuNet + MobileNetV4 Multi-Task + MobileNetV4 Distraction`)

Vì toàn bộ 3 mô hình đã huấn luyện xong với độ chính xác Test rất cao (**96,3% – 99,4% F1**) và đã có sẵn file **ONNX tĩnh**, phương án tối ưu nhất cho mốc **3 tuần** là **không đập đi train lại**, mà tập trung tối ưu hóa 4 điểm nút cổ chai của chính kiến trúc này:

1. **Chuẩn hóa trục ONNX cho cả 3 mô hình làm lõi triển khai (Single Source of Truth):**
   - Dùng chung 3 file `.onnx` đã xuất (`face_detection_yunet_2023mar.onnx`, `dms_multitask_static.onnx`, `dms_distraction_static.onnx`).
   - **Jetson:** bổ sung lệnh `trtexec --fp16` vào `build_jetson_engine.sh` cho cả **YuNet** và **Distraction** (không chỉ riêng MultiTask Core) để toàn bộ pipeline chạy trên GPU TensorRT.
   - **Android:** ưu tiên **ONNX Runtime Mobile (XNNPACK / NNAPI)** nạp trực tiếp 3 file `.onnx` để đồng nhất 100% giữa PC/Colab/Android và tránh lỗi chuyển đổi INT8 của `onnx2tf`; nếu dùng **LiteRT** theo `dms_config.yaml`, chỉ cần xuất thêm bản **FP16** cho `dms_distraction_static.onnx` (vì Core FP16 5.4 MB đã convert thành công và đủ nhẹ).
2. **Tối ưu lịch chạy bất đồng bộ & Tracking (giảm > 70% tải tính toán):**
   - **YuNet (`320×320`):** không chạy mỗi frame; chạy **mỗi 5–10 frame** hoặc khi tracker mất dấu.
   - **MultiTask Core (`112×112`):** chạy ở **15–30 FPS** (CPU Colab chỉ tốn `1,55 ms/frame`).
   - **Distraction (`224×224`):** tốn `13,20 ms` trên CPU nên chạy ở **3–5 FPS** trên luồng nền riêng (mỗi 5–6 frame mới suy luận 1 lần), giúp tổng độ trễ trung bình mỗi khung hình trên Android luôn nằm dưới **< 20 ms**.
3. **Chọn FP16 mặc định thay cho ép INT8 rủi ro:**
   - Bản `float16.tflite` của Core chỉ nặng **5,4 MB** và TensorRT FP16 trên Jetson chạy rất nhanh mà gần như giữ nguyên F1 gốc. Chỉ dùng INT8 (qua `onnx2tf` per-tensor hoặc QAT PyTorch) nếu thiết bị Android thực tế bị quá nhiệt hoặc vượt ngưỡng 20 ms.
4. **Khắc phục nhanh nhánh `pose_3d` chưa học mà không cần train lại ngay:**
   - Do `pose_head` trong `DMSMultiTaskNet` chưa có nhãn 300W-LP, dùng ngay **5 điểm mốc khuôn mặt từ YuNet** (hai mắt, chóp mũi, hai khóe miệng) kết hợp `solvePnP` (hoặc tỷ lệ hình học mũi–mắt) để tính Yaw/Pitch/Roll tức thì; chỉ bổ sung 300W-LP train fine-tune lại nếu còn dư thời gian sau Tuần 2.

### 6.2. So sánh kiến trúc hiện tại với các lựa chọn model khác

| Kiến trúc / Model | Độ chính xác & Bao phủ bài toán | Tốc độ & Tài nguyên ONNX / Edge | Chi phí hoàn thiện trong 3 tuần | Đánh giá & Kết luận |
|---|---|---|---|---|
| **Kiến trúc hiện tại trên Drive** (`YuNet 320` + `MobileNetV4 Core 112` + `MobileNetV4 Distraction 224`) | **Đã kiểm chứng:** Drowsy F1 `96,34%`, Eye `99,44%`, Yawn `99,17%`, Distraction 10 lớp F1 `98,85%` | Nhánh lõi cực nhẹ (`1,55 ms` CPU ONNX); chạy kèm Tracker & Distraction 3–5 FPS dễ giữ < 20 ms | **Thấp nhất** — đã xong NB01–NB04 và 3 file `.onnx`, chỉ còn tối ưu lịch chạy, vá pose & test/deploy | **CHỌN (Tối ưu nhất với hiện trạng)** |
| **YOLO26n / YOLO11n đơn tầng** (Multi-class Object Detection) | Bắt đồng thời mắt/ngáp/ĐT trong 1 pass, không cần face crop; nhưng chưa phân loại mịn 10 hành vi State Farm nếu không tự gán nhãn lại | Đồ thị đơn rất gọn (đặc biệt YOLO26n bỏ DFL, NMS-free), 1 model duy nhất | **Cao** — phải bỏ toàn bộ code/checkpoint đã train xong, gom & gán nhãn lại bbox từ đầu | Chỉ cân nhắc nếu làm lại v2 từ con số 0 |
| **MediaPipe Face Landmarker** (BlazeFace + FaceMesh 478 điểm) | Tốt cho tính EAR/MAR và góc đầu, nhưng **không nhận diện được 10 hành vi cabin** (điện thoại, uống nước, radio...) | Rất nhẹ trên Android (~2–10 ms), nhưng gắn chặt hệ sinh thái MediaPipe/TFLite, không thuần ONNX | Trung bình (phải ghép thêm model Distraction riêng) | Loại (kém linh hoạt cho Jetson & thiếu hành vi cabin) |
| **YOLOv12n / RT-DETR-Nano** | Độ chính xác detection cao | Block attention / Transformer nặng hơn trên CPU/NPU Android tầm trung | Cao (train lại từ đầu + khó tối ưu runtime) | Loại |

---

## Bước 7: Kiểm thử mô phỏng (Thực hiện trong Tuần 2)

| Bài test | Cách làm | Tiêu chí |
|---|---|---|
| **Offline evaluation đầy đủ** | Chạy PyTorch (`.pt`), ONNX (`dms_multitask_static.onnx`, `dms_distraction_static.onnx`), TensorRT FP16 và LiteRT FP16 trên `manifest_test.csv` (`n=275`) và tập Test Distraction (`n=350`) | Duy trì F1 ≥ 92–94%; sụt giảm sau nén FP16/INT8 < 1,5% |
| **Augmentation stress test** | Kiểm tra trọn chuỗi `YuNet → Core + Distraction` trên ảnh xám/IR ban đêm, tương phản thấp, lóa đèn pha, mờ chuyển động, xoay/cắt lệch | Detector giữ mặt ổn định; classifier không tụt mạnh |
| **Temporal replay** | Phát lại kịch bản chớp mắt (100–300 ms), nói chuyện/ngáp ngắn, nhìn gương, buồn ngủ thật và dùng ĐT qua `PERCLOSTemporalEngine` | Không báo giả khi bình thường (< 2%); đúng Cấp 1/Cấp 2 |
| **Inference benchmark** | Đo `ms/frame` và RAM cho cả chuỗi (`YuNet` chạy cách quãng + `Core 112×112` + `Distraction 224×224` ở 3–5 FPS) trên ONNX Runtime / LiteRT / TensorRT | Nhánh lõi < 20 ms trên Android; tổng vòng lặp ≥ 25–30 FPS trên Jetson |

---

## Bước 8: Triển khai thực tế & nghiệm thu (Tuần 3)

Hoàn thiện ứng dụng tích hợp camera thật trên **Jetson** (TensorRT FP16 + Ring Buffer) và **Android** (CameraX `KEEP_ONLY_LATEST` + ORT Mobile/LiteRT FP16 + quản lý nhiệt), chạy bền ngày/đêm và xuất hồ sơ nghiệm thu.
