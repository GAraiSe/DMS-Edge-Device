#!/bin/bash
set -e
# Cài đặt môi trường tối giản trên NVIDIA Jetson (JetPack 6.2.3+)
# Không ghi đè OpenCV / TensorRT đi kèm JetPack!

echo "=== Kiểm tra môi trường JetPack / TensorRT ==="
python3 -c "import cv2; print('OpenCV:', cv2.__version__)"
python3 -c "import tensorrt as trt; print('TensorRT:', trt.__version__)" || echo "[WARN] Chưa thấy python3-libnvinfer (TensorRT Python API)"
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())" || echo "[WARN] Chưa cài PyTorch cho Jetson (cần cho _TensorRTRunner CUDA buffer, hoặc cài onnxruntime-gpu)"

echo "=== Cài đặt thư viện phụ trợ nhẹ ==="
python3 -m pip install --user -q pyyaml numpy

echo "=== Bật chế độ hiệu năng ổn định (15W/25W) — tùy chọn ==="
echo "Gợi ý: chạy 'sudo nvpmodel -m 0 && sudo jetson_clocks' khi đo benchmark tối đa."
echo "Hoàn tất setup!"
