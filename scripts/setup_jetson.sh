#!/bin/bash
set -e
# Cài đặt môi trường tối giản trên NVIDIA Jetson (JetPack 6.2.3+)
# Không ghi đè OpenCV / TensorRT đi kèm JetPack!

echo "=== Kiểm tra môi trường JetPack / TensorRT / CUDA Runtime ==="
python3 -c "import cv2; print('OpenCV:', cv2.__version__)"
python3 -c "import tensorrt as trt; print('TensorRT:', trt.__version__)" || echo "[WARN] Chưa thấy python3-libnvinfer (TensorRT Python API)"
python3 -c "import ctypes; ctypes.CDLL('libcudart.so'); print('CUDA Runtime (libcudart): OK (không cần PyTorch)')" || echo "[WARN] Chưa thấy libcudart.so (kiểm tra LD_LIBRARY_PATH=/usr/local/cuda/lib64)"

echo "=== Cài đặt thư viện phụ trợ nhẹ ==="
python3 -m pip install --user -q pyyaml numpy pyserial Pillow

echo "=== Bật chế độ hiệu năng ổn định (15W/25W) — tùy chọn ==="
echo "Gợi ý: chạy 'sudo nvpmodel -m 0 && sudo jetson_clocks' khi đo benchmark tối đa."
echo "Hoàn tất setup!"
