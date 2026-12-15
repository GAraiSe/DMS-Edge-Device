#!/bin/bash
set -e
# Biên dịch TensorRT Engine trực tiếp trên NVIDIA Jetson (JetPack 6.2.3+ / TensorRT 10.3+)
# Cách chạy từ gốc dự án: bash scripts/build_jetson_engine.sh models

EXPORT_DIR="${1:-models}"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"

if [ ! -x "$TRTEXEC" ]; then
    echo "[ERROR] Không tìm thấy trtexec tại $TRTEXEC. Kiểm tra JetPack / TensorRT!"
    exit 1
fi

CORE_ONNX="$EXPORT_DIR/dms_multitask_static.onnx"
CORE_FP16="$EXPORT_DIR/dms_multitask_fp16.engine"
CORE_INT8="$EXPORT_DIR/dms_multitask_int8.engine"

if [ ! -f "$CORE_ONNX" ]; then
    echo "[ERROR] Thiếu file $CORE_ONNX"
    exit 1
fi

echo "=== [1/2] Building Core Multi-Task TensorRT FP16 Engine (Mặc định) ==="
"$TRTEXEC" \
    --onnx="$CORE_ONNX" \
    --saveEngine="$CORE_FP16" \
    --fp16 \
    --memPoolSize=workspace:1024M \
    --avgRuns=100

echo "=== [2/2] Building Core Multi-Task TensorRT INT8 Engine (Tùy chọn sau kiểm chuẩn) ==="
"$TRTEXEC" \
    --onnx="$CORE_ONNX" \
    --saveEngine="$CORE_INT8" \
    --fp16 --int8 \
    --memPoolSize=workspace:1024M \
    --avgRuns=100

# Nếu đã có model nhánh Distraction (224x224) thì biên dịch luôn
DIST_ONNX="$EXPORT_DIR/dms_distraction_static.onnx"
DIST_FP16="$EXPORT_DIR/dms_distraction_fp16.engine"
if [ -f "$DIST_ONNX" ]; then
    echo "=== [Bonus] Building Distraction TensorRT FP16 Engine ==="
    "$TRTEXEC" \
        --onnx="$DIST_ONNX" \
        --saveEngine="$DIST_FP16" \
        --fp16 \
        --memPoolSize=workspace:1024M \
        --avgRuns=100
fi

echo "=== Hoàn tất! Danh sách engine đã biên dịch ==="
ls -lh "$EXPORT_DIR"/*.engine
