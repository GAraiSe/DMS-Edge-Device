#!/bin/bash
set -e
# Khởi chạy MediaMTX WebRTC server + đẩy luồng camera H.264 độ trễ thấp (CP-3 / DMS-10)
# Lưu ý: Jetson Orin Nano không có NVENC nên dùng x264enc tune=zerolatency ở 640x480@15fps (~600kbps).
# Cách chạy: bash scripts/start_webrtc_edge.sh /dev/video0

CAM_DEV="${1:-/dev/video0}"
MEDIAMTX_BIN="${MEDIAMTX_BIN:-mediamtx}"
CFG_FILE="$(dirname "$0")/../deploy/mediamtx.yml"

if ! command -v "$MEDIAMTX_BIN" >/dev/null 2>&1; then
    echo "[ERROR] Chưa cài mediamtx. Tải bản ARM64 tại https://github.com/bluenviron/mediamtx/releases"
    exit 1
fi

echo "=== [1/2] Khởi động MediaMTX WebRTC (:8889/dms) ==="
"$MEDIAMTX_BIN" "$CFG_FILE" &
MTX_PID=$!
trap 'kill $MTX_PID 2>/dev/null || true' EXIT
sleep 1

echo "=== [2/2] Đẩy luồng H.264 zerolatency từ $CAM_DEV sang rtsp://127.0.0.1:8554/dms ==="
gst-launch-1.0 -v \
    v4l2src device="$CAM_DEV" ! \
    video/x-raw,width=640,height=480,framerate=15/1 ! \
    videoconvert ! \
    x264enc tune=zerolatency speed-preset=ultrafast bitrate=600 key-int-max=15 ! \
    rtspclientsink location=rtsp://127.0.0.1:8554/dms
