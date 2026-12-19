"""Web Dashboard entrypoint for DMS Edge AI (PC & Jetson)."""

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dms.config import load_config, resolve_config_path, resolve_default_models
from dms.web_server import DMSWebController, create_http_server


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DMS Edge AI — Modern Web Dashboard")
    p.add_argument("--config", default="configs/dms_config.yaml", help="Đường dẫn dms_config.yaml")
    p.add_argument("--source", default="0", help="Camera index (0, 1...), RTSP URL, hoặc video .mp4")
    p.add_argument("--csi", action="store_true", help="Dùng camera CSI Jetson")
    p.add_argument("--flip-method", type=int, default=0, help="GStreamer flip-method (0-7)")
    p.add_argument("--width", type=int, default=640, help="Chiều rộng camera")
    p.add_argument("--height", type=int, default=480, help="Chiều cao camera")
    p.add_argument("--fps", type=int, default=30, help="FPS camera mục tiêu")
    p.add_argument("--host", default="127.0.0.1", help="Host lắng nghe (mặc định 127.0.0.1)")
    p.add_argument("--port", type=int, default=8080, help="Cổng HTTP (mặc định 8080)")
    p.add_argument("--events-dir", default="./events", help="Thư mục lưu sự kiện")
    p.add_argument("--no-audio", action="store_true", help="Tắt cảnh báo âm thanh mặc định")
    p.add_argument("--no-pose-alert", action="store_true", help="Tắt cảnh báo gục đầu & quay đầu mặc định")
    p.add_argument("--serial-port", default=None, help="Cổng UART STM32 Blue Pill (vd: COM3 hoặc /dev/ttyUSB0)")
    p.add_argument("--baudrate", type=int, default=115200, help="Tốc độ baud UART STM32 (mặc định 115200)")
    p.add_argument("--mock-stm32", action="store_true", help="Mô phỏng STM32 Blue Pill không cần phần cứng")
    p.add_argument("--api-token", default="", help="Bearer token bảo vệ API cho Web Dashboard & Android (DMS-10)")
    p.add_argument("--webrtc-url", default="", help="Địa chỉ luồng MediaMTX WebRTC (vd: :8889/dms)")
    p.add_argument("--no-cuda", action="store_true", help="Ép dùng CPU cho ONNXRuntime")
    p.add_argument("--no-browser", action="store_true", help="Không tự động mở trình duyệt")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = PROJECT_ROOT

    cfg = load_config(resolve_config_path(base_dir, args.config))
    paths = resolve_default_models(
        base_dir=base_dir,
        cfg=cfg,
        disable_distraction=True,
    )
    yunet_path = paths["yunet"]
    core_path = paths["core"]
    if not yunet_path or not core_path:
        print("[ERROR] Không tìm thấy model YuNet hoặc Core ONNX trong thư mục models/.")
        return 1

    events_dir = Path(args.events_dir)
    if not events_dir.is_absolute():
        events_dir = (base_dir / events_dir).resolve()

    controller = DMSWebController(
        cfg=cfg,
        yunet_path=yunet_path,
        core_path=core_path,
        source=args.source,
        width=args.width,
        height=args.height,
        fps=args.fps,
        use_csi=args.csi,
        flip_method=args.flip_method,
        events_dir=str(events_dir),
        enable_audio=(not args.no_audio),
        enable_pose_alert=(not args.no_pose_alert),
        prefer_cuda=(not args.no_cuda),
        serial_port=args.serial_port,
        baudrate=args.baudrate,
        mock_stm32=args.mock_stm32,
        webrtc_url=args.webrtc_url,
    )
    controller.start()

    web_dir = base_dir / "web"
    server = create_http_server(
        controller=controller,
        web_dir=web_dir,
        host=args.host,
        port=args.port,
        api_token=args.api_token,
    )
    url = f"http://{args.host}:{args.port}"
    if args.api_token:
        url = f"{url}/?token={args.api_token}"

    print("=== DMS Edge AI — Web Dashboard ===")
    print(f"  Dashboard  : {url}")
    print(f"  Core Model : {Path(core_path).name} ({controller.core_engine.backend})")
    print(f"  Camera     : {'OK' if controller.camera_ok else f'OFF ({controller.camera_error})'}")
    print("  Nhấn Ctrl+C để dừng server.")

    if not args.no_browser:
        def _open_browser() -> None:
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open_browser, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐang dừng DMS Web Dashboard...")
    finally:
        server.shutdown()
        server.server_close()
        controller.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
