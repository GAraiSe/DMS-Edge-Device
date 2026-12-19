"""Main entrypoint for DMS Edge AI on NVIDIA Jetson (Orin Nano Super / Orin NX) and PC dev."""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dms.alert_manager import AlertManager
from dms.camera import LatestFrameCamera
from dms.config import load_config, resolve_config_path, resolve_default_models
from dms.face_stage import FaceStage
from dms.inference import DMSCoreEngine
from dms.ring_buffer import EventRingBuffer
from dms.stm32_bridge import MockSTM32Worker, STM32UartWorker, temporal_to_stm32_payload
from dms.temporal_engine import PERCLOSTemporalEngine, is_frame_occluded


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DMS Edge AI — Driver Monitoring System (PC & Jetson)")
    p.add_argument("--config", default="configs/dms_config.yaml", help="Đường dẫn dms_config.yaml")
    p.add_argument("--source", default="0", help="Camera index (0, 1...), RTSP URL, hoặc đường dẫn video .mp4")
    p.add_argument("--csi", action="store_true", help="Dùng camera CSI Jetson (nvarguscamerasrc GStreamer)")
    p.add_argument("--flip-method", type=int, default=0, help="GStreamer flip-method cho camera CSI (0-7)")
    p.add_argument("--width", type=int, default=640, help="Chiều rộng khung hình camera")
    p.add_argument("--height", type=int, default=480, help="Chiều cao khung hình camera")
    p.add_argument("--fps", type=int, default=30, help="FPS camera mục tiêu")
    p.add_argument("--yunet", default=None, help="Đường dẫn face_detection_yunet_2023mar.onnx")
    p.add_argument("--core-model", default=None, help="Đường dẫn model MultiTask core (.engine TensorRT hoặc .onnx)")
    p.add_argument("--events-dir", default="./events", help="Thư mục lưu clip sự kiện từ Ring Buffer")
    p.add_argument("--headless", action="store_true", help="Chạy không mở cửa sổ hiển thị (cho Jetson không màn hình)")
    p.add_argument("--audio", action="store_true", help="Bật cảnh báo âm thanh khi vượt ngưỡng")
    p.add_argument("--enable-pose-alert", action="store_true", help="Bật cảnh báo gục đầu & quay đầu (đã bật mặc định từ v1.1)")
    p.add_argument("--no-pose-alert", action="store_true", help="Tắt cảnh báo gục đầu & quay đầu")
    p.add_argument("--eye-thresh", type=float, default=None, help="Ngưỡng xác suất nhắm mắt (mặc định 0.45)")
    p.add_argument("--yawn-thresh", type=float, default=None, help="Ngưỡng xác suất ngáp (mặc định 0.50)")
    p.add_argument("--pitch-thresh", type=float, default=None, help="Ngưỡng góc gục đầu độ (mặc định -25.0)")
    p.add_argument("--serial-port", default=None, help="Cổng UART STM32 Blue Pill (vd: COM3 hoặc /dev/ttyUSB0)")
    p.add_argument("--baudrate", type=int, default=115200, help="Tốc độ baud UART STM32 (mặc định 115200)")
    p.add_argument("--mock-stm32", action="store_true", help="Mô phỏng STM32 Blue Pill không cần phần cứng")
    p.add_argument("--max-frames", type=int, default=0, help="Dừng sau N frame (0 = chạy vô hạn, hữu ích để benchmark)")
    p.add_argument("--no-cuda", action="store_true", help="Ép dùng CPU cho ONNXRuntime")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    cfg = load_config(resolve_config_path(base_dir, args.config))

    paths = resolve_default_models(
        base_dir=base_dir,
        cfg=cfg,
        yunet_arg=args.yunet,
        core_arg=args.core_model,
        disable_distraction=True,
    )
    yunet_path = paths["yunet"] or cfg.yunet_path
    core_path = paths["core"] or cfg.core_model_path

    print("=== DMS Edge AI — Driver Monitoring Runner ===")
    print(f"  YuNet      : {yunet_path}")

    face_stage = FaceStage(
        yunet_onnx_path=yunet_path,
        detector_size=cfg.detector_input_size,
        out_size=cfg.img_size,
        score_threshold=cfg.face_score_threshold,
        detect_every_n=cfg.detect_every_n_frames,
        margin=cfg.face_margin,
    )
    core_engine = DMSCoreEngine(core_path, prefer_cuda=(not args.no_cuda))
    print(f"  Core Model : {core_path} ({core_engine.backend})")

    camera = LatestFrameCamera(
        source=args.source,
        width=args.width,
        height=args.height,
        fps=args.fps,
        use_csi=args.csi,
        flip_method=args.flip_method,
    )
    effective_fps = max(1, int(round(camera.fps))) if not camera.is_live else cfg.target_fps

    pose_alert_on = False if args.no_pose_alert else (args.enable_pose_alert or cfg.enable_pose_alert)
    temporal = PERCLOSTemporalEngine(
        fps=effective_fps,
        window_sec=cfg.window_seconds,
        perclos_warning=cfg.perclos_warning_threshold,
        perclos_critical=cfg.perclos_critical_threshold,
        consec_closed_sec_critical=cfg.consec_closed_sec_critical,
        head_drop_pitch_deg=(args.pitch_thresh if args.pitch_thresh is not None else cfg.head_drop_pitch_deg),
        yaw_distraction_deg=cfg.yaw_distraction_deg,
        yaw_distraction_sec_warning=cfg.yaw_distraction_sec_warning,
        yaw_distraction_sec_critical=cfg.yaw_distraction_sec_critical,
        no_face_sec_warning=cfg.no_face_sec_warning,
        no_face_sec_critical=cfg.no_face_sec_critical,
        eye_closed_threshold=(args.eye_thresh if args.eye_thresh is not None else cfg.eye_closed_prob_threshold),
        yawn_threshold=(args.yawn_thresh if args.yawn_thresh is not None else cfg.yawn_prob_threshold),
        drowsy_prob_threshold=cfg.drowsy_prob_threshold,
        yawn_sec_warning=cfg.yawn_sec_warning,
        distraction_sec_warning=cfg.distraction_sec_warning,
        enable_pose_alert=pose_alert_on,
    )

    ring_buffer = EventRingBuffer(
        max_frames=cfg.ring_buffer_frames,
        fps=effective_fps,
        events_dir=args.events_dir,
        max_storage_mb=cfg.max_events_storage_mb,
    )
    alerts = AlertManager(enable_audio=args.audio, cooldown_sec=cfg.alert_cooldown_sec)

    stm32_worker = None
    if args.serial_port:
        stm32_worker = STM32UartWorker(port=args.serial_port, baudrate=args.baudrate)
        stm32_worker.start()
        print(f"  STM32 Link : UART {args.serial_port} @ {args.baudrate} baud (type 0x10/0x11, CRC16)")
    elif args.mock_stm32:
        stm32_worker = MockSTM32Worker()
        stm32_worker.start()
        print("  STM32 Link : [MOCK] Mô phỏng Blue Pill (OLED / LED / Buzzer / Servo)")
    else:
        print("  STM32 Link : [OFF] (truyền --serial-port COMx hoặc --mock-stm32 để bật)")

    stm32_seq = 1

    eye_ema: Optional[float] = None
    yawn_ema: Optional[float] = None
    latencies_ms = []
    frame_count = 0
    fps_ema = float(effective_fps)
    t_prev = time.perf_counter()
    print("  Hotkeys    : [c] Calibrate góc đầu thẳng | [r] Reset PERCLOS | [q/ESC] Thoát")

    try:
        while True:
            ok, frame, _ = camera.read()
            if not ok or frame is None:
                if not camera.is_live:
                    break
                continue

            t0 = time.perf_counter()
            dt_real = max(1e-4, t0 - t_prev)
            t_prev = t0
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt_real)

            ring_buffer.push(frame)

            face = face_stage.process(frame)
            core_pred = None

            if face is not None:
                core_pred = core_engine.predict(face.tensor_nchw)
                eye_ema = core_pred.eye_closed_prob if eye_ema is None else (0.65 * core_pred.eye_closed_prob + 0.35 * eye_ema)
                yawn_ema = core_pred.yawn_prob if yawn_ema is None else (0.65 * core_pred.yawn_prob + 0.35 * yawn_ema)
                state = temporal.update(
                    eye_closed_prob=eye_ema,
                    yawn_prob=yawn_ema,
                    pitch_deg=face.pitch,
                    yaw_deg=face.yaw,
                    drowsy_prob=core_pred.drowsy_prob,
                    dt_sec=(dt_real if camera.is_live else None),
                )
            else:
                occluded = is_frame_occluded(frame, cfg.occlusion_luma_std_threshold)
                state = temporal.update_no_face(
                    dt_sec=(dt_real if camera.is_live else None),
                    is_occluded=occluded,
                )

            infer_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(infer_ms)

            alerts.notify(state)

            stm32_snap = None
            if stm32_worker is not None:
                h_img, w_img = frame.shape[:2]
                dx = int((face.bbox[0] + face.bbox[2] // 2) - (w_img // 2)) if face is not None else None
                ai_msg = temporal_to_stm32_payload(
                    sequence=stm32_seq,
                    temporal_level=state.level,
                    temporal_reason=state.reason,
                    consec_closed_sec=state.consec_closed_sec,
                    face_valid=(face is not None),
                    ear=None,
                    mar=None,
                    pitch=(face.pitch if face else None),
                    yaw=(face.yaw if face else None),
                    roll=(face.roll if face else None),
                    delta_x=dx,
                )
                stm32_seq = (stm32_seq + 1) & 0xFFFFFFFF
                stm32_worker.submit(ai_msg)
                stm32_snap = stm32_worker.snapshot()

            event_meta = {
                "level": state.level,
                "reason": state.reason,
                "perclos": round(state.perclos, 4),
                "consec_closed_sec": round(state.consec_closed_sec, 2),
                "eye_closed_prob": round(core_pred.eye_closed_prob, 4) if core_pred else None,
                "yawn_prob": round(core_pred.yawn_prob, 4) if core_pred else None,
            }
            if state.level == "ALERT_LEVEL_2_CRITICAL":
                ring_buffer.capture_image(frame, event_meta, cooldown_sec=5.0)
                ring_buffer.trigger_dump(metadata=event_meta)
            elif state.level == "ALERT_LEVEL_1_WARNING":
                ring_buffer.capture_image(frame, event_meta, cooldown_sec=5.0)

            if not args.headless:
                vis = alerts.draw_hud(frame, face, core_pred, state, fps_ema, infer_ms, None, stm32_snap)
                cv2.imshow("DMS Edge AI", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                elif key == ord("c"):
                    face_stage.calibrate_neutral_pitch()
                    print("[INFO] Đang hiệu chuẩn lại góc đầu thẳng (giữ thẳng đầu ~0.5s)...")
                elif key == ord("r"):
                    temporal.reset()
                    eye_ema, yawn_ema = None, None
                    print("[INFO] Đã reset bộ đếm PERCLOS & cảnh báo.")

            frame_count += 1
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    except KeyboardInterrupt:
        print("\nĐã dừng bởi người dùng.")
    finally:
        camera.release()
        ring_buffer.wait_pending()
        if stm32_worker is not None:
            stm32_worker.close()
        if not args.headless:
            cv2.destroyAllWindows()

    if latencies_ms:
        arr = np.asarray(latencies_ms)
        print(
            f"\n=== Benchmark Summary ({len(arr)} frames) ===\n"
            f"  Avg latency : {arr.mean():.2f} ms ({1000.0 / max(arr.mean(), 1e-3):.1f} FPS)\n"
            f"  P50 latency : {np.percentile(arr, 50):.2f} ms\n"
            f"  P95 latency : {np.percentile(arr, 95):.2f} ms"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
