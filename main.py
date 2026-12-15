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
from dms.config import load_config
from dms.face_stage import FaceStage
from dms.inference import DMSCoreEngine, DistractionEngine, DistractionPrediction
from dms.ring_buffer import EventRingBuffer
from dms.temporal_engine import PERCLOSTemporalEngine, TemporalState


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
    p.add_argument("--core-model", default=None, help="Đường dẫn model core (.engine TensorRT hoặc .onnx)")
    p.add_argument("--distraction-model", default=None, help="Đường dẫn model mất tập trung (.engine hoặc .onnx; tự động nhận diện nếu có)")
    p.add_argument("--distraction-labels", default=None, help="Đường dẫn distraction_labels.json")
    p.add_argument("--no-distraction", action="store_true", help="Tắt nhánh phân loại 10 hành vi mất tập trung")
    p.add_argument("--events-dir", default="./events", help="Thư mục lưu clip sự kiện từ Ring Buffer")
    p.add_argument("--headless", action="store_true", help="Chạy không mở cửa sổ hiển thị (cho Jetson không màn hình)")
    p.add_argument("--audio", action="store_true", help="Bật cảnh báo âm thanh khi vượt ngưỡng")
    p.add_argument("--enable-pose-alert", action="store_true", help="Bật cảnh báo gục đầu (ước lượng từ 5 landmarks YuNet)")
    p.add_argument("--eye-thresh", type=float, default=None, help="Ngưỡng xác suất nhắm mắt (mặc định 0.65)")
    p.add_argument("--yawn-thresh", type=float, default=None, help="Ngưỡng xác suất ngáp (mặc định 0.70)")
    p.add_argument("--distraction-conf", type=float, default=None, help="Ngưỡng tin cậy nhánh mất tập trung (mặc định 0.75)")
    p.add_argument("--pitch-thresh", type=float, default=None, help="Ngưỡng góc gục đầu độ (mặc định -25.0)")
    p.add_argument("--max-frames", type=int, default=0, help="Dừng sau N frame (0 = chạy vô hạn, hữu ích để benchmark)")
    p.add_argument("--no-cuda", action="store_true", help="Ép dùng CPU cho ONNXRuntime")
    return p.parse_args()


def resolve_default_core_model(base_dir: Path, cfg_path: str) -> str:
    """Prefer compiled TensorRT FP16 engine on Jetson if present, else fall back to ONNX."""
    models_dir = base_dir / "models"
    for name in ("dms_multitask_fp16.engine", "dms_multitask_int8.engine", "dms_multitask_static.onnx"):
        cand = models_dir / name
        if cand.exists():
            return str(cand)
    return cfg_path


def resolve_default_distraction_model(base_dir: Path, cfg_path: Optional[str]) -> Optional[str]:
    """Auto-discover distraction engine/ONNX in models/ if present."""
    models_dir = base_dir / "models"
    for name in ("dms_distraction_fp16.engine", "dms_distraction_static.onnx"):
        cand = models_dir / name
        if cand.exists():
            return str(cand)
    return cfg_path


def main() -> int:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent
    cfg_path = args.config
    if cfg_path and not Path(cfg_path).is_absolute() and not Path(cfg_path).exists():
        cand_cfg = (base_dir / cfg_path).resolve()
        if cand_cfg.exists():
            cfg_path = str(cand_cfg)
    cfg = load_config(cfg_path)

    yunet_path = args.yunet or cfg.yunet_path
    if not Path(yunet_path).is_absolute() and not Path(yunet_path).exists():
        yunet_path = str((base_dir / yunet_path).resolve())

    core_path = args.core_model or resolve_default_core_model(base_dir, cfg.core_model_path)
    if not Path(core_path).is_absolute() and not Path(core_path).exists():
        core_path = str((base_dir / core_path).resolve())

    print("=== DMS Edge AI — Jetson Runner ===")
    print(f"  YuNet      : {yunet_path}")
    print(f"  Core Model : {core_path}")

    face_stage = FaceStage(
        yunet_onnx_path=yunet_path,
        detector_size=cfg.detector_input_size,
        out_size=cfg.img_size,
        score_threshold=cfg.face_score_threshold,
        detect_every_n=cfg.detect_every_n_frames,
        margin=cfg.face_margin,
    )
    core_engine = DMSCoreEngine(core_path, prefer_cuda=(not args.no_cuda))
    print(f"  Core Backend: {core_engine.backend}")

    distraction_engine: Optional[DistractionEngine] = None
    if not args.no_distraction:
        dist_path = args.distraction_model or resolve_default_distraction_model(base_dir, cfg.distraction_model_path)
        if dist_path and not Path(dist_path).is_absolute() and not Path(dist_path).exists():
            dist_path = str((base_dir / dist_path).resolve())
        if dist_path and Path(dist_path).exists():
            labels_path = args.distraction_labels or cfg.distraction_labels_path
            if labels_path and not Path(labels_path).is_absolute() and not Path(labels_path).exists():
                labels_path = str((base_dir / labels_path).resolve())
            distraction_engine = DistractionEngine(
                model_path=dist_path,
                labels_json=labels_path,
                img_size=cfg.distraction_img_size,
                prefer_cuda=(not args.no_cuda),
                conf_threshold=(args.distraction_conf if args.distraction_conf is not None else cfg.distraction_conf_threshold),
            )
            print(f"  Distraction : {dist_path} ({distraction_engine.backend})")
        else:
            print("  Distraction : [OFF] (không tìm thấy dms_distraction_static.onnx / .engine)")
    else:
        print("  Distraction : [OFF] (--no-distraction)")

    camera = LatestFrameCamera(
        source=args.source,
        width=args.width,
        height=args.height,
        fps=args.fps,
        use_csi=args.csi,
        flip_method=args.flip_method,
    )
    effective_fps = max(1, int(round(camera.fps))) if not camera.is_live else cfg.target_fps

    temporal = PERCLOSTemporalEngine(
        fps=effective_fps,
        window_sec=cfg.window_seconds,
        perclos_warning=cfg.perclos_warning_threshold,
        perclos_critical=cfg.perclos_critical_threshold,
        consec_closed_sec_critical=cfg.consec_closed_sec_critical,
        head_drop_pitch_deg=(args.pitch_thresh if args.pitch_thresh is not None else cfg.head_drop_pitch_deg),
        eye_closed_threshold=(args.eye_thresh if args.eye_thresh is not None else cfg.eye_closed_prob_threshold),
        yawn_threshold=(args.yawn_thresh if args.yawn_thresh is not None else cfg.yawn_prob_threshold),
        yawn_sec_warning=cfg.yawn_sec_warning,
        distraction_sec_warning=cfg.distraction_sec_warning,
        enable_pose_alert=(args.enable_pose_alert or cfg.enable_pose_alert),
    )

    ring_buffer = EventRingBuffer(
        max_frames=cfg.ring_buffer_frames,
        fps=effective_fps,
        events_dir=args.events_dir,
    )
    alerts = AlertManager(enable_audio=args.audio, cooldown_sec=cfg.alert_cooldown_sec)

    dist_interval = max(1, int(round(max(effective_fps, camera.fps) / max(1.0, cfg.distraction_fps))))
    dist_enabled = distraction_engine is not None
    last_dist: Optional[DistractionPrediction] = None
    eye_ema: Optional[float] = None
    yawn_ema: Optional[float] = None
    latencies_ms = []
    frame_count = 0
    fps_ema = float(effective_fps)
    t_prev = time.perf_counter()
    print("  Hotkeys    : [c] Calibrate góc đầu thẳng | [d] Bật/tắt Distraction | [r] Reset PERCLOS | [q/ESC] Thoát")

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

            if dist_enabled and distraction_engine is not None and (frame_count % dist_interval == 0):
                last_dist = distraction_engine.predict(frame)
            elif not dist_enabled:
                last_dist = None

            if face is not None:
                core_pred = core_engine.predict(face.tensor_nchw)
                eye_ema = core_pred.eye_closed_prob if eye_ema is None else (0.65 * core_pred.eye_closed_prob + 0.35 * eye_ema)
                yawn_ema = core_pred.yawn_prob if yawn_ema is None else (0.65 * core_pred.yawn_prob + 0.35 * yawn_ema)
                state = temporal.update(
                    eye_closed_prob=eye_ema,
                    yawn_prob=yawn_ema,
                    pitch_deg=face.pitch,
                    is_distracted=(last_dist.is_distracted if last_dist else False),
                    distraction_label=(last_dist.class_name if last_dist else None),
                    dt_sec=(dt_real if camera.is_live else None),
                )
            else:
                state = TemporalState(
                    level="NORMAL",
                    perclos=0.0,
                    consec_closed_sec=0.0,
                    yawn_sec_in_window=0.0,
                    distracted_sec=0.0,
                    reason="Khong thay khuon mat",
                )

            infer_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(infer_ms)

            alerts.notify(state)
            if state.level == "ALERT_LEVEL_2_CRITICAL":
                ring_buffer.trigger_dump(
                    metadata={
                        "level": state.level,
                        "reason": state.reason,
                        "perclos": round(state.perclos, 4),
                        "consec_closed_sec": round(state.consec_closed_sec, 2),
                        "eye_closed_prob": round(core_pred.eye_closed_prob, 4) if core_pred else None,
                        "yawn_prob": round(core_pred.yawn_prob, 4) if core_pred else None,
                        "distraction": last_dist.class_name if last_dist else None,
                    }
                )

            if not args.headless:
                vis = alerts.draw_hud(frame, face, core_pred, state, fps_ema, infer_ms, last_dist)
                cv2.imshow("DMS Edge AI (Jetson)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                elif key == ord("c"):
                    face_stage.calibrate_neutral_pitch()
                    print("[INFO] Đang hiệu chuẩn lại góc đầu thẳng (giữ thẳng đầu ~0.5s)...")
                elif key == ord("d") and distraction_engine is not None:
                    dist_enabled = not dist_enabled
                    distraction_engine.reset()
                    print(f"[INFO] Nhánh Distraction: {'ON' if dist_enabled else 'OFF'}")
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
