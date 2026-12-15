"""Threaded HTTP + MJPEG Web Server & Realtime Telemetry API for DMS Edge AI."""

from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
import json
import mimetypes
import threading
import time
import cv2
import numpy as np

from .alert_manager import AlertManager
from .camera import LatestFrameCamera
from .config import DMSConfig
from .face_stage import FaceResult, FaceStage
from .inference import CorePrediction, DMSCoreEngine, DistractionEngine, DistractionPrediction
from .ring_buffer import EventRingBuffer
from .temporal_engine import PERCLOSTemporalEngine, TemporalState


DISTRACTION_LABELS_VI: Dict[str, str] = {
    "c0_safe_driving": "Lái xe an toàn",
    "c1_texting_right": "Nhắn tin tay phải",
    "c2_talking_phone_right": "Nghe điện thoại tay phải",
    "c3_texting_left": "Nhắn tin tay trái",
    "c4_talking_phone_left": "Nghe điện thoại tay trái",
    "c5_operating_radio": "Chỉnh radio / màn hình",
    "c6_drinking": "Uống nước",
    "c7_reaching_behind": "Với tay ra phía sau",
    "c8_hair_makeup": "Chỉnh tóc / trang điểm",
    "c9_talking_passenger": "Nói chuyện với hành khách",
}

LEVEL_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "NORMAL": (129, 185, 16),             # Emerald #10b981
    "ALERT_LEVEL_1_WARNING": (11, 158, 245),  # Amber #f59e0b
    "ALERT_LEVEL_2_CRITICAL": (68, 68, 239),  # Red #ef4444
}


def _draw_adas_overlay(
    frame_bgr: np.ndarray,
    face: Optional[FaceResult],
    state: TemporalState,
) -> np.ndarray:
    """Draw clean automotive-style corner brackets & 5 facial landmarks (no cluttered text)."""
    vis = frame_bgr.copy()
    color = LEVEL_COLORS_BGR.get(state.level, (200, 200, 200))

    if face is not None:
        x, y, w, h = face.bbox
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(vis.shape[1] - 1, x + w), min(vis.shape[0] - 1, y + h)
        corner = max(12, int(min(w, h) * 0.22))
        thickness = 2

        # Subtle full box
        overlay = vis.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)

        # Crisp corner brackets
        pts = [
            ((x1, y1), (x1 + corner, y1), (x1, y1 + corner)),
            ((x2, y1), (x2 - corner, y1), (x2, y1 + corner)),
            ((x1, y2), (x1 + corner, y2), (x1, y2 - corner)),
            ((x2, y2), (x2 - corner, y2), (x2, y2 - corner)),
        ]
        for p0, p1, p2 in pts:
            cv2.line(vis, p0, p1, color, thickness, cv2.LINE_AA)
            cv2.line(vis, p0, p2, color, thickness, cv2.LINE_AA)

        # 5 facial landmarks (eyes, nose, mouth corners)
        lm = face.landmarks
        if lm is not None and len(lm) == 5:
            # Eye line
            p_re = (int(lm[0][0]), int(lm[0][1]))
            p_le = (int(lm[1][0]), int(lm[1][1]))
            cv2.line(vis, p_re, p_le, (250, 210, 80), 1, cv2.LINE_AA)
            for idx, (lx, ly) in enumerate(lm):
                dot_color = (250, 210, 80) if idx < 2 else ((120, 230, 255) if idx == 2 else (180, 200, 255))
                cv2.circle(vis, (int(lx), int(ly)), 3, dot_color, -1, cv2.LINE_AA)

    if state.level == "ALERT_LEVEL_2_CRITICAL":
        cv2.rectangle(vis, (3, 3), (vis.shape[1] - 4, vis.shape[0] - 4), color, 4)

    return vis


def _make_placeholder_jpeg(title: str, subtitle: str, width: int = 640, height: int = 480) -> bytes:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (23, 15, 11)  # BGR dark slate
    cv2.putText(
        canvas,
        title,
        (40, height // 2 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        subtitle,
        (40, height // 2 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (160, 175, 195),
        1,
        cv2.LINE_AA,
    )
    ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return enc.tobytes() if ok else b""


def _format_reason_vi(reason: str) -> str:
    """Convert ASCII temporal engine reasons to accented Vietnamese for UI display."""
    mapping = [
        ("Nham mat lien tuc", "Nhắm mắt liên tục"),
        ("PERCLOS cao", "PERCLOS cao"),
        ("PERCLOS canh bao", "PERCLOS cảnh báo"),
        ("Guc dau", "Gục đầu"),
        ("Ngap nhieu", "Ngáp nhiều"),
        ("Mat tap trung:", "Mất tập trung:"),
        ("Binh thuong", "Lái xe bình thường"),
        ("Khong thay khuon mat", "Không phát hiện khuôn mặt"),
    ]
    out = reason
    for src, dst in mapping:
        if src in out:
            out = out.replace(src, dst)
    for cls_key, vi_name in DISTRACTION_LABELS_VI.items():
        if cls_key in out:
            out = out.replace(cls_key, vi_name)
    return out


class DMSWebController:
    """Runs the real-time DMS pipeline in a background thread and serves state/frames to HTTP clients."""

    def __init__(
        self,
        cfg: DMSConfig,
        yunet_path: str,
        core_path: str,
        distraction_path: Optional[str],
        distraction_labels_path: Optional[str],
        source: str = "0",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        use_csi: bool = False,
        flip_method: int = 0,
        events_dir: str = "./events",
        enable_audio: bool = True,
        enable_pose_alert: bool = True,
        prefer_cuda: bool = True,
    ):
        self.cfg = cfg
        self.source = source
        self.events_dir = Path(events_dir).resolve()
        self.events_dir.mkdir(parents=True, exist_ok=True)

        self.face_stage = FaceStage(
            yunet_onnx_path=yunet_path,
            detector_size=cfg.detector_input_size,
            out_size=cfg.img_size,
            score_threshold=cfg.face_score_threshold,
            detect_every_n=cfg.detect_every_n_frames,
            margin=cfg.face_margin,
        )
        self.core_engine = DMSCoreEngine(core_path, prefer_cuda=prefer_cuda)

        self.distraction_engine: Optional[DistractionEngine] = None
        if distraction_path and Path(distraction_path).exists():
            self.distraction_engine = DistractionEngine(
                model_path=distraction_path,
                labels_json=distraction_labels_path,
                img_size=cfg.distraction_img_size,
                prefer_cuda=prefer_cuda,
                conf_threshold=cfg.distraction_conf_threshold,
            )

        self.camera: Optional[LatestFrameCamera] = None
        self.camera_ok = False
        self.camera_error: Optional[str] = None
        try:
            self.camera = LatestFrameCamera(
                source=source,
                width=width,
                height=height,
                fps=fps,
                use_csi=use_csi,
                flip_method=flip_method,
            )
            self.camera_ok = True
        except Exception as exc:
            self.camera_error = str(exc)

        effective_fps = (
            max(1, int(round(self.camera.fps)))
            if (self.camera is not None and not self.camera.is_live)
            else cfg.target_fps
        )
        self.effective_fps = effective_fps
        cam_fps = self.camera.fps if self.camera is not None else float(fps)
        self.dist_interval = max(1, int(round(max(effective_fps, cam_fps) / max(1.0, cfg.distraction_fps))))

        self.temporal = PERCLOSTemporalEngine(
            fps=effective_fps,
            window_sec=cfg.window_seconds,
            perclos_warning=cfg.perclos_warning_threshold,
            perclos_critical=cfg.perclos_critical_threshold,
            consec_closed_sec_critical=cfg.consec_closed_sec_critical,
            head_drop_pitch_deg=cfg.head_drop_pitch_deg,
            eye_closed_threshold=cfg.eye_closed_prob_threshold,
            yawn_threshold=cfg.yawn_prob_threshold,
            yawn_sec_warning=cfg.yawn_sec_warning,
            distraction_sec_warning=cfg.distraction_sec_warning,
            enable_pose_alert=enable_pose_alert,
        )
        self.ring_buffer = EventRingBuffer(
            max_frames=cfg.ring_buffer_frames,
            fps=effective_fps,
            events_dir=str(self.events_dir),
        )
        self.alerts = AlertManager(enable_audio=enable_audio, cooldown_sec=cfg.alert_cooldown_sec)

        # Runtime toggles
        self._ctrl_lock = threading.Lock()
        self.dist_enabled = self.distraction_engine is not None
        self.overlay_enabled = True
        self.mirror_enabled = True

        # Shared telemetry & frame state
        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._latest_jpeg: bytes = _make_placeholder_jpeg(
            "DMS Edge AI — Starting...",
            self.camera_error or f"Connecting to camera source {source}",
        )
        self._frame_seq = 0
        self._alert_history: deque = deque(maxlen=30)
        self._last_logged_level = "NORMAL"
        self._last_logged_ts = 0.0
        self._eye_ema: Optional[float] = None
        self._yawn_ema: Optional[float] = None
        self._last_dist: Optional[DistractionPrediction] = None
        self._latest_state: Dict[str, Any] = self._build_initial_state()

        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

    def _build_initial_state(self) -> Dict[str, Any]:
        return {
            "timestamp": time.time(),
            "camera_ok": self.camera_ok,
            "camera_error": self.camera_error,
            "source": str(self.source),
            "level": "NORMAL",
            "reason": "Đang khởi động hệ thống..." if self.camera_ok else "Chưa kết nối được camera",
            "fps": 0.0,
            "latency_ms": 0.0,
            "backend_core": self.core_engine.backend,
            "backend_distraction": self.distraction_engine.backend if self.distraction_engine else "OFF",
            "face_detected": False,
            "face_score": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "eye_closed_prob": 0.0,
            "eye_ema": 0.0,
            "yawn_prob": 0.0,
            "yawn_ema": 0.0,
            "drowsy_prob": 0.0,
            "perclos": 0.0,
            "consec_closed_sec": 0.0,
            "yawn_sec_in_window": 0.0,
            "distracted_sec": 0.0,
            "distraction": {
                "available": self.distraction_engine is not None,
                "enabled": self.dist_enabled,
                "class_index": 0,
                "class_name": "c0_safe_driving",
                "label_vi": DISTRACTION_LABELS_VI["c0_safe_driving"],
                "confidence": 0.0,
                "is_distracted": False,
                "top_classes": [],
            },
            "settings": self._get_settings_dict(),
            "alert_history": [],
        }

    def _get_settings_dict(self) -> Dict[str, Any]:
        return {
            "distraction_available": self.distraction_engine is not None,
            "distraction_enabled": self.dist_enabled,
            "audio_enabled": self.alerts.enable_audio,
            "pose_alert_enabled": self.temporal.enable_pose_alert,
            "overlay_enabled": self.overlay_enabled,
            "mirror_enabled": self.mirror_enabled,
            "eye_thresh": round(self.temporal.eye_closed_threshold, 2),
            "yawn_thresh": round(self.temporal.yawn_threshold, 2),
            "distraction_conf": round(
                self.distraction_engine.conf_threshold if self.distraction_engine else self.cfg.distraction_conf_threshold,
                2,
            ),
            "pitch_thresh": round(self.temporal.head_drop_pitch_deg, 1),
            "perclos_warning": round(self.temporal.perclos_warning, 2),
            "perclos_critical": round(self.temporal.perclos_critical, 2),
        }

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_loop, name="dms-pipeline", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=3.0)
        if self.camera is not None:
            self.camera.release()
        self.ring_buffer.wait_pending(timeout_sec=3.0)

    def _publish_jpeg(self, jpeg_bytes: bytes) -> None:
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def get_next_jpeg(self, last_seq: int, timeout: float = 1.0) -> Tuple[int, bytes]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._frame_seq, self._latest_jpeg

    def get_state(self) -> Dict[str, Any]:
        with self._state_lock:
            return dict(self._latest_state)

    def handle_control(self, action: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._ctrl_lock:
            if action == "calibrate":
                self.face_stage.calibrate_neutral_pitch()
                msg = "Đang hiệu chuẩn góc đầu thẳng (giữ đầu thẳng ~0.5s)"
            elif action == "reset":
                self.temporal.reset()
                self._eye_ema = None
                self._yawn_ema = None
                msg = "Đã đặt lại bộ đếm PERCLOS & cảnh báo"
            elif action == "toggle_distraction":
                if self.distraction_engine is not None:
                    self.dist_enabled = not self.dist_enabled
                    self.distraction_engine.reset()
                    if not self.dist_enabled:
                        self._last_dist = None
                    msg = f"Phân loại mất tập trung: {'BẬT' if self.dist_enabled else 'TẮT'}"
                else:
                    msg = "Không tìm thấy model Distraction"
            elif action == "toggle_audio":
                self.alerts.enable_audio = not self.alerts.enable_audio
                msg = f"Cảnh báo âm thanh: {'BẬT' if self.alerts.enable_audio else 'TẮT'}"
            elif action == "toggle_pose_alert":
                self.temporal.enable_pose_alert = not self.temporal.enable_pose_alert
                msg = f"Cảnh báo gục đầu: {'BẬT' if self.temporal.enable_pose_alert else 'TẮT'}"
            elif action == "toggle_overlay":
                self.overlay_enabled = not self.overlay_enabled
                msg = f"Khung mặt Overlay: {'BẬT' if self.overlay_enabled else 'TẮT'}"
            elif action == "toggle_mirror":
                self.mirror_enabled = not self.mirror_enabled
                msg = f"Lật gương camera: {'BẬT' if self.mirror_enabled else 'TẮT'}"
            elif action == "update_thresholds":
                if "eye_thresh" in payload:
                    self.temporal.eye_closed_threshold = float(np.clip(float(payload["eye_thresh"]), 0.2, 0.95))
                if "yawn_thresh" in payload:
                    self.temporal.yawn_threshold = float(np.clip(float(payload["yawn_thresh"]), 0.2, 0.95))
                if "distraction_conf" in payload and self.distraction_engine is not None:
                    self.distraction_engine.conf_threshold = float(np.clip(float(payload["distraction_conf"]), 0.3, 0.98))
                if "pitch_thresh" in payload:
                    self.temporal.head_drop_pitch_deg = float(np.clip(float(payload["pitch_thresh"]), -45.0, -5.0))
                msg = "Đã cập nhật ngưỡng phát hiện"
            elif action == "snapshot":
                st = self.get_state()
                prefix = self.ring_buffer.trigger_dump(
                    metadata={
                        "level": st.get("level", "MANUAL"),
                        "reason": "Chụp thủ công từ Web Dashboard",
                        "perclos": round(float(st.get("perclos", 0.0)), 4),
                        "consec_closed_sec": round(float(st.get("consec_closed_sec", 0.0)), 2),
                        "eye_closed_prob": round(float(st.get("eye_closed_prob", 0.0)), 4),
                        "yawn_prob": round(float(st.get("yawn_prob", 0.0)), 4),
                        "distraction": st.get("distraction", {}).get("class_name"),
                    },
                    force=True,
                )
                msg = f"Đã lưu sự kiện: {prefix.name}" if prefix else "Chưa có khung hình trong bộ đệm"
            else:
                return {"ok": False, "message": f"Hành động không hợp lệ: {action}"}

            settings = self._get_settings_dict()

        with self._state_lock:
            self._latest_state["settings"] = settings
        return {"ok": True, "message": msg, "settings": settings}

    def list_events(self, limit: int = 24) -> List[Dict[str, Any]]:
        if not self.events_dir.exists():
            return []
        json_files = sorted(self.events_dir.glob("dms_event_*.json"), reverse=True)[:limit]
        items: List[Dict[str, Any]] = []
        for jf in json_files:
            stem = jf.stem
            jpg_file = self.events_dir / f"{stem}.jpg"
            mp4_file = self.events_dir / f"{stem}.mp4"
            meta: Dict[str, Any] = {}
            try:
                with jf.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                meta = {}

            # Parse timestamp from filename dms_event_YYYYMMDD_HHMMSS
            display_time = stem.replace("dms_event_", "")
            try:
                dt = datetime.strptime(display_time, "%Y%m%d_%H%M%S")
                display_time = dt.strftime("%d/%m/%Y %H:%M:%S")
            except ValueError:
                pass

            items.append(
                {
                    "id": stem,
                    "time": display_time,
                    "level": meta.get("level", "ALERT_LEVEL_2_CRITICAL"),
                    "reason": _format_reason_vi(str(meta.get("reason", "Sự kiện DMS"))),
                    "perclos": meta.get("perclos"),
                    "consec_closed_sec": meta.get("consec_closed_sec"),
                    "eye_closed_prob": meta.get("eye_closed_prob"),
                    "yawn_prob": meta.get("yawn_prob"),
                    "distraction": meta.get("distraction"),
                    "distraction_vi": DISTRACTION_LABELS_VI.get(str(meta.get("distraction", "")), ""),
                    "image_url": f"/events/{jpg_file.name}" if jpg_file.exists() else None,
                    "video_url": f"/events/{mp4_file.name}" if mp4_file.exists() else None,
                }
            )
        return items

    def _run_loop(self) -> None:
        if self.camera is None:
            placeholder = _make_placeholder_jpeg(
                "Camera Unavailable",
                self.camera_error or f"Could not open source: {self.source}",
            )
            self._publish_jpeg(placeholder)
            return

        fps_ema = float(self.effective_fps)
        t_prev = time.perf_counter()
        frame_count = 0

        while not self._stop_event.is_set():
            ok, frame, _ = self.camera.read()
            if not ok or frame is None:
                if not self.camera.is_live:
                    # Loop video file for continuous demo
                    self.camera.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    time.sleep(0.05)
                    continue
                time.sleep(0.01)
                continue

            with self._ctrl_lock:
                mirror = self.mirror_enabled
                overlay = self.overlay_enabled
                dist_on = self.dist_enabled

            if mirror and self.camera.is_live:
                frame = cv2.flip(frame, 1)

            t0 = time.perf_counter()
            dt_real = max(1e-4, t0 - t_prev)
            t_prev = t0
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt_real)

            self.ring_buffer.push(frame)

            with self._ctrl_lock:
                face = self.face_stage.process(frame)
                core_pred: Optional[CorePrediction] = None

                if dist_on and self.distraction_engine is not None and (frame_count % self.dist_interval == 0):
                    self._last_dist = self.distraction_engine.predict(frame)
                elif not dist_on:
                    self._last_dist = None

                last_dist = self._last_dist

                if face is not None:
                    core_pred = self.core_engine.predict(face.tensor_nchw)
                    self._eye_ema = (
                        core_pred.eye_closed_prob
                        if self._eye_ema is None
                        else (0.65 * core_pred.eye_closed_prob + 0.35 * self._eye_ema)
                    )
                    self._yawn_ema = (
                        core_pred.yawn_prob
                        if self._yawn_ema is None
                        else (0.65 * core_pred.yawn_prob + 0.35 * self._yawn_ema)
                    )
                    state = self.temporal.update(
                        eye_closed_prob=self._eye_ema,
                        yawn_prob=self._yawn_ema,
                        pitch_deg=face.pitch,
                        is_distracted=(last_dist.is_distracted if last_dist else False),
                        distraction_label=(last_dist.class_name if last_dist else None),
                        dt_sec=(dt_real if self.camera.is_live else None),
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

                settings_snap = self._get_settings_dict()
                eye_ema_val = float(self._eye_ema or 0.0)
                yawn_ema_val = float(self._yawn_ema or 0.0)

            infer_ms = (time.perf_counter() - t0) * 1000.0

            self.alerts.notify(state)
            if state.level == "ALERT_LEVEL_2_CRITICAL":
                self.ring_buffer.trigger_dump(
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

            now_ts = time.time()
            if state.level != "NORMAL" and (
                state.level != self._last_logged_level or (now_ts - self._last_logged_ts) >= 4.0
            ):
                self._alert_history.appendleft(
                    {
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "level": state.level,
                        "reason": _format_reason_vi(state.reason),
                        "perclos": round(state.perclos * 100.0, 1),
                    }
                )
                self._last_logged_ts = now_ts
            self._last_logged_level = state.level

            # Render clean ADAS overlay for browser MJPEG stream
            vis = _draw_adas_overlay(frame, face, state) if overlay else frame
            ok_enc, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok_enc:
                self._publish_jpeg(enc.tobytes())

            # Build top distraction probabilities
            top_classes: List[Dict[str, Any]] = []
            if last_dist is not None and last_dist.probs and self.distraction_engine is not None:
                paired = list(zip(self.distraction_engine.classes, last_dist.probs))
                paired.sort(key=lambda item: item[1], reverse=True)
                for cls_name, prob in paired[:5]:
                    top_classes.append(
                        {
                            "class_name": cls_name,
                            "label_vi": DISTRACTION_LABELS_VI.get(cls_name, cls_name),
                            "prob": round(float(prob), 4),
                        }
                    )

            state_dict = {
                "timestamp": now_ts,
                "camera_ok": True,
                "camera_error": None,
                "source": str(self.source),
                "level": state.level,
                "reason": _format_reason_vi(state.reason),
                "fps": round(fps_ema, 1),
                "latency_ms": round(infer_ms, 1),
                "backend_core": self.core_engine.backend,
                "backend_distraction": self.distraction_engine.backend if self.distraction_engine else "OFF",
                "face_detected": face is not None,
                "face_score": round(float(face.score), 3) if face else 0.0,
                "yaw": round(float(face.yaw), 1) if face else 0.0,
                "pitch": round(float(face.pitch), 1) if face else 0.0,
                "roll": round(float(face.roll), 1) if face else 0.0,
                "eye_closed_prob": round(float(core_pred.eye_closed_prob), 4) if core_pred else 0.0,
                "eye_ema": round(eye_ema_val, 4),
                "yawn_prob": round(float(core_pred.yawn_prob), 4) if core_pred else 0.0,
                "yawn_ema": round(yawn_ema_val, 4),
                "drowsy_prob": round(float(core_pred.drowsy_prob), 4) if core_pred else 0.0,
                "perclos": round(float(state.perclos), 4),
                "consec_closed_sec": round(float(state.consec_closed_sec), 2),
                "yawn_sec_in_window": round(float(state.yawn_sec_in_window), 2),
                "distracted_sec": round(float(state.distracted_sec), 2),
                "distraction": {
                    "available": self.distraction_engine is not None,
                    "enabled": dist_on,
                    "class_index": last_dist.class_index if last_dist else 0,
                    "class_name": last_dist.class_name if last_dist else "c0_safe_driving",
                    "label_vi": DISTRACTION_LABELS_VI.get(
                        last_dist.class_name if last_dist else "c0_safe_driving",
                        last_dist.class_name if last_dist else "c0_safe_driving",
                    ),
                    "confidence": round(float(last_dist.confidence), 4) if last_dist else 0.0,
                    "is_distracted": bool(last_dist.is_distracted) if last_dist else False,
                    "top_classes": top_classes,
                },
                "settings": settings_snap,
                "alert_history": list(self._alert_history),
            }

            with self._state_lock:
                self._latest_state = state_dict

            frame_count += 1


def create_http_server(
    controller: DMSWebController,
    web_dir: Path,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given DMSWebController and static web directory."""
    web_root = web_dir.resolve()
    events_root = controller.events_dir.resolve()

    class DMSRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean; skip noisy polling logs
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _serve_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(path))
            if not mime:
                mime = "application/octet-stream"
            if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
                mime = f"{mime}; charset=utf-8"
            data = path.read_bytes()
            self._send_bytes(data, mime)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path

            try:
                if route in ("/", "/index.html"):
                    self._serve_file(web_root / "index.html")
                elif route.startswith("/static/"):
                    rel = route[len("/static/"):]
                    target = (web_root / rel).resolve()
                    if web_root not in target.parents and target != web_root:
                        self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
                        return
                    self._serve_file(target)
                elif route == "/api/state":
                    self._send_json(controller.get_state())
                elif route == "/api/events":
                    self._send_json({"events": controller.list_events()})
                elif route.startswith("/events/"):
                    fname = Path(route[len("/events/"):]).name
                    self._serve_file(events_root / fname)
                elif route == "/video_feed":
                    self._stream_mjpeg()
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/control":
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                action = str(payload.get("action", ""))
                res = controller.handle_control(action, payload)
                self._send_json(res, status=HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"ok": False, "message": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def _stream_mjpeg(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Connection", "close")
            self.end_headers()

            last_seq = -1
            while True:
                last_seq, jpeg = controller.get_next_jpeg(last_seq, timeout=1.0)
                if not jpeg:
                    continue
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(header)
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()

    server = ThreadingHTTPServer((host, port), DMSRequestHandler)
    server.daemon_threads = True
    return server
