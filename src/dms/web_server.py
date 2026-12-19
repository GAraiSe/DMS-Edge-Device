"""Threaded HTTP + MJPEG Web Server & Realtime Telemetry API for DMS Edge AI."""

from collections import deque
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse
import json
import mimetypes
import threading
import time
import cv2
import numpy as np

from .alert_manager import AlertManager
from .camera import LatestFrameCamera
from .config import DMSConfig
from .driver_analytics import DriverFaceID, DriverMatch, DriverSafetyScorer, EyeGazeEstimator, GazeResult
from .face_stage import FaceResult, FaceStage
from .inference import CorePrediction, DMSCoreEngine
from .ring_buffer import EventRingBuffer
from .stm32_bridge import MockSTM32Worker, STM32UartWorker, temporal_to_stm32_payload
from .temporal_engine import PERCLOSTemporalEngine, TemporalState, is_frame_occluded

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
        ("Camera bi che khuat", "Camera bị che khuất"),
        ("Mat khuon mat qua lau", "Mất khuôn mặt quá lâu"),
        ("Nham mat lien tuc", "Nhắm mắt liên tục"),
        ("PERCLOS cao", "PERCLOS cao"),
        ("PERCLOS canh bao", "PERCLOS cảnh báo"),
        ("Dau hieu buon ngu", "Dấu hiệu buồn ngủ"),
        ("Guc dau", "Gục đầu"),
        ("Quay dau mat tap trung", "Quay đầu mất tập trung"),
        ("Quay dau nhin ngang", "Quay đầu nhìn ngang"),
        ("Ngap nhieu", "Ngáp nhiều"),
        ("Mat tap trung:", "Mất tập trung:"),
        ("Binh thuong", "Lái xe bình thường"),
        ("Khong thay khuon mat", "Không phát hiện khuôn mặt"),
    ]
    out = reason
    for src, dst in mapping:
        if src in out:
            out = out.replace(src, dst)
    return out


class DMSWebController:
    """Runs the real-time DMS pipeline in a background thread and serves state/frames to HTTP clients."""

    def __init__(
        self,
        cfg: DMSConfig,
        yunet_path: str,
        core_path: str,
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
        serial_port: Optional[str] = None,
        baudrate: int = 115200,
        mock_stm32: bool = False,
        webrtc_url: str = "",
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

        self.temporal = PERCLOSTemporalEngine(
            fps=effective_fps,
            window_sec=cfg.window_seconds,
            perclos_warning=cfg.perclos_warning_threshold,
            perclos_critical=cfg.perclos_critical_threshold,
            consec_closed_sec_critical=cfg.consec_closed_sec_critical,
            head_drop_pitch_deg=cfg.head_drop_pitch_deg,
            yaw_distraction_deg=cfg.yaw_distraction_deg,
            yaw_distraction_sec_warning=cfg.yaw_distraction_sec_warning,
            yaw_distraction_sec_critical=cfg.yaw_distraction_sec_critical,
            no_face_sec_warning=cfg.no_face_sec_warning,
            no_face_sec_critical=cfg.no_face_sec_critical,
            eye_closed_threshold=cfg.eye_closed_prob_threshold,
            yawn_threshold=cfg.yawn_prob_threshold,
            drowsy_prob_threshold=cfg.drowsy_prob_threshold,
            yawn_sec_warning=cfg.yawn_sec_warning,
            distraction_sec_warning=cfg.distraction_sec_warning,
            enable_pose_alert=enable_pose_alert,
        )
        self.ring_buffer = EventRingBuffer(
            max_frames=cfg.ring_buffer_frames,
            fps=effective_fps,
            events_dir=str(self.events_dir),
            max_storage_mb=cfg.max_events_storage_mb,
        )
        self.alerts = AlertManager(enable_audio=enable_audio, cooldown_sec=cfg.alert_cooldown_sec)

        self.webrtc_url = str(webrtc_url or "")
        self.gaze_estimator = EyeGazeEstimator()
        self.face_id = DriverFaceID()
        self.safety_scorer = DriverSafetyScorer()
        self._last_aligned_face: Optional[np.ndarray] = None
        self._last_driver_match: DriverMatch = DriverMatch("unknown", "Chưa đăng ký tài xế", 0.0, False)
        self._last_gaze: GazeResult = GazeResult(0.0, 0.0, False, "CENTER")

        self.stm32_worker = None
        self._stm32_seq = 1
        if serial_port:
            self.stm32_worker = STM32UartWorker(port=serial_port, baudrate=baudrate)
            self.stm32_worker.start()
        elif mock_stm32:
            self.stm32_worker = MockSTM32Worker()
            self.stm32_worker.start()

        # Runtime toggles
        self._ctrl_lock = threading.Lock()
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
            "no_face_sec": 0.0,
            "yaw_away_sec": 0.0,
            "webrtc_url": self.webrtc_url,
            "gaze": {
                "gaze_x": self._last_gaze.gaze_x,
                "gaze_y": self._last_gaze.gaze_y,
                "looking_away": self._last_gaze.looking_away,
                "direction": self._last_gaze.direction,
                "backend": self._last_gaze.backend,
            },
            "driver": {
                "driver_id": self._last_driver_match.driver_id,
                "name": self._last_driver_match.name,
                "similarity": self._last_driver_match.similarity,
                "verified": self._last_driver_match.verified,
                "backend": self._last_driver_match.backend,
            },
            "safety_score": self.safety_scorer.snapshot(),
            "stm32": self.stm32_worker.snapshot() if self.stm32_worker else None,
            "settings": self._get_settings_dict(),
            "alert_history": [],
        }

    def _get_settings_dict(self) -> Dict[str, Any]:
        return {
            "audio_enabled": self.alerts.enable_audio,
            "pose_alert_enabled": self.temporal.enable_pose_alert,
            "overlay_enabled": self.overlay_enabled,
            "mirror_enabled": self.mirror_enabled,
            "eye_thresh": round(self.temporal.eye_closed_threshold, 2),
            "yawn_thresh": round(self.temporal.yawn_threshold, 2),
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
        if self.stm32_worker is not None:
            self.stm32_worker.close()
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

    def enroll_current_driver(self, driver_id: str, name: str) -> Dict[str, Any]:
        with self._ctrl_lock:
            if self._last_aligned_face is None:
                return {"ok": False, "message": "Chưa thấy khuôn mặt tài xế để đăng ký"}
            match = self.face_id.enroll(driver_id or "driver_01", name or "Tài xế chính", self._last_aligned_face)
            self._last_driver_match = match
            return {"ok": True, "message": f"Đã đăng ký Face ID cho {match.name}", "driver_id": match.driver_id}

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

    @staticmethod
    def _parse_event_timestamp(stem: str) -> Tuple[str, str]:
        raw = stem
        for prefix in ("dms_event_", "dms_capture_"):
            if raw.startswith(prefix):
                raw = raw[len(prefix):]
                break
        for fmt in ("%Y%m%d_%H%M%S_%f", "%Y%m%d_%H%M%S"):
            try:
                dt = datetime.strptime(raw, fmt)
                return raw, dt.strftime("%d/%m/%Y %H:%M:%S")
            except ValueError:
                continue
        return raw, raw

    def list_events(self, limit: int = 24) -> List[Dict[str, Any]]:
        if not self.events_dir.exists():
            return []
        candidates = list(self.events_dir.glob("dms_event_*.json")) + list(
            self.events_dir.glob("dms_capture_*.json")
        )
        json_files = sorted(
            candidates,
            key=lambda p: self._parse_event_timestamp(p.stem)[0],
            reverse=True,
        )[:limit]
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

            _, display_time = self._parse_event_timestamp(stem)
            default_level = (
                "ALERT_LEVEL_1_WARNING" if stem.startswith("dms_capture_") else "ALERT_LEVEL_2_CRITICAL"
            )

            items.append(
                {
                    "id": stem,
                    "time": display_time,
                    "level": meta.get("level", default_level),
                    "reason": _format_reason_vi(str(meta.get("reason", "Sự kiện DMS"))),
                    "perclos": meta.get("perclos"),
                    "consec_closed_sec": meta.get("consec_closed_sec"),
                    "eye_closed_prob": meta.get("eye_closed_prob"),
                    "yawn_prob": meta.get("yawn_prob"),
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

                if face is not None:
                    self._last_aligned_face = face.aligned_bgr.copy()
                    self._last_gaze = self.gaze_estimator.estimate(face.aligned_bgr)
                    if frame_count % 15 == 0:
                        self._last_driver_match = self.face_id.identify(face.aligned_bgr)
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
                        yaw_deg=face.yaw,
                        drowsy_prob=core_pred.drowsy_prob,
                        dt_sec=(dt_real if self.camera.is_live else None),
                    )
                else:
                    occluded = is_frame_occluded(frame, self.cfg.occlusion_luma_std_threshold)
                    state = self.temporal.update_no_face(
                        dt_sec=(dt_real if self.camera.is_live else None),
                        is_occluded=occluded,
                    )

                settings_snap = self._get_settings_dict()
                eye_ema_val = float(self._eye_ema or 0.0)
                yawn_ema_val = float(self._yawn_ema or 0.0)

            infer_ms = (time.perf_counter() - t0) * 1000.0

            self.alerts.notify(state)
            self.safety_scorer.record(
                level=state.level,
                reason=state.reason,
                gaze_looking_away=(self._last_gaze.looking_away if face is not None else False),
            )

            stm32_snap = None
            if self.stm32_worker is not None:
                _, w_img = frame.shape[:2]
                dx = int((face.bbox[0] + face.bbox[2] // 2) - (w_img // 2)) if face is not None else None
                ai_msg = temporal_to_stm32_payload(
                    sequence=self._stm32_seq,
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
                self._stm32_seq = (self._stm32_seq + 1) & 0xFFFFFFFF
                self.stm32_worker.submit(ai_msg)
                stm32_snap = self.stm32_worker.snapshot()

            event_meta = {
                "level": state.level,
                "reason": state.reason,
                "perclos": round(state.perclos, 4),
                "consec_closed_sec": round(state.consec_closed_sec, 2),
                "eye_closed_prob": round(core_pred.eye_closed_prob, 4) if core_pred else None,
                "yawn_prob": round(core_pred.yawn_prob, 4) if core_pred else None,
            }
            if state.level == "ALERT_LEVEL_2_CRITICAL":
                self.ring_buffer.capture_image(frame, event_meta, cooldown_sec=5.0)
                self.ring_buffer.trigger_dump(metadata=event_meta)
            elif state.level == "ALERT_LEVEL_1_WARNING":
                self.ring_buffer.capture_image(frame, event_meta, cooldown_sec=5.0)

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
                "no_face_sec": round(float(state.no_face_sec), 2),
                "yaw_away_sec": round(float(state.yaw_away_sec), 2),
                "webrtc_url": self.webrtc_url,
                "gaze": {
                    "gaze_x": self._last_gaze.gaze_x,
                    "gaze_y": self._last_gaze.gaze_y,
                    "looking_away": self._last_gaze.looking_away,
                    "direction": self._last_gaze.direction,
                    "backend": self._last_gaze.backend,
                },
                "driver": {
                    "driver_id": self._last_driver_match.driver_id,
                    "name": self._last_driver_match.name,
                    "similarity": self._last_driver_match.similarity,
                    "verified": self._last_driver_match.verified,
                    "backend": self._last_driver_match.backend,
                },
                "safety_score": self.safety_scorer.snapshot(),
                "stm32": stm32_snap,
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
    api_token: str = "",
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given DMSWebController and static web directory."""
    web_root = web_dir.resolve()
    events_root = controller.events_dir.resolve()
    expected_token = str(api_token or "").strip()

    class DMSRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean; skip noisy polling logs
            return

        def _check_auth(self, query_str: str = "") -> bool:
            if not expected_token:
                return True
            auth = self.headers.get("Authorization", "")
            if auth == f"Bearer {expected_token}":
                return True
            if query_str:
                tok_vals = parse_qs(query_str).get("token", [])
                if tok_vals and tok_vals[0] == expected_token:
                    return True
            self._send_json({"error": "Unauthorized"}, status=HTTPStatus.UNAUTHORIZED)
            return False

        def _send_cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._send_cors_headers()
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
            query = parsed.query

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
                    if self._check_auth(query):
                        self._send_json(controller.get_state())
                elif route == "/api/events":
                    if self._check_auth(query):
                        self._send_json({"events": controller.list_events()})
                elif route == "/api/safety-score":
                    if self._check_auth(query):
                        self._send_json(controller.safety_scorer.snapshot())
                elif route.startswith("/events/"):
                    if self._check_auth(query):
                        fname = Path(route[len("/events/"):]).name
                        self._serve_file(events_root / fname)
                elif route == "/video_feed":
                    if self._check_auth(query):
                        self._stream_mjpeg()
                else:
                    self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path not in ("/api/control", "/api/driver/enroll"):
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            if not self._check_auth():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                if parsed.path == "/api/driver/enroll":
                    res = controller.enroll_current_driver(
                        str(payload.get("driver_id", "driver_01")),
                        str(payload.get("name", "Tài xế chính")),
                    )
                else:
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
