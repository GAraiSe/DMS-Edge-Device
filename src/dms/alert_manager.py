"""Visual HUD renderer & multi-level alert dispatcher (console / audio hook / Jetson GPIO hook)."""

from typing import Optional
import subprocess
import sys
import threading
import time
import cv2
import numpy as np

from .face_stage import FaceResult
from .inference import CorePrediction, DistractionPrediction
from .temporal_engine import TemporalState


COLOR_MAP = {
    "NORMAL": (60, 200, 80),
    "ALERT_LEVEL_1_WARNING": (0, 200, 255),
    "ALERT_LEVEL_2_CRITICAL": (40, 40, 240),
}


class AlertManager:
    """Manages HUD rendering and rate-limited audio/console alerts."""

    def __init__(self, enable_audio: bool = False, cooldown_sec: float = 3.0):
        self.enable_audio = enable_audio
        self.cooldown_sec = float(cooldown_sec)
        self._last_beep_ts: float = 0.0

    def notify(self, state: TemporalState) -> None:
        if state.level == "NORMAL":
            return
        now = time.time()
        if (now - self._last_beep_ts) < self.cooldown_sec:
            return
        self._last_beep_ts = now
        print(f"[{state.level}] {state.reason} | PERCLOS={state.perclos*100:.1f}%")

        if self.enable_audio:
            self._trigger_audio_beep(critical=(state.level == "ALERT_LEVEL_2_CRITICAL"))

    @staticmethod
    def _trigger_audio_beep(critical: bool = False) -> None:
        # Không chặn luồng chính: winsound trên Windows, paplay trên Linux Jetson
        if sys.platform == "win32":
            def _win_beep() -> None:
                try:
                    import winsound
                    freq = 1200 if critical else 800
                    dur = 350 if critical else 180
                    winsound.Beep(freq, dur)
                except Exception:
                    pass
            threading.Thread(target=_win_beep, daemon=True).start()
            return
        if sys.platform.startswith("linux"):
            sound = "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga" if critical else "/usr/share/sounds/freedesktop/stereo/bell.oga"
            try:
                subprocess.Popen(["paplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except FileNotFoundError:
                pass
        sys.stdout.write("\a")
        sys.stdout.flush()

    @staticmethod
    def draw_hud(
        frame_bgr: np.ndarray,
        face: Optional[FaceResult],
        core: Optional[CorePrediction],
        state: TemporalState,
        fps: float,
        latency_ms: float,
        distraction: Optional[DistractionPrediction] = None,
        stm32_status: Optional[dict] = None,
    ) -> np.ndarray:
        vis = frame_bgr.copy()
        color = COLOR_MAP.get(state.level, (200, 200, 200))

        # Vẽ khung mặt & 5 landmarks YuNet
        if face is not None:
            x, y, w, h = face.bbox
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            for lx, ly in face.landmarks:
                cv2.circle(vis, (int(lx), int(ly)), 2, (255, 220, 0), -1)

        # Thanh banner trạng thái trên cùng
        banner_h = 92 if stm32_status is not None else 74
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (vis.shape[1], banner_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, vis, 0.35, 0, vis)

        cv2.putText(
            vis,
            f"DMS: {state.level} | {state.reason}",
            (12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )

        metrics_line = (
            f"FPS: {fps:.1f} | Lat: {latency_ms:.1f}ms | "
            f"PERCLOS: {state.perclos*100:.1f}% | Closed: {state.consec_closed_sec:.1f}s"
        )
        cv2.putText(
            vis,
            metrics_line,
            (12, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        if core is not None:
            prob_line = (
                f"EyeClosed: {core.eye_closed_prob:.2f} | "
                f"Yawn: {core.yawn_prob:.2f} | Drowsy: {core.drowsy_prob:.2f}"
            )
            if face is not None:
                prob_line += f" | P:{face.pitch:+.0f} Y:{face.yaw:+.0f}"
            if distraction is not None:
                prob_line += f" | Dist:{distraction.class_name}({distraction.confidence:.2f})"
            cv2.putText(
                vis,
                prob_line,
                (12, 69),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 230, 255),
                1,
                cv2.LINE_AA,
            )

        if stm32_status is not None:
            if stm32_status.get("connected"):
                tag = "MOCK" if stm32_status.get("mock") else "UART"
                mcu_line = (
                    f"STM32 [{tag}]: OK | LED:{int(bool(stm32_status.get('led')))} "
                    f"BUZZ:{int(bool(stm32_status.get('buzzer')))} "
                    f"SERVO:{stm32_status.get('servo_angle', '-')}deg "
                    f"OLED:{stm32_status.get('oled_status', '?')}"
                )
                mcu_col = (120, 255, 160)
            else:
                mcu_line = "STM32 [UART]: DISCONNECTED (dang cho ket noi...)"
                mcu_col = (0, 180, 255)
            cv2.putText(
                vis,
                mcu_line,
                (12, 86),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                mcu_col,
                1,
                cv2.LINE_AA,
            )

        # Viền đỏ nhấp nháy khi Critical
        if state.level == "ALERT_LEVEL_2_CRITICAL":
            cv2.rectangle(vis, (2, 2), (vis.shape[1] - 3, vis.shape[0] - 3), (40, 40, 240), 5)

        return vis
