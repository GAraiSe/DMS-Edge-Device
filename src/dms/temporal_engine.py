"""Temporal Logic Engine: 30s PERCLOS sliding window, continuous eye-closure, yawn & distraction filter."""

from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class TemporalState:
    level: str                 # NORMAL | ALERT_LEVEL_1_WARNING | ALERT_LEVEL_2_CRITICAL
    perclos: float             # 0.0 -> 1.0
    consec_closed_sec: float   # seconds of uninterrupted eye closure
    yawn_sec_in_window: float  # seconds of yawning in 30s window
    distracted_sec: float      # continuous distraction duration
    reason: str                # human-readable trigger reason


class PERCLOSTemporalEngine:
    """False-alarm-resistant temporal state machine aligned with DMS_8_buoc_thiet_ke.md."""

    def __init__(
        self,
        fps: int = 15,
        window_sec: int = 30,
        perclos_warning: float = 0.15,
        perclos_critical: float = 0.20,
        consec_closed_sec_critical: float = 1.5,
        head_drop_pitch_deg: float = -25.0,
        eye_closed_threshold: float = 0.60,
        yawn_threshold: float = 0.65,
        yawn_sec_warning: float = 4.0,
        distraction_sec_warning: float = 3.0,
        enable_pose_alert: bool = False,
    ):
        self.fps = max(1, int(fps))
        self.window_sec = float(max(1, int(window_sec)))
        self.window_frames = self.fps * max(1, int(window_sec))
        self.perclos_warning = float(perclos_warning)
        self.perclos_critical = float(perclos_critical)
        self.consec_closed_sec_critical = float(consec_closed_sec_critical)
        self.head_drop_pitch_deg = float(head_drop_pitch_deg)
        self.eye_closed_threshold = float(eye_closed_threshold)
        self.yawn_threshold = float(yawn_threshold)
        self.yawn_sec_warning = float(yawn_sec_warning)
        self.distraction_sec_warning = float(distraction_sec_warning)
        self.enable_pose_alert = bool(enable_pose_alert)

        # Time-based sliding window entries: (dt_sec, is_closed, is_yawn)
        self._window: deque = deque()
        self._window_total_sec: float = 0.0
        self._window_closed_sec: float = 0.0
        self._window_yawn_sec: float = 0.0
        self.consec_closed_sec: float = 0.0
        self.consec_distracted_sec: float = 0.0

    def reset(self) -> None:
        self._window.clear()
        self._window_total_sec = 0.0
        self._window_closed_sec = 0.0
        self._window_yawn_sec = 0.0
        self.consec_closed_sec = 0.0
        self.consec_distracted_sec = 0.0

    def update(
        self,
        eye_closed_prob: float,
        yawn_prob: float,
        pitch_deg: float = 0.0,
        is_distracted: bool = False,
        distraction_label: Optional[str] = None,
        dt_sec: Optional[float] = None,
    ) -> TemporalState:
        dt = (1.0 / float(self.fps)) if dt_sec is None else float(min(max(dt_sec, 0.001), 0.5))
        is_closed = 1 if eye_closed_prob >= self.eye_closed_threshold else 0
        is_yawn = 1 if yawn_prob >= self.yawn_threshold else 0

        self._window.append((dt, is_closed, is_yawn))
        self._window_total_sec += dt
        if is_closed:
            self._window_closed_sec += dt
        if is_yawn:
            self._window_yawn_sec += dt

        while self._window and (self._window_total_sec - self._window[0][0]) >= self.window_sec:
            old_dt, old_c, old_y = self._window.popleft()
            self._window_total_sec -= old_dt
            if old_c:
                self._window_closed_sec -= old_dt
            if old_y:
                self._window_yawn_sec -= old_dt

        if is_closed:
            self.consec_closed_sec += dt
        else:
            self.consec_closed_sec = 0.0

        if is_distracted:
            self.consec_distracted_sec += dt
        else:
            self.consec_distracted_sec = 0.0

        # Chỉ tính PERCLOS đầy đủ sau tối thiểu 2 giây dữ liệu để tránh báo giả ngay frame đầu
        min_perclos_sec = min(self.window_sec, 2.0)
        if self._window_total_sec >= min_perclos_sec - 1e-6:
            perclos = max(0.0, min(1.0, self._window_closed_sec / max(self._window_total_sec, 1e-6)))
        else:
            perclos = 0.0

        consec_closed_sec = self.consec_closed_sec
        yawn_sec = max(0.0, self._window_yawn_sec)
        distracted_sec = self.consec_distracted_sec

        # Kiểm tra ngưỡng Cấp 2 (Khẩn cấp)
        if consec_closed_sec >= self.consec_closed_sec_critical:
            return TemporalState(
                level="ALERT_LEVEL_2_CRITICAL",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Nham mat lien tuc {consec_closed_sec:.1f}s",
            )
        if perclos >= self.perclos_critical:
            return TemporalState(
                level="ALERT_LEVEL_2_CRITICAL",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"PERCLOS cao ({perclos * 100:.1f}%)",
            )
        if self.enable_pose_alert and pitch_deg < self.head_drop_pitch_deg:
            return TemporalState(
                level="ALERT_LEVEL_2_CRITICAL",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Guc dau (pitch={pitch_deg:.1f} deg)",
            )

        # Kiểm tra ngưỡng Cấp 1 (Cảnh báo sớm)
        if perclos >= self.perclos_warning:
            return TemporalState(
                level="ALERT_LEVEL_1_WARNING",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"PERCLOS canh bao ({perclos * 100:.1f}%)",
            )
        if yawn_sec >= self.yawn_sec_warning:
            return TemporalState(
                level="ALERT_LEVEL_1_WARNING",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Ngap nhieu ({yawn_sec:.1f}s/30s)",
            )
        if distracted_sec >= self.distraction_sec_warning:
            lbl = distraction_label or "distraction"
            return TemporalState(
                level="ALERT_LEVEL_1_WARNING",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Mat tap trung: {lbl} ({distracted_sec:.1f}s)",
            )

        return TemporalState(
            level="NORMAL",
            perclos=perclos,
            consec_closed_sec=consec_closed_sec,
            yawn_sec_in_window=yawn_sec,
            distracted_sec=distracted_sec,
            reason="Binh thuong",
        )
