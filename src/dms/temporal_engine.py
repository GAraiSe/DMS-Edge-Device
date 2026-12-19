"""Temporal Logic Engine: 30s PERCLOS sliding window, occlusion detection, yaw/pitch & drowsy fusion."""

from collections import deque
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np


def is_frame_occluded(frame_bgr: np.ndarray, luma_std_threshold: float = 18.0) -> bool:
    """Detect covered/blocked camera lens via low spatial luminance variance on a downsampled frame."""
    if frame_bgr is None or frame_bgr.size == 0:
        return True
    small = cv2.resize(frame_bgr, (64, 48), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return float(np.std(gray)) < float(luma_std_threshold)


@dataclass
class TemporalState:
    level: str                 # NORMAL | ALERT_LEVEL_1_WARNING | ALERT_LEVEL_2_CRITICAL
    perclos: float             # 0.0 -> 1.0
    consec_closed_sec: float   # seconds of uninterrupted eye closure
    yawn_sec_in_window: float  # seconds of yawning in 30s window
    distracted_sec: float      # continuous distraction duration
    reason: str                # human-readable trigger reason
    no_face_sec: float = 0.0   # continuous missing/occluded face duration (DMS-01)
    yaw_away_sec: float = 0.0  # continuous head-turn duration (DMS-02)


class PERCLOSTemporalEngine:
    """False-alarm-resistant temporal state machine aligned with Euro NCAP / DMS 2026."""

    def __init__(
        self,
        fps: int = 15,
        window_sec: int = 30,
        perclos_warning: float = 0.15,
        perclos_critical: float = 0.20,
        consec_closed_sec_critical: float = 1.5,
        head_drop_pitch_deg: float = -25.0,
        yaw_distraction_deg: float = 35.0,
        yaw_distraction_sec_warning: float = 3.0,
        yaw_distraction_sec_critical: float = 5.0,
        no_face_sec_warning: float = 5.0,
        no_face_sec_critical: float = 10.0,
        eye_closed_threshold: float = 0.60,
        yawn_threshold: float = 0.65,
        drowsy_prob_threshold: float = 0.70,
        yawn_sec_warning: float = 4.0,
        distraction_sec_warning: float = 3.0,
        enable_pose_alert: bool = True,
    ):
        self.fps = max(1, int(fps))
        self.window_sec = float(max(1, int(window_sec)))
        self.perclos_warning = float(perclos_warning)
        self.perclos_critical = float(perclos_critical)
        self.consec_closed_sec_critical = float(consec_closed_sec_critical)
        self.head_drop_pitch_deg = float(head_drop_pitch_deg)
        self.yaw_distraction_deg = float(yaw_distraction_deg)
        self.yaw_distraction_sec_warning = float(yaw_distraction_sec_warning)
        self.yaw_distraction_sec_critical = float(yaw_distraction_sec_critical)
        self.no_face_sec_warning = float(no_face_sec_warning)
        self.no_face_sec_critical = float(no_face_sec_critical)
        self.eye_closed_threshold = float(eye_closed_threshold)
        self.yawn_threshold = float(yawn_threshold)
        self.drowsy_prob_threshold = float(drowsy_prob_threshold)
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
        self.consec_no_face_sec: float = 0.0
        self.consec_yaw_away_sec: float = 0.0
        self.consec_drowsy_sec: float = 0.0

    def reset(self) -> None:
        self._window.clear()
        self._window_total_sec = 0.0
        self._window_closed_sec = 0.0
        self._window_yawn_sec = 0.0
        self.consec_closed_sec = 0.0
        self.consec_distracted_sec = 0.0
        self.consec_no_face_sec = 0.0
        self.consec_yaw_away_sec = 0.0
        self.consec_drowsy_sec = 0.0

    def _current_perclos(self) -> float:
        min_perclos_sec = min(self.window_sec, 2.0)
        if self._window_total_sec >= min_perclos_sec - 1e-6:
            return max(0.0, min(1.0, self._window_closed_sec / max(self._window_total_sec, 1e-6)))
        return 0.0

    def update_no_face(
        self,
        dt_sec: Optional[float] = None,
        is_occluded: bool = False,
    ) -> TemporalState:
        """Track missing face / occluded camera duration instead of silently returning NORMAL (DMS-01)."""
        dt = (1.0 / float(self.fps)) if dt_sec is None else float(min(max(dt_sec, 0.001), 0.5))
        self.consec_no_face_sec += dt
        self.consec_closed_sec = 0.0
        self.consec_yaw_away_sec = 0.0
        self.consec_drowsy_sec = 0.0

        perclos = self._current_perclos()
        yawn_sec = max(0.0, self._window_yawn_sec)
        no_face = self.consec_no_face_sec

        eps = 1e-6
        if no_face >= self.no_face_sec_critical - eps or (is_occluded and no_face >= self.no_face_sec_warning - eps):
            reason = (
                f"Camera bi che khuat ({no_face:.1f}s)"
                if is_occluded
                else f"Mat khuon mat qua lau ({no_face:.1f}s)"
            )
            return TemporalState(
                level="ALERT_LEVEL_2_CRITICAL",
                perclos=perclos,
                consec_closed_sec=0.0,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=self.consec_distracted_sec,
                reason=reason,
                no_face_sec=no_face,
                yaw_away_sec=0.0,
            )
        if no_face >= self.no_face_sec_warning - eps:
            return TemporalState(
                level="ALERT_LEVEL_1_WARNING",
                perclos=perclos,
                consec_closed_sec=0.0,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=self.consec_distracted_sec,
                reason=f"Khong thay khuon mat ({no_face:.1f}s)",
                no_face_sec=no_face,
                yaw_away_sec=0.0,
            )
        return TemporalState(
            level="NORMAL",
            perclos=perclos,
            consec_closed_sec=0.0,
            yawn_sec_in_window=yawn_sec,
            distracted_sec=self.consec_distracted_sec,
            reason="Khong thay khuon mat",
            no_face_sec=no_face,
            yaw_away_sec=0.0,
        )

    def update(
        self,
        eye_closed_prob: float,
        yawn_prob: float,
        pitch_deg: float = 0.0,
        is_distracted: bool = False,
        distraction_label: Optional[str] = None,
        dt_sec: Optional[float] = None,
        yaw_deg: float = 0.0,
        drowsy_prob: float = 0.0,
    ) -> TemporalState:
        dt = (1.0 / float(self.fps)) if dt_sec is None else float(min(max(dt_sec, 0.001), 0.5))
        self.consec_no_face_sec = 0.0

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

        if self.enable_pose_alert and abs(yaw_deg) >= self.yaw_distraction_deg:
            self.consec_yaw_away_sec += dt
        else:
            self.consec_yaw_away_sec = 0.0

        # Tận dụng đầu ra drowsy_prob của Multi-task Core model (DMS-06)
        if drowsy_prob >= self.drowsy_prob_threshold:
            self.consec_drowsy_sec += dt
        else:
            self.consec_drowsy_sec = max(0.0, self.consec_drowsy_sec - 2.0 * dt)

        perclos = self._current_perclos()
        consec_closed_sec = self.consec_closed_sec
        yawn_sec = max(0.0, self._window_yawn_sec)
        distracted_sec = self.consec_distracted_sec
        yaw_away_sec = self.consec_yaw_away_sec

        eps = 1e-6
        # Kiểm tra ngưỡng Cấp 2 (Khẩn cấp)
        if consec_closed_sec >= self.consec_closed_sec_critical - eps:
            return TemporalState(
                level="ALERT_LEVEL_2_CRITICAL",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Nham mat lien tuc {consec_closed_sec:.1f}s",
                yaw_away_sec=yaw_away_sec,
            )
        if perclos >= self.perclos_critical:
            return TemporalState(
                level="ALERT_LEVEL_2_CRITICAL",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"PERCLOS cao ({perclos * 100:.1f}%)",
                yaw_away_sec=yaw_away_sec,
            )
        if self.enable_pose_alert and pitch_deg < self.head_drop_pitch_deg:
            return TemporalState(
                level="ALERT_LEVEL_2_CRITICAL",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Guc dau (pitch={pitch_deg:.1f} deg)",
                yaw_away_sec=yaw_away_sec,
            )
        if self.enable_pose_alert and yaw_away_sec >= self.yaw_distraction_sec_critical - eps:
            return TemporalState(
                level="ALERT_LEVEL_2_CRITICAL",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Quay dau mat tap trung ({yaw_away_sec:.1f}s, yaw={yaw_deg:+.0f} deg)",
                yaw_away_sec=yaw_away_sec,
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
                yaw_away_sec=yaw_away_sec,
            )
        if self.consec_drowsy_sec >= 2.5 - eps:
            return TemporalState(
                level="ALERT_LEVEL_1_WARNING",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Dau hieu buon ngu ({self.consec_drowsy_sec:.1f}s)",
                yaw_away_sec=yaw_away_sec,
            )
        if yawn_sec >= self.yawn_sec_warning - eps:
            return TemporalState(
                level="ALERT_LEVEL_1_WARNING",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Ngap nhieu ({yawn_sec:.1f}s/30s)",
                yaw_away_sec=yaw_away_sec,
            )
        if self.enable_pose_alert and yaw_away_sec >= self.yaw_distraction_sec_warning - eps:
            return TemporalState(
                level="ALERT_LEVEL_1_WARNING",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Quay dau nhin ngang ({yaw_away_sec:.1f}s, yaw={yaw_deg:+.0f} deg)",
                yaw_away_sec=yaw_away_sec,
            )
        if distracted_sec >= self.distraction_sec_warning - eps:
            lbl = distraction_label or "distraction"
            return TemporalState(
                level="ALERT_LEVEL_1_WARNING",
                perclos=perclos,
                consec_closed_sec=consec_closed_sec,
                yawn_sec_in_window=yawn_sec,
                distracted_sec=distracted_sec,
                reason=f"Mat tap trung: {lbl} ({distracted_sec:.1f}s)",
                yaw_away_sec=yaw_away_sec,
            )

        return TemporalState(
            level="NORMAL",
            perclos=perclos,
            consec_closed_sec=consec_closed_sec,
            yawn_sec_in_window=yawn_sec,
            distracted_sec=distracted_sec,
            reason="Binh thuong",
            yaw_away_sec=yaw_away_sec,
        )
