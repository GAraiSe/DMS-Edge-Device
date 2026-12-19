"""CP-2 (DMS-08) & CP-3 Analytics: Eye Gaze Estimation, Driver Face ID (QCVN 06:2024), and Safety Scorer."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import time
import cv2
import numpy as np


@dataclass
class GazeResult:
    gaze_x: float          # -1.0 (trái) .. 0.0 (thẳng) .. +1.0 (phải)
    gaze_y: float          # -1.0 (lên)  .. 0.0 (thẳng) .. +1.0 (xuống)
    looking_away: bool     # True khi liếc mắt quá ngưỡng dù đầu giữ thẳng
    direction: str         # CENTER | LEFT | RIGHT | DOWN | UP
    backend: str = "iris_centroid"


@dataclass
class DriverMatch:
    driver_id: str
    name: str
    similarity: float
    verified: bool
    backend: str = "appearance_embed"


class EyeGazeEstimator:
    """Lightweight eye-gaze direction estimator on 112x112 aligned faces (DMS-08).

    Uses fast iris-centroid geometry on both eye ROIs by default (<0.2ms CPU) so it works
    immediately on PC/Jetson without extra weights, and supports drop-in ONNX gaze models.
    """

    def __init__(
        self,
        yaw_thresh: float = 0.36,
        pitch_down_thresh: float = 0.40,
        onnx_path: Optional[str] = None,
    ):
        self.yaw_thresh = float(yaw_thresh)
        self.pitch_down_thresh = float(pitch_down_thresh)
        self.onnx_session = None
        self.backend = "iris_centroid"
        if onnx_path and Path(onnx_path).exists():
            try:
                import onnxruntime as ort
                self.onnx_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                self.backend = "onnx_gaze"
            except Exception:
                self.onnx_session = None

    @staticmethod
    def _eye_centroid_offset(eye_gray: np.ndarray) -> Tuple[float, float]:
        if eye_gray.size == 0 or eye_gray.shape[0] < 4 or eye_gray.shape[1] < 6:
            return 0.0, 0.0
        blur = cv2.GaussianBlur(eye_gray, (3, 3), 0)
        # Đồng tử tối hơn vùng củng mạc xung quanh -> lấy phần tối nhất (20% thấp nhất)
        thresh_val = float(np.percentile(blur, 22))
        mask = (blur <= thresh_val).astype(np.float32)
        total = float(mask.sum())
        if total < 1.0:
            return 0.0, 0.0
        h, w = blur.shape
        ys, xs = np.mgrid[0:h, 0:w]
        cx = float((xs * mask).sum() / total)
        cy = float((ys * mask).sum() / total)
        nx = (cx / max(w - 1, 1)) * 2.0 - 1.0
        ny = (cy / max(h - 1, 1)) * 2.0 - 1.0
        return float(np.clip(nx, -1.0, 1.0)), float(np.clip(ny, -1.0, 1.0))

    def estimate(self, aligned_bgr: np.ndarray) -> GazeResult:
        if aligned_bgr is None or aligned_bgr.size == 0:
            return GazeResult(0.0, 0.0, False, "CENTER", self.backend)

        h, w = aligned_bgr.shape[:2]
        gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY) if aligned_bgr.ndim == 3 else aligned_bgr

        # Vùng hai mắt trên khuôn mặt đã căn chỉnh trục mắt (112x112)
        y1, y2 = int(h * 0.28), int(h * 0.46)
        right_eye = gray[y1:y2, int(w * 0.18) : int(w * 0.46)]
        left_eye = gray[y1:y2, int(w * 0.54) : int(w * 0.82)]

        rx, ry = self._eye_centroid_offset(right_eye)
        lx, ly = self._eye_centroid_offset(left_eye)
        gx = 0.5 * (rx + lx)
        gy = 0.5 * (ry + ly)

        direction = "CENTER"
        if gx <= -self.yaw_thresh:
            direction = "LEFT"
        elif gx >= self.yaw_thresh:
            direction = "RIGHT"
        elif gy >= self.pitch_down_thresh:
            direction = "DOWN"
        elif gy <= -self.pitch_down_thresh:
            direction = "UP"

        looking_away = direction != "CENTER"
        return GazeResult(
            gaze_x=round(gx, 3),
            gaze_y=round(gy, 3),
            looking_away=looking_away,
            direction=direction,
            backend=self.backend,
        )


class DriverFaceID:
    """Driver face enrollment & identification for QCVN 06:2024/BCA driver login (DMS-08).

    Supports drop-in MobileFaceNet ONNX (`models/mobilefacenet.onnx`) when available,
    falling back to a lightweight cosine appearance embedding for immediate testing.
    """

    def __init__(
        self,
        db_path: str = "configs/drivers_db.json",
        onnx_path: Optional[str] = None,
        sim_threshold: float = 0.72,
    ):
        self.db_path = Path(db_path)
        self.sim_threshold = float(sim_threshold)
        self.onnx_session = None
        self.backend = "appearance_embed"
        if onnx_path and Path(onnx_path).exists():
            try:
                import onnxruntime as ort
                self.onnx_session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                self.backend = "MobileFaceNet(ONNX)"
            except Exception:
                self.onnx_session = None
        self._db: Dict[str, Dict] = self._load_db()

    def _load_db(self) -> Dict[str, Dict]:
        if not self.db_path.exists():
            return {}
        try:
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.write_text(json.dumps(self._db, ensure_ascii=False, indent=2), encoding="utf-8")

    def extract_embedding(self, aligned_bgr: np.ndarray) -> np.ndarray:
        if self.onnx_session is not None:
            rgb = cv2.resize(aligned_bgr, (112, 112))
            rgb = (cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 128.0
            inp = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...], dtype=np.float32)
            in_name = self.onnx_session.get_inputs()[0].name
            vec = self.onnx_session.run(None, {in_name: inp})[0].reshape(-1).astype(np.float32)
        else:
            # Fallback vector chuẩn hóa 128 chiều từ cường độ xám + gradient Sobel 8x8
            gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY) if aligned_bgr.ndim == 3 else aligned_bgr
            gray = cv2.equalizeHist(cv2.resize(gray, (32, 32)))
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            f1 = cv2.resize(gray.astype(np.float32), (8, 8)).reshape(-1)
            f2 = cv2.resize(mag.astype(np.float32), (8, 8)).reshape(-1)
            vec = np.concatenate([f1, f2]).astype(np.float32)

        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-6)

    def enroll(self, driver_id: str, name: str, aligned_bgr: np.ndarray) -> DriverMatch:
        emb = self.extract_embedding(aligned_bgr)
        self._db[driver_id] = {
            "name": name,
            "embedding": [round(float(x), 6) for x in emb],
            "updated_at": time.time(),
        }
        self._save_db()
        return DriverMatch(driver_id=driver_id, name=name, similarity=1.0, verified=True, backend=self.backend)

    def identify(self, aligned_bgr: np.ndarray) -> DriverMatch:
        if not self._db:
            return DriverMatch(driver_id="unknown", name="Chưa đăng ký tài xế", similarity=0.0, verified=False, backend=self.backend)

        emb = self.extract_embedding(aligned_bgr)
        best_id, best_name, best_sim = "unknown", "Tài xế lạ", -1.0
        for did, entry in self._db.items():
            ref = np.asarray(entry.get("embedding", []), dtype=np.float32)
            if ref.shape != emb.shape:
                continue
            sim = float(np.dot(emb, ref))
            if sim > best_sim:
                best_sim = sim
                best_id = did
                best_name = str(entry.get("name", did))

        verified = best_sim >= self.sim_threshold
        return DriverMatch(
            driver_id=best_id if verified else "unknown",
            name=best_name if verified else "Tài xế lạ",
            similarity=round(max(0.0, best_sim), 3),
            verified=verified,
            backend=self.backend,
        )


@dataclass
class SafetyScoreSnapshot:
    score: int
    grade: str
    trip_duration_sec: float
    warning_count: int
    critical_count: int
    occlusion_count: int
    gaze_away_count: int


class DriverSafetyScorer:
    """Real-time 0-100 Driver Safety Score tracker for Android Companion App (CP-3 / DMS-09)."""

    def __init__(self, penalty_cooldown_sec: float = 8.0):
        self.penalty_cooldown_sec = float(penalty_cooldown_sec)
        self.reset()

    def reset(self) -> None:
        self._started_at = time.time()
        self._last_penalty_ts: Dict[str, float] = {}
        self.score: float = 100.0
        self.warning_count: int = 0
        self.critical_count: int = 0
        self.occlusion_count: int = 0
        self.gaze_away_count: int = 0

    def record(self, level: str, reason: str = "", gaze_looking_away: bool = False, now: Optional[float] = None) -> None:
        ts = time.time() if now is None else float(now)
        low = reason.lower()

        if level == "ALERT_LEVEL_2_CRITICAL":
            key = "occlusion" if ("che khuat" in low or "mat khuon mat" in low) else "critical"
            if (ts - self._last_penalty_ts.get(key, 0.0)) >= self.penalty_cooldown_sec:
                self._last_penalty_ts[key] = ts
                if key == "occlusion":
                    self.occlusion_count += 1
                    self.score = max(0.0, self.score - 10.0)
                else:
                    self.critical_count += 1
                    self.score = max(0.0, self.score - 8.0)
        elif level == "ALERT_LEVEL_1_WARNING":
            if (ts - self._last_penalty_ts.get("warning", 0.0)) >= self.penalty_cooldown_sec:
                self._last_penalty_ts["warning"] = ts
                self.warning_count += 1
                self.score = max(0.0, self.score - 2.0)

        if gaze_looking_away:
            if (ts - self._last_penalty_ts.get("gaze", 0.0)) >= self.penalty_cooldown_sec:
                self._last_penalty_ts["gaze"] = ts
                self.gaze_away_count += 1
                self.score = max(0.0, self.score - 1.0)

    def snapshot(self) -> Dict:
        s = int(round(self.score))
        grade = "A" if s >= 90 else ("B" if s >= 75 else ("C" if s >= 60 else "D"))
        return {
            "score": s,
            "grade": grade,
            "trip_duration_sec": round(time.time() - self._started_at, 1),
            "warning_count": self.warning_count,
            "critical_count": self.critical_count,
            "occlusion_count": self.occlusion_count,
            "gaze_away_count": self.gaze_away_count,
        }
