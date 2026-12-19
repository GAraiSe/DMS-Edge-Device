"""Face Stage: YuNet 320x320 + interleaved tracking + 5-landmark eye-line alignment -> 112x112."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np

from .config import IMAGENET_MEAN, IMAGENET_STD


@dataclass
class FaceResult:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in original frame coords
    score: float
    landmarks: np.ndarray            # shape (5, 2): right_eye, left_eye, nose, right_mouth, left_mouth
    aligned_bgr: np.ndarray          # (112, 112, 3) uint8 BGR
    tensor_nchw: np.ndarray          # (1, 3, 112, 112) float32 normalized RGB
    from_detector: bool              # True if YuNet ran on this frame, False if tracked/cached
    yaw: float = 0.0                 # estimated yaw in degrees (+ right, - left)
    pitch: float = 0.0               # estimated pitch in degrees (- head drop / nodding down)
    roll: float = 0.0                # estimated roll in degrees (eye-line tilt)


def estimate_head_pose_from_landmarks(landmarks: np.ndarray) -> Tuple[float, float, float]:
    """Estimate (yaw, pitch, roll) in degrees from YuNet 5 facial landmarks.

    Landmarks order: [right_eye, left_eye, nose_tip, right_mouth, left_mouth].
    Negative pitch corresponds to head dropping / nodding downward (matches head_drop_pitch_deg=-25).
    """
    re, le, nose, rm, lm = landmarks.astype(np.float32)
    eye_mid = 0.5 * (re + le)
    mouth_mid = 0.5 * (rm + lm)

    dx_eye = float(le[0] - re[0])
    dy_eye = float(le[1] - re[1])
    iod = max(float(np.hypot(dx_eye, dy_eye)), 1.0)
    roll_rad = float(np.arctan2(dy_eye, dx_eye))
    roll_deg = float(np.degrees(roll_rad))

    # Un-rotate nose and mouth midpoint by -roll so pitch/yaw are invariant to head tilt
    c, s = float(np.cos(-roll_rad)), float(np.sin(-roll_rad))
    n_rel = nose - eye_mid
    m_rel = mouth_mid - eye_mid

    nose_dx = c * float(n_rel[0]) - s * float(n_rel[1])
    nose_dy = s * float(n_rel[0]) + c * float(n_rel[1])
    mouth_dy = max(s * float(m_rel[0]) + c * float(m_rel[1]), 1.0)

    yaw_deg = float(np.clip((nose_dx / iod) * 70.0, -60.0, 60.0))
    nose_ratio = nose_dy / mouth_dy  # ~0.55 neutral; >0.80 when nodding down
    pitch_deg = float(np.clip((0.55 - nose_ratio) * 100.0, -60.0, 60.0))
    return yaw_deg, pitch_deg, roll_deg


class FaceStage:
    """YuNet face detector with interleaved detection skip and eye-line alignment."""

    def __init__(
        self,
        yunet_onnx_path: str,
        detector_size: int = 320,
        out_size: int = 112,
        score_threshold: float = 0.65,
        detect_every_n: int = 3,
        margin: float = 0.25,
    ):
        model_path = Path(yunet_onnx_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy YuNet ONNX: {model_path}")

        self.detector_size = int(detector_size)
        self.out_size = int(out_size)
        self.detect_every_n = max(1, int(detect_every_n))
        self.margin = float(margin)

        try:
            # Load from bytes buffer to avoid OpenCV C++ non-ASCII path failures on Windows (e.g. "Kì 5")
            self.detector = cv2.FaceDetectorYN.create(
                framework="onnx",
                bufferModel=model_path.read_bytes(),
                bufferConfig=b"",
                input_size=(self.detector_size, self.detector_size),
                score_threshold=float(score_threshold),
                nms_threshold=0.3,
                top_k=500,
            )
        except (TypeError, cv2.error):
            self.detector = cv2.FaceDetectorYN.create(
                model=str(model_path),
                config="",
                input_size=(self.detector_size, self.detector_size),
                score_threshold=float(score_threshold),
                nms_threshold=0.3,
                top_k=500,
            )
        self._frame_idx = 0
        self._last_bbox: Optional[Tuple[float, float, float, float]] = None
        self._last_landmarks: Optional[np.ndarray] = None
        self._last_score: float = 0.0
        self._pitch_baseline: Optional[float] = None
        self._pitch_calib_samples: list = []
        self._yaw_baseline: Optional[float] = None
        self._yaw_calib_samples: list = []

    def reset(self) -> None:
        self._frame_idx = 0
        self._last_bbox = None
        self._last_landmarks = None
        self._last_score = 0.0

    def calibrate_neutral_pitch(
        self,
        current_raw_pitch: Optional[float] = None,
        current_raw_yaw: Optional[float] = None,
    ) -> None:
        """Reset or lock current upright head pitch/yaw as 0-degree neutral baseline."""
        if current_raw_pitch is not None:
            self._pitch_baseline = float(current_raw_pitch)
            self._pitch_calib_samples.clear()
        else:
            self._pitch_baseline = None
            self._pitch_calib_samples.clear()
        if current_raw_yaw is not None:
            self._yaw_baseline = float(current_raw_yaw)
            self._yaw_calib_samples.clear()
        else:
            self._yaw_baseline = None
            self._yaw_calib_samples.clear()

    def _run_yunet(self, frame_bgr: np.ndarray) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[np.ndarray], float]:
        h, w = frame_bgr.shape[:2]
        resized = cv2.resize(frame_bgr, (self.detector_size, self.detector_size))
        self.detector.setInputSize((self.detector_size, self.detector_size))
        _, faces = self.detector.detect(resized)
        if faces is None or len(faces) == 0:
            return None, None, 0.0

        # Chọn khuôn mặt lớn nhất (tài xế gần camera nhất)
        areas = faces[:, 2] * faces[:, 3]
        best = faces[int(np.argmax(areas))]

        sx = w / float(self.detector_size)
        sy = h / float(self.detector_size)
        x, y, bw, bh = best[0] * sx, best[1] * sy, best[2] * sx, best[3] * sy
        score = float(best[14])

        # YuNet landmarks: [re_x, re_y, le_x, le_y, nose_x, nose_y, rm_x, rm_y, lm_x, lm_y]
        lm = best[4:14].reshape(5, 2).copy()
        lm[:, 0] *= sx
        lm[:, 1] *= sy
        return (x, y, bw, bh), lm, score

    def _align_and_crop(
        self,
        frame_bgr: np.ndarray,
        bbox: Tuple[float, float, float, float],
        landmarks: np.ndarray,
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        x, y, bw, bh = bbox

        # Xoay thẳng theo trục hai mắt khi góc nghiêng nằm trong 3°–35° (khớp tiền xử lý NB01)
        re, le = landmarks[0], landmarks[1]
        dx = float(le[0] - re[0])
        dy = float(le[1] - re[1])
        angle_deg = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle_deg) < 3.0 or abs(angle_deg) > 35.0:
            angle_deg = 0.0

        cx = x + bw * 0.5
        cy = y + bh * 0.5
        side = max(bw, bh) * (1.0 + 2.0 * self.margin)

        # Affine warp trực tiếp ra kích thước đích (112x112) trong 1 phép biến đổi duy nhất
        scale = self.out_size / max(side, 1.0)
        mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
        mat[0, 2] += (self.out_size * 0.5) - cx
        mat[1, 2] += (self.out_size * 0.5) - cy

        aligned = cv2.warpAffine(
            frame_bgr,
            mat,
            (self.out_size, self.out_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned

    @staticmethod
    def preprocess_bgr(aligned_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(norm.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def process(self, frame_bgr: np.ndarray) -> Optional[FaceResult]:
        need_detect = (
            self._last_bbox is None
            or (self._frame_idx % self.detect_every_n == 0)
        )
        self._frame_idx += 1

        if need_detect:
            bbox, lm, score = self._run_yunet(frame_bgr)
            if bbox is None:
                self._last_bbox = None
                self._last_landmarks = None
                self._last_score = 0.0
                return None

            # EMA làm mượt nhẹ tọa độ khi phát hiện liên tục để giảm rung lắc khung
            if self._last_bbox is not None and self._last_landmarks is not None:
                alpha = 0.7
                bbox = tuple(alpha * n + (1.0 - alpha) * o for n, o in zip(bbox, self._last_bbox))
                lm = alpha * lm + (1.0 - alpha) * self._last_landmarks

            self._last_bbox = bbox
            self._last_landmarks = lm
            self._last_score = score
            from_detector = True
        else:
            bbox = self._last_bbox
            lm = self._last_landmarks
            score = self._last_score
            from_detector = False

        aligned = self._align_and_crop(frame_bgr, bbox, lm)
        tensor = self.preprocess_bgr(aligned)
        raw_yaw, raw_pitch, roll = estimate_head_pose_from_landmarks(lm)
        if self._pitch_baseline is None:
            self._pitch_calib_samples.append(raw_pitch)
            if len(self._pitch_calib_samples) >= 15:
                self._pitch_baseline = float(np.median(self._pitch_calib_samples))
        if self._yaw_baseline is None:
            self._yaw_calib_samples.append(raw_yaw)
            if len(self._yaw_calib_samples) >= 15:
                self._yaw_baseline = float(np.median(self._yaw_calib_samples))
        pitch = raw_pitch - (self._pitch_baseline if self._pitch_baseline is not None else 0.0)
        yaw = raw_yaw - (self._yaw_baseline if self._yaw_baseline is not None else 0.0)
        ix, iy, iw, ih = [int(round(v)) for v in bbox]
        return FaceResult(
            bbox=(ix, iy, iw, ih),
            score=score,
            landmarks=lm.copy(),
            aligned_bgr=aligned,
            tensor_nchw=tensor,
            from_detector=from_detector,
            yaw=yaw,
            pitch=pitch,
            roll=roll,
        )
