"""Unit & integration tests for the DMS Jetson deployment package (Step 7 & 8 readiness)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dms.alert_manager import AlertManager
from dms.config import load_config
from dms.face_stage import FaceStage, estimate_head_pose_from_landmarks
from dms.inference import DMSCoreEngine, DistractionEngine
from dms.ring_buffer import EventRingBuffer
from dms.temporal_engine import PERCLOSTemporalEngine


class TestDMSPipeline(unittest.TestCase):
    def test_load_config(self):
        cfg_path = REPO / "configs" / "dms_config.yaml"
        cfg = load_config(str(cfg_path))
        self.assertEqual(cfg.img_size, 112)
        self.assertEqual(cfg.target_fps, 15)
        self.assertAlmostEqual(cfg.perclos_warning_threshold, 0.15)
        self.assertAlmostEqual(cfg.perclos_critical_threshold, 0.20)
        self.assertAlmostEqual(cfg.consec_closed_sec_critical, 1.5)

    def test_temporal_engine_normal_blinks_no_false_alarm(self):
        """Chớp mắt bình thường 200ms (3 frame @ 15 FPS) mỗi 4 giây không được báo động giả."""
        eng = PERCLOSTemporalEngine(fps=15, window_sec=30)
        for frame in range(450):  # 30 giây
            is_blink = (frame % 60) < 3
            st = eng.update(eye_closed_prob=0.9 if is_blink else 0.05, yawn_prob=0.05)
            self.assertEqual(st.level, "NORMAL", f"False alarm at frame {frame}: {st}")

    def test_temporal_engine_microsleep_triggers_critical(self):
        """Nhắm mắt liên tục >= 1.5s (23 frame @ 15 FPS) phải kích hoạt ALERT_LEVEL_2_CRITICAL."""
        eng = PERCLOSTemporalEngine(fps=15, window_sec=30, consec_closed_sec_critical=1.5)
        for _ in range(30):
            eng.update(eye_closed_prob=0.05, yawn_prob=0.05)
        last_state = None
        for _ in range(23):
            last_state = eng.update(eye_closed_prob=0.95, yawn_prob=0.05)
        self.assertEqual(last_state.level, "ALERT_LEVEL_2_CRITICAL")
        self.assertGreaterEqual(last_state.consec_closed_sec, 1.5)

    def test_temporal_engine_yawn_triggers_warning(self):
        """Ngáp kéo dài >= 4.0s trong cửa sổ 30s phải kích hoạt ALERT_LEVEL_1_WARNING."""
        eng = PERCLOSTemporalEngine(fps=15, window_sec=30, yawn_sec_warning=4.0)
        last_state = None
        for _ in range(60):  # 4.0 giây
            last_state = eng.update(eye_closed_prob=0.05, yawn_prob=0.90)
        self.assertEqual(last_state.level, "ALERT_LEVEL_1_WARNING")

    def test_ring_buffer_dump_mp4_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            rb = EventRingBuffer(max_frames=20, fps=15, events_dir=tmp, cooldown_sec=0.0)
            for i in range(15):
                frame = np.full((120, 160, 3), i * 15, dtype=np.uint8)
                rb.push(frame)
            prefix = rb.trigger_dump({"level": "ALERT_LEVEL_2_CRITICAL", "reason": "unit_test"}, async_write=False)
            self.assertIsNotNone(prefix)
            self.assertTrue(Path(f"{prefix}.jpg").exists())
            self.assertTrue(Path(f"{prefix}.mp4").exists())
            meta = json.loads(Path(f"{prefix}.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["num_frames"], 15)

    def test_yunet_face_stage_initialization(self):
        yunet = REPO / "models" / "face_detection_yunet_2023mar.onnx"
        if not yunet.exists():
            self.skipTest("YuNet ONNX chưa có trong models/")
        fs = FaceStage(str(yunet))
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertIsNone(fs.process(blank))

    def test_onnx_core_engine_real_model(self):
        onnx_path = REPO / "models" / "dms_multitask_static.onnx"
        if not onnx_path.exists():
            self.skipTest("dms_multitask_static.onnx chưa có trong models/")
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime chưa cài trên môi trường local này")

        engine = DMSCoreEngine(str(onnx_path), prefer_cuda=False)
        dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
        pred = engine.predict(dummy)
        self.assertGreaterEqual(pred.eye_closed_prob, 0.0)
        self.assertLessEqual(pred.eye_closed_prob, 1.0)
        self.assertGreaterEqual(pred.yawn_prob, 0.0)
        self.assertLessEqual(pred.yawn_prob, 1.0)
        self.assertGreaterEqual(pred.drowsy_prob, 0.0)
        self.assertLessEqual(pred.drowsy_prob, 1.0)

        # Kiểm tra HUD rendering không lỗi
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        eng = PERCLOSTemporalEngine(fps=15, window_sec=30)
        st = eng.update(pred.eye_closed_prob, pred.yawn_prob, pred.pitch)
        vis = AlertManager.draw_hud(frame, None, pred, st, fps=25.0, latency_ms=8.5)
        self.assertEqual(vis.shape, frame.shape)

    def test_onnx_distraction_engine_real_model(self):
        onnx_path = REPO / "models" / "dms_distraction_static.onnx"
        labels_path = REPO / "models" / "distraction_labels.json"
        if not onnx_path.exists():
            self.skipTest("dms_distraction_static.onnx chưa có trong models/")
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime chưa cài trên môi trường local này")

        engine = DistractionEngine(str(onnx_path), labels_json=str(labels_path), prefer_cuda=False)
        self.assertEqual(len(engine.classes), 10)
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pred = engine.predict(dummy_frame)
        self.assertGreaterEqual(pred.class_index, 0)
        self.assertLess(pred.class_index, 10)
        self.assertGreaterEqual(pred.confidence, 0.0)
        self.assertLessEqual(pred.confidence, 1.0)

    def test_head_pose_estimation_from_5_landmarks(self):
        # Neutral upright face: eyes at y=100, nose at y=155, mouth at y=200 -> pitch ~ 0, yaw ~ 0, roll ~ 0
        neutral = np.array([
            [170.0, 100.0],  # right eye
            [230.0, 100.0],  # left eye
            [200.0, 155.0],  # nose tip
            [180.0, 200.0],  # right mouth
            [220.0, 200.0],  # left mouth
        ], dtype=np.float32)
        yaw, pitch, roll = estimate_head_pose_from_landmarks(neutral)
        self.assertAlmostEqual(yaw, 0.0, delta=2.0)
        self.assertAlmostEqual(pitch, 0.0, delta=2.0)
        self.assertAlmostEqual(roll, 0.0, delta=1.0)

        # Head drop (nodding down): nose moves down toward mouth (y=185) -> pitch <= -25 deg
        nod_down = neutral.copy()
        nod_down[2, 1] = 185.0
        _, pitch_down, _ = estimate_head_pose_from_landmarks(nod_down)
        self.assertLessEqual(pitch_down, -25.0)


if __name__ == "__main__":
    unittest.main()
