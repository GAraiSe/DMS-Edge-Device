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
from dms.stm32_bridge import (
    AI_RESULT,
    MCU_STATUS,
    FrameParser,
    MockSTM32Worker,
    crc16,
    decode_ai,
    decode_status,
    encode_ai,
    encode_status,
    temporal_to_stm32_payload,
)
from dms.temporal_engine import PERCLOSTemporalEngine, is_frame_occluded


class TestDMSPipeline(unittest.TestCase):
    def test_load_config(self):
        cfg_path = REPO / "configs" / "dms_config.yaml"
        cfg = load_config(str(cfg_path))
        self.assertEqual(cfg.img_size, 112)
        self.assertEqual(cfg.target_fps, 15)
        self.assertAlmostEqual(cfg.perclos_warning_threshold, 0.15)
        self.assertAlmostEqual(cfg.perclos_critical_threshold, 0.20)
        self.assertAlmostEqual(cfg.consec_closed_sec_critical, 1.5)
        self.assertAlmostEqual(cfg.eye_closed_prob_threshold, 0.45)
        self.assertAlmostEqual(cfg.yawn_prob_threshold, 0.50)
        self.assertAlmostEqual(cfg.distraction_conf_threshold, 0.40)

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
            snap = rb.capture_image(frame, {"level": "ALERT_LEVEL_1_WARNING", "reason": "yawn"}, force=True)
            self.assertIsNotNone(snap)
            self.assertTrue(Path(f"{snap}.jpg").exists())
            self.assertTrue(Path(f"{snap}.json").exists())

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

    def test_stm32_wire_vectors_and_mock_worker(self):
        # Verify exact CRC-16/CCITT-FALSE check value
        self.assertEqual(crc16(b"123456789"), 0x29B1)

        # Verify exact wire test vectors shared with STM32 Blue Pill firmware (docs/jetson_dms.md)
        expected_ai = bytes.fromhex(
            "a5 5a 01 10 69 13 69 00 00 00 05 02 01 b4 00 40 01 1e fb 08 02 82 00 0c 00 82 d2"
        )
        pkt_ai = encode_ai(
            105,
            {
                "state": "DROWSY",
                "level": 2,
                "face_valid": True,
                "ear": 0.18,
                "mar": 0.32,
                "pitch": -12.5,
                "yaw": 5.2,
                "roll": 1.3,
                "delta_x": 12,
            },
        )
        self.assertEqual(pkt_ai, expected_ai)
        frames = FrameParser().feed(pkt_ai)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0][0], AI_RESULT)
        seq, decoded_ai = decode_ai(frames[0][2])
        self.assertEqual(seq, 105)
        self.assertEqual(decoded_ai["state"], "DROWSY")
        self.assertEqual(decoded_ai["level"], 2)

        expected_ack = bytes.fromhex(
            "a5 5a 01 11 69 0a 69 00 00 00 01 01 01 5b 01 00 8e 42"
        )
        pkt_ack = encode_status(105, 1, 1, 1, 91, 1, 0)
        self.assertEqual(pkt_ack, expected_ack)
        ack_frames = FrameParser().feed(pkt_ack)
        self.assertEqual(ack_frames[0][0], MCU_STATUS)
        st = decode_status(ack_frames[0][1], ack_frames[0][2])
        self.assertTrue(st["ack"] and st["led"] and st["buzzer"])
        self.assertEqual(st["servo_angle"], 91)

        # Verify MockSTM32Worker roundtrip from temporal state
        mock = MockSTM32Worker()
        msg = temporal_to_stm32_payload(
            sequence=10,
            temporal_level="ALERT_LEVEL_2_CRITICAL",
            temporal_reason="Nham mat lien tuc 2.0s",
            consec_closed_sec=2.0,
            face_valid=True,
            ear=0.14,
            mar=0.22,
            pitch=-10.0,
            yaw=2.0,
            roll=0.5,
            delta_x=-30,
        )
        mock.submit(msg)
        snap = mock.snapshot()
        self.assertTrue(snap["connected"] and snap["led"] and snap["buzzer"])
        # DMS-04: Servo angle phải khớp công thức DMS_Node.ino: constrain(90 + int(dx / 8), 45, 135)
        self.assertEqual(snap["servo_angle"], 90 + int(-30 / 8))

    def test_temporal_engine_camera_occlusion_and_no_face(self):
        """DMS-01: Che ống kính hoặc mất khuôn mặt liên tục phải kích hoạt cảnh báo thay vì NORMAL."""
        dark_frame = np.full((120, 160, 3), 12, dtype=np.uint8)
        self.assertTrue(is_frame_occluded(dark_frame))

        eng = PERCLOSTemporalEngine(fps=15, no_face_sec_warning=5.0, no_face_sec_critical=10.0)
        st = None
        for _ in range(75):  # 5.0s @ 15 FPS
            st = eng.update_no_face(is_occluded=True)
        self.assertEqual(st.level, "ALERT_LEVEL_2_CRITICAL")
        self.assertIn("che khuat", st.reason.lower())

        eng.reset()
        for _ in range(75):
            st = eng.update_no_face(is_occluded=False)
        self.assertEqual(st.level, "ALERT_LEVEL_1_WARNING")
        for _ in range(75):
            st = eng.update_no_face(is_occluded=False)
        self.assertEqual(st.level, "ALERT_LEVEL_2_CRITICAL")

    def test_temporal_engine_yaw_and_drowsy_fusion(self):
        """DMS-02 & DMS-06: Cảnh báo quay đầu (yaw) và tích hợp đầu ra drowsy_prob."""
        eng = PERCLOSTemporalEngine(
            fps=15,
            yaw_distraction_deg=35.0,
            yaw_distraction_sec_warning=3.0,
            yaw_distraction_sec_critical=5.0,
        )
        st = None
        for _ in range(45):  # 3.0s quay đầu 45 độ
            st = eng.update(eye_closed_prob=0.05, yawn_prob=0.05, yaw_deg=45.0)
        self.assertEqual(st.level, "ALERT_LEVEL_1_WARNING")
        for _ in range(30):  # tổng 5.0s
            st = eng.update(eye_closed_prob=0.05, yawn_prob=0.05, yaw_deg=45.0)
        self.assertEqual(st.level, "ALERT_LEVEL_2_CRITICAL")

        eng.reset()
        for _ in range(38):  # ~2.53s @ 15 FPS
            st = eng.update(eye_closed_prob=0.1, yawn_prob=0.1, drowsy_prob=0.85)
        self.assertEqual(st.level, "ALERT_LEVEL_1_WARNING")
        self.assertIn("buon ngu", st.reason.lower())

    def test_ring_buffer_storage_quota_fifo(self):
        """DMS-03: Tự động xoay vòng xóa file cũ nhất khi vượt ngưỡng dung lượng đĩa."""
        with tempfile.TemporaryDirectory() as tmp:
            rb = EventRingBuffer(max_frames=10, fps=15, events_dir=tmp, cooldown_sec=0.0, max_storage_mb=0.01)
            noisy = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
            for i in range(6):
                rb.capture_image(noisy, {"idx": i}, force=True)
            total_bytes = sum(p.stat().st_size for p in Path(tmp).iterdir() if p.is_file())
            self.assertLessEqual(total_bytes, rb.max_storage_bytes)
            rb.wait_pending()

    def test_inference_has_no_torch_dependency(self):
        """DMS-07: inference.py không được import PyTorch để tiết kiệm ~2GB RAM trên Jetson."""
        src_text = (REPO / "src" / "dms" / "inference.py").read_text(encoding="utf-8")
        self.assertNotIn("import torch", src_text)
        self.assertIn("class _CudaRuntime", src_text)
        self.assertIn("TensorrtExecutionProvider", src_text)

    def test_cp2_gaze_face_id_and_safety_score(self):
        """CP-2/CP-3 (DMS-08 & DMS-09): Eye Gaze, Driver Face ID enroll/identify và Safety Score."""
        from dms.driver_analytics import DriverFaceID, DriverSafetyScorer, EyeGazeEstimator

        face_img = np.full((112, 112, 3), 220, dtype=np.uint8)
        face_img[34:46, 22:28] = 15  # đồng tử mắt phải lệch trái
        face_img[34:46, 62:68] = 15  # đồng tử mắt trái lệch trái
        gaze = EyeGazeEstimator().estimate(face_img)
        self.assertEqual(gaze.direction, "LEFT")
        self.assertTrue(gaze.looking_away)

        with tempfile.TemporaryDirectory() as tmp:
            fid = DriverFaceID(db_path=str(Path(tmp) / "drivers.json"))
            sample = np.random.RandomState(42).randint(0, 255, (112, 112, 3), dtype=np.uint8)
            fid.enroll("drv_01", "Nguyen Van A", sample)
            match = fid.identify(sample)
            self.assertTrue(match.verified)
            self.assertEqual(match.driver_id, "drv_01")
            self.assertGreaterEqual(match.similarity, 0.99)

        scorer = DriverSafetyScorer(penalty_cooldown_sec=5.0)
        scorer.record("ALERT_LEVEL_2_CRITICAL", "Camera bi che khuat", now=10.0)
        scorer.record("ALERT_LEVEL_2_CRITICAL", "Camera bi che khuat", now=12.0)
        scorer.record("ALERT_LEVEL_1_WARNING", "Ngap nhieu", now=10.0)
        snap = scorer.snapshot()
        self.assertEqual(snap["score"], 88)
        self.assertEqual(snap["occlusion_count"], 1)
        self.assertEqual(snap["warning_count"], 1)

    def test_high_bugfixes_events_quota_and_auth_cors(self):
        """Verify High-severity PC/Linux fixes: ms timestamps, dms_capture listing, stem FIFO, CORS/Auth."""
        import http.client
        import threading
        from types import SimpleNamespace
        from dms.web_server import DMSWebController, create_http_server

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1 & 2: Both dms_event_* (with ms) and dms_capture_* must appear and parse cleanly
            ev1 = tmp_path / "dms_event_20261218_201500_123"
            ev1.with_suffix(".json").write_text(json.dumps({"level": "ALERT_LEVEL_2_CRITICAL", "reason": "PERCLOS cao"}), encoding="utf-8")
            ev1.with_suffix(".jpg").write_bytes(b"\xff\xd8\xff")
            ev2 = tmp_path / "dms_capture_20261218_201605_456"
            ev2.with_suffix(".json").write_text(json.dumps({"level": "ALERT_LEVEL_1_WARNING", "reason": "Ngap nhieu"}), encoding="utf-8")
            ev2.with_suffix(".jpg").write_bytes(b"\xff\xd8\xff")

            fake_ctrl = SimpleNamespace(
                events_dir=tmp_path,
                get_state=lambda: {"level": "NORMAL"},
                list_events=lambda limit=24: DMSWebController.list_events(fake_ctrl, limit=limit),
                _parse_event_timestamp=DMSWebController._parse_event_timestamp,
                safety_scorer=SimpleNamespace(snapshot=lambda: {"score": 100}),
            )
            items = fake_ctrl.list_events()
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["id"], "dms_capture_20261218_201605_456")
            self.assertEqual(items[0]["time"], "18/12/2026 20:16:05")
            self.assertEqual(items[1]["id"], "dms_event_20261218_201500_123")
            self.assertEqual(items[1]["time"], "18/12/2026 20:15:00")

            # 3: CORS OPTIONS preflight & Bearer/query token Auth
            server = create_http_server(fake_ctrl, REPO / "web", host="127.0.0.1", port=0, api_token="sec123")
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                conn.request("OPTIONS", "/api/control")
                r_opt = conn.getresponse()
                r_opt.read()
                self.assertEqual(r_opt.status, 204)
                self.assertIn("Authorization", r_opt.getheader("Access-Control-Allow-Headers", ""))

                conn.request("GET", "/api/state")
                r_401 = conn.getresponse()
                r_401.read()
                self.assertEqual(r_401.status, 401)

                conn.request("GET", "/api/state", headers={"Authorization": "Bearer sec123"})
                r_200 = conn.getresponse()
                r_200.read()
                self.assertEqual(r_200.status, 200)

                conn.request("GET", "/events/dms_capture_20261218_201605_456.jpg")
                r_ev_401 = conn.getresponse()
                r_ev_401.read()
                self.assertEqual(r_ev_401.status, 401)

                conn.request("GET", "/events/dms_capture_20261218_201605_456.jpg?token=sec123")
                r_ev_200 = conn.getresponse()
                r_ev_200.read()
                self.assertEqual(r_ev_200.status, 200)
                conn.close()
            finally:
                server.shutdown()
                server.server_close()

            # 4: FIFO quota must delete entire event stem atomically (no orphan .json)
            with tempfile.TemporaryDirectory() as qdir:
                rb = EventRingBuffer(max_frames=10, fps=15, events_dir=qdir, cooldown_sec=0.0, max_storage_mb=0.01)
                noisy = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
                for i in range(6):
                    rb.capture_image(noisy, {"idx": i}, force=True)
                qp = Path(qdir)
                jsons = {p.stem for p in qp.glob("*.json")}
                jpgs = {p.stem for p in qp.glob("*.jpg")}
                self.assertEqual(jsons, jpgs, "Orphan .json or .jpg detected after FIFO quota")
                rb.wait_pending()


if __name__ == "__main__":
    unittest.main()
