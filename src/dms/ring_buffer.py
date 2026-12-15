"""Event-triggered compressed JPEG Ring Buffer (avoids continuous CPU video encoding on Jetson)."""

from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import threading
import time
import cv2
import numpy as np


class EventRingBuffer:
    """Stores the last N frames as JPEG bytes in RAM and writes MP4 + JSON asynchronously on alert."""

    def __init__(
        self,
        max_frames: int = 150,
        fps: int = 15,
        events_dir: str = "./events",
        jpeg_quality: int = 80,
        cooldown_sec: float = 10.0,
    ):
        self.max_frames = max(10, int(max_frames))
        self.fps = max(1, int(fps))
        self.events_dir = Path(events_dir)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.jpeg_quality = int(jpeg_quality)
        self.cooldown_sec = float(cooldown_sec)

        self._buffer: deque = deque(maxlen=self.max_frames)
        self._lock = threading.Lock()
        self._last_dump_ts: float = 0.0
        self._active_threads: List[threading.Thread] = []

    def push(self, frame_bgr: np.ndarray) -> None:
        ok, enc = cv2.imencode(
            ".jpg",
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return
        with self._lock:
            self._buffer.append(enc.tobytes())

    def trigger_dump(
        self,
        metadata: Dict[str, Any],
        force: bool = False,
        async_write: bool = True,
    ) -> Optional[Path]:
        now = time.time()
        if not force and (now - self._last_dump_ts) < self.cooldown_sec:
            return None

        with self._lock:
            if not self._buffer:
                return None
            frames_snapshot = list(self._buffer)

        self._last_dump_ts = now
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        event_prefix = self.events_dir / f"dms_event_{stamp}"

        if async_write:
            t = threading.Thread(
                target=self._write_event,
                args=(event_prefix, frames_snapshot, dict(metadata)),
                daemon=True,
            )
            t.start()
            self._active_threads.append(t)
        else:
            self._write_event(event_prefix, frames_snapshot, dict(metadata))
        return event_prefix

    def _write_event(
        self,
        event_prefix: Path,
        jpeg_frames: List[bytes],
        metadata: Dict[str, Any],
    ) -> None:
        first = cv2.imdecode(np.frombuffer(jpeg_frames[0], dtype=np.uint8), cv2.IMREAD_COLOR)
        if first is None:
            return
        h, w = first.shape[:2]

        # Lưu ảnh chụp thời điểm cảnh báo (frame mới nhất)
        last_img = cv2.imdecode(np.frombuffer(jpeg_frames[-1], dtype=np.uint8), cv2.IMREAD_COLOR)
        if last_img is not None:
            cv2.imwrite(f"{event_prefix}.jpg", last_img)

        # Xuất video MP4 từ Ring Buffer
        mp4_path = f"{event_prefix}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(mp4_path, fourcc, float(self.fps), (w, h))
        for raw in jpeg_frames:
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                if img.shape[0] != h or img.shape[1] != w:
                    img = cv2.resize(img, (w, h))
                writer.write(img)
        writer.release()

        metadata["num_frames"] = len(jpeg_frames)
        metadata["clip_path"] = mp4_path
        with open(f"{event_prefix}.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def wait_pending(self, timeout_sec: float = 5.0) -> None:
        for t in self._active_threads:
            t.join(timeout=timeout_sec)
        self._active_threads.clear()
