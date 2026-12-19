"""Event-triggered compressed JPEG Ring Buffer with FIFO disk quota and bounded worker pool."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import sys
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
        max_storage_mb: float = 500.0,
    ):
        self.max_frames = max(10, int(max_frames))
        self.fps = max(1, int(fps))
        self.events_dir = Path(events_dir)
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.jpeg_quality = int(jpeg_quality)
        self.cooldown_sec = float(cooldown_sec)
        self.max_storage_bytes = max(1, int(float(max_storage_mb) * 1024 * 1024))

        self._buffer: deque = deque(maxlen=self.max_frames)
        self._lock = threading.Lock()
        self._quota_lock = threading.Lock()
        self._last_dump_ts: float = 0.0
        self._last_snap_ts: float = 0.0
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dms-ringbuf")
        self._pending_futures: List[Future] = []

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

    def _prune_done_futures(self) -> None:
        self._pending_futures = [f for f in self._pending_futures if not f.done()]

    def _enforce_storage_quota(self) -> None:
        """Delete oldest event groups (by stem) when events_dir exceeds max_storage_bytes (DMS-03)."""
        with self._quota_lock:
            groups: Dict[str, List[Path]] = {}
            total = 0
            for p in self.events_dir.iterdir():
                if not p.is_file():
                    continue
                try:
                    total += p.stat().st_size
                except OSError:
                    continue
                groups.setdefault(p.stem, []).append(p)

            if total <= self.max_storage_bytes:
                return

            def _group_mtime(paths: List[Path]) -> float:
                mtimes = []
                for item in paths:
                    try:
                        mtimes.append(item.stat().st_mtime)
                    except OSError:
                        pass
                return min(mtimes) if mtimes else 0.0

            ordered_groups = sorted(groups.values(), key=_group_mtime)
            for grp in ordered_groups:
                if total <= self.max_storage_bytes:
                    break
                for path in grp:
                    try:
                        sz = path.stat().st_size
                        path.unlink()
                        total -= sz
                    except OSError:
                        continue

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
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        event_prefix = self.events_dir / f"dms_event_{stamp}"

        if async_write:
            self._prune_done_futures()
            fut = self._executor.submit(self._write_event, event_prefix, frames_snapshot, dict(metadata))
            self._pending_futures.append(fut)
        else:
            self._write_event(event_prefix, frames_snapshot, dict(metadata))
        return event_prefix

    def capture_image(
        self,
        frame_bgr: np.ndarray,
        metadata: Dict[str, Any],
        cooldown_sec: float = 5.0,
        force: bool = False,
    ) -> Optional[Path]:
        """Capture and save a single event snapshot (.jpg + .json) using Unicode-safe write."""
        now = time.time()
        if not force and (now - self._last_snap_ts) < cooldown_sec:
            return None
        self._last_snap_ts = now
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        prefix = self.events_dir / f"dms_capture_{stamp}"
        ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            return None
        jpg_path = Path(f"{prefix}.jpg")
        jpg_path.write_bytes(enc.tobytes())
        meta = dict(metadata)
        meta["image_path"] = str(jpg_path)
        meta["captured_at"] = datetime.now().isoformat(timespec="seconds")
        Path(f"{prefix}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self._enforce_storage_quota()
        print(f"[EVENT] Đã lưu ảnh sự kiện: {jpg_path}")
        return prefix

    _CACHED_CODEC: Optional[str] = None

    @classmethod
    def _open_video_writer(cls, mp4_path: str, fps: float, size: tuple) -> cv2.VideoWriter:
        if cls._CACHED_CODEC is not None:
            return cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*cls._CACHED_CODEC), float(fps), size)

        # Windows opencv-python không kèm openh264-*.dll nên dùng mp4v để tránh log lỗi libopenh264;
        # Linux/Jetson ưu tiên H.264 (avc1/H264) cho trình duyệt & Android rồi mới fallback mp4v.
        codecs = ("mp4v",) if sys.platform == "win32" else ("avc1", "H264", "mp4v")
        for codec in codecs:
            writer = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*codec), float(fps), size)
            if writer.isOpened():
                cls._CACHED_CODEC = codec
                return writer
            writer.release()
        cls._CACHED_CODEC = "mp4v"
        return cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)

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

        # Lưu ảnh chụp thời điểm cảnh báo (frame mới nhất, hỗ trợ đường dẫn Unicode trên Windows)
        Path(f"{event_prefix}.jpg").write_bytes(jpeg_frames[-1])

        # Xuất video MP4 từ Ring Buffer
        mp4_path = f"{event_prefix}.mp4"
        writer = self._open_video_writer(mp4_path, float(self.fps), (w, h))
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

        self._enforce_storage_quota()

    def wait_pending(self, timeout_sec: float = 5.0) -> None:
        deadline = time.time() + timeout_sec
        for fut in list(self._pending_futures):
            rem = max(0.0, deadline - time.time())
            try:
                fut.result(timeout=rem)
            except Exception:
                pass
        self._pending_futures.clear()
        self._executor.shutdown(wait=False)
