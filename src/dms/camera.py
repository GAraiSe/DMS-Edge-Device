"""Low-latency camera & video source reader for Jetson (USB/V4L2, CSI GStreamer, Video file)."""

import sys
import threading
import time
from typing import Optional, Tuple, Union
import cv2
import numpy as np


def build_csi_gstreamer_pipeline(
    sensor_id: int = 0,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    flip_method: int = 0,
) -> str:
    """Build hardware-accelerated GStreamer pipeline for Jetson CSI camera (IMX219/IMX477)."""
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, "
        f"format=(string)NV12, framerate=(fraction){fps}/1 ! "
        f"nvvidconv flip-method={flip_method} ! "
        f"video/x-raw, width=(int){width}, height=(int){height}, format=(string)BGRx ! "
        f"videoconvert ! video/x-raw, format=(string)BGR ! "
        f"appsink max-buffers=1 drop=true sync=false"
    )


class LatestFrameCamera:
    """Threaded camera reader that always returns the latest frame (drops stale buffered frames).

    For video files (offline replay), reads sequentially without dropping frames so replay is deterministic.
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        use_csi: bool = False,
        flip_method: int = 0,
    ):
        src = int(source) if isinstance(source, str) and source.isdigit() else source
        self.is_live = isinstance(src, int) or use_csi or str(src).startswith(("rtsp://", "http://", "https://"))
        if use_csi:
            sensor_id = int(src) if isinstance(src, int) else 0
            pipeline = build_csi_gstreamer_pipeline(sensor_id, width, height, fps, flip_method)
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        else:
            if isinstance(src, int) and sys.platform == "win32":
                self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap.release()
                    self.cap = cv2.VideoCapture(src)
            else:
                self.cap = cv2.VideoCapture(src)
            if self.is_live:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_FPS, fps)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Không mở được nguồn camera/video: {source} (use_csi={use_csi})")

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or float(fps)

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._running = False
        self._thread: Optional[threading.Thread] = None

        if self.is_live:
            self._running = True
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def _reader_loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = time.time()

    def read(self, timeout_sec: float = 2.0) -> Tuple[bool, Optional[np.ndarray], float]:
        if not self.is_live:
            ok, frame = self.cap.read()
            return ok, frame, time.time()

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            with self._lock:
                if self._latest_frame is not None:
                    frame = self._latest_frame
                    ts = self._latest_ts
                    self._latest_frame = None
                    return True, frame, ts
            time.sleep(0.002)
        return False, None, time.time()

    def release(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.cap.release()
