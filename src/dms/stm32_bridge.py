"""Bidirectional UART v1 bridge between DMS AI (PC/Jetson) and STM32 Blue Pill (F103C8).

Wire format (115200 8N1, little-endian):
  A5 5A | version=0x01 | type | seq8 | length | payload | crc16_ccitt_false_le
- Type 0x10 (AI -> STM32, 19 bytes): <IBBBHHhhhh
  (sequence, state, level, flags, ear*1000, mar*1000, pitch*100, yaw*100, roll*100, delta_x)
- Type 0x11 (STM32 -> AI, 10 bytes): <IBBBBBB
  (sequence, ack, led, buzzer, servo_angle, oled_status, error_code)
"""

import logging
import math
import queue
import struct
import threading
import time
from typing import Dict, Optional, Tuple

LOG = logging.getLogger("dms.stm32")

MAGIC = b"\xa5\x5a"
VERSION = 1
MAX_PAYLOAD = 32
FRAME_GAP_SECONDS = 0.250

AI_RESULT = 0x10
MCU_STATUS = 0x11
AI_FORMAT = struct.Struct("<IBBBHHhhhh")
STATUS_FORMAT = struct.Struct("<IBBBBBB")

STATE_NAMES = ("UNKNOWN", "NORMAL", "BLINKING", "YAWN", "DISTRACTED", "DROWSY", "SOS")
STATE_IDS = {name: idx for idx, name in enumerate(STATE_NAMES)}
UNKNOWN_U16 = 65535
UNKNOWN_I16 = 32767
ACK, NACK, NOTICE = 1, 0, 2

HEARTBEAT_S = 0.5
ACK_TIMEOUT_S = 0.3
MCU_TIMEOUT_S = 1.5
SAMPLE_MAX_AGE_S = 1.5
MAX_RETRIES = 2


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE: poly 0x1021, init 0xffff, no reflection, xorout 0."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ (0x1021 if crc & 0x8000 else 0)) & 0xFFFF
    return crc


def encode_frame(kind: int, sequence8: int, payload: bytes = b"") -> bytes:
    if not 0 <= kind <= 255 or not 0 <= sequence8 <= 255:
        raise ValueError("type and sequence must fit in one byte")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload too long")
    body = bytes((VERSION, kind, sequence8, len(payload))) + payload
    return MAGIC + body + struct.pack("<H", crc16(body))


class FrameParser:
    def __init__(self) -> None:
        self.buffer = bytearray()
        self.last_data_time: Optional[float] = None

    def feed(self, data: bytes, now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        if self.buffer and self.last_data_time is not None and (now - self.last_data_time) >= FRAME_GAP_SECONDS:
            self.buffer.clear()
        if data:
            self.last_data_time = now
        self.buffer.extend(data)
        frames = []
        while True:
            start = self.buffer.find(MAGIC)
            if start < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer.endswith(MAGIC[:1]) else b""
                break
            del self.buffer[:start]
            if len(self.buffer) < 6:
                break
            version, kind, seq8, length = self.buffer[2:6]
            if version != VERSION or length > MAX_PAYLOAD:
                del self.buffer[:2]
                continue
            frame_len = 6 + length + 2
            if len(self.buffer) < frame_len:
                break
            body = bytes(self.buffer[2 : 6 + length])
            expected_crc = struct.unpack_from("<H", self.buffer, 6 + length)[0]
            if crc16(body) != expected_crc:
                del self.buffer[:2]
                continue
            payload = bytes(self.buffer[6 : 6 + length])
            del self.buffer[:frame_len]
            frames.append((kind, seq8, payload))
        return frames


def _fixed(value, scale: float, minimum: int, maximum: int, missing: int) -> int:
    if value is None:
        return missing
    val = float(value)
    if not math.isfinite(val):
        raise ValueError("non-finite measurement")
    scaled = round(val * scale)
    if not minimum <= scaled <= maximum:
        scaled = max(minimum, min(maximum, scaled))
    return int(scaled)


def encode_ai(sequence: int, ai: Dict) -> bytes:
    state = STATE_IDS[ai["state"]]
    level = int(ai["level"])
    if not 0 <= level <= 3:
        raise ValueError("invalid warning level")
    valid = bool(ai.get("face_valid", False))
    if not valid and (state != 0 or level != 0):
        raise ValueError("invalid face requires UNKNOWN state and level 0")
    data = AI_FORMAT.pack(
        sequence & 0xFFFFFFFF,
        state,
        level,
        int(valid),
        _fixed(ai.get("ear") if valid else None, 1000, 0, 65534, UNKNOWN_U16),
        _fixed(ai.get("mar") if valid else None, 1000, 0, 65534, UNKNOWN_U16),
        _fixed(ai.get("pitch") if valid else None, 100, -32768, 32766, UNKNOWN_I16),
        _fixed(ai.get("yaw") if valid else None, 100, -32768, 32766, UNKNOWN_I16),
        _fixed(ai.get("roll") if valid else None, 100, -32768, 32766, UNKNOWN_I16),
        _fixed(ai.get("delta_x") if valid else None, 1, -32768, 32766, UNKNOWN_I16),
    )
    return encode_frame(AI_RESULT, sequence & 0xFF, data)


def decode_ai(payload: bytes) -> Tuple[int, Dict]:
    seq, state, level, flags, ear, mar, pitch, yaw, roll, dx = AI_FORMAT.unpack(payload)
    if state >= len(STATE_NAMES) or level > 3 or (flags & ~1) or (not flags and (state or level)):
        raise ValueError("invalid AI fields")

    def _val(n, missing, scale):
        return None if n == missing else n / scale

    return seq, {
        "state": STATE_NAMES[state],
        "level": level,
        "face_valid": bool(flags),
        "ear": _val(ear, UNKNOWN_U16, 1000.0),
        "mar": _val(mar, UNKNOWN_U16, 1000.0),
        "pitch": _val(pitch, UNKNOWN_I16, 100.0),
        "yaw": _val(yaw, UNKNOWN_I16, 100.0),
        "roll": _val(roll, UNKNOWN_I16, 100.0),
        "delta_x": _val(dx, UNKNOWN_I16, 1.0),
    }


def encode_status(sequence: int, ack: int, led: int, buzzer: int, angle: int, oled: int, error: int) -> bytes:
    payload = STATUS_FORMAT.pack(sequence & 0xFFFFFFFF, ack, led, buzzer, angle, oled, error)
    return encode_frame(MCU_STATUS, sequence & 0xFF, payload)


def decode_status(header_seq8: int, payload: bytes) -> Dict:
    if len(payload) != STATUS_FORMAT.size:
        raise ValueError("invalid MCU status length")
    seq, ack, led, buzzer, angle, oled, error = STATUS_FORMAT.unpack(payload)
    if header_seq8 != (seq & 0xFF) or ack not in (ACK, NACK, NOTICE) or led > 1 or buzzer > 1 or angle > 180 or oled > 2:
        raise ValueError("invalid MCU status")
    return {
        "sequence": seq,
        "ack": None if ack == NOTICE else (ack == ACK),
        "led": bool(led),
        "buzzer": bool(buzzer),
        "servo_angle": angle,
        "oled_status": ("unknown", "i2c_ack", "missing")[oled],
        "error_code": error,
        "physically_verified": False,
    }


def unknown_status() -> Dict:
    return {
        "connected": False,
        "ack": None,
        "led": None,
        "buzzer": None,
        "servo_angle": None,
        "oled_status": "unknown",
        "error_code": None,
        "physically_verified": False,
    }


def temporal_to_stm32_payload(
    sequence: int,
    temporal_level: str,
    temporal_reason: str,
    consec_closed_sec: float,
    face_valid: bool,
    ear: Optional[float] = None,
    mar: Optional[float] = None,
    pitch: Optional[float] = None,
    yaw: Optional[float] = None,
    roll: Optional[float] = None,
    delta_x: Optional[int] = None,
    sos_closed_sec: float = 5.0,
) -> Dict:
    """Convert PERCLOSTemporalEngine state to STM32 wire v1 AI payload dict."""
    if not face_valid:
        return {
            "sequence": sequence,
            "state": "UNKNOWN",
            "level": 0,
            "face_valid": False,
            "ear": None,
            "mar": None,
            "pitch": None,
            "yaw": None,
            "roll": None,
            "delta_x": None,
        }

    reason_low = temporal_reason.lower()
    if consec_closed_sec >= sos_closed_sec:
        state, level = "SOS", 3
    elif temporal_level == "ALERT_LEVEL_2_CRITICAL":
        state, level = "DROWSY", 2
    elif temporal_level == "ALERT_LEVEL_1_WARNING":
        if "ngap" in reason_low or "yawn" in reason_low:
            state, level = "YAWN", 1
        elif "mat tap trung" in reason_low or "distract" in reason_low or "quay" in reason_low:
            state, level = "DISTRACTED", 1
        else:
            state, level = "DROWSY", 1
    elif consec_closed_sec > 0.0:
        state, level = "BLINKING", 0
    else:
        state, level = "NORMAL", 0

    return {
        "sequence": sequence,
        "state": state,
        "level": level,
        "face_valid": True,
        "ear": ear,
        "mar": mar,
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll,
        "delta_x": delta_x,
    }


class STM32UartWorker:
    """Non-blocking background UART worker with bounded 1-sample mailbox, ACK, retry, and auto-reconnect."""

    def __init__(self, port: str, baudrate: int = 115200):
        self.port = port
        self.baudrate = int(baudrate)
        self.mailbox: "queue.Queue[Tuple[float, Dict]]" = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.status: Dict = unknown_status()
        self.received_at: float = 0.0
        self.thread = threading.Thread(target=self._run, name="dms-stm32-uart", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def submit(self, ai: Dict) -> None:
        item = (time.monotonic(), dict(ai))
        try:
            self.mailbox.put_nowait(item)
        except queue.Full:
            try:
                self.mailbox.get_nowait()
            except queue.Empty:
                pass
            try:
                self.mailbox.put_nowait(item)
            except queue.Full:
                pass

    def snapshot(self) -> Dict:
        with self.lock:
            if not self.received_at or (time.monotonic() - self.received_at) >= MCU_TIMEOUT_S:
                return unknown_status()
            return dict(self.status)

    def _set_status(self, value: Dict, received: bool = False) -> None:
        with self.lock:
            self.status = value
            self.received_at = time.monotonic() if received else 0.0

    def _run(self) -> None:
        try:
            import serial
        except ImportError:
            LOG.error("Cần cài pyserial (pip install pyserial) để kết nối UART STM32.")
            return

        while not self.stop_event.is_set():
            try:
                with serial.Serial(self.port, self.baudrate, timeout=0, write_timeout=0.1) as sp:
                    LOG.info("Đã mở UART STM32 tại %s (%d baud)", self.port, self.baudrate)
                    parser = FrameParser()
                    pending = None
                    current = None
                    sent_at = 0.0
                    next_send = 0.0
                    while not self.stop_event.is_set():
                        now = time.monotonic()
                        try:
                            while True:
                                current = self.mailbox.get_nowait()
                        except queue.Empty:
                            pass

                        for kind, hdr_seq, payload in parser.feed(sp.read(256)):
                            if kind != MCU_STATUS:
                                continue
                            try:
                                st = decode_status(hdr_seq, payload)
                            except (ValueError, TypeError):
                                continue
                            ack = st["ack"]
                            if ack is not None:
                                if pending is None or st["sequence"] != pending[0]:
                                    continue
                                pending = None
                            st["connected"] = True
                            self._set_status(st, received=True)

                        if self.received_at and (now - self.received_at) >= MCU_TIMEOUT_S:
                            self._set_status(unknown_status())

                        if pending and (now - sent_at) >= ACK_TIMEOUT_S:
                            seq, pkt, retries = pending
                            if retries >= MAX_RETRIES:
                                pending = None
                                self._set_status(unknown_status())
                            else:
                                if sp.write(pkt) != len(pkt):
                                    raise OSError("UART short write")
                                pending = (seq, pkt, retries + 1)
                                sent_at = now

                        if pending is None and current and now >= next_send and (now - current[0]) < SAMPLE_MAX_AGE_S:
                            seq = current[1]["sequence"]
                            try:
                                pkt = encode_ai(seq, current[1])
                            except (ValueError, KeyError, OverflowError):
                                current = None
                                continue
                            if sp.write(pkt) != len(pkt):
                                raise OSError("UART short write")
                            pending = (seq, pkt, 0)
                            sent_at = now
                            next_send = now + HEARTBEAT_S

                        self.stop_event.wait(0.02)
            except (Exception,) as exc:
                LOG.warning("UART STM32 mất kết nối (%s): %s", self.port, type(exc).__name__)
                self._set_status(unknown_status())
                self.stop_event.wait(1.0)

    def close(self) -> None:
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=1.5)


class MockSTM32Worker:
    """In-memory STM32 Blue Pill simulator for testing the full UART protocol without hardware."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._servo_angle = 90
        self._status: Dict = {
            "connected": True,
            "mock": True,
            "ack": True,
            "led": False,
            "buzzer": False,
            "servo_angle": 90,
            "oled_status": "i2c_ack",
            "error_code": 0,
            "physically_verified": False,
        }

    def start(self) -> None:
        pass

    def submit(self, ai: Dict) -> None:
        # Exercise full encode -> parse -> decode wire roundtrip so bugs surface even in mock mode
        pkt = encode_ai(ai["sequence"], ai)
        frames = FrameParser().feed(pkt)
        if not frames:
            return
        _, _, payload = frames[0]
        seq, decoded = decode_ai(payload)
        level = decoded["level"]
        dx = decoded["delta_x"] or 0
        with self._lock:
            # Khớp công thức constrain(90 + dx / 8, 45, 135) của DMS_Node.ino (DMS-04)
            self._servo_angle = int(max(45, min(135, 90 + int(dx / 8))))
            self._status = {
                "sequence": seq,
                "connected": True,
                "mock": True,
                "ack": True,
                "led": level >= 1,
                "buzzer": level >= 2,
                "servo_angle": self._servo_angle,
                "oled_status": "i2c_ack",
                "error_code": 0,
                "physically_verified": False,
            }

    def snapshot(self) -> Dict:
        with self._lock:
            return dict(self._status)

    def close(self) -> None:
        pass
