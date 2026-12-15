"""Dual-backend inference engines for Jetson: TensorRT (.engine) & ONNXRuntime (.onnx)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    x = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


@dataclass
class CorePrediction:
    eye_closed_prob: float
    yawn_prob: float
    drowsy_prob: float
    yaw: float
    pitch: float
    roll: float
    backend: str


@dataclass
class DistractionPrediction:
    class_index: int
    class_name: str
    confidence: float
    is_distracted: bool
    backend: str
    probs: Optional[List[float]] = None


class _BaseRunner:
    backend_name: str = "unknown"

    def infer(self, feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        raise NotImplementedError


class _OnnxRunner(_BaseRunner):
    def __init__(self, onnx_path: str, prefer_cuda: bool = True):
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = []
        if prefer_cuda and "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
        self.output_names = [o.name for o in self.session.get_outputs()]
        active = self.session.get_providers()[0]
        self.backend_name = f"ONNXRuntime({active})"

    def infer(self, feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        outs = self.session.run(self.output_names, feeds)
        return dict(zip(self.output_names, outs))


class _TensorRTRunner(_BaseRunner):
    """TensorRT 10.x runner using PyTorch CUDA tensors (no pycuda compilation needed on JetPack 6.2+)."""

    def __init__(self, engine_path: str):
        import tensorrt as trt
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT .engine yêu cầu CUDA GPU (Jetson).")

        self.trt = trt
        self.torch = torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Không nạp được TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.input_names: List[str] = []
        self.output_names: List[str] = []
        self.buffers: Dict[str, "torch.Tensor"] = {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
            buf = torch.empty(shape, dtype=torch_dtype, device="cuda")
            self.buffers[name] = buf
            self.context.set_tensor_address(name, int(buf.data_ptr()))
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self.backend_name = "TensorRT"

    def infer(self, feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        torch = self.torch
        with torch.cuda.stream(self.stream):
            for name in self.input_names:
                arr = np.ascontiguousarray(feeds[name])
                self.buffers[name].copy_(torch.from_numpy(arr), non_blocking=True)
            ok = self.context.execute_async_v3(stream_handle=int(self.stream.cuda_stream))
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed!")
        self.stream.synchronize()
        return {name: self.buffers[name].detach().cpu().numpy() for name in self.output_names}


def _create_runner(model_path: str, prefer_cuda: bool = True) -> _BaseRunner:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy model: {path}")
    suffix = path.suffix.lower()
    if suffix in (".engine", ".trt", ".plan"):
        return _TensorRTRunner(str(path))
    if suffix == ".onnx":
        return _OnnxRunner(str(path), prefer_cuda=prefer_cuda)
    raise ValueError(f"Định dạng model không được hỗ trợ: {suffix} (chỉ hỗ trợ .engine / .onnx)")


class DMSCoreEngine:
    """Multi-task DMS core model (1x3x112x112 -> eye, yawn, drowsy, pose_3d)."""

    def __init__(self, model_path: str, prefer_cuda: bool = True):
        self.runner = _create_runner(model_path, prefer_cuda=prefer_cuda)
        self.backend = self.runner.backend_name

    def predict(self, face_tensor_nchw: np.ndarray) -> CorePrediction:
        outs = self.runner.infer({"face_rgb": face_tensor_nchw})
        eye_p = _softmax(outs["eye_logits"][0])
        yawn_p = _softmax(outs["yawn_logits"][0])
        drowsy_p = _softmax(outs["drowsy_logits"][0])
        pose = outs["pose_3d"][0]
        return CorePrediction(
            eye_closed_prob=float(eye_p[1]),
            yawn_prob=float(yawn_p[1]),
            drowsy_prob=float(drowsy_p[1]),
            yaw=float(pose[0]),
            pitch=float(pose[1]),
            roll=float(pose[2]),
            backend=self.backend,
        )


class DistractionEngine:
    """Optional secondary distraction classifier (1x3x224x224 -> 10 cabin classes)."""

    DEFAULT_CLASSES = [
        "c0_safe_driving",
        "c1_texting_right",
        "c2_talking_phone_right",
        "c3_texting_left",
        "c4_talking_phone_left",
        "c5_operating_radio",
        "c6_drinking",
        "c7_reaching_behind",
        "c8_hair_makeup",
        "c9_talking_passenger",
    ]

    def __init__(
        self,
        model_path: str,
        labels_json: Optional[str] = None,
        img_size: int = 224,
        prefer_cuda: bool = True,
        conf_threshold: float = 0.75,
        ema_alpha: float = 0.55,
    ):
        self.runner = _create_runner(model_path, prefer_cuda=prefer_cuda)
        self.backend = self.runner.backend_name
        self.img_size = int(img_size)
        self.conf_threshold = float(conf_threshold)
        self.ema_alpha = float(ema_alpha)
        self._ema_probs: Optional[np.ndarray] = None
        self.classes = list(self.DEFAULT_CLASSES)

        if labels_json and Path(labels_json).exists():
            with open(labels_json, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and "classes" in data:
                    self.classes = list(data["classes"])

    def reset(self) -> None:
        self._ema_probs = None

    def preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame_bgr, (self.img_size, self.img_size))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(norm.transpose(2, 0, 1)[None, ...], dtype=np.float32)

    def predict(self, frame_bgr: np.ndarray) -> DistractionPrediction:
        inp = self.preprocess(frame_bgr)
        outs = self.runner.infer({"cabin_rgb": inp})
        raw_probs = _softmax(outs["distraction_logits"][0])
        if self._ema_probs is None or self._ema_probs.shape != raw_probs.shape:
            self._ema_probs = raw_probs.copy()
        else:
            self._ema_probs = self.ema_alpha * raw_probs + (1.0 - self.ema_alpha) * self._ema_probs
        probs = self._ema_probs
        idx = int(np.argmax(probs))
        name = self.classes[idx] if idx < len(self.classes) else f"class_{idx}"
        conf = float(probs[idx])
        is_distracted = (idx != 0) and (conf >= self.conf_threshold)
        return DistractionPrediction(
            class_index=idx,
            class_name=name,
            confidence=conf,
            is_distracted=is_distracted,
            backend=self.backend,
            probs=[float(p) for p in probs],
        )
