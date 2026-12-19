"""Dual-backend inference engines for Jetson: TensorRT (.engine) & ONNXRuntime (.onnx)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import cv2
import numpy as np

from .config import IMAGENET_MEAN, IMAGENET_STD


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
        if prefer_cuda:
            if "TensorrtExecutionProvider" in avail:
                providers.append("TensorrtExecutionProvider")
            if "CUDAExecutionProvider" in avail:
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


class _CudaRuntime:
    """Zero-dependency ctypes wrapper around libcudart (replaces heavy PyTorch on Jetson, DMS-07)."""

    MEMCPY_HOST_TO_DEVICE = 1
    MEMCPY_DEVICE_TO_HOST = 2

    def __init__(self) -> None:
        import ctypes
        import ctypes.util
        import sys

        self._ctypes = ctypes
        candidates = []
        if sys.platform == "win32":
            candidates.extend(["cudart64_12.dll", "cudart64_110.dll", "cudart.dll"])
        else:
            candidates.extend([
                "libcudart.so",
                "libcudart.so.12",
                "libcudart.so.11.0",
                "/usr/local/cuda/lib64/libcudart.so",
            ])
        found = ctypes.util.find_library("cudart")
        if found:
            candidates.insert(0, found)

        lib = None
        last_err = None
        for name in candidates:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as exc:
                last_err = exc
        if lib is None:
            raise RuntimeError(
                f"Không nạp được thư viện CUDA Runtime (libcudart): {last_err}. "
                "Kiểm tra CUDA/JetPack trên thiết bị."
            )

        c_void_p = ctypes.c_void_p
        c_size_t = ctypes.c_size_t
        c_int = ctypes.c_int

        lib.cudaMalloc.argtypes = [ctypes.POINTER(c_void_p), c_size_t]
        lib.cudaMalloc.restype = c_int
        lib.cudaFree.argtypes = [c_void_p]
        lib.cudaFree.restype = c_int
        lib.cudaStreamCreate.argtypes = [ctypes.POINTER(c_void_p)]
        lib.cudaStreamCreate.restype = c_int
        lib.cudaStreamDestroy.argtypes = [c_void_p]
        lib.cudaStreamDestroy.restype = c_int
        lib.cudaStreamSynchronize.argtypes = [c_void_p]
        lib.cudaStreamSynchronize.restype = c_int
        lib.cudaMemcpyAsync.argtypes = [c_void_p, c_void_p, c_size_t, c_int, c_void_p]
        lib.cudaMemcpyAsync.restype = c_int
        self._lib = lib

    @staticmethod
    def _check(code: int, op: str) -> None:
        if code != 0:
            raise RuntimeError(f"CUDA Runtime error {code} during {op}")

    def malloc(self, nbytes: int) -> int:
        ptr = self._ctypes.c_void_p()
        self._check(self._lib.cudaMalloc(self._ctypes.byref(ptr), int(nbytes)), "cudaMalloc")
        return int(ptr.value)

    def free(self, ptr: int) -> None:
        if ptr:
            self._lib.cudaFree(self._ctypes.c_void_p(ptr))

    def stream_create(self) -> int:
        stream = self._ctypes.c_void_p()
        self._check(self._lib.cudaStreamCreate(self._ctypes.byref(stream)), "cudaStreamCreate")
        return int(stream.value)

    def stream_destroy(self, stream: int) -> None:
        if stream:
            self._lib.cudaStreamDestroy(self._ctypes.c_void_p(stream))

    def stream_synchronize(self, stream: int) -> None:
        self._check(self._lib.cudaStreamSynchronize(self._ctypes.c_void_p(stream)), "cudaStreamSynchronize")

    def memcpy_htod_async(self, dst_ptr: int, host_arr: np.ndarray, stream: int) -> None:
        self._check(
            self._lib.cudaMemcpyAsync(
                self._ctypes.c_void_p(dst_ptr),
                self._ctypes.c_void_p(host_arr.ctypes.data),
                int(host_arr.nbytes),
                self.MEMCPY_HOST_TO_DEVICE,
                self._ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync(H2D)",
        )

    def memcpy_dtoh_async(self, host_arr: np.ndarray, src_ptr: int, stream: int) -> None:
        self._check(
            self._lib.cudaMemcpyAsync(
                self._ctypes.c_void_p(host_arr.ctypes.data),
                self._ctypes.c_void_p(src_ptr),
                int(host_arr.nbytes),
                self.MEMCPY_DEVICE_TO_HOST,
                self._ctypes.c_void_p(stream),
            ),
            "cudaMemcpyAsync(D2H)",
        )


class _TensorRTRunner(_BaseRunner):
    """Lightweight TensorRT 10.x runner using libcudart via ctypes (no PyTorch or pycuda needed, DMS-07)."""

    def __init__(self, engine_path: str):
        import tensorrt as trt

        self.trt = trt
        self.cudart = _CudaRuntime()
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Không nạp được TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        self.stream: int = self.cudart.stream_create()
        self.input_names: List[str] = []
        self.output_names: List[str] = []
        self.device_ptrs: Dict[str, int] = {}
        self.host_outputs: Dict[str, np.ndarray] = {}
        self.dtypes: Dict[str, np.dtype] = {}

        try:
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                mode = self.engine.get_tensor_mode(name)
                shape = tuple(self.engine.get_tensor_shape(name))
                if any(dim < 0 for dim in shape):
                    raise RuntimeError(
                        f"TensorRT engine có dynamic shape chưa được cố định ({name}: {shape}). "
                        "Hãy export ONNX/engine với static shape."
                    )
                dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
                nbytes = int(np.prod(shape)) * int(dtype.itemsize)
                dev_ptr = self.cudart.malloc(max(1, nbytes))
                self.device_ptrs[name] = dev_ptr
                self.dtypes[name] = dtype
                self.context.set_tensor_address(name, dev_ptr)
                if mode == trt.TensorIOMode.INPUT:
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
                    self.host_outputs[name] = np.empty(shape, dtype=dtype)
        except Exception:
            self.close()
            raise

        self.backend_name = "TensorRT(cudart)"

    def infer(self, feeds: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        for name in self.input_names:
            arr = np.ascontiguousarray(feeds[name], dtype=self.dtypes[name])
            self.cudart.memcpy_htod_async(self.device_ptrs[name], arr, self.stream)

        ok = self.context.execute_async_v3(stream_handle=self.stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed!")

        for name in self.output_names:
            self.cudart.memcpy_dtoh_async(self.host_outputs[name], self.device_ptrs[name], self.stream)

        self.cudart.stream_synchronize(self.stream)
        return {name: self.host_outputs[name].copy() for name in self.output_names}

    def close(self) -> None:
        for ptr in self.device_ptrs.values():
            try:
                self.cudart.free(ptr)
            except Exception:
                pass
        self.device_ptrs.clear()
        if getattr(self, "stream", 0):
            try:
                self.cudart.stream_destroy(self.stream)
            except Exception:
                pass
            self.stream = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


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
