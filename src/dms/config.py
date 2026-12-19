"""Configuration loader for DMS Jetson deployment."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import yaml

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DMSConfig:
    project_name: str = "DMS_Edge_AI"
    img_size: int = 112
    distraction_img_size: int = 224
    detector_input_size: int = 320

    # Paths (resolved relative to project root if not absolute)
    yunet_path: str = "models/face_detection_yunet_2023mar.onnx"
    core_model_path: str = "models/dms_multitask_static.onnx"
    distraction_model_path: Optional[str] = None
    distraction_labels_path: str = "models/distraction_labels.json"

    # Face stage
    face_score_threshold: float = 0.65
    detect_every_n_frames: int = 3
    face_margin: float = 0.18  # Khớp 18% margin của NB01 khi train

    # Temporal engine (PERCLOS & multi-level alerts)
    target_fps: int = 15
    window_seconds: int = 30
    perclos_warning_threshold: float = 0.15
    perclos_critical_threshold: float = 0.20
    consec_closed_sec_critical: float = 1.5
    head_drop_pitch_deg: float = -25.0
    yaw_distraction_deg: float = 35.0
    yaw_distraction_sec_warning: float = 3.0
    yaw_distraction_sec_critical: float = 5.0
    no_face_sec_warning: float = 5.0
    no_face_sec_critical: float = 10.0
    occlusion_luma_std_threshold: float = 18.0
    eye_closed_prob_threshold: float = 0.45
    yawn_prob_threshold: float = 0.50
    drowsy_prob_threshold: float = 0.70
    yawn_sec_warning: float = 4.0
    distraction_fps: float = 4.0
    distraction_conf_threshold: float = 0.40
    distraction_sec_warning: float = 3.0
    enable_pose_alert: bool = True  # Bật mặc định cảnh báo gục đầu & quay đầu (DMS-02)

    # Ring buffer & alerts
    ring_buffer_frames: int = 150
    events_dir: str = "./events"
    max_events_storage_mb: float = 500.0
    alert_cooldown_sec: float = 5.0
    precision: str = "fp16"

    # Task labels
    eye_classes: List[str] = field(default_factory=lambda: ["open", "closed"])
    yawn_classes: List[str] = field(default_factory=lambda: ["no_yawn", "yawn"])
    drowsy_classes: List[str] = field(default_factory=lambda: ["alert", "drowsy"])


def load_config(yaml_path: Optional[str] = None) -> DMSConfig:
    """Load DMSConfig from dms_config.yaml, falling back to defaults."""
    cfg = DMSConfig()
    if not yaml_path:
        return cfg

    path = Path(yaml_path)
    if not path.exists():
        return cfg

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    project = raw.get("project", {})
    model = raw.get("model", {})
    tasks = model.get("tasks", {})
    temporal = raw.get("temporal_engine", {})
    jetson = raw.get("deploy", {}).get("jetson", {})

    cfg.project_name = project.get("name", cfg.project_name)
    cfg.img_size = int(model.get("img_size", cfg.img_size))
    cfg.eye_classes = tasks.get("eye_classes", cfg.eye_classes)
    cfg.yawn_classes = tasks.get("yawn_classes", cfg.yawn_classes)
    cfg.drowsy_classes = tasks.get("drowsy_classes", cfg.drowsy_classes)

    cfg.target_fps = int(temporal.get("target_fps", cfg.target_fps))
    cfg.window_seconds = int(temporal.get("window_seconds", cfg.window_seconds))
    cfg.perclos_warning_threshold = float(
        temporal.get("perclos_warning_threshold", cfg.perclos_warning_threshold)
    )
    cfg.perclos_critical_threshold = float(
        temporal.get("perclos_critical_threshold", cfg.perclos_critical_threshold)
    )
    cfg.consec_closed_sec_critical = float(
        temporal.get("consec_closed_sec_critical", cfg.consec_closed_sec_critical)
    )
    cfg.head_drop_pitch_deg = float(
        temporal.get("head_drop_pitch_deg", cfg.head_drop_pitch_deg)
    )
    cfg.eye_closed_prob_threshold = float(
        temporal.get("eye_closed_prob_threshold", cfg.eye_closed_prob_threshold)
    )
    cfg.yawn_prob_threshold = float(
        temporal.get("yawn_prob_threshold", cfg.yawn_prob_threshold)
    )
    cfg.distraction_conf_threshold = float(
        temporal.get("distraction_conf_threshold", cfg.distraction_conf_threshold)
    )

    cfg.precision = str(jetson.get("precision", cfg.precision))
    cfg.ring_buffer_frames = int(jetson.get("ring_buffer_frames", cfg.ring_buffer_frames))

    # Resolve YuNet filename relative to models/ if present
    face_det = model.get("face_detector")
    if face_det:
        export_candidate = path.parent.parent / "models" / face_det
        if export_candidate.exists():
            cfg.yunet_path = str(export_candidate)

    return cfg


def resolve_config_path(base_dir: Path, cfg_arg: Optional[str]) -> Optional[str]:
    """Resolve config file path relative to project root if needed."""
    if not cfg_arg:
        return None
    p = Path(cfg_arg)
    if p.exists():
        return str(p)
    cand = (base_dir / p).resolve()
    return str(cand) if cand.exists() else cfg_arg


def resolve_model_path(
    base_dir: Path,
    candidates: Tuple[str, ...],
    explicit_or_fallback: Optional[str] = None,
) -> Optional[str]:
    """Resolve an explicit model path, or pick the first matching artifact in models/."""
    if explicit_or_fallback:
        p = Path(explicit_or_fallback)
        if p.exists():
            return str(p)
        rel = (base_dir / p).resolve()
        if rel.exists():
            return str(rel)
    models_dir = base_dir / "models"
    for name in candidates:
        cand = models_dir / name
        if cand.exists():
            return str(cand)
    return None


def resolve_default_models(
    base_dir: Path,
    cfg: DMSConfig,
    yunet_arg: Optional[str] = None,
    core_arg: Optional[str] = None,
    distraction_arg: Optional[str] = None,
    labels_arg: Optional[str] = None,
    disable_distraction: bool = False,
) -> Dict[str, Optional[str]]:
    """Single source of truth for resolving YuNet, Core, Distraction, and Labels paths."""
    yunet = resolve_model_path(
        base_dir, ("face_detection_yunet_2023mar.onnx",), yunet_arg
    ) or resolve_model_path(base_dir, ("face_detection_yunet_2023mar.onnx",), cfg.yunet_path)

    core = resolve_model_path(
        base_dir,
        ("dms_multitask_fp16.engine", "dms_multitask_int8.engine", "dms_multitask_static.onnx"),
        core_arg,
    ) or resolve_model_path(
        base_dir,
        ("dms_multitask_fp16.engine", "dms_multitask_int8.engine", "dms_multitask_static.onnx"),
        cfg.core_model_path,
    )

    distraction = None
    if not disable_distraction:
        distraction = resolve_model_path(
            base_dir,
            ("dms_distraction_fp16.engine", "dms_distraction_static.onnx"),
            distraction_arg or cfg.distraction_model_path,
        )

    labels = resolve_model_path(
        base_dir,
        ("distraction_labels.json",),
        labels_arg or cfg.distraction_labels_path,
    )
    return {
        "yunet": yunet,
        "core": core,
        "distraction": distraction,
        "labels": labels,
    }
