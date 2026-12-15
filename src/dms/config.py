"""Configuration loader for DMS Jetson deployment."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import yaml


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
    eye_closed_prob_threshold: float = 0.65
    yawn_prob_threshold: float = 0.70
    yawn_sec_warning: float = 4.0
    distraction_fps: float = 4.0
    distraction_conf_threshold: float = 0.75
    distraction_sec_warning: float = 3.0
    enable_pose_alert: bool = False  # Bật True khi dùng --enable-pose-alert (5-landmark pitch)

    # Ring buffer & alerts
    ring_buffer_frames: int = 150
    events_dir: str = "./events"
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

    cfg.precision = str(jetson.get("precision", cfg.precision))
    cfg.ring_buffer_frames = int(jetson.get("ring_buffer_frames", cfg.ring_buffer_frames))

    # Resolve YuNet filename relative to models/ if present
    face_det = model.get("face_detector")
    if face_det:
        export_candidate = path.parent.parent / "models" / face_det
        if export_candidate.exists():
            cfg.yunet_path = str(export_candidate)

    return cfg
