from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_MODELS = (
    "yolo11n-pose.pt",
    "yolo26n-pose.pt",
    "yolov8n-pose.pt",
)


@dataclass(slots=True)
class SupervisorConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    camera_source: str = "0"
    camera_backend: str = "auto"
    gstreamer_pipeline: str | None = None
    csi_sensor_id: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    conf: float = 0.5
    imgsz: int = 640
    device: str | None = None
    model_path: str | None = None
    title: str = "dunexa - supervisorio PPE"
    frame_quality: int = 85
    face_recognition_enabled: bool = True
    face_gallery_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "faces")
    face_model_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "models")
    face_match_threshold: float = 0.363
    face_detect_score: float = 0.85
    face_refresh_interval: float = 0.35
    face_unknown_label: str = "Desconhecido"
    static_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "static")
    brand_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def model_candidates(self) -> tuple[str, ...]:
        if self.model_path:
            return (self.model_path,)

        candidates: list[str] = []
        for model_name in DEFAULT_MODELS:
            local_model = self.root_dir / "models" / model_name
            if local_model.exists():
                candidates.append(str(local_model))
            else:
                candidates.append(model_name)
        return tuple(candidates)
