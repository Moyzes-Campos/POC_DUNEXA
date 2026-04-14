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
    camera_index: int = 0
    conf: float = 0.5
    imgsz: int = 640
    device: str | None = None
    model_path: str | None = None
    title: str = "dunexa - supervis\u00f3rio PPE"
    frame_quality: int = 85
    static_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "static")
    brand_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)

    @property
    def model_candidates(self) -> tuple[str, ...]:
        if self.model_path:
            return (self.model_path,)
        return DEFAULT_MODELS
