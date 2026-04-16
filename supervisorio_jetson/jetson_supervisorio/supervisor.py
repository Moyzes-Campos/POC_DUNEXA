from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict, field
from datetime import datetime
import importlib
from pathlib import Path
import sys
import threading
import time
from typing import Any
import unicodedata

import cv2

from .config import SupervisorConfig
from .face_recognition import FaceRecognitionEngine


def _normalize_label(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    cleaned = ascii_value.lower().replace("_", " ").replace("-", " ").strip()
    return " ".join(cleaned.split())

PPE_ITEMS = (
    ("capacete", "Capacete"),
    ("oculos", "\u00d3culos"),
    ("colete", "Colete"),
    ("uniforme", "Uniforme"),
    ("luva", "Luva"),
    ("botas", "Botas"),
)

RAW_PPE_CLASS_ALIASES = {
    "capacete": ("capacete", "capacetes", "helmet", "hard hat", "hardhat", "safety helmet"),
    "oculos": ("oculos", "oculo", "glasses", "goggles", "safety glasses", "safety goggles", "protective eyewear"),
    "colete": ("colete", "vest", "safety vest", "reflective vest", "hi vis vest", "high visibility vest"),
    "uniforme": (
        "uniforme",
        "uniform",
        "coverall",
        "coveralls",
        "overall",
        "overalls",
        "workwear",
        "work clothes",
        "jumpsuit",
        "protective clothing",
    ),
    "luva": ("luva", "luvas", "glove", "gloves", "safety glove", "protective gloves"),
    "botas": ("bota", "botas", "boot", "boots", "shoe", "shoes", "safety boot", "safety shoe"),
}

PPE_CLASS_ALIASES = {
    item_id: {_normalize_label(alias) for alias in aliases}
    for item_id, aliases in RAW_PPE_CLASS_ALIASES.items()
}

PERSON_CLASS_ALIASES = {
    _normalize_label(alias)
    for alias in ("person", "people", "worker", "workers", "man", "woman", "human")
}


@dataclass(slots=True)
class DashboardState:
    started_at: float
    camera_online: bool = False
    inference_online: bool = False
    service_state: str = "starting"
    model_name: str = "n\u00e3o carregado"
    last_error: str = ""
    fps: float = 0.0
    inference_ms: float = 0.0
    frame_count: int = 0
    pose_count: int = 0
    image_width: int = 0
    image_height: int = 0
    last_frame_at: float = 0.0
    detected_ppe_items: tuple[str, ...] = field(default_factory=tuple)
    supported_ppe_items: tuple[str, ...] = field(default_factory=tuple)
    detected_face_count: int = 0
    recognized_identities: tuple[str, ...] = field(default_factory=tuple)
    face_recognition_enabled: bool = False
    face_recognition_available: bool = False
    face_gallery_count: int = 0
    face_message: str = ""


class VisionSupervisor:
    def __init__(self, config: SupervisorConfig) -> None:
        self.config = config
        self._state = DashboardState(started_at=time.time())
        self._state.face_recognition_enabled = config.face_recognition_enabled
        self._state.face_message = "Reconhecimento facial aguardando inicializacao"
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera: cv2.VideoCapture | None = None
        self._model: Any | None = None
        self._frame_jpeg: bytes | None = None
        self._events: deque[dict[str, str]] = deque(maxlen=40)
        self._last_pose_bucket = -1
        self._last_camera_status = False
        self._last_inference_status = False
        self._next_model_retry_at = 0.0
        self._yolo_class: Any | None = None
        self._yolo_import_error = ""
        self._face_engine = FaceRecognitionEngine(config)
        self._log_event("Servi\u00e7o inicializado")

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="vision-supervisor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        self._release_camera()

    def latest_frame(self) -> bytes | None:
        with self._lock:
            return self._frame_jpeg

    def recent_events(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._events)

    def status(self) -> dict[str, Any]:
        with self._lock:
            state = DashboardState(**asdict(self._state))
        uptime_seconds = max(time.time() - state.started_at, 0.0)
        ppe_payload = self._build_ppe_payload(state)
        face_payload = self._build_face_payload(state)
        return {
            "title": self.config.title,
            "service_state": state.service_state,
            "camera_online": state.camera_online,
            "inference_online": state.inference_online,
            "model_name": state.model_name,
            "last_error": state.last_error,
            "fps": round(state.fps, 1),
            "inference_ms": round(state.inference_ms, 1),
            "frame_count": state.frame_count,
            "pose_count": state.pose_count,
            "image_width": state.image_width,
            "image_height": state.image_height,
            "last_frame_at": self._format_timestamp(state.last_frame_at),
            "started_at": self._format_timestamp(state.started_at),
            "uptime_seconds": int(uptime_seconds),
            "uptime_human": self._format_duration(uptime_seconds),
            "camera_source": self.config.camera_source,
            "camera_backend": self.config.camera_backend,
            "host": self.config.host,
            "port": self.config.port,
            "device": self.config.device or "auto",
            "conf": self.config.conf,
            "imgsz": self.config.imgsz,
            "ppe_display": ppe_payload["display"],
            "ppe_items": ppe_payload["items"],
            "face_display": face_payload["display"],
            "face_matches": face_payload["matches"],
        }

    def health_status(self) -> tuple[int, dict[str, str]]:
        status = self.status()
        if status["camera_online"] and status["inference_online"]:
            return 200, {"status": "ok"}
        if status["camera_online"]:
            return 200, {"status": "degraded"}
        return 503, {"status": "offline"}

    def _run(self) -> None:
        prev_time = time.perf_counter()
        while not self._stop_event.is_set():
            if self._camera is None and not self._ensure_camera():
                time.sleep(2.0)
                continue

            self._ensure_model()

            assert self._camera is not None
            ok, frame = self._camera.read()
            if not ok:
                self._set_error("Falha ao capturar frame da c\u00e2mera")
                self._set_camera_online(False)
                self._release_camera()
                time.sleep(1.0)
                continue

            frame_start = time.perf_counter()
            annotated_frame = frame.copy()
            pose_count = 0
            inference_online = False
            detected_ppe_items: tuple[str, ...] = ()
            supported_ppe_items: tuple[str, ...] = ()
            face_runtime = self._face_engine.snapshot()
            face_matches = face_runtime.matches

            if self._model is not None:
                try:
                    results = self._model.predict(
                        source=frame,
                        conf=self.config.conf,
                        imgsz=self.config.imgsz,
                        device=self.config.device,
                        verbose=False,
                    )
                    result = results[0]
                    summary = self._summarize_result(result)
                    pose_count = summary["person_count"]
                    detected_ppe_items = summary["detected_ppe_items"]
                    supported_ppe_items = summary["supported_ppe_items"]
                    annotated_frame = result.plot()
                    inference_online = True
                    self._clear_error()
                except Exception as exc:
                    self._model = None
                    self._set_error(f"Infer\u00eancia indispon\u00edvel: {exc}")
                    self._log_event("Modelo entrou em modo degradado")
                    self._next_model_retry_at = time.time() + 10.0
            else:
                self._draw_banner(
                    annotated_frame,
                    "INFER\u00caNCIA OFFLINE",
                    "Aguardando modelo ou tentando reconectar",
                    (25, 70, 220),
                )

            if face_runtime.enabled:
                face_matches = self._face_engine.process(frame)
                if face_matches:
                    self._face_engine.draw_matches(annotated_frame, face_matches)
                face_runtime = self._face_engine.snapshot()

            current_time = time.perf_counter()
            fps = 1.0 / max(current_time - prev_time, 1e-6)
            prev_time = current_time
            inference_ms = (time.perf_counter() - frame_start) * 1000.0

            self._decorate_frame(annotated_frame, fps=fps, pose_count=pose_count, inference_ms=inference_ms)
            encoded, buffer = cv2.imencode(
                ".jpg",
                annotated_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.config.frame_quality],
            )
            if not encoded:
                self._set_error("Falha ao codificar frame JPEG")
                time.sleep(0.05)
                continue

            with self._lock:
                self._frame_jpeg = buffer.tobytes()
                self._state.camera_online = True
                self._state.inference_online = inference_online
                self._state.service_state = self._compute_service_state(
                    camera_online=True,
                    inference_online=inference_online,
                )
                self._state.fps = fps
                self._state.inference_ms = inference_ms
                self._state.frame_count += 1
                self._state.pose_count = pose_count
                self._state.image_width = int(annotated_frame.shape[1])
                self._state.image_height = int(annotated_frame.shape[0])
                self._state.last_frame_at = time.time()
                self._state.detected_ppe_items = detected_ppe_items
                self._state.supported_ppe_items = supported_ppe_items
                self._state.detected_face_count = len(face_matches)
                self._state.recognized_identities = tuple(
                    sorted({match.label for match in face_matches if match.known})
                )
                self._state.face_recognition_enabled = face_runtime.enabled
                self._state.face_recognition_available = face_runtime.available
                self._state.face_gallery_count = face_runtime.gallery_count
                self._state.face_message = face_runtime.message

            self._track_transitions(camera_online=True, inference_online=inference_online, pose_count=pose_count)

        self._release_camera()

    def _ensure_camera(self) -> bool:
        camera_candidates = self._camera_candidates()
        for source, backend, description in camera_candidates:
            camera = cv2.VideoCapture(source, backend) if backend is not None else cv2.VideoCapture(source)
            if camera.isOpened():
                if backend != cv2.CAP_GSTREAMER:
                    self._apply_camera_properties(camera)
                self._camera = camera
                self._set_camera_online(True)
                self._log_event(f"Camera conectada: {description}")
                return True
            camera.release()

        self._set_error(f"Nao foi possivel abrir a camera: {self.config.camera_source}")
        self._set_camera_online(False)
        self._track_transitions(camera_online=False, inference_online=False, pose_count=0)
        return False

    def _camera_candidates(self) -> list[tuple[Any, int | None, str]]:
        if self.config.gstreamer_pipeline:
            return [
                (
                    self.config.gstreamer_pipeline,
                    cv2.CAP_GSTREAMER,
                    "pipeline gstreamer customizado",
                )
            ]

        backend = (self.config.camera_backend or "auto").lower()
        if backend == "csi":
            return [
                (
                    self._build_csi_pipeline(),
                    cv2.CAP_GSTREAMER,
                    f"csi sensor {self.config.csi_sensor_id}",
                )
            ]

        source_value = self._parse_camera_source(self.config.camera_source)
        if backend == "gstreamer":
            return [(str(self.config.camera_source), cv2.CAP_GSTREAMER, f"gstreamer {self.config.camera_source}")]

        if backend == "v4l2":
            return [(source_value, cv2.CAP_V4L2, f"v4l2 {self.config.camera_source}")]

        if backend == "any":
            return [(source_value, None, f"camera {self.config.camera_source}")]

        candidates: list[tuple[Any, int | None, str]] = []
        if isinstance(source_value, int):
            candidates.extend(
                [
                    (source_value, cv2.CAP_V4L2, f"v4l2 index {source_value}"),
                    (source_value, None, f"camera index {source_value}"),
                ]
            )
        else:
            candidates.extend(
                [
                    (source_value, None, f"stream {self.config.camera_source}"),
                    (source_value, cv2.CAP_GSTREAMER, f"gstreamer {self.config.camera_source}"),
                ]
            )
        return candidates

    def _apply_camera_properties(self, camera: cv2.VideoCapture) -> None:
        if self.config.camera_width > 0:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_width)
        if self.config.camera_height > 0:
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_height)
        if self.config.camera_fps > 0:
            camera.set(cv2.CAP_PROP_FPS, self.config.camera_fps)

    def _parse_camera_source(self, value: str) -> Any:
        normalized = str(value).strip()
        if normalized.isdigit():
            return int(normalized)
        return normalized

    def _build_csi_pipeline(self) -> str:
        width = max(self.config.camera_width, 640)
        height = max(self.config.camera_height, 480)
        fps = max(self.config.camera_fps, 1)
        return (
            "nvarguscamerasrc sensor-id={sensor_id} ! "
            "video/x-raw(memory:NVMM), width={width}, height={height}, framerate={fps}/1 ! "
            "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink drop=1"
        ).format(
            sensor_id=self.config.csi_sensor_id,
            width=width,
            height=height,
            fps=fps,
        )

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        if time.time() < self._next_model_retry_at:
            return

        yolo_class = self._resolve_yolo_class()
        if yolo_class is None:
            self._set_error(self._yolo_import_error or "Ultralytics n\u00e3o est\u00e1 instalado no ambiente Python")
            self._next_model_retry_at = time.time() + 30.0
            return

        last_error: Exception | None = None
        for candidate in self.config.model_candidates:
            try:
                self._model = yolo_class(candidate)
                with self._lock:
                    self._state.model_name = Path(candidate).name
                self._log_event(f"Modelo carregado: {Path(candidate).name}")
                return
            except Exception as exc:
                last_error = exc

        if last_error is not None:
            self._set_error(f"Falha ao carregar modelo: {last_error}")
            self._next_model_retry_at = time.time() + 15.0

    def _resolve_yolo_class(self) -> Any | None:
        if self._yolo_class is not None:
            return self._yolo_class
        if self._yolo_import_error:
            return None

        try:
            ultralytics_module = importlib.import_module("ultralytics")
        except Exception as exc:
            self._yolo_import_error = f"Falha ao importar Ultralytics/Torch: {exc}"
            self._log_event("Falha ao importar stack de infer\u00eancia")
            return None

        self._yolo_class = getattr(ultralytics_module, "YOLO", None)
        if self._yolo_class is None:
            self._yolo_import_error = "Pacote ultralytics encontrado, mas YOLO n\u00e3o est\u00e1 dispon\u00edvel"
            self._log_event("Classe YOLO n\u00e3o encontrada")
            return None

        self._log_event("Stack de infer\u00eancia carregada")
        return self._yolo_class

    def _summarize_result(self, result: Any) -> dict[str, Any]:
        available_labels = self._extract_available_labels(result)
        class_counts = self._extract_class_counts(result)
        person_count = self._extract_person_count(result, class_counts)

        supported_ppe_items = tuple(
            item_id for item_id, _ in PPE_ITEMS if PPE_CLASS_ALIASES[item_id] & available_labels
        )
        detected_ppe_items = tuple(
            item_id
            for item_id, _ in PPE_ITEMS
            if any(class_counts.get(alias, 0) > 0 for alias in PPE_CLASS_ALIASES[item_id])
        )

        if person_count <= 0 and detected_ppe_items:
            person_count = 1

        return {
            "person_count": person_count,
            "supported_ppe_items": supported_ppe_items,
            "detected_ppe_items": detected_ppe_items,
        }

    def _extract_available_labels(self, result: Any) -> set[str]:
        names = getattr(result, "names", None)
        if names is None and self._model is not None:
            names = getattr(self._model, "names", None)

        if isinstance(names, dict):
            values = names.values()
        elif isinstance(names, (list, tuple)):
            values = names
        else:
            return set()

        return {_normalize_label(str(value)) for value in values if str(value).strip()}

    def _extract_class_counts(self, result: Any) -> dict[str, int]:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return {}

        names = getattr(result, "names", None)
        if names is None and self._model is not None:
            names = getattr(self._model, "names", None)

        if not isinstance(names, (dict, list, tuple)):
            return {}

        class_values = self._to_list(getattr(boxes, "cls", None))
        counts: dict[str, int] = {}
        for class_value in class_values:
            try:
                class_index = int(class_value)
            except (TypeError, ValueError):
                continue

            if isinstance(names, dict):
                raw_label = names.get(class_index, str(class_index))
            elif 0 <= class_index < len(names):
                raw_label = names[class_index]
            else:
                raw_label = str(class_index)

            label = _normalize_label(str(raw_label))
            if not label:
                continue
            counts[label] = counts.get(label, 0) + 1

        return counts

    def _extract_person_count(self, result: Any, class_counts: dict[str, int]) -> int:
        keypoints = getattr(result, "keypoints", None)
        if keypoints is not None:
            keypoint_data = getattr(keypoints, "data", keypoints)
            try:
                return int(len(keypoint_data))
            except TypeError:
                pass

        person_count = sum(class_counts.get(alias, 0) for alias in PERSON_CLASS_ALIASES)
        return int(person_count)

    def _to_list(self, value: Any) -> list[Any]:
        if value is None:
            return []
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            data = value.tolist()
        else:
            try:
                data = list(value)
            except TypeError:
                return [value]

        if isinstance(data, list):
            return data
        return [data]

    def _build_ppe_payload(self, state: DashboardState) -> dict[str, Any]:
        if not state.camera_online:
            display_state = "offline"
            display_message = "Sem c\u00e2mera dispon\u00edvel"
            items = [
                {
                    "id": item_id,
                    "label": item_label,
                    "state": "offline",
                    "detail": "Sem conex\u00e3o",
                }
                for item_id, item_label in PPE_ITEMS
            ]
        elif not state.inference_online:
            display_state = "attention"
            display_message = "Leitura indispon\u00edvel"
            items = [
                {
                    "id": item_id,
                    "label": item_label,
                    "state": "attention",
                    "detail": "Aguardando",
                }
                for item_id, item_label in PPE_ITEMS
            ]
        elif state.pose_count <= 0:
            display_state = "standby"
            display_message = "Sem pessoa em cena"
            items = [
                {
                    "id": item_id,
                    "label": item_label,
                    "state": "standby",
                    "detail": "Aguardando",
                }
                for item_id, item_label in PPE_ITEMS
            ]
        else:
            supported_items = set(state.supported_ppe_items)
            detected_items = set(state.detected_ppe_items)
            missing_labels: list[str] = []
            detected_labels: list[str] = []
            unsupported_labels: list[str] = []
            items = []

            for item_id, item_label in PPE_ITEMS:
                if item_id not in supported_items:
                    item_state = "analysis"
                    item_detail = "Sem classe"
                    unsupported_labels.append(item_label)
                elif item_id in detected_items:
                    item_state = "ok"
                    item_detail = "Detectado"
                    detected_labels.append(item_label)
                else:
                    item_state = "missing"
                    item_detail = "Ausente"
                    missing_labels.append(item_label)

                items.append(
                    {
                        "id": item_id,
                        "label": item_label,
                        "state": item_state,
                        "detail": item_detail,
                    }
                )

            if missing_labels:
                display_state = "attention"
                display_message = self._format_item_summary("Ausente", missing_labels)
            elif detected_labels and not unsupported_labels:
                display_state = "ok"
                display_message = "EPIs detectados"
            elif detected_labels:
                display_state = "analysis"
                display_message = "Leitura parcial"
            else:
                display_state = "analysis"
                display_message = "Modelo sem classes de EPI"

        return {
            "display": {
                "state": display_state,
                "message": display_message,
            },
            "items": items,
        }

    def _build_face_payload(self, state: DashboardState) -> dict[str, Any]:
        if not state.face_recognition_enabled:
            display_state = "disabled"
            display_message = "Reconhecimento facial desativado"
        elif not state.face_recognition_available:
            display_state = "offline"
            display_message = state.face_message or "Reconhecimento facial indisponivel"
        elif state.face_gallery_count <= 0:
            display_state = "analysis"
            display_message = "Galeria facial vazia"
        elif state.detected_face_count <= 0:
            display_state = "standby"
            display_message = "Nenhum rosto em cena"
        elif state.recognized_identities:
            display_state = "ok"
            display_message = self._format_item_summary("Reconhecido", list(state.recognized_identities))
        else:
            display_state = "attention"
            display_message = "Rosto desconhecido"

        matches = [
            {
                "label": identity,
                "state": "ok",
            }
            for identity in state.recognized_identities
        ]

        return {
            "display": {
                "state": display_state,
                "message": display_message,
                "gallery_count": state.face_gallery_count,
                "detected_faces": state.detected_face_count,
            },
            "matches": matches,
        }

    def _decorate_frame(self, frame: Any, *, fps: float, pose_count: int, inference_ms: float) -> None:
        cv2.putText(frame, f"FPS {fps:04.1f}", (16, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"LAT {inference_ms:04.1f} ms",
            (110, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    def _draw_banner(self, frame: Any, title: str, subtitle: str, color: tuple[int, int, int]) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, frame.shape[0] - 88), (frame.shape[1], frame.shape[0]), color, -1)
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
        cv2.putText(frame, title, (20, frame.shape[0] - 44), cv2.FONT_HERSHEY_DUPLEX, 0.9, (250, 250, 250), 2, cv2.LINE_AA)
        cv2.putText(frame, subtitle, (20, frame.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (232, 235, 236), 2, cv2.LINE_AA)

    def _track_transitions(self, *, camera_online: bool, inference_online: bool, pose_count: int) -> None:
        pose_bucket = 0 if pose_count == 0 else 1 if pose_count == 1 else 2
        if self._last_camera_status != camera_online:
            self._log_event("C\u00e2mera online" if camera_online else "C\u00e2mera offline")
            self._last_camera_status = camera_online
        if self._last_inference_status != inference_online:
            self._log_event("Infer\u00eancia ativa" if inference_online else "Infer\u00eancia degradada")
            self._last_inference_status = inference_online
        if pose_bucket != self._last_pose_bucket:
            if pose_bucket == 0:
                self._log_event("Nenhuma pessoa detectada")
            elif pose_bucket == 1:
                self._log_event("1 pessoa em cena")
            else:
                self._log_event(f"{pose_count} pessoas em cena")
            self._last_pose_bucket = pose_bucket

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._state.last_error = message
            self._state.service_state = self._compute_service_state(
                camera_online=self._state.camera_online,
                inference_online=self._state.inference_online,
            )

    def _clear_error(self) -> None:
        with self._lock:
            self._state.last_error = ""

    def _set_camera_online(self, online: bool) -> None:
        with self._lock:
            self._state.camera_online = online
            self._state.service_state = self._compute_service_state(
                camera_online=online,
                inference_online=self._state.inference_online,
            )

    def _release_camera(self) -> None:
        if self._camera is not None:
            self._camera.release()
            self._camera = None

    def _log_event(self, message: str) -> None:
        event = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "message": message,
        }
        with self._lock:
            self._events.appendleft(event)

    def _compute_service_state(self, *, camera_online: bool, inference_online: bool) -> str:
        if camera_online and inference_online:
            return "operacional"
        if camera_online:
            return "degradado"
        return "offline"

    def _format_timestamp(self, value: float) -> str:
        if value <= 0:
            return "-"
        return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M:%S")

    def _format_item_summary(self, prefix: str, labels: list[str]) -> str:
        if not labels:
            return prefix
        if len(labels) <= 2:
            suffix = ", ".join(labels)
        else:
            suffix = f"{labels[0]}, {labels[1]} e mais {len(labels) - 2}"
        return f"{prefix}: {suffix}"

    def _format_duration(self, seconds: float) -> str:
        total = int(seconds)
        hours, remainder = divmod(total, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
