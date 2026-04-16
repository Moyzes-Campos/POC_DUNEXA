from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import ssl
import time
from typing import Any
import urllib.request

import cv2
import numpy as np


YUNET_MODEL_NAME = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_NAME = "face_recognition_sface_2021dec.onnx"

YUNET_MODEL_URL = (
    "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
SFACE_MODEL_URL = (
    "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_recognition_sface/"
    "face_recognition_sface_2021dec.onnx"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(slots=True)
class FaceMatch:
    label: str
    score: float
    bbox: tuple[int, int, int, int]
    known: bool


@dataclass(slots=True)
class FaceRuntimeState:
    enabled: bool
    available: bool
    message: str
    identities: tuple[str, ...]
    gallery_count: int
    matches: tuple[FaceMatch, ...]


class FaceRecognitionEngine:
    def __init__(self, config: Any) -> None:
        self.config = config
        self._detector: Any | None = None
        self._recognizer: Any | None = None
        self._gallery_features: dict[str, np.ndarray] = {}
        self._gallery_signature: tuple[tuple[str, int, int], ...] = ()
        self._last_gallery_scan_at = 0.0
        self._last_process_at = 0.0
        self._cached_matches: tuple[FaceMatch, ...] = ()
        self._available = False
        self._message = "Reconhecimento facial aguardando inicializacao"

    def snapshot(self) -> FaceRuntimeState:
        self._ensure_runtime()
        return FaceRuntimeState(
            enabled=self.config.face_recognition_enabled,
            available=self._available,
            message=self._message,
            identities=tuple(sorted(self._gallery_features)),
            gallery_count=len(self._gallery_features),
            matches=self._cached_matches,
        )

    def process(self, frame: np.ndarray) -> tuple[FaceMatch, ...]:
        self._ensure_runtime()
        if not self._available:
            self._cached_matches = ()
            return self._cached_matches

        now = time.time()
        if now - self._last_process_at < self.config.face_refresh_interval:
            return self._cached_matches

        self._reload_gallery_if_needed()
        faces = self._detect_faces(frame)
        matches: list[FaceMatch] = []

        for face in faces:
            feature = self._extract_feature(frame, face)
            if feature is None:
                continue

            best_label = self.config.face_unknown_label
            best_score = -1.0
            for label, gallery_feature in self._gallery_features.items():
                score = float(
                    self._recognizer.match(feature, gallery_feature, cv2.FaceRecognizerSF_FR_COSINE)
                )
                if score > best_score:
                    best_score = score
                    best_label = label

            known = bool(self._gallery_features) and best_score >= self.config.face_match_threshold
            x, y, w, h = [int(round(value)) for value in face[:4]]
            matches.append(
                FaceMatch(
                    label=best_label if known else self.config.face_unknown_label,
                    score=max(best_score, 0.0),
                    bbox=(x, y, w, h),
                    known=known,
                )
            )

        self._cached_matches = tuple(matches)
        self._last_process_at = now

        if matches:
            if any(match.known for match in matches):
                names = ", ".join(match.label for match in matches if match.known)
                self._message = f"Reconhecido: {names}"
            elif self._gallery_features:
                self._message = "Rosto desconhecido"
            else:
                self._message = "Galeria facial vazia"
        elif self._gallery_features:
            self._message = "Nenhum rosto em cena"
        else:
            self._message = "Galeria facial vazia"

        return self._cached_matches

    def draw_matches(self, frame: np.ndarray, matches: tuple[FaceMatch, ...]) -> None:
        for match in matches:
            x, y, w, h = match.bbox
            if w <= 0 or h <= 0:
                continue

            color = (84, 214, 104) if match.known else (82, 190, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2, cv2.LINE_AA)

            label = match.label
            if match.score > 0:
                label = f"{label} {match.score:.2f}"

            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            text_top = max(y - text_height - 12, 0)
            cv2.rectangle(
                frame,
                (x, text_top),
                (x + text_width + 12, text_top + text_height + 10),
                color,
                -1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (x + 6, text_top + text_height + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (9, 16, 20),
                2,
                cv2.LINE_AA,
            )

    def _ensure_runtime(self) -> None:
        if not self.config.face_recognition_enabled:
            self._available = False
            self._message = "Reconhecimento facial desativado"
            return

        if self._detector is not None and self._recognizer is not None:
            self._reload_gallery_if_needed()
            return

        self.config.face_model_dir.mkdir(parents=True, exist_ok=True)
        self.config.face_gallery_dir.mkdir(parents=True, exist_ok=True)

        detector_model = self.config.face_model_dir / YUNET_MODEL_NAME
        recognizer_model = self.config.face_model_dir / SFACE_MODEL_NAME

        try:
            self._ensure_model_file(detector_model, YUNET_MODEL_URL)
            self._ensure_model_file(recognizer_model, SFACE_MODEL_URL)
            detector_buffer = detector_model.read_bytes()
            recognizer_buffer = recognizer_model.read_bytes()
            self._detector = cv2.FaceDetectorYN_create(
                "ONNX",
                detector_buffer,
                b"",
                (320, 320),
                self.config.face_detect_score,
                0.3,
                5000,
            )
            self._recognizer = cv2.FaceRecognizerSF_create("ONNX", recognizer_buffer, b"")
            self._available = True
            self._message = "Reconhecimento facial ativo"
            self._reload_gallery_if_needed(force=True)
        except Exception as exc:
            self._detector = None
            self._recognizer = None
            self._available = False
            self._message = f"Reconhecimento facial indisponivel: {exc}"

    def _ensure_model_file(self, path: Path, url: str) -> None:
        if path.exists():
            return

        path.parent.mkdir(parents=True, exist_ok=True)
        context = ssl.create_default_context()
        with urllib.request.urlopen(url, timeout=60, context=context) as response:
            data = response.read()
        path.write_bytes(data)

    def _reload_gallery_if_needed(self, *, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_gallery_scan_at < 2.0:
            return

        self._last_gallery_scan_at = now
        signature = self._compute_gallery_signature()
        if not force and signature == self._gallery_signature:
            return

        self._gallery_signature = signature
        self._gallery_features = self._load_gallery_features()
        if self._gallery_features:
            identities = ", ".join(sorted(self._gallery_features))
            self._message = f"Galeria carregada: {identities}"
        else:
            self._message = "Galeria facial vazia"

    def _compute_gallery_signature(self) -> tuple[tuple[str, int, int], ...]:
        if not self.config.face_gallery_dir.exists():
            return ()

        signature: list[tuple[str, int, int]] = []
        for image_path in self._iter_gallery_images():
            stat = image_path.stat()
            relative_path = image_path.relative_to(self.config.face_gallery_dir).as_posix()
            signature.append((relative_path, stat.st_mtime_ns, stat.st_size))
        signature.sort()
        return tuple(signature)

    def _load_gallery_features(self) -> dict[str, np.ndarray]:
        if self._detector is None or self._recognizer is None:
            return {}

        gallery: dict[str, list[np.ndarray]] = {}
        for image_path in self._iter_gallery_images():
            identity = image_path.parent.name.strip()
            if not identity:
                continue

            image = self._read_image(image_path)
            if image is None:
                continue

            faces = self._detect_faces(image)
            if not faces:
                continue

            feature = self._extract_feature(image, faces[0])
            if feature is None:
                continue

            gallery.setdefault(identity, []).append(feature)

        normalized_gallery: dict[str, np.ndarray] = {}
        for identity, features in gallery.items():
            stacked = np.vstack(features).astype(np.float32)
            mean_feature = np.mean(stacked, axis=0, keepdims=True)
            normalized_gallery[identity] = self._normalize_feature(mean_feature)
        return normalized_gallery

    def _iter_gallery_images(self):
        if not self.config.face_gallery_dir.exists():
            return []
        return (
            path
            for path in sorted(self.config.face_gallery_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    def _detect_faces(self, image: np.ndarray) -> list[np.ndarray]:
        if self._detector is None:
            return []

        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            return []

        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        if faces is None or len(faces) == 0:
            return []

        sorted_faces = sorted(
            (np.asarray(face, dtype=np.float32) for face in faces),
            key=lambda face: float(face[2] * face[3]),
            reverse=True,
        )
        return sorted_faces

    def _extract_feature(self, image: np.ndarray, face: np.ndarray) -> np.ndarray | None:
        if self._recognizer is None:
            return None

        try:
            aligned_face = self._recognizer.alignCrop(image, face)
            feature = self._recognizer.feature(aligned_face)
        except Exception:
            return None
        return self._normalize_feature(feature)

    def _normalize_feature(self, feature: Any) -> np.ndarray:
        array = np.asarray(feature, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)

        norm = np.linalg.norm(array, axis=1, keepdims=True)
        norm = np.clip(norm, 1e-12, None)
        return array / norm

    def _read_image(self, path: Path) -> np.ndarray | None:
        try:
            buffer = np.fromfile(path, dtype=np.uint8)
        except OSError:
            return None
        if buffer.size == 0:
            return None
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)
