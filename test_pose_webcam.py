from __future__ import annotations

import argparse
import sys
import time

import cv2

try:
    from ultralytics import YOLO
except ImportError as exc:
    print(
        "Ultralytics nao esta instalado neste ambiente.\n"
        "Instale com:\n"
        "  .\\.venv\\Scripts\\python.exe -m pip install -U ultralytics",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc


DEFAULT_MODELS = (
    "yolo11n-pose.pt",
    "yolo26n-pose.pt",
    "yolov8n-pose.pt",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Teste simples de pose estimation com webcam usando Ultralytics."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Nome ou caminho do modelo pose (.pt). Ex.: yolo11n-pose.pt",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Indice da webcam. Normalmente 0.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confianca minima para as deteccoes.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Tamanho de inferencia.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo do modelo. Ex.: cpu, 0, cuda:0",
    )
    return parser.parse_args()


def load_model(model_name: str | None):
    candidates = [model_name] if model_name else list(DEFAULT_MODELS)
    last_error = None

    for candidate in candidates:
        try:
            model = YOLO(candidate)
            print(f"Modelo carregado: {candidate}")
            return model
        except Exception as exc:  # pragma: no cover - depende do ambiente/modelo
            last_error = exc
            print(f"Falha ao carregar '{candidate}': {exc}", file=sys.stderr)

    raise RuntimeError(
        "Nao foi possivel carregar um modelo de pose.\n"
        "Passe --model com um arquivo .pt valido."
    ) from last_error


def open_camera(camera_index: int) -> cv2.VideoCapture:
    if sys.platform.startswith("win"):
        backends = (cv2.CAP_DSHOW, cv2.CAP_ANY)
    else:
        backends = (cv2.CAP_ANY,)

    for backend in backends:
        cap = (
            cv2.VideoCapture(camera_index, backend)
            if backend != cv2.CAP_ANY
            else cv2.VideoCapture(camera_index)
        )
        if cap.isOpened():
            return cap
        cap.release()

    raise RuntimeError(f"Nao foi possivel abrir a webcam de indice {camera_index}.")


def main() -> None:
    args = parse_args()
    model = load_model(args.model)
    cap = open_camera(args.camera)

    print("Pressione 'q' para sair.")

    prev_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Falha ao capturar frame da webcam.", file=sys.stderr)
                break

            results = model.predict(
                source=frame,
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False,
            )
            annotated_frame = results[0].plot()

            current_time = time.time()
            fps = 1.0 / max(current_time - prev_time, 1e-6)
            prev_time = current_time

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Ultralytics Pose Webcam", annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
