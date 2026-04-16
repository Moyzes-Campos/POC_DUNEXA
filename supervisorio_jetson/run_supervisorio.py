from __future__ import annotations

import argparse
from pathlib import Path

from jetson_supervisorio.config import SupervisorConfig
from jetson_supervisorio.server import create_server
from jetson_supervisorio.supervisor import VisionSupervisor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inicia o supervisorio web para Jetson com camera, deteccao de EPI e reconhecimento facial."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Host de escuta HTTP.")
    parser.add_argument("--port", type=int, default=8080, help="Porta HTTP.")
    parser.add_argument("--camera-source", default="0", help="Indice da camera, /dev/video0, rtsp://... ou outra fonte.")
    parser.add_argument(
        "--camera-backend",
        default="auto",
        choices=("auto", "v4l2", "gstreamer", "csi", "any"),
        help="Backend da camera para Linux/Jetson.",
    )
    parser.add_argument("--gstreamer-pipeline", default=None, help="Pipeline GStreamer completo para appsink.")
    parser.add_argument("--csi-sensor-id", type=int, default=0, help="Sensor id para camera CSI na Jetson.")
    parser.add_argument("--camera-width", type=int, default=1280, help="Largura desejada da camera.")
    parser.add_argument("--camera-height", type=int, default=720, help="Altura desejada da camera.")
    parser.add_argument("--camera-fps", type=int, default=30, help="FPS desejado da camera.")
    parser.add_argument("--conf", type=float, default=0.5, help="Confianca minima das deteccoes.")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamanho de inferencia do modelo.")
    parser.add_argument("--device", default=None, help="Dispositivo do modelo. Ex.: cpu, 0, cuda:0")
    parser.add_argument("--model", default=None, help="Arquivo .pt do modelo. Se omitido, tenta os padroes locais.")
    parser.add_argument("--title", default="dunexa - supervisorio PPE", help="Titulo exibido no dashboard.")
    parser.add_argument("--quality", type=int, default=85, help="Qualidade JPEG do stream entre 10 e 100.")
    parser.add_argument("--disable-face-recognition", action="store_true", help="Desativa reconhecimento facial.")
    parser.add_argument("--faces-dir", default=None, help="Diretorio da galeria facial.")
    parser.add_argument("--face-threshold", type=float, default=0.363, help="Threshold de similaridade facial.")
    parser.add_argument("--face-score", type=float, default=0.85, help="Score minimo do detector facial.")
    parser.add_argument("--face-refresh-ms", type=int, default=350, help="Intervalo entre inferencias faciais em ms.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = Path(__file__).resolve().parent
    static_dir = root_dir / "jetson_supervisorio" / "static"
    face_gallery_dir = Path(args.faces_dir).resolve() if args.faces_dir else root_dir / "faces"
    face_model_dir = root_dir / "models"

    config = SupervisorConfig(
        host=args.host,
        port=args.port,
        camera_source=args.camera_source,
        camera_backend=args.camera_backend,
        gstreamer_pipeline=args.gstreamer_pipeline,
        csi_sensor_id=args.csi_sensor_id,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        model_path=args.model,
        title=args.title,
        frame_quality=max(10, min(args.quality, 100)),
        face_recognition_enabled=not args.disable_face_recognition,
        face_gallery_dir=face_gallery_dir,
        face_model_dir=face_model_dir,
        face_match_threshold=args.face_threshold,
        face_detect_score=args.face_score,
        face_refresh_interval=max(args.face_refresh_ms, 100) / 1000.0,
        static_dir=static_dir,
        brand_dir=static_dir,
        root_dir=root_dir,
    )

    supervisor = VisionSupervisor(config)
    supervisor.start()
    server = create_server(config, supervisor)
    print(
        f"Supervisorio Jetson disponivel em http://{config.host}:{config.port} "
        "(camera e inferencia inicializam em segundo plano)"
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        supervisor.stop()


if __name__ == "__main__":
    main()
