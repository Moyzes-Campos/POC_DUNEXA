from __future__ import annotations

import argparse
from pathlib import Path

from supervisorio.config import SupervisorConfig
from supervisorio.server import create_server
from supervisorio.supervisor import VisionSupervisor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inicia o supervis\u00f3rio web para c\u00e2mera e infer\u00eancia em tempo real."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host de escuta. Use 0.0.0.0 para acesso em rede.")
    parser.add_argument("--port", type=int, default=8080, help="Porta HTTP do dashboard.")
    parser.add_argument("--camera", type=int, default=0, help="\u00cdndice da c\u00e2mera.")
    parser.add_argument("--conf", type=float, default=0.5, help="Confian\u00e7a m\u00ednima das detec\u00e7\u00f5es.")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamanho de infer\u00eancia do modelo.")
    parser.add_argument("--device", default=None, help="Dispositivo do modelo. Ex.: cpu, 0, cuda:0")
    parser.add_argument("--model", default=None, help="Arquivo .pt do modelo. Se omitido, tenta os padr\u00f5es do projeto.")
    parser.add_argument("--title", default="dunexa - supervis\u00f3rio PPE", help="T\u00edtulo exibido no dashboard.")
    parser.add_argument("--quality", type=int, default=85, help="Qualidade JPEG do stream entre 10 e 100.")
    parser.add_argument("--disable-face-recognition", action="store_true", help="Desativa reconhecimento facial.")
    parser.add_argument("--faces-dir", default=None, help="Diret\u00f3rio da galeria facial (uma pasta por pessoa).")
    parser.add_argument("--face-threshold", type=float, default=0.363, help="Threshold de similaridade facial por cosseno.")
    parser.add_argument("--face-score", type=float, default=0.85, help="Score m\u00ednimo do detector facial.")
    parser.add_argument("--face-refresh-ms", type=int, default=350, help="Intervalo entre infer\u00eancias faciais em milissegundos.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = Path(__file__).resolve().parent
    static_dir = root_dir / "supervisorio" / "static"
    if not (static_dir / "index.html").exists():
        nested_static_dir = static_dir / "static"
        if (nested_static_dir / "index.html").exists():
            static_dir = nested_static_dir
    face_gallery_dir = Path(args.faces_dir).resolve() if args.faces_dir else root_dir / "faces"
    face_model_dir = root_dir / "models"

    config = SupervisorConfig(
        host=args.host,
        port=args.port,
        camera_index=args.camera,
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
        brand_dir=root_dir,
    )

    supervisor = VisionSupervisor(config)
    supervisor.start()
    server = create_server(config, supervisor)
    print(
        f"Supervis\u00f3rio dispon\u00edvel em http://{config.host}:{config.port} "
        "(c\u00e2mera e infer\u00eancia inicializam em segundo plano)"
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
