# Supervisorio Jetson

Aplicacao Python/HTTP para Jetson com:

- stream MJPEG local
- deteccao de EPI via YOLO
- reconhecimento facial com OpenCV DNN
- dashboard web
- suporte a USB, CSI e pipeline GStreamer
- unidade `systemd` pronta

## Estrutura

```text
supervisorio_jetson/
  run_supervisorio.py
  install_jetson.sh
  start_supervisorio.sh
  requirements-jetson.txt
  systemd/
  faces/
  models/
  jetson_supervisorio/
```

## Instalacao na Jetson

Copie esta pasta para um caminho Linux sem espacos, por exemplo:

```bash
sudo mkdir -p /opt/supervisorio_jetson
sudo chown -R $USER:$USER /opt/supervisorio_jetson
cp -r ./supervisorio_jetson/* /opt/supervisorio_jetson/
cd /opt/supervisorio_jetson
chmod +x install_jetson.sh start_supervisorio.sh
./install_jetson.sh
```

Observacao:

- o script cria a `venv` com `--system-site-packages` para reaproveitar `torch` e `opencv` fornecidos pelo JetPack
- `ultralytics` e dependencias puras sao instalados por `pip`

## Como rodar

USB / `/dev/video0`:

```bash
./.venv/bin/python ./run_supervisorio.py --host 0.0.0.0 --port 8080 --camera-source 0 --camera-backend auto
```

USB forçando V4L2:

```bash
./.venv/bin/python ./run_supervisorio.py --camera-source 0 --camera-backend v4l2
```

Camera CSI da Jetson:

```bash
./.venv/bin/python ./run_supervisorio.py --camera-backend csi --csi-sensor-id 0 --camera-width 1280 --camera-height 720 --camera-fps 30
```

Pipeline GStreamer customizado:

```bash
./.venv/bin/python ./run_supervisorio.py --camera-backend gstreamer --gstreamer-pipeline "nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! appsink drop=1"
```

Depois abra:

```text
http://IP_DA_JETSON:8080
```

## Reconhecimento facial

Coloque fotos em `faces/NomeDaPessoa/`.

Exemplo:

```text
faces/
  Moyzes/
    01.jpg
    02.jpg
```

O servico recarrega a galeria automaticamente.

## Service systemd

```bash
sudo cp systemd/supervisorio-jetson.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable supervisorio-jetson
sudo systemctl start supervisorio-jetson
sudo systemctl status supervisorio-jetson
```

## Parametros uteis

- `--model /opt/supervisorio_jetson/models/seu_modelo.pt`
- `--device 0`
- `--conf 0.4`
- `--imgsz 640`
- `--disable-face-recognition`
- `--face-threshold 0.363`
- `--face-score 0.85`

## Observacoes

- a deteccao facial usa `YuNet + SFace` do OpenCV Zoo
- os modelos faciais ONNX sao baixados automaticamente no primeiro start
- a inferencia YOLO depende de `torch`/`ultralytics` estarem funcionais na Jetson
