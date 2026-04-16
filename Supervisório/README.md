# Supervisorio PPE

Aplicacao web de supervisao para camera e inferencia em tempo real. A ideia e a mesma nos dois ambientes:

- notebook para desenvolvimento e validacao rapida;
- Jetson para execucao continua como servico `systemd`.

## O que esta primeira versao entrega

- backend Python continuo para captura da camera;
- tentativa automatica de carregamento do modelo pose;
- subida rapida do servidor HTTP, com camera e inferencia iniciando em segundo plano;
- dashboard web local com stream MJPEG;
- metricas operacionais: FPS, latencia, pessoas detectadas, frames, uptime e status;
- eventos recentes e modo degradado quando camera ou inferencia caem;
- endpoint `/api/health` para monitoramento simples;
- exemplo de unidade `systemd` para a Jetson.

## Como rodar no notebook

No diretorio raiz do projeto:

```powershell
.\Supervisório\run_notebook.ps1
```

Ou manualmente:

```powershell
.\.venv\Scripts\python.exe .\Supervisório\run_supervisorio.py --host 127.0.0.1 --port 8080 --camera 0
```

Se quiser forcar um modelo especifico:

```powershell
.\.venv\Scripts\python.exe .\Supervisório\run_supervisorio.py --model .\yolo11n-pose.pt
```

Abra:

```text
http://127.0.0.1:8080
```

## Parametros uteis

- `--host 0.0.0.0` expoe o dashboard na rede local.
- `--camera 1` troca o indice da camera.
- `--device cpu` ou `--device cuda:0` define o dispositivo do modelo.
- `--conf 0.4` ajusta a confianca minima.
- `--imgsz 640` ajusta o tamanho de inferencia.
- `--quality 75` reduz o peso do stream MJPEG.
- `--faces-dir .\Supervisório\faces` define a galeria facial.
- `--face-threshold 0.363` ajusta o limiar de reconhecimento facial.
- `--disable-face-recognition` desliga o reconhecimento facial.

## Reconhecimento facial

O supervis\u00f3rio agora suporta reconhecimento facial com os modelos oficiais `YuNet` e `SFace` do OpenCV Zoo.

Como preparar:

1. Coloque imagens faciais em `Supervisório/faces`, uma pasta por pessoa.
2. Inicie o supervis\u00f3rio normalmente.
3. Na primeira execucao, os modelos `.onnx` serao baixados para `Supervisório/models`.

Exemplo de galeria:

```text
Supervisório/faces/
  Moyzes/
    01.jpg
    02.jpg
  Fulano/
    01.png
```

O stream passa a desenhar o box do rosto e o nome reconhecido diretamente na imagem. O backend tambem expoe `face_display` e `face_matches` em `/api/status`.

## Migracao para Jetson

Sugestao pratica:

1. Copiar o projeto para um caminho Linux sem espaco e sem acento, por exemplo `/opt/ppe`.
2. Criar uma `venv` no Linux e instalar as dependencias necessarias para `opencv` e `ultralytics`.
3. Ajustar o arquivo `systemd/supervisorio-ppe.service`.
4. Instalar a unidade:

```bash
sudo cp systemd/supervisorio-ppe.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable supervisorio-ppe
sudo systemctl start supervisorio-ppe
```

5. Verificar:

```bash
systemctl status supervisorio-ppe
journalctl -u supervisorio-ppe -f
```

## Observacoes

- O dashboard continua no ar mesmo se o modelo nao carregar ou a camera cair.
- Quando a inferencia falha, o sistema entra em modo degradado e tenta reconectar o modelo automaticamente.
- O servico atual usa a logica de pose do projeto. Na proxima etapa, podemos conectar regras especificas de EPI, alarmes, historico e gravacao de evidencias.
