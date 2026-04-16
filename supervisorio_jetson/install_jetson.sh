#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

python3 -m venv --system-site-packages .venv
source .venv/bin/activate

python -m pip install --upgrade pip wheel
python -m pip install -r requirements-jetson.txt

# On Jetson, torch/opencv usually come from JetPack system packages.
# ultralytics is installed without deps to avoid replacing those vendor packages.
python -m pip install --no-deps ultralytics

mkdir -p faces models

echo "Instalacao concluida."
echo "Execute:"
echo "  ./.venv/bin/python ./run_supervisorio.py --host 0.0.0.0 --port 8080 --camera-source 0"
