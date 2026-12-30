#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
echo "Setup complete. Activate with: source .venv/bin/activate"
echo "If RoboDK is not found, install its Python API with: python -m pip install robodk"
