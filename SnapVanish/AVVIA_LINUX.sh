#!/usr/bin/env bash
# Linux launcher: creates the local Python environment, installs the
# requirements once, then starts the webcam app with the given arguments.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

VENV_DIR=".venv-linux"
PYTHON="$VENV_DIR/bin/python"

if [ ! -x "$PYTHON" ]; then
    echo "[Vanish Lab] Creo l'ambiente Python locale..."
    if ! python3 -m venv "$VENV_DIR"; then
        echo "[Vanish Lab] Impossibile creare il venv. Su Debian/Ubuntu installa python3-venv." >&2
        exit 1
    fi
fi

if ! "$PYTHON" -c "import cv2, mediapipe, numpy, pygame" >/dev/null 2>&1; then
    echo "[Vanish Lab] Installo i componenti necessari. Serve internet solo questa volta..."
    "$PYTHON" -m pip install --upgrade pip
    "$PYTHON" -m pip install -r requirements.txt
fi

echo "[Vanish Lab] Avvio la webcam..."
exec "$PYTHON" vanish_cam.py "$@"
