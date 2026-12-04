#!/usr/bin/env bash
# Build the Linux version of SnapVanish (single-file executable).
#
#   ./BUILD_LINUX.sh
#
# The executable is written to SnapVanish/dist/VanishCam.
# System packages needed for the GUI/video stack (Arch/CachyOS, Debian/Ubuntu):
#   sudo pacman -S --needed python tk libgl glu libxcb ffmpeg
#   sudo apt install python3-venv python3-tk libgl1 libglib2.0-0 libxcb-cursor0 ffmpeg
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$ROOT_DIR/SnapVanish"
VENV_DIR="$APP_DIR/.venv-linux"
PYTHON="$VENV_DIR/bin/python"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3 non trovato. Installa python3 e riprova." >&2
    exit 1
fi

if [ ! -x "$PYTHON" ]; then
    echo "[Build] Creo l'ambiente Python locale in $VENV_DIR..."
    if ! python3 -m venv "$VENV_DIR"; then
        echo "Impossibile creare il venv. Su Debian/Ubuntu installa python3-venv." >&2
        exit 1
    fi
fi

echo "[Build] Installo le dipendenze di build (serve internet la prima volta)..."
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r "$APP_DIR/requirements.txt" "pyinstaller>=6,<7"

cd "$APP_DIR"

if [ ! -f "models/gesture_recognizer.task" ] || [ ! -f "models/selfie_segmenter_landscape.tflite" ]; then
    echo "[Build] Scarico i modelli MediaPipe necessari..."
    "$PYTHON" -c "from vanish_cam import download_models; download_models()"
fi

echo "[Build] Creo l'eseguibile..."
"$PYTHON" -m PyInstaller --noconfirm --distpath dist --workpath build VanishCam-linux.spec

echo "[Build] Verifico l'eseguibile..."
./dist/VanishCam --self-test

echo
echo "Pronto: $APP_DIR/dist/VanishCam"
echo "Avvio:  $APP_DIR/dist/VanishCam --mode normal"
