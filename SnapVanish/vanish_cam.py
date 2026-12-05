"""Webcam locale: dissolvenza avviata dal gesto con indice e medio a V."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

try:
    from .goku_effect import (
        EFFECT_SECONDS as GOKU_SECONDS, HOLD_SECONDS as GOKU_HOLD_SECONDS,
        MIN_FINGER_SCORE as GOKU_FINGER_SCORE, fingers_on_forehead,
        forehead_anchor, render_teleport,
    )
    from .naruto_effect import (
        EFFECT_SECONDS, joined_hands_from_landmarks, landed_log_anchor,
        load_log, overlay_log, render_substitution, substitution_anchor,
    )
    from .vanish_sound import GOKU_SOUND_PATH, SOUND_PATH, VanishSound
except ImportError:
    from goku_effect import (
        EFFECT_SECONDS as GOKU_SECONDS, HOLD_SECONDS as GOKU_HOLD_SECONDS,
        MIN_FINGER_SCORE as GOKU_FINGER_SCORE, fingers_on_forehead,
        forehead_anchor, render_teleport,
    )
    from naruto_effect import (
        EFFECT_SECONDS, joined_hands_from_landmarks, landed_log_anchor,
        load_log, overlay_log, render_substitution, substitution_anchor,
    )
    from vanish_sound import GOKU_SOUND_PATH, SOUND_PATH, VanishSound


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
WINDOW_NAME = "Webcam - Anteprima"

SEGMENTER_MODEL = MODEL_DIR / "selfie_segmenter_landscape.tflite"
GESTURE_MODEL = MODEL_DIR / "gesture_recognizer.task"
HAND_MODEL = APP_DIR / "hand_landmarker.task"
FACE_MODEL = APP_DIR / "face_landmarker.task"

MODEL_URLS = {
    SEGMENTER_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
        "selfie_segmenter_landscape/float16/latest/"
        "selfie_segmenter_landscape.tflite"
    ),
    GESTURE_MODEL: (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/1/gesture_recognizer.task"
    ),
}

CALIBRATION_SECONDS = 4.0
BACKGROUND_SAMPLE_SECONDS = 0.55
VANISH_SECONDS = 3.6
GESTURE_INTERVAL_SECONDS = 0.14
GOKU_INTERVAL_SECONDS = 0.08
GOKU_ANCHOR_MEMORY_SECONDS = 2.0
# A clean plate may not contain more than 10% of a person; an empty room
# measures ~2%, a person in frame 15-35%. Otherwise the "vanish" would swap
# the live body for a still photo of the same body.
BACKGROUND_PERSON_LIMIT = 0.10
# The clean plate belongs to the room it was captured in. A new room changes
# almost every pixel (measured: ~50 median), while a body covering even 60% of
# the frame and a +/-20% lighting change stay under 32 when the low percentile
# is used, so the check reads that percentile instead of the whole picture.
SCENE_CHANGE_THRESHOLD = 40.0
SCENE_LOW_PERCENTILE = 20
SCENE_CHECK_SECONDS = 0.15
SCENE_SETTLE_SECONDS = 1.2
SCENE_GRACE_SECONDS = 2.0
SCENE_SAMPLE_DIVISOR = 8


@dataclass
class AppState:
    phase: str = "calibrating"
    calibration_started: float = 0.0
    vanish_started: float | None = None
    last_gesture_check: float = 0.0
    fullscreen: bool = False


def positive_fps(value: str) -> float:
    fps = float(value)
    if not np.isfinite(fps) or not 1 <= fps <= 120:
        raise argparse.ArgumentTypeError("Gli FPS devono essere compresi tra 1 e 120.")
    return fps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scegli Normal Vanish, Naruto Vanish o Goku Vanish per la webcam."
    )
    parser.add_argument("--camera", type=int, default=0, help="Indice della webcam")
    parser.add_argument("--width", type=int, default=960, help="Larghezza video")
    parser.add_argument("--height", type=int, default=540, help="Altezza video")
    parser.add_argument(
        "--fullscreen", action="store_true", help="Avvia a schermo intero"
    )
    parser.add_argument(
        "--no-mirror", action="store_true", help="Non specchiare la webcam"
    )
    parser.add_argument("--fps", type=positive_fps, default=30.0, help="FPS massimi dell'uscita virtuale (default: 30)")
    parser.add_argument(
        "--virtual-camera", action=argparse.BooleanOptionalAction, default=None,
        help="Richiede la webcam virtuale; per default si attiva se disponibile. --no-virtual-camera la disattiva",
    )
    parser.add_argument(
        "--virtual-backend", choices=("obs", "unitycapture", "v4l2loopback"),
        help="Driver della webcam virtuale da usare",
    )
    parser.add_argument("--virtual-device", help="Nome del dispositivo virtuale da usare")
    parser.add_argument(
        "--mode", choices=("normal", "naruto", "goku"),
        help="Salta il menu iniziale e avvia direttamente la modalità scelta",
    )
    parser.add_argument(
        "--gesture-debug", action="store_true",
        help="Stampa nel terminale lo stato del riconoscimento (senza scritte nel video)",
    )
    parser.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def choose_mode() -> str | None:
    """Simple keyboard/mouse menu shown before the clean camera feed."""
    title = "Scegli effetto"
    selected = [None]
    window = np.zeros((520, 700, 3), dtype=np.uint8)
    window[:] = (26, 29, 34)
    cv2.putText(window, "SCEGLI IL TUO VANISH", (68, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (236, 239, 242), 2, cv2.LINE_AA)
    buttons = (
        ("normal", "1  NORMAL VANISH", "Segno a V  /  dissolvenza", 130),
        ("naruto", "2  NARUTO VANISH", "Mani unite  /  tronco e fumo", 245),
        ("goku", "3  GOKU VANISH", "Due dita sulla fronte  /  teletrasporto", 360),
    )
    for mode, heading, detail, top in buttons:
        cv2.rectangle(window, (65, top), (635, top + 94), (48, 54, 62), -1, cv2.LINE_AA)
        cv2.rectangle(window, (65, top), (635, top + 94), (111, 142, 153), 2, cv2.LINE_AA)
        cv2.putText(window, heading, (90, top + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.77, (240, 245, 247), 2, cv2.LINE_AA)
        cv2.putText(window, detail, (90, top + 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.53, (179, 195, 201), 1, cv2.LINE_AA)

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONUP and 65 <= x <= 635:
            for mode, _, _, top in buttons:
                if top <= y <= top + 94:
                    selected[0] = mode

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, on_mouse)
    try:
        while selected[0] is None:
            cv2.imshow(title, window)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("1"):
                selected[0] = "normal"
            elif key == ord("2"):
                selected[0] = "naruto"
            elif key == ord("3"):
                selected[0] = "goku"
            elif key in (ord("q"), 27):
                return None
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
        return selected[0]
    finally:
        cv2.destroyWindow(title)


def virtual_camera_help(error: Exception) -> str:
    """Explain the missing virtual-camera driver for the current platform."""
    if platform.system() == "Linux":
        return (
            "Webcam virtuale non disponibile. Installa pyvirtualcam e carica il "
            "modulo v4l2loopback: sudo modprobe v4l2loopback video_nr=10 "
            "card_label=SnapVanish exclusive_caps=1 (dispositivo /dev/video10). "
            "Avvia da AVVIA_LINUX.sh per installare le dipendenze. "
            f"Dettaglio: {error}"
        )
    return (
        "Webcam virtuale non disponibile. Installa OBS Studio (con il driver "
        "OBS Virtual Camera) oppure Unity Capture. Se usi OBS Virtual Camera, "
        "ferma 'Avvia fotocamera virtuale' in OBS. "
        "Avvia da AVVIA_LOCALE.bat per installare pyvirtualcam. "
        f"Dettaglio: {error}"
    )


def open_virtual_camera(args: argparse.Namespace, width: int, height: int):
    if args.virtual_camera is False:
        return None
    try:
        import pyvirtualcam

        camera = pyvirtualcam.Camera(
            width=width, height=height, fps=args.fps,
            fmt=pyvirtualcam.PixelFormat.BGR,
            backend=args.virtual_backend, device=args.virtual_device,
        )
    except (ImportError, RuntimeError, OSError, ValueError) as error:
        message = virtual_camera_help(error)
        if args.virtual_camera is True or args.virtual_backend or args.virtual_device:
            raise RuntimeError(message) from error
        print(f"[Webcam] {message}\n[Webcam] Proseguo con l'anteprima locale.")
        return None
    print(f"[Webcam] Uscita virtuale attiva: {camera.device} ({width}x{height}, {args.fps:g} FPS massimi)")
    return camera


def send_virtual_frame(camera, frame: np.ndarray) -> None:
    if frame.shape[:2] != (camera.height, camera.width):
        frame = cv2.resize(frame, (camera.width, camera.height), interpolation=cv2.INTER_LINEAR)
    camera.send(np.ascontiguousarray(frame))


def download_models(mode: str = "normal") -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for destination, url in MODEL_URLS.items():
        if mode != "normal" and destination == GESTURE_MODEL:
            continue
        if destination.exists() and destination.stat().st_size > 100_000:
            continue

        temporary = destination.with_suffix(destination.suffix + ".part")
        print(f"[Vanish Lab] Scarico {destination.name}...")
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "Vanish-Lab/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                total = int(response.headers.get("Content-Length", 0))
                received = 0
                with temporary.open("wb") as output:
                    while chunk := response.read(1024 * 256):
                        output.write(chunk)
                        received += len(chunk)
                        if total:
                            percent = int(received * 100 / total)
                            print(f"\r  {percent:3d}%", end="", flush=True)
            print()
            os.replace(temporary, destination)
        except (OSError, urllib.error.URLError) as error:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(
                "Non riesco a scaricare i modelli MediaPipe. "
                "Controlla la connessione internet e riprova."
            ) from error


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    system = platform.system()
    if system == "Windows":
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(index)
    elif system == "Linux":
        # V4L2 e il backend nativo; il fallback automatico copre FFmpeg/GStreamer.
        capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(index)
    else:
        capture = cv2.VideoCapture(index)

    if not capture.isOpened():
        if system == "Linux":
            raise RuntimeError(
                f"Webcam {index} non disponibile su /dev/video{index}. "
                "Controlla 'v4l2-ctl --list-devices', i permessi (gruppo video) e le "
                "altre app che usano la webcam, oppure prova --camera 2."
            )
        raise RuntimeError(
            f"Webcam {index} non disponibile. Chiudi le altre app oppure prova --camera 1."
        )

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def hand_landmarker_options() -> vision.HandLandmarkerOptions:
    return vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.45,
    )


def create_tasks(
    mode: str = "normal",
) -> tuple[vision.ImageSegmenter, MultiViewGestureRecognizer | MultiViewHandLandmarker | GokuPoseRecognizer]:
    segmenter_options = vision.ImageSegmenterOptions(
        base_options=python.BaseOptions(model_asset_path=str(SEGMENTER_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        output_confidence_masks=True,
        output_category_mask=False,
    )
    if mode in ("naruto", "goku") and not HAND_MODEL.is_file():
        raise RuntimeError(f"Modello delle mani non trovato: {HAND_MODEL}")

    segmenter = vision.ImageSegmenter.create_from_options(segmenter_options)
    try:
        if mode == "goku":
            if not FACE_MODEL.is_file():
                raise RuntimeError(f"Modello del volto non trovato: {FACE_MODEL}")
            hands = vision.HandLandmarker.create_from_options(hand_landmarker_options())
            try:
                face = vision.FaceLandmarker.create_from_options(
                    vision.FaceLandmarkerOptions(
                        base_options=python.BaseOptions(model_asset_path=str(FACE_MODEL)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_faces=1,
                        min_face_detection_confidence=0.4,
                        min_face_presence_confidence=0.4,
                        min_tracking_confidence=0.4,
                    )
                )
            except Exception:
                hands.close()
                raise
            return segmenter, GokuPoseRecognizer(hands, face)

        if mode == "naruto":
            options = hand_landmarker_options()
            task_class = vision.HandLandmarker
            wrapper_class = MultiViewHandLandmarker
        else:
            classifier_options = mp.tasks.components.processors.ClassifierOptions(
                score_threshold=0.55,
                category_allowlist=["Victory"],
            )
            options = vision.GestureRecognizerOptions(
                base_options=python.BaseOptions(model_asset_path=str(GESTURE_MODEL)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
                min_tracking_confidence=0.5,
                canned_gesture_classifier_options=classifier_options,
            )
            task_class = vision.GestureRecognizer
            wrapper_class = MultiViewGestureRecognizer

        primary = task_class.create_from_options(options)
        try:
            alternate = task_class.create_from_options(
                replace(options, running_mode=vision.RunningMode.IMAGE)
            )
        except Exception:
            primary.close()
            raise
        return segmenter, wrapper_class(primary, alternate)
    except Exception:
        segmenter.close()
        raise


def smoothstep(edge0: float, edge1: float, values: np.ndarray) -> np.ndarray:
    values = np.clip((values - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def ease_in_out_cubic(value: float) -> float:
    if value < 0.5:
        return 4.0 * value * value * value
    return 1.0 - ((-2.0 * value + 2.0) ** 3) / 2.0


def make_dissolve_fields(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7391)
    y, x = np.mgrid[0:height, 0:width]
    y_normal = y.astype(np.float32) / max(height - 1, 1)
    x_normal = x.astype(np.float32) / max(width - 1, 1)
    low_noise = rng.random((max(2, height // 10), max(2, width // 10)), dtype=np.float32)
    low_noise = cv2.resize(low_noise, (width, height), interpolation=cv2.INTER_CUBIC)
    fine_noise = rng.random((height, width), dtype=np.float32)
    field = (
        (1.0 - y_normal) * 0.72
        + low_noise * 0.17
        + fine_noise * 0.08
        + np.sin(x_normal * 18.0) * 0.025
    )
    return np.clip(field, 0.0, 1.0), fine_noise


def person_mask(
    segmenter: vision.ImageSegmenter,
    image: mp.Image,
    timestamp_ms: int,
    width: int,
    height: int,
) -> np.ndarray:
    result = segmenter.segment_for_video(image, timestamp_ms)
    if not result.confidence_masks:
        return np.zeros((height, width), dtype=np.float32)
    raw = np.squeeze(result.confidence_masks[0].numpy_view()).astype(np.float32)
    resized = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR)
    resized = cv2.GaussianBlur(resized, (0, 0), sigmaX=2.2, sigmaY=2.2)
    return np.clip((resized - 0.12) / 0.68, 0.0, 1.0)


def background_person_coverage(
    segmenter: vision.ImageSegmenter,
    image: mp.Image,
    timestamp_ms: int,
    width: int,
    height: int,
) -> float:
    """Fraction of the frame covered by a person (0.0 for an empty room)."""
    return float((person_mask(segmenter, image, timestamp_ms, width, height) > 0.5).mean())


def _fill_from_edges(frame: np.ndarray, solid: np.ndarray) -> np.ndarray:
    """Stretch the real pixels just outside a silhouette back across it.

    Every masked row becomes a linear ramp between the closest clean pixels on
    its left and right, so walls keep their colour and their edges instead of
    turning into the smear that inpainting a whole body produces. Rows with no
    clean pixel at all are filled from the nearest clean rows above and below.
    """
    height, width = solid.shape
    filled = frame.copy()
    columns = np.broadcast_to(np.arange(width), (height, width))
    known = ~solid

    left = np.maximum.accumulate(np.where(known, columns, -1), axis=1)
    right = np.minimum.accumulate(np.where(known, columns, width)[:, ::-1], axis=1)[:, ::-1]
    left_ok, right_ok = left >= 0, right < width
    left_c = np.clip(left, 0, width - 1)
    right_c = np.clip(right, 0, width - 1)
    left_values = np.take_along_axis(frame, left_c[:, :, None], axis=1).astype(np.float32)
    right_values = np.take_along_axis(frame, right_c[:, :, None], axis=1).astype(np.float32)
    weight = ((columns - left_c) / np.maximum(right_c - left_c, 1))[:, :, None]
    ramp = left_values * (1.0 - weight) + right_values * weight
    ramp = np.where(left_ok[:, :, None], ramp, right_values)
    ramp = np.where(right_ok[:, :, None], ramp, left_values)
    usable = solid & (left_ok | right_ok)
    filled[usable] = np.rint(np.clip(ramp[usable], 0, 255)).astype(np.uint8)

    remaining = solid & ~usable
    if remaining.any():
        rows = np.broadcast_to(np.arange(height)[:, None], (height, width))
        open_pixels = ~remaining
        above = np.maximum.accumulate(np.where(open_pixels, rows, -1), axis=0)
        below = np.minimum.accumulate(
            np.where(open_pixels, rows, height)[::-1], axis=0
        )[::-1]
        above_c = np.clip(above, 0, height - 1)
        below_c = np.clip(below, 0, height - 1)
        top = np.take_along_axis(filled, above_c[:, :, None], axis=0).astype(np.float32)
        bottom = np.take_along_axis(filled, below_c[:, :, None], axis=0).astype(np.float32)
        weight = ((rows - above_c) / np.maximum(below_c - above_c, 1))[:, :, None]
        ramp = top * (1.0 - weight) + bottom * weight
        ramp = np.where((above >= 0)[:, :, None], ramp, bottom)
        ramp = np.where((below < height)[:, :, None], ramp, top)
        filled[remaining] = np.rint(np.clip(ramp[remaining], 0, 255)).astype(np.uint8)
    return filled


def build_clean_plate(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rebuild the room behind a person who is still in frame.

    Used when the 4 second capture still contains someone: the silhouette is
    replaced by the room around it, never by a blurred inpaint, which left a
    soft patch exactly where the head had been. The vanish therefore reveals a
    sharp background even without stepping out of the frame.
    """
    binary = (mask > 0.45).astype(np.uint8) * 255
    if not binary.any():
        return frame.copy()
    binary = cv2.dilate(binary, np.ones((9, 9), np.uint8), iterations=2)
    solid = binary > 0
    repaired = _fill_from_edges(frame, solid)
    feather = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 2.0)[:, :, None]
    return np.rint(
        frame.astype(np.float32) * (1.0 - feather)
        + repaired.astype(np.float32) * feather
    ).astype(np.uint8)


def background_has_person(
    segmenter: vision.ImageSegmenter,
    frame: np.ndarray,
    timestamp_ms: int,
) -> bool:
    """True when the captured clean plate still contains a person."""
    height, width = frame.shape[:2]
    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    )
    return background_person_coverage(segmenter, image, timestamp_ms, width, height) > BACKGROUND_PERSON_LIMIT


def scene_mismatch(frame: np.ndarray, background: np.ndarray) -> float:
    """Typical colour gap between the live room and the stored clean plate.

    A person in frame only hides part of the room, so the low percentile stays
    near zero for the same room and jumps when the whole scene changes.
    """
    height, width = frame.shape[:2]
    small = cv2.resize(
        frame, (max(1, width // SCENE_SAMPLE_DIVISOR), max(1, height // SCENE_SAMPLE_DIVISOR)),
        interpolation=cv2.INTER_AREA,
    ).astype(np.int16)
    reference = cv2.resize(
        background, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA
    ).astype(np.int16)
    difference = np.abs(small - reference).mean(axis=2)
    return float(np.percentile(difference, SCENE_LOW_PERCENTILE))


def alpha_composite(person: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha_3 = alpha[:, :, None]
    return (
        person.astype(np.float32) * alpha_3
        + background.astype(np.float32) * (1.0 - alpha_3)
    ).astype(np.uint8)


def apply_dissolve(
    frame: np.ndarray,
    background: np.ndarray,
    mask: np.ndarray,
    progress: float,
    field: np.ndarray,
    sparkle_noise: np.ndarray,
) -> np.ndarray:
    if progress <= 0.002:
        return alpha_composite(frame, background, mask)
    if progress >= 0.999:
        return background.copy()

    points = cv2.findNonZero((mask > 0.01).astype(np.uint8))
    if points is None:
        return background.copy()
    x, y, width, height = cv2.boundingRect(points)
    left, top = max(0, x - 18), max(0, y - 18)
    right = min(mask.shape[1], x + width + 18)
    bottom = min(mask.shape[0], y + height + 18)
    area = np.s_[top:bottom, left:right]
    mask = mask[area]
    field = field[area]
    sparkle_noise = sparkle_noise[area]
    eased = ease_in_out_cubic(progress)
    survival = smoothstep(eased - 0.055, eased + 0.055, field)
    alpha = mask * survival
    output = alpha_composite(frame[area], background[area], alpha)
    edge = (
        (np.abs(field - eased) < 0.018)
        & (mask > 0.48)
        & (sparkle_noise > 0.54)
    ).astype(np.float32)
    glow = cv2.GaussianBlur(edge, (0, 0), sigmaX=5.0, sigmaY=5.0)
    glow = np.clip(glow * 5.0 + edge, 0.0, 1.0)[:, :, None]
    cyan = np.full_like(output, (255, 228, 92), dtype=np.uint8)
    result = np.clip(
        output.astype(np.float32) * (1.0 - glow * 0.8)
        + cyan.astype(np.float32) * glow * 0.8,
        0,
        255,
    ).astype(np.uint8)
    canvas = background.copy()
    canvas[area] = result
    return canvas


def victory_landmark_score(points: np.ndarray) -> float:
    """Riconosci indice e medio distesi usando distanze 3D, non l'orientamento."""
    if points.shape != (21, 3) or not np.isfinite(points).all():
        return 0.0

    straightness = []
    extended = []
    folded = []
    lengths = []
    # MCP, PIP, DIP e punta: indice, medio, anulare, mignolo.
    for index, base in enumerate((5, 9, 13, 17)):
        finger = points[base : base + 4]
        length = float(np.linalg.norm(np.diff(finger, axis=0), axis=1).sum())
        if length < 1e-6:
            if index < 2:
                return 0.0
            straightness.append(0.0)
            lengths.append(0.0)
            extended.append(False)
            folded.append(True)
            continue
        ratio = float(np.linalg.norm(finger[3] - finger[0])) / length
        tip_distance = float(np.linalg.norm(finger[3] - points[0]))
        joint_distance = float(np.linalg.norm(finger[1] - points[0]))
        straightness.append(ratio)
        lengths.append(length)
        extended.append(ratio >= 0.82 and tip_distance > joint_distance * 1.10)
        folded.append(ratio < 0.78 or tip_distance <= joint_distance * 1.05)

    # Di lato le dita ripiegate possono apparire dritte ma molto corte:
    # non pretendere articolazioni ben visibili per anulare e mignolo.
    reference_length = min(lengths[:2])
    for index, base in ((2, 13), (3, 17)):
        reach = float(np.linalg.norm(points[base + 3] - points[base]))
        folded[index] = folded[index] or reach < reference_length * 0.65
    if not (extended[0] and extended[1] and folded[2] and folded[3]):
        return 0.0
    # Le due punte devono essere separate; il pollice puo' restare nascosto.
    separation = float(np.linalg.norm(points[8] - points[12]))
    if separation < min(lengths[:2]) * 0.20:
        return 0.0
    # Qualita' geometrica delle dita distese, non probabilita' del classificatore.
    return float(np.clip(min(straightness[:2]), 0.0, 1.0))


def classify_gesture_result(
    result: vision.GestureRecognizerResult,
    image: mp.Image,
) -> tuple[str, float]:
    # I landmark vengono restituiti anche quando il classificatore non riconosce
    # "Victory" (ad esempio con il dorso della mano rivolto alla webcam).
    for landmarks in result.hand_world_landmarks:
        points = np.array([(point.x, point.y, point.z) for point in landmarks])
        score = victory_landmark_score(points)
        if score:
            return "Victory", score
    # Controlla SEMPRE anche la geometria visibile: la profondita' stimata
    # puo' essere imprecisa quando palmo e dita piegate sono nascosti.
    for landmarks in result.hand_landmarks:
        points = np.array([(point.x * image.width, point.y * image.height, 0.0)
                           for point in landmarks])
        score = victory_landmark_score(points)
        if score:
            return "Victory", score
    for categories in result.gestures:
        for category in categories:
            if category.category_name == "Victory" and category.score >= 0.62:
                return "Victory", float(category.score)
    if result.hand_landmarks or result.hand_world_landmarks:
        return "Hand_Detected", 0.0
    return "No_Hand", 0.0


class MultiViewGestureRecognizer:
    """Riprova la rilevazione su fotogrammi ruotati senza alterare il tracking."""

    def __init__(self, primary, alternate):
        self.primary = primary
        self.alternate = alternate
        self.preferred_rotation: int | None = None
        self.preferred_crop: str | None = None
        self.next_retry_ms = 0
        self.retry_cursor = 0

    def recognize_gesture(self, image: mp.Image, timestamp_ms: int) -> tuple[str, float]:
        result = self.primary.recognize_for_video(image, timestamp_ms)
        best = classify_gesture_result(result, image)
        if best[0] == "Victory":
            self.preferred_rotation = None
            self.preferred_crop = None
            return best
        if timestamp_ms < self.next_retry_ms:
            return best

        # IMAGE forza una nuova rilevazione; il modello VIDEO resta sul frame
        # originale. Evita timestamp/tracking incoerenti tra rotazioni diverse.
        rgb = image.numpy_view()
        height, width = rgb.shape[:2]
        # Il palmo nella posa laterale e' spesso troppo piccolo nel frame
        # completo. I due ritagli inferiori si sovrappongono e coprono entrambe
        # le mani, anche quando l'immagine e' specchiata.
        crops = {
            "full": rgb,
            "lower_left": rgb[int(height * 0.28):, :int(width * 0.78)],
            "lower_right": rgb[int(height * 0.28):, int(width * 0.22):],
        }
        views = [("full", rotation) for rotation in (0, 1, 3, 2)]
        views += [(crop, rotation) for crop in ("lower_left", "lower_right")
                  for rotation in (0, 1, 3)]
        preferred = (self.preferred_crop, self.preferred_rotation)
        selected = []
        if preferred in views:
            selected.append(preferred)
        # Spread the expensive IMAGE attempts over successive video frames.
        while len(selected) < 3:
            view = views[self.retry_cursor % len(views)]
            self.retry_cursor += 1
            if view not in selected:
                selected.append(view)
        for crop, rotation in selected:
            rotated = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(np.rot90(crops[crop], rotation)),
            )
            result = self.alternate.recognize(rotated)
            candidate = classify_gesture_result(result, rotated)
            if candidate[0] == "Victory":
                self.preferred_rotation = rotation
                self.preferred_crop = crop
                self.next_retry_ms = timestamp_ms + int(GESTURE_INTERVAL_SECONDS * 1000)
                return candidate
            if candidate[0] == "Hand_Detected":
                best = candidate
        self.preferred_rotation = None
        self.preferred_crop = None
        self.next_retry_ms = timestamp_ms + int(GESTURE_INTERVAL_SECONDS * 1000)
        return best

    def close(self) -> None:
        try:
            self.primary.close()
        finally:
            self.alternate.close()


class MultiViewHandLandmarker:
    """Track two hands in video and retry difficult views with the hand model."""

    def __init__(self, primary, alternate):
        self.primary = primary
        self.alternate = alternate
        self.preferred_view: tuple[str, int] | None = None
        self.next_retry_ms = 0
        self.last_hand_count = 0
        self.retry_cursor = 0

    def recognize_joined_hands(self, image: mp.Image, timestamp_ms: int) -> bool:
        result = self.primary.detect_for_video(image, timestamp_ms)
        self.last_hand_count = len(result.hand_landmarks)
        if joined_hands_from_landmarks(result.hand_landmarks, image.width, image.height):
            self.preferred_view = None
            return True
        if timestamp_ms < self.next_retry_ms:
            return False

        rgb = image.numpy_view()
        height, width = rgb.shape[:2]
        views = {
            "full": rgb,
            "center": rgb[int(height * 0.18):, int(width * 0.12):int(width * 0.88)],
            "lower_left": rgb[int(height * 0.22):, :int(width * 0.78)],
            "lower_right": rgb[int(height * 0.22):, int(width * 0.22):],
        }
        attempts = [("full", rotation) for rotation in (1, 3, 2)]
        attempts += [("center", rotation) for rotation in (0, 1, 3)]
        attempts += [("lower_left", 0), ("lower_right", 0)]
        selected = []
        if self.preferred_view in attempts:
            selected.append(self.preferred_view)
        while len(selected) < 2:
            view = attempts[self.retry_cursor % len(attempts)]
            self.retry_cursor += 1
            if view not in selected:
                selected.append(view)
        for crop, rotation in selected:
            rotated = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(np.rot90(views[crop], rotation)),
            )
            result = self.alternate.detect(rotated)
            self.last_hand_count = max(self.last_hand_count, len(result.hand_landmarks))
            if joined_hands_from_landmarks(result.hand_landmarks, rotated.width, rotated.height):
                self.preferred_view = (crop, rotation)
                self.next_retry_ms = timestamp_ms + 90
                return True
        self.preferred_view = None
        self.next_retry_ms = timestamp_ms + 80
        return False

    def close(self) -> None:
        try:
            self.primary.close()
        finally:
            self.alternate.close()


def pose_at_anchor(
    hand_landmarks,
    forehead,
    face_size: float,
    width: int,
    height: int,
) -> bool:
    """Two extended fingers resting on the forehead at a known anchor."""
    for hand in hand_landmarks or []:
        if len(hand) != 21:
            continue
        points = np.array([(point.x * width, point.y * height, 0.0) for point in hand])
        if victory_landmark_score(points) < GOKU_FINGER_SCORE:
            continue
        if fingers_on_forehead(points[[8, 12], :2], forehead, face_size):
            return True
    return False


def detect_goku_pose(
    face_landmarks,
    hand_landmarks,
    width: int,
    height: int,
) -> bool:
    """Two extended fingers resting on a visible forehead."""
    faces = face_landmarks or []
    if not faces:
        return False
    anchor = forehead_anchor(faces[0], width, height)
    if anchor is None:
        return False
    return pose_at_anchor(hand_landmarks, anchor[0], anchor[1], width, height)


class GokuPoseRecognizer:
    """Face and hand landmarks, with hold timing for the forehead pose."""

    def __init__(self, hands, face):
        self.hands = hands
        self.face = face
        self.pose_since: float | None = None
        self.last_pose = False
        self.holding = False
        self.last_anchor = None
        self.anchor_seen_at = float("-inf")

    def recognize_pose(self, image: mp.Image, timestamp_ms: int, now: float) -> bool:
        hand_result = self.hands.detect_for_video(image, timestamp_ms)
        face_result = self.face.detect_for_video(image, timestamp_ms)
        faces = face_result.face_landmarks or []
        anchor = forehead_anchor(faces[0], image.width, image.height) if faces else None
        if anchor is not None:
            self.last_anchor = anchor
            self.anchor_seen_at = now
        elif now - self.anchor_seen_at > GOKU_ANCHOR_MEMORY_SECONDS:
            # The hand covering the forehead can hide the face for a moment;
            # keep the last forehead long enough to survive that.
            self.last_anchor = None
        pose = False
        if self.last_anchor is not None:
            pose = pose_at_anchor(
                hand_result.hand_landmarks, self.last_anchor[0], self.last_anchor[1],
                image.width, image.height,
            )
        self.last_pose = pose
        if not pose:
            self.pose_since = None
            self.holding = False
            return False
        if self.pose_since is None:
            self.pose_since = now
        self.holding = now - self.pose_since >= GOKU_HOLD_SECONDS
        return self.holding

    def close(self) -> None:
        try:
            self.hands.close()
        finally:
            self.face.close()


def start_goku_on_pose(state: AppState, holding: bool, now: float) -> bool:
    """Start the teleport only once the forehead pose has been held."""
    if state.phase == "ready" and holding:
        state.phase = "goku_vanishing"
        state.vanish_started = now
        return True
    return False


def recognize_gesture(
    recognizer: MultiViewGestureRecognizer,
    image: mp.Image,
    timestamp_ms: int,
) -> tuple[str, float]:
    if isinstance(recognizer, MultiViewGestureRecognizer):
        return recognizer.recognize_gesture(image, timestamp_ms)
    return classify_gesture_result(recognizer.recognize_for_video(image, timestamp_ms), image)


def start_vanish_on_gesture(state: AppState, name: str, score: float, now: float) -> bool:
    """Avvia la dissolvenza al primo riconoscimento affidabile della V."""
    if state.phase == "ready" and name == "Victory" and score >= 0.62:
        state.phase = "vanishing"
        state.vanish_started = now
        return True
    return False


def start_naruto_on_join(state: AppState, joined: bool, now: float) -> bool:
    if state.phase == "ready" and joined:
        state.phase = "naruto_vanishing"
        state.vanish_started = now
        return True
    return False


def set_fullscreen(enabled: bool) -> None:
    mode = cv2.WINDOW_FULLSCREEN if enabled else cv2.WINDOW_NORMAL
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)


def audio_decoder_available() -> bool:
    """True when pygame.mixer or the ffplay fallback can decode the sounds."""
    try:
        import pygame.mixer  # noqa: F401  (pygame can ship without SDL2_mixer)
        from pygame import mixer
        mixer.get_init()
        return True
    except (ImportError, NotImplementedError):
        return shutil.which("ffplay") is not None


def self_test() -> int:
    """Check bundled resources and model initialization without opening a webcam."""
    required = (
        SEGMENTER_MODEL, GESTURE_MODEL, HAND_MODEL, FACE_MODEL, SOUND_PATH,
        GOKU_SOUND_PATH,
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Risorse mancanti: {', '.join(missing)}")
    load_log()
    if not audio_decoder_available():
        raise RuntimeError(
            "Nessun decoder audio per gli effetti: installa pygame con il mixer "
            "oppure ffmpeg (comando ffplay)."
        )
    for mode in ("normal", "naruto", "goku"):
        segmenter, recognizer = create_tasks(mode)
        try:
            recognizer.close()
        finally:
            segmenter.close()
    print("[Webcam] Self-test completato: modelli, asset e audio presenti.")
    return 0


def run() -> int:
    args = parse_args()
    if getattr(args, "self_test", False):
        return self_test()
    mode = args.mode or choose_mode()
    if mode is None:
        return 0
    with ExitStack() as resources:
        return run_camera(args, resources, mode)


def run_camera(args: argparse.Namespace, resources: ExitStack, mode: str) -> int:
    download_models(mode)
    capture = open_camera(args.camera, args.width, args.height)
    resources.callback(capture.release)
    capture.set(cv2.CAP_PROP_FPS, args.fps)
    segmenter, recognizer = create_tasks(mode)
    resources.callback(segmenter.close)
    resources.callback(recognizer.close)
    log_sprite = load_log() if mode == "naruto" else None
    vanish_sound = None
    if mode in ("naruto", "goku"):
        # Naruto uses the substitution MP3, Goku the Instant Transmission whoosh.
        sound_path = GOKU_SOUND_PATH if mode == "goku" else SOUND_PATH
        try:
            vanish_sound = VanishSound(sound_path)
        except RuntimeError as error:
            # Linux senza server audio (o senza pygame/ffplay): nessun blocco.
            print(f"[Audio] {error}\n[Audio] Proseguo senza effetto sonoro.")
        else:
            resources.callback(vanish_sound.close)
    resources.callback(cv2.destroyAllWindows)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, args.width, args.height)

    state = AppState(
        calibration_started=time.perf_counter(), fullscreen=args.fullscreen
    )
    if state.fullscreen:
        set_fullscreen(True)

    background: np.ndarray | None = None
    background_samples: list[np.ndarray] = []
    last_mask: np.ndarray | None = None
    last_mask_at = float("-inf")
    dissolve_field: np.ndarray | None = None
    sparkle_noise: np.ndarray | None = None
    log_anchor: tuple[int, int, int] | None = None
    log_cache: dict[int, np.ndarray] = {}
    vanished_frame: np.ndarray | None = None
    virtual_camera = None
    virtual_camera_initialized = False
    calibration_remaining = None
    last_gesture_report = 0.0
    last_scene_check = 0.0
    scene_changed_since: float | None = None
    scene_grace_until = 0.0
    started = time.perf_counter()
    print("[Webcam] Esci dall'inquadratura per 4 secondi: acquisisco lo sfondo.")
    print("[Webcam] Comandi nella finestra: SPAZIO nuovo sfondo, R riappari, V svanisci, F fullscreen, Q esci.")
    print("[Webcam] Se cambi stanza lo sfondo viene riacquisito da solo.")

    try:
        while True:
            ok, camera_frame = capture.read()
            if not ok:
                raise RuntimeError("La webcam ha smesso di restituire immagini.")

            if not args.no_mirror:
                camera_frame = cv2.flip(camera_frame, 1)

            height, width = camera_frame.shape[:2]
            if not virtual_camera_initialized:
                virtual_camera = open_virtual_camera(args, width, height)
                virtual_camera_initialized = True
                if virtual_camera is not None:
                    resources.callback(virtual_camera.close)
            if mode == "normal" and (dissolve_field is None or dissolve_field.shape != (height, width)):
                dissolve_field, sparkle_noise = make_dissolve_fields(height, width)
            now = time.perf_counter()

            # The plate was captured in one room; a different room would replay
            # the old one after vanishing, so re-acquire when the scene stops
            # matching for a moment.
            if (
                background is not None
                and state.phase in ("ready", "vanished")
                and now >= scene_grace_until
                and now - last_scene_check >= SCENE_CHECK_SECONDS
            ):
                last_scene_check = now
                if scene_mismatch(camera_frame, background) >= SCENE_CHANGE_THRESHOLD:
                    if scene_changed_since is None:
                        scene_changed_since = now
                    if now - scene_changed_since >= SCENE_SETTLE_SECONDS:
                        print(
                            "[Webcam] Stanza diversa: acquisisco il nuovo sfondo. "
                            "Esci dall'inquadratura."
                        )
                        state.phase = "calibrating"
                        state.calibration_started = now
                        state.vanish_started = None
                        log_anchor = None
                        last_mask = None
                        last_mask_at = float("-inf")
                        vanished_frame = None
                        background_samples.clear()
                        calibration_remaining = None
                        scene_changed_since = None
                        scene_grace_until = now + SCENE_GRACE_SECONDS
                else:
                    scene_changed_since = None

            elapsed_ms = int((now - started) * 1000)
            mp_image = None

            if state.phase == "calibrating":
                elapsed = now - state.calibration_started
                remaining = max(0, int(np.ceil(CALIBRATION_SECONDS - elapsed)))
                if remaining != calibration_remaining:
                    print(
                        f"[Webcam] Acquisizione sfondo: {remaining} secondi. "
                        "Esci dall'inquadratura."
                    )
                    calibration_remaining = remaining
                if elapsed >= CALIBRATION_SECONDS - BACKGROUND_SAMPLE_SECONDS:
                    background_samples.append(camera_frame.copy())
                if elapsed >= CALIBRATION_SECONDS:
                    if background_samples:
                        stack = np.stack(background_samples[-18:], axis=0)
                        candidate = np.median(stack, axis=0).astype(np.uint8)
                    else:
                        candidate = camera_frame.copy()
                    background_samples.clear()
                    if background_has_person(segmenter, candidate, elapsed_ms):
                        # A plate with a person in it would freeze the live body
                        # into a still photo, so rebuild the room behind them
                        # instead of waiting forever for an empty frame.
                        probe = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(candidate, cv2.COLOR_BGR2RGB),
                        )
                        plate_mask = person_mask(
                            segmenter, probe, elapsed_ms + 1, width, height
                        )
                        background = build_clean_plate(candidate, plate_mask)
                        state.phase = "ready"
                        print(
                            "[Webcam] Sei ancora nell'inquadratura: ricostruisco lo "
                            "sfondo. Per un risultato perfetto premi SPAZIO e resta "
                            "fuori per 4 secondi."
                        )
                    else:
                        background = candidate
                        state.phase = "ready"
                        print("[Webcam] Sfondo pronto. Puoi rientrare nell'inquadratura.")
                    scene_changed_since = None
                    scene_grace_until = now + SCENE_GRACE_SECONDS
                display = camera_frame

            elif background is None:
                state.phase = "calibrating"
                state.calibration_started = now
                display = camera_frame

            elif state.phase == "vanished":
                if vanished_frame is None:
                    vanished_frame = background.copy()
                    if mode == "naruto" and log_anchor is not None:
                        overlay_log(vanished_frame, log_sprite, landed_log_anchor(log_anchor, height),
                                    cache=log_cache)
                display = vanished_frame

            else:
                mask = last_mask
                interval = (
                    GOKU_INTERVAL_SECONDS if mode == "goku"
                    else 0.08 if mode == "naruto"
                    else GESTURE_INTERVAL_SECONDS
                )
                if state.phase == "ready" and now - state.last_gesture_check >= interval:
                    state.last_gesture_check = now
                    rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    if mode == "normal":
                        name, score = recognize_gesture(recognizer, mp_image, elapsed_ms)
                        if args.gesture_debug and now - last_gesture_report >= 1.0:
                            print(
                                f"[Gesto] {name}, valore={score:.2f}, "
                                f"ritaglio={recognizer.preferred_crop or 'full'}, "
                                f"rotazione={recognizer.preferred_rotation or 0}"
                            )
                            last_gesture_report = now
                        start_vanish_on_gesture(state, name, score, now)
                    elif mode == "naruto":
                        joined = recognizer.recognize_joined_hands(mp_image, elapsed_ms)
                        if args.gesture_debug and now - last_gesture_report >= 1.0:
                            print(f"[Mani] rilevate={recognizer.last_hand_count}, "
                                  f"unite={joined}, vista={recognizer.preferred_view or 'full'}")
                            last_gesture_report = now
                        if start_naruto_on_join(state, joined, time.perf_counter()):
                            if vanish_sound is not None:
                                vanish_sound.play()
                    else:
                        holding = recognizer.recognize_pose(mp_image, elapsed_ms, now)
                        if args.gesture_debug and now - last_gesture_report >= 1.0:
                            print(f"[Goku] due dita sulla fronte={recognizer.last_pose}, "
                                  f"posa mantenuta={holding}")
                            last_gesture_report = now
                        if start_goku_on_pose(state, holding, time.perf_counter()):
                            print("[Goku] Teletrasporto avviato.")
                            if vanish_sound is not None:
                                vanish_sound.play()

                if state.phase in ("vanishing", "naruto_vanishing", "goku_vanishing"):
                    # Normal and Goku track the silhouette at 20 Hz; Naruto
                    # needs it only while the person is still visible.
                    needs_mask = (
                        (mode in ("normal", "goku") and (mask is None or now - last_mask_at >= 0.05))
                        or (mode == "naruto" and (log_anchor is None or now - state.vanish_started < 0.13))
                    )
                    if needs_mask:
                        if mp_image is None:
                            rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
                            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        mask = person_mask(segmenter, mp_image, elapsed_ms, width, height)
                        last_mask = mask
                        last_mask_at = now
                    if mode == "naruto" and log_anchor is None:
                        log_anchor = substitution_anchor(mask)

                if mode == "goku" and state.phase == "goku_vanishing":
                    progress = 0.0
                    if state.vanish_started is not None:
                        progress = min(
                            1.0,
                            max(0.0, (time.perf_counter() - state.vanish_started) / GOKU_SECONDS),
                        )
                    display = (
                        render_teleport(camera_frame, background, mask, progress)
                        if mask is not None else camera_frame
                    )
                    if progress >= 1.0:
                        state.phase = "vanished"
                        vanished_frame = display
                elif mode == "naruto" and state.phase == "naruto_vanishing":
                    age = max(0.04, time.perf_counter() - state.vanish_started)
                    display = render_substitution(
                        camera_frame, background, mask, log_sprite, log_anchor, age, log_cache
                    )
                    if age >= EFFECT_SECONDS:
                        state.phase = "vanished"
                        vanished_frame = display
                elif state.phase == "ready":
                    display = camera_frame
                else:
                    progress = 0.0
                    if state.phase == "vanishing" and state.vanish_started is not None:
                        progress = min(
                            1.0, (time.perf_counter() - state.vanish_started) / VANISH_SECONDS
                        )
                        if progress >= 1.0:
                            state.phase = "vanished"
                    display = apply_dissolve(
                        camera_frame, background, mask, progress, dissolve_field, sparkle_noise
                    )
                    if state.phase == "vanished":
                        vanished_frame = display

            if virtual_camera is not None:
                send_virtual_frame(virtual_camera, display)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                state.phase = "calibrating"
                state.calibration_started = now
                state.vanish_started = None
                log_anchor = None
                last_mask = None
                last_mask_at = float("-inf")
                vanished_frame = None
                background_samples.clear()
                calibration_remaining = None
                scene_changed_since = None
                scene_grace_until = now + SCENE_GRACE_SECONDS
                print("[Webcam] Esci dall'inquadratura per 4 secondi: acquisisco il nuovo sfondo.")
            elif key == ord("r"):
                if background is not None:
                    state.phase = "ready"
                    state.vanish_started = None
                    vanished_frame = None
                    log_anchor = None
                    last_mask = None
                    last_mask_at = float("-inf")
            elif key == ord("v") and background is not None:
                state.phase = {
                    "naruto": "naruto_vanishing", "goku": "goku_vanishing",
                }.get(mode, "vanishing")
                state.vanish_started = time.perf_counter()
                if mode in ("naruto", "goku"):
                    if vanish_sound is not None:
                        vanish_sound.play()
                    if mode == "naruto":
                        log_anchor = None
                vanished_frame = None
            elif key == ord("f"):
                state.fullscreen = not state.fullscreen
                set_fullscreen(state.fullscreen)
            if virtual_camera is not None:
                virtual_camera.sleep_until_next_frame()
    finally:
        resources.close()

    return 0


def main() -> int:
    try:
        return run()
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"\n[Vanish Lab] ERRORE: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
