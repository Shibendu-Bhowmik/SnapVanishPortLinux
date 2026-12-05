"""Goku Mode: two fingers on the forehead plus an Instant-Transmission vanish.

The pose is the anime classic: index and middle fingers extended (the same
V shape used by Normal Vanish) with their tips resting on the forehead, above
the eyes. The effect drags the silhouette upwards into a pillar of light and
finishes with a flash, leaving the captured clean background behind.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

EFFECT_SECONDS = 1.5
HOLD_SECONDS = 0.22
MIN_FINGER_SCORE = 0.50
# Distances are fractions of the face height (forehead to chin). The pose is
# held slightly below the hairline and the fingertips are often partly hidden
# against the skin, so the window is deliberately forgiving.
FOREHEAD_REACH = 0.75
FOREHEAD_DROP = 0.55
FINGER_SPREAD = 1.05

FOREHEAD = 10
CHIN = 152


def forehead_anchor(face_landmarks, width: int, height: int):
    """Return ((x, y), face_height_px) for a MediaPipe face landmark list."""
    if not face_landmarks or len(face_landmarks) < 468:
        return None
    points = np.array(
        [(point.x * width, point.y * height) for point in face_landmarks],
        dtype=np.float32,
    )
    if not np.isfinite(points).all():
        return None
    forehead = points[FOREHEAD]
    face_height = float(np.linalg.norm(forehead - points[CHIN]))
    if face_height < 24.0:
        return None
    return forehead, face_height


def fingers_on_forehead(tips, forehead, face_height: float) -> bool:
    """True when both fingertips rest on the forehead, above the eyes."""
    tips = np.asarray(tips, dtype=np.float32)
    if tips.shape != (2, 2) or not np.isfinite(tips).all():
        return False
    center = tips.mean(axis=0)
    if float(np.linalg.norm(center - forehead)) > face_height * FOREHEAD_REACH:
        return False
    if float(center[1]) > float(forehead[1]) + face_height * FOREHEAD_DROP:
        return False
    return float(np.linalg.norm(tips[0] - tips[1])) < face_height * FINGER_SPREAD


def _blend(person: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    alpha = np.clip(alpha, 0.0, 1.0)[:, :, None]
    return (
        person.astype(np.float32) * alpha
        + background.astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)


def _silhouette(mask: np.ndarray) -> np.ndarray:
    """Crisp body alpha from the soft segmenter mask.

    The segmenter returns a feathery mask; blending it straight over the plate
    leaves a half-transparent copy of the face, which reads as a blurred ghost
    around the head once the teleport starts. A steep ramp keeps the body opaque
    right up to its edge.
    """
    return np.clip((mask - 0.06) / 0.40, 0.0, 1.0)


def _smoothstep(value: float) -> float:
    value = min(1.0, max(0.0, value))
    return value * value * (3.0 - 2.0 * value)


def render_teleport(
    frame: np.ndarray,
    background: np.ndarray,
    mask: np.ndarray,
    progress: float,
) -> np.ndarray:
    """Composite one Instant-Transmission animation frame."""
    if progress <= 0.004:
        return _blend(frame, background, _silhouette(mask))
    if progress >= 0.999:
        return background.copy()

    height, width = mask.shape[:2]
    points = cv2.findNonZero((mask > 0.02).astype(np.uint8))
    if points is None:
        return background.copy()
    x, y, box_width, box_height = cv2.boundingRect(points)
    pad = max(16, int(min(width, height) * 0.06))
    left, top = max(0, x - pad), max(0, y - pad)
    right = min(width, x + box_width + pad)
    bottom = min(height, y + box_height + pad)
    if left >= right or top >= bottom:
        return background.copy()

    area = np.s_[top:bottom, left:right]
    local = frame[area]
    plate = background[area]
    local_mask = mask[area]
    eased = _smoothstep(progress)

    # The body is pulled upwards into a pillar of light and fades out.
    drift = np.float32([[1, 0, 0], [0, 1, -eased * (bottom - top) * 0.35]])
    body = cv2.warpAffine(
        local, drift, (right - left, bottom - top), borderMode=cv2.BORDER_REPLICATE
    )
    body_mask = cv2.warpAffine(
        _silhouette(local_mask), drift, (right - left, bottom - top),
        borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    # The body dissolves upwards instead of fading out as a whole, so it is
    # never left as a half-transparent (blurry) copy of the face over the plate.
    rows = np.linspace(0.0, 1.0, bottom - top, dtype=np.float32)[:, None]
    sweep = np.clip((rows - eased * 1.10) / 0.10, 0.0, 1.0)
    alpha = body_mask * sweep
    output = _blend(body, plate, alpha)

    # Cyan ki aura around the body. It is additive and follows the body alpha,
    # so no halo or smudge of the person stays on the clean plate afterwards.
    aura = cv2.GaussianBlur(body_mask, (0, 0), sigmaX=5.0, sigmaY=5.0)
    aura = np.clip(aura * alpha * 1.6, 0.0, 1.0)[:, :, None]
    ki = np.array((255, 240, 140), dtype=np.float32)  # BGR cyan-white.
    output = np.clip(
        output.astype(np.float32) + ki * aura * 0.7, 0, 255
    ).astype(np.uint8)

    # Light streaks rushing upwards.
    rng = np.random.default_rng(4099)
    streaks = np.zeros_like(output)
    for _ in range(18):
        streak_x = int(rng.integers(0, max(1, right - left)))
        streak_y = int(rng.integers(0, max(1, bottom - top)))
        length = int(rng.integers(14, 70) * (0.5 + eased * 1.5))
        cv2.line(streaks, (streak_x, streak_y), (streak_x, max(0, streak_y - length)),
                 (235, 250, 255), 1, cv2.LINE_AA)
    streaks = cv2.GaussianBlur(streaks, (0, 0), 1.1).astype(np.float32)
    output = np.clip(output.astype(np.float32) + streaks * 0.8, 0, 255).astype(np.uint8)

    # Final teleport flash, shaped like the silhouette: a full-frame pulse
    # would flash a white box around where the person stood.
    if progress > 0.72:
        flash = math.sin(math.pi * min(1.0, (progress - 0.72) / 0.28)) * 0.85
        flare = cv2.GaussianBlur(body_mask, (0, 0), sigmaX=11.0, sigmaY=11.0)
        flare = np.clip(flare * 1.5 + body_mask, 0.0, 1.0)[:, :, None]
        output = np.clip(
            output.astype(np.float32) + 255.0 * flash * flare, 0, 255
        ).astype(np.uint8)

    canvas = background.copy()
    canvas[area] = output
    return canvas
