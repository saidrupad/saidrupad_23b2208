"""Scene memory: a small ring buffer of keyframes plus a compact text summary for the LLM.

Instead of putting N frames x hundreds of image tokens into the context, the LLM receives a short
"[Camera]" note (~30-60 tokens): the newest VLM caption, instant OpenCV facts (dominant colours,
faces, lighting) and what changed recently. Cloud VLMs additionally get the single newest keyframe.
"""
from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np

from .keyframes import Keyframe

_NAMES = np.array(["white", "grey", "black", "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown"])


def _color_ids(bgr_pixels: np.ndarray) -> np.ndarray:
    """Name pixels by HSV rules (robust to lighting): achromatic by value, chromatic by hue."""
    hsv = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0] * 2.0, hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    out = np.full(len(h), 1)                                   # grey
    achrom = (s < 0.25) | (v < 0.18)
    out[achrom & (v >= 0.72)] = 0                               # white
    out[achrom & (v < 0.28)] = 2                                # black
    c = ~achrom
    bins = [(h < 15) | (h >= 345), (h >= 15) & (h < 40), (h >= 40) & (h < 70), (h >= 70) & (h < 170),
            (h >= 170) & (h < 260), (h >= 260) & (h < 300), (h >= 300) & (h < 345)]
    for idx, m in zip([3, 4, 5, 6, 7, 8, 9], bins):
        out[c & m] = idx
    out[c & ((out == 3) | (out == 4)) & (v < 0.5)] = 10           # dark red/orange -> brown
    return out


_face = None


def _face_detector():
    global _face
    if _face is None:
        try:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            det = cv2.CascadeClassifier(path)
            _face = det if not det.empty() else False
        except Exception:  # cv2.data missing in some builds
            _face = False
    return _face


def visual_facts(bgr: np.ndarray) -> dict:
    """Cheap, deterministic facts (~3-6 ms): object vs background colours, face count, lighting.

    The background colour is the most common colour name on the frame border; pixels with a
    different colour name are foreground, so "a red ball on a white table" gives colors=[red],
    background=white.
    """
    small = cv2.resize(bgr, (64, 48), interpolation=cv2.INTER_AREA)
    ids = _color_ids(small).reshape(48, 64)
    border = np.concatenate([ids[:3].ravel(), ids[-3:].ravel(), ids[:, :3].ravel(), ids[:, -3:].ravel()])
    bg_id = int(np.bincount(border, minlength=len(_NAMES)).argmax())
    if bg_id <= 2:
        # achromatic background: shading / vignetting splits it into white-grey(-black); those shades are
        # not objects. Achromatic objects (e.g. white text on grey) are reported only when nothing
        # colourful is in view - a known limitation of these cheap facts; the caption covers them.
        achrom = ids <= 2
        fg = ids[~achrom]
        if fg.size < 0.02 * ids.size:      # nothing colourful: fall back to brightness differences
            fg = ids[ids != bg_id]
    else:
        fg = ids[ids != bg_id]
    counts = np.bincount(fg, minlength=len(_NAMES)) / max(1, fg.size)
    colors = [str(_NAMES[i]) for i in np.argsort(-counts) if counts[i] >= 0.12][:3] if fg.size >= 0.02 * ids.size else []
    grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = 0
    det = _face_detector()
    if det:
        g = cv2.resize(grey, (320, int(320 * grey.shape[0] / grey.shape[1])))
        faces = len(det.detectMultiScale(g, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40)))
    b = float(grey.mean())
    light = "dark" if b < 60 else "bright" if b > 190 else "normal"
    return {"colors": colors, "background": str(_NAMES[bg_id]), "foreground_pct": round(100 * fg.size / ids.size, 1),
            "faces": faces, "lighting": light}


class SceneMemory:
    def __init__(self, size: int = 6):
        self.frames: deque[Keyframe] = deque(maxlen=size)
        self.version = 0  # bumps whenever the summary text could change

    def add(self, kf: Keyframe) -> None:
        kf.facts = visual_facts(kf.bgr)
        self.frames.append(kf)
        self.version += 1

    def set_caption(self, kf_id: int, caption: str) -> bool:
        for kf in self.frames:
            if kf.id == kf_id:
                kf.caption = caption
                self.version += 1
                return True
        return False

    @property
    def latest(self) -> Keyframe | None:
        return self.frames[-1] if self.frames else None

    def latest_uncaptioned(self) -> Keyframe | None:
        kf = self.latest
        return kf if kf is not None and kf.caption is None else None

    def note(self, now_ms: float | None = None) -> str:
        """Compact camera description for the LLM prompt."""
        kf = self.latest
        if kf is None:
            return ""
        now_ms = now_ms if now_ms is not None else time.perf_counter() * 1000
        parts = []
        caption = kf.caption or next((f.caption for f in reversed(self.frames) if f.caption), None)
        if caption:
            parts.append(caption if kf.caption else f"(updating) {caption}")
        f = kf.facts
        if f.get("faces"):
            parts.append(f"{f['faces']} face{'s' if f['faces'] > 1 else ''} visible.")
        if f.get("colors"):
            parts.append("Object colors: " + ", ".join(f["colors"]) + f"; background {f.get('background')}.")
        elif f.get("background"):
            parts.append(f"Mostly {f['background']}.")
        if f.get("lighting") and f["lighting"] != "normal":
            parts.append(f"Lighting is {f['lighting']}.")
        prev = [x for x in self.frames if x is not kf and x.caption and x.caption != caption]
        if prev and now_ms - prev[-1].t_ms < 30000:
            # no elapsed-seconds counter here: a note that changes every second would invalidate the
            # LLM's cached KV prefix on every turn
            parts.append(f"Shortly before: {prev[-1].caption}")
        return " ".join(parts)
