"""Phase 2 - dynamic visual buffering.

Three layers of compute saving, cheapest first:
  1. Client-side downsampling: frames are resized to <= 448 px and JPEG-encoded in the browser at an
     fps chosen by the server (``RateController``): high while the scene moves, low when static.
  2. ``analyze`` (~1 ms/frame): 64x64 grey thumbnail, 96x72 colour thumbnail, 64-bit dHash, HSV colour
     histogram, variance-of-Laplacian sharpness. No neural network runs on ordinary frames.
  3. ``KeyframeSelector``: only frames that differ semantically from the last keyframe become keyframes.
     Global cues (perceptual hash distance, histogram shift, pixel change) catch new subjects; a
     motion-compensated local cue catches a small object appearing while ignoring camera shake and
     lighting drift. Blurry candidates (sharpness far below the recent median) are deferred until a
     sharp frame arrives. Only keyframes reach the VLM captioner / the LLM context.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass(slots=True)
class FrameFeatures:
    thumb: np.ndarray          # 64x64 float32 grey
    dhash: int                 # 64-bit perceptual difference hash
    hist: np.ndarray           # normalised HSV histogram (H x S)
    sharpness: float           # variance of Laplacian
    brightness: float
    color: np.ndarray | None = None   # 96x72 float32 BGR, for the motion-compensated local cue


def analyze(bgr: np.ndarray) -> FrameFeatures:
    small = cv2.resize(bgr, (160, int(160 * bgr.shape[0] / bgr.shape[1])), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(grey, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (d[:, 1:] > d[:, :-1]).flatten()
    dhash = int(np.packbits(bits).view(">u8")[0])
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
    sharp = float(cv2.Laplacian(grey, cv2.CV_64F).var())
    color = cv2.resize(small, (96, 72), interpolation=cv2.INTER_AREA).astype(np.float32)
    return FrameFeatures(thumb, dhash, hist, sharp, float(grey.mean()), color)


LOCAL_GRID = 6
LOCAL_FLOOR = 10.0     # grey levels of local excess explained by shake residue / JPEG noise
LOCAL_RANGE = 40.0


def local_change(a: np.ndarray, b: np.ndarray) -> float:
    """Localised change in [0, 1], robust to camera shake and global lighting changes.

    The previous frame is aligned to the new one by phase correlation (global translation = hand
    shake), then the per-cell mean absolute colour difference is compared with the frame-wide mean:
    a small object appearing raises one cell far above the rest, lighting drift raises all cells.
    """
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    a2 = cv2.warpAffine(a, m, (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REFLECT)
    d = np.abs(cv2.GaussianBlur(a2, (3, 3), 0) - cv2.GaussianBlur(b, (3, 3), 0)).max(axis=2)[4:-4, 4:-4]
    h, w = d.shape[0] // LOCAL_GRID, d.shape[1] // LOCAL_GRID
    cells = d[:h * LOCAL_GRID, :w * LOCAL_GRID].reshape(LOCAL_GRID, h, LOCAL_GRID, w).mean(axis=(1, 3))
    excess = float(cells.max() - d.mean())
    return float(np.clip((excess - LOCAL_FLOOR) / LOCAL_RANGE, 0.0, 1.0))


def change_score(a: FrameFeatures, b: FrameFeatures) -> dict[str, float]:
    """Scene-change evidence in [0, 1] from four complementary cues (max of them is the score)."""
    ham = bin(a.dhash ^ b.dhash).count("1") / 64.0            # structure / layout
    hist = 1.0 - float(cv2.compareHist(a.hist, b.hist, cv2.HISTCMP_INTERSECT))  # colour content
    # appearance change with global brightness removed (auto-exposure / lighting drift carry no new content)
    pix = float(np.mean(np.abs((a.thumb - a.brightness) - (b.thumb - b.brightness)))) / 64.0
    pix = min(pix, 1.0)
    loc = local_change(b.color, a.color) if a.color is not None and b.color is not None else 0.0
    return {"hash": ham, "hist": hist, "pixel": pix, "local": loc, "score": max(ham, hist, 0.7 * pix, loc)}


@dataclass
class Keyframe:
    id: int
    t_ms: float
    jpeg: bytes
    bgr: np.ndarray
    features: FrameFeatures
    reason: str
    score: float
    caption: str | None = None
    facts: dict = field(default_factory=dict)


@dataclass
class SelectorStats:
    frames_in: int = 0
    frames_analyzed: int = 0
    keyframes: int = 0
    deferred_blurry: int = 0
    analyze_ms_total: float = 0.0

    def as_dict(self) -> dict:
        kept = self.keyframes / self.frames_in if self.frames_in else 0.0
        return {"frames_in": self.frames_in, "frames_analyzed": self.frames_analyzed,
                "keyframes": self.keyframes, "deferred_blurry": self.deferred_blurry,
                "keep_ratio": round(kept, 4), "reduction_pct": round(100 * (1 - kept), 2),
                "avg_analyze_ms": round(self.analyze_ms_total / max(1, self.frames_analyzed), 2)}


class KeyframeSelector:
    def __init__(self, change_threshold: float = 0.22, min_interval_ms: float = 400,
                 max_interval_ms: float = 8000, blur_threshold: float = 40.0, blur_patience_ms: float = 700,
                 blur_relative: float = 0.45):
        self.thr = change_threshold
        self.min_iv = min_interval_ms
        self.max_iv = max_interval_ms
        self.blur_thr = blur_threshold
        self.blur_rel = blur_relative
        self.blur_patience = blur_patience_ms
        self._sharp_hist: deque[float] = deque(maxlen=8)
        self.last: FrameFeatures | None = None
        self.last_t = -1e18
        self._pending_since: float | None = None   # a change was seen but frames were blurry
        self.stats = SelectorStats()

    def consider(self, feats: FrameFeatures, t_ms: float) -> tuple[bool, str, float]:
        """Decide whether this frame becomes a keyframe. Returns (keep, reason, score)."""
        self.stats.frames_analyzed += 1
        ref = float(np.median(self._sharp_hist)) if self._sharp_hist else 0.0
        self._sharp_hist.append(feats.sharpness)
        blurry = feats.sharpness < max(self.blur_thr, self.blur_rel * ref)
        if self.last is None:
            return self._accept(feats, t_ms, "first", 1.0)
        sc = change_score(feats, self.last)["score"]
        since = t_ms - self.last_t
        changed = sc >= self.thr or self._pending_since is not None
        if changed and since >= self.min_iv:
            if blurry:
                # motion blur: wait for a sharper frame, unless we have waited too long
                if self._pending_since is None:
                    self._pending_since = t_ms
                    self.stats.deferred_blurry += 1
                    return False, "blurry", sc
                if t_ms - self._pending_since < self.blur_patience:
                    return False, "blurry", sc
            return self._accept(feats, t_ms, "scene_change", sc)
        if since >= self.max_iv and sc >= self.thr * 0.25:
            return self._accept(feats, t_ms, "refresh", sc)   # slow drift guard
        return False, "redundant", sc

    def _accept(self, feats: FrameFeatures, t_ms: float, reason: str, sc: float):
        self.last, self.last_t, self._pending_since = feats, t_ms, None
        self.stats.keyframes += 1
        return True, reason, sc


class RateController:
    """Adapts the client's capture fps to scene motion (dynamic downsampling at the source)."""

    def __init__(self, fps_active: float = 4.0, fps_idle: float = 1.0, motion_threshold: float = 0.06,
                 idle_after_ms: float = 2500):
        self.fps_active, self.fps_idle = fps_active, fps_idle
        self.motion_thr = motion_threshold
        self.idle_after = idle_after_ms
        self.prev: FrameFeatures | None = None
        self.last_motion_t = 0.0
        self.fps = fps_active

    def update(self, feats: FrameFeatures, t_ms: float, boost: bool = False) -> float | None:
        """Returns a new fps when it should change, else None. ``boost``: user is speaking."""
        if self.prev is not None:
            motion = change_score(feats, self.prev)["score"]
            if motion >= self.motion_thr:
                self.last_motion_t = t_ms
        else:
            self.last_motion_t = t_ms
        self.prev = feats
        target = self.fps_active if (boost or t_ms - self.last_motion_t < self.idle_after) else self.fps_idle
        if target != self.fps:
            self.fps = target
            return target
        return None
