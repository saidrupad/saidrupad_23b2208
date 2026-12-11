"""Deterministic synthetic test media with ground truth.

* ``render_scene`` draws one of several scenes with realistic nuisances (sensor noise, hand-held
  camera shake, lighting drift, optional motion blur), so a change detector has to tell nuisance
  apart from real content changes.
* ``SCENES`` / ``VISUAL_QA`` give ground-truth content for visual-verbal accuracy checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

W, H = 448, 336


def _bg(color, rng, t):
    img = np.empty((H, W, 3), np.float32)
    img[:] = color
    # slow lighting drift (+-8%) and a soft vignette
    img *= 1.0 + 0.08 * math.sin(t * 0.35)
    yy, xx = np.mgrid[0:H, 0:W]
    vign = 1.0 - 0.18 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 4
    return img * vign[..., None]


def _text(img, s, org, scale, color, thick):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def scene_red_circle(img):
    cv2.circle(img, (W // 2, H // 2), 95, (30, 30, 210), -1, cv2.LINE_AA)


def scene_blue_square_yellow_triangle(img):
    cv2.rectangle(img, (50, 90), (200, 240), (200, 90, 20), -1)
    pts = np.array([[300, 240], [400, 240], [350, 100]], np.int32)
    cv2.fillPoly(img, [pts], (30, 220, 235), cv2.LINE_AA)


def scene_hello_text(img):
    _text(img, "HELLO", (70, 200), 3.0, (255, 255, 255), 6)


def scene_stop_sign(img):
    c, r = (W // 2, H // 2), 110
    pts = np.array([[c[0] + r * math.cos(math.pi / 8 + k * math.pi / 4),
                     c[1] + r * math.sin(math.pi / 8 + k * math.pi / 4)] for k in range(8)], np.int32)
    cv2.fillPoly(img, [pts], (30, 30, 200), cv2.LINE_AA)
    _text(img, "STOP", (c[0] - 88, c[1] + 25), 2.0, (255, 255, 255), 5)


def scene_smiley(img):
    c = (W // 2, H // 2)
    cv2.circle(img, c, 110, (40, 210, 240), -1, cv2.LINE_AA)
    cv2.circle(img, (c[0] - 38, c[1] - 30), 14, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (c[0] + 38, c[1] - 30), 14, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.ellipse(img, (c[0], c[1] + 20), (60, 40), 0, 15, 165, (20, 20, 20), 8, cv2.LINE_AA)


def scene_green_bars(img):
    for i in range(6):
        cv2.rectangle(img, (40 + i * 65, 260 - i * 30), (90 + i * 65, 290), (60, 170, 60), -1)


def scene_red_circle_plus_small_star(img):
    """'Hard positive': same as red circle but a small new object appears (about 4% of the frame)."""
    scene_red_circle(img)
    cx, cy, r = 380, 70, 34
    pts = []
    for k in range(10):
        rr = r if k % 2 == 0 else r * 0.45
        a = -math.pi / 2 + k * math.pi / 5
        pts.append([cx + rr * math.cos(a), cy + rr * math.sin(a)])
    cv2.fillPoly(img, [np.array(pts, np.int32)], (200, 60, 160), cv2.LINE_AA)


@dataclass(frozen=True)
class Scene:
    name: str
    bg: tuple[int, int, int]
    draw: object
    description: str


SCENES = {
    "red_circle": Scene("red_circle", (235, 235, 235), scene_red_circle, "a large red circle on a white background"),
    "blue_square_triangle": Scene("blue_square_triangle", (235, 235, 235), scene_blue_square_yellow_triangle,
                                  "a blue square and a yellow triangle"),
    "hello_text": Scene("hello_text", (40, 120, 40), scene_hello_text, "the word HELLO in white on green"),
    "stop_sign": Scene("stop_sign", (200, 170, 120), scene_stop_sign, "a red stop sign"),
    "smiley": Scene("smiley", (90, 60, 40), scene_smiley, "a yellow smiley face"),
    "green_bars": Scene("green_bars", (245, 245, 245), scene_green_bars, "a green bar chart"),
    "red_circle_star": Scene("red_circle_star", (235, 235, 235), scene_red_circle_plus_small_star,
                             "a red circle and a small purple star"),
}


def render_scene(name: str, t: float, rng: np.random.Generator, shake_px: float = 3.0, noise: float = 4.0,
                 blur: int = 0) -> np.ndarray:
    sc = SCENES[name]
    img = _bg(sc.bg, rng, t)
    canvas = np.clip(img, 0, 255).astype(np.uint8)
    sc.draw(canvas)
    # hand-held camera shake (smooth) + jitter
    dx = shake_px * math.sin(t * 2.3) + rng.normal(0, shake_px * 0.3)
    dy = shake_px * math.cos(t * 1.7) + rng.normal(0, shake_px * 0.3)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    canvas = cv2.warpAffine(canvas, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    if blur > 1:
        k = np.zeros((blur, blur), np.float32)
        k[blur // 2, :] = 1.0 / blur  # horizontal motion blur
        canvas = cv2.filter2D(canvas, -1, k)
    out = canvas.astype(np.float32) + rng.normal(0, noise, canvas.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def encode_jpeg(bgr: np.ndarray, quality: int = 70) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


# (scene, spoken question, any-of keywords expected in the answer)
VISUAL_QA = [
    ("red_circle", "What shape do you see on my screen?", ["circle", "round"]),
    ("red_circle", "What color is the shape you can see?", ["red"]),
    ("blue_square_triangle", "What shapes are in front of me?", ["square", "triangle", "rectangle"]),
    ("blue_square_triangle", "What color is the square?", ["blue"]),
    ("hello_text", "What word is written on the screen?", ["hello"]),
    ("stop_sign", "What kind of sign am I showing you?", ["stop"]),
    ("smiley", "What is the face on the screen like?", ["smil", "happy", "yellow"]),
    ("green_bars", "What color are the bars?", ["green"]),
]

GENERAL_PROMPTS = [
    "Hi there, how are you doing today?",
    "What is the capital of France?",
    "Tell me a fun fact about cats.",
    "Can you recommend a good book to read?",
    "How many days are there in a week?",
    "What should I cook for dinner tonight?",
    "Why is the sky blue?",
    "Give me a quick tip for staying focused.",
    "What is two plus two?",
    "Say something nice about Mondays.",
    "What is your name?",
    "How far away is the moon?",
]
