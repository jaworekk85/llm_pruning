"""Deterministic synthetic object scenes: specification, layout sampling and rendering.

A scene is a JSON-ready list of coloured shapes on a plain background. Rendering is a
pure function of the specification, so datasets can store specs instead of images.
Bump ``RENDERER_VERSION`` whenever an existing shape's drawing changes; adding a shape
is additive. ``SHAPES`` lists drawable shapes; task builders choose their own subsets.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass

RENDERER_VERSION = "shapes_v1"
COLORS = {"red": (220, 30, 30), "green": (30, 160, 50), "blue": (30, 70, 220),
          "yellow": (240, 210, 20), "purple": (140, 40, 170), "orange": (245, 130, 20)}
SHAPES = ("circle", "square", "triangle", "diamond", "star", "cross")
BACKGROUND = (245, 245, 245)


@dataclass(frozen=True)
class SceneObject:
    shape: str
    color: str
    x: int  # centre, pixels
    y: int
    size: int  # bounding-box side, pixels

    def __post_init__(self):
        if self.shape not in SHAPES or self.color not in COLORS:
            raise ValueError(f"Unknown shape/color: {self.shape}/{self.color}")
        if self.size <= 0:
            raise ValueError("Object size must be positive")


@dataclass(frozen=True)
class Scene:
    width: int
    height: int
    objects: tuple[SceneObject, ...]

    def __post_init__(self):
        for obj in self.objects:
            half = obj.size / 2
            if not (half <= obj.x <= self.width - half and half <= obj.y <= self.height - half):
                raise ValueError(f"Object outside canvas: {obj}")
        for i, a in enumerate(self.objects):
            for b in self.objects[i + 1:]:
                if max(abs(a.x - b.x), abs(a.y - b.y)) < (a.size + b.size) / 2:
                    raise ValueError("Objects overlap")

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "objects": [asdict(o) for o in self.objects]}

    @classmethod
    def from_dict(cls, data: dict) -> "Scene":
        return cls(int(data["width"]), int(data["height"]), tuple(SceneObject(**o) for o in data["objects"]))

    def subset(self, indices) -> "Scene":
        return Scene(self.width, self.height, tuple(self.objects[i] for i in indices))

    def fingerprint(self) -> str:
        payload = json.dumps({"renderer": RENDERER_VERSION, **self.to_dict()}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def sample_positions(rng: random.Random, count: int, *, width: int, height: int, size: int,
                     grid: int = 3, jitter: float = 0.15) -> list[tuple[int, int]]:
    """Distinct grid cells with bounded jitter; objects never overlap if size <= cell."""
    cell_w, cell_h = width / grid, height / grid
    if count > grid * grid or size > min(cell_w, cell_h):
        raise ValueError("Too many or too large objects for the grid")
    cells = rng.sample(range(grid * grid), count)
    slack_x, slack_y = (cell_w - size) / 2, (cell_h - size) / 2
    positions = []
    for cell in cells:
        cx, cy = (cell % grid + 0.5) * cell_w, (cell // grid + 0.5) * cell_h
        dx = rng.uniform(-1, 1) * min(slack_x, jitter * cell_w)
        dy = rng.uniform(-1, 1) * min(slack_y, jitter * cell_h)
        positions.append((round(cx + dx), round(cy + dy)))
    return positions


def _polygon(shape: str, x: float, y: float, r: float):
    if shape == "square":
        return [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)]
    if shape == "triangle":
        return [(x, y - r), (x + r, y + r), (x - r, y + r)]
    if shape == "diamond":
        return [(x, y - r), (x + r, y), (x, y + r), (x - r, y)]
    if shape == "star":
        points = []
        for k in range(10):
            radius = r if k % 2 == 0 else r * 0.45
            angle = -math.pi / 2 + k * math.pi / 5
            points.append((x + radius * math.cos(angle), y + radius * math.sin(angle)))
        return points
    if shape == "cross":  # plus sign; arm half-width 0.3 r
        w = r * 0.3
        return [(x - w, y - r), (x + w, y - r), (x + w, y - w), (x + r, y - w), (x + r, y + w), (x + w, y + w),
                (x + w, y + r), (x - w, y + r), (x - w, y + w), (x - r, y + w), (x - r, y - w), (x - w, y - w)]
    raise ValueError(shape)


def render_scene(scene: Scene):
    """Render to an RGB PIL image (Pillow is imported lazily: optional dependency)."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (scene.width, scene.height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    for obj in scene.objects:
        r, fill = obj.size / 2, COLORS[obj.color]
        if obj.shape == "circle":
            draw.ellipse([obj.x - r, obj.y - r, obj.x + r, obj.y + r], fill=fill)
        else:
            draw.polygon(_polygon(obj.shape, obj.x, obj.y, r), fill=fill)
    return image
