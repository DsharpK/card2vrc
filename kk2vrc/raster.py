"""A small orthographic rasteriser: which triangle of a mesh is seen at each pixel of a view.

Views look at the avatar from the front, the back and its two sides. Space: glTF (metres, Y up, the avatar
faces +Z, its left hand is at +X). In the front view the avatar's left is on the picture's right, as when
you look at a person.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# view -> (world axis across the picture, its sign, axis towards the camera, its sign)
VIEWS = {
    "front": (0, +1.0, 2, +1.0),
    "back": (0, -1.0, 2, -1.0),
    "left": (2, -1.0, 0, +1.0),   # the avatar's left side: its front is on the picture's left
    "right": (2, +1.0, 0, -1.0),
}


@dataclass
class Window:
    """What part of the world a picture shows."""
    half_width: float    # metres from the middle to the picture's left or right edge
    bottom: float        # world height at the picture's bottom edge
    top: float           # world height at its top edge
    width: int           # pixels
    height: int

    @property
    def scale(self) -> float:
        return self.height / (self.top - self.bottom)

    def to_pixels(self, view: str, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(column, row, nearness) of world points; a larger nearness is closer to the camera."""
        across, sign, towards, near = VIEWS[view]
        u = self.width / 2 + points[:, across] * sign * self.scale
        v = (self.top - points[:, 1]) * self.scale
        return u, v, points[:, towards] * near

    def to_uv(self, view: str, points: np.ndarray) -> np.ndarray:
        u, v, _ = self.to_pixels(view, points)
        return np.stack([u / self.width, v / self.height], axis=1)

    def scaled(self, width: int, height: int) -> "Window":
        return Window(self.half_width, self.bottom, self.top, width, height)


def window_for(view: str, height: int = 2048, reach: float = 0.73, bottom: float = -0.06, top: float = 1.40) -> Window:
    """The standard window of a view: square for front and back, half as wide for the sides."""
    half = reach if view in ("front", "back") else reach / 2
    return Window(half, bottom, top, int(round(2 * half * height / (top - bottom))), height)


@dataclass
class Seen:
    triangle: np.ndarray  # (H, W) index of the triangle seen, -1 where none
    depth: np.ndarray     # (H, W) nearness of what is seen, -inf where nothing
    bary: np.ndarray      # (H, W, 3) where in the triangle


def render(view: str, window: Window, vertices: np.ndarray, triangles: np.ndarray) -> Seen:
    u, v, near = window.to_pixels(view, vertices)
    return render_pixels(u, v, near, triangles, window.width, window.height)


def render_pixels(u: np.ndarray, v: np.ndarray, near: np.ndarray, triangles: np.ndarray, width: int, height: int) -> Seen:
    """The same for vertices that are already in pixels (column u, row v, nearness): any straight-on view."""
    best = np.full((height, width), -np.inf)
    owner = np.full((height, width), -1, dtype=np.int64)
    bary = np.zeros((height, width, 3), dtype=np.float32)
    if not len(triangles):
        return Seen(owner, best, bary)
    tu, tv, tn = u[triangles], v[triangles], near[triangles]
    lows_u = np.clip(np.floor(tu.min(axis=1)).astype(int), 0, width - 1)
    highs_u = np.clip(np.ceil(tu.max(axis=1)).astype(int), 0, width - 1)
    lows_v = np.clip(np.floor(tv.min(axis=1)).astype(int), 0, height - 1)
    highs_v = np.clip(np.ceil(tv.max(axis=1)).astype(int), 0, height - 1)
    area = (tu[:, 1] - tu[:, 0]) * (tv[:, 2] - tv[:, 0]) - (tu[:, 2] - tu[:, 0]) * (tv[:, 1] - tv[:, 0])
    outside = (tu.max(axis=1) < 0) | (tu.min(axis=1) > width) | (tv.max(axis=1) < 0) | (tv.min(axis=1) > height)
    for index in np.nonzero((np.abs(area) > 1e-9) & ~outside)[0]:
        x0, x1, y0, y1 = lows_u[index], highs_u[index], lows_v[index], highs_v[index]
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5
        ys = np.arange(y0, y1 + 1) + 0.5
        px, py = np.meshgrid(xs, ys)
        a = area[index]
        w0 = ((tu[index, 1] - px) * (tv[index, 2] - py) - (tu[index, 2] - px) * (tv[index, 1] - py)) / a
        w1 = ((tu[index, 2] - px) * (tv[index, 0] - py) - (tu[index, 0] - px) * (tv[index, 2] - py)) / a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * tn[index, 0] + w1 * tn[index, 1] + w2 * tn[index, 2]
        region = best[y0:y1 + 1, x0:x1 + 1]
        closer = inside & (z > region)
        if not closer.any():
            continue
        region[closer] = z[closer]
        owner[y0:y1 + 1, x0:x1 + 1][closer] = index
        patch = bary[y0:y1 + 1, x0:x1 + 1]
        patch[closer] = np.stack([w0, w1, w2], axis=-1)[closer]
    return Seen(owner, best, bary)


def visible(view: str, window: Window, seen: Seen, points: np.ndarray, slack: float = 0.004) -> np.ndarray:
    """Is each point what the view sees at its pixel (not behind something else)?"""
    u, v, near = window.to_pixels(view, points)
    column, row = np.floor(u).astype(int), np.floor(v).astype(int)
    inside = (column >= 0) & (column < window.width) & (row >= 0) & (row < window.height)
    out = np.zeros(len(points), dtype=bool)
    out[inside] = near[inside] >= seen.depth[row[inside], column[inside]] - slack
    return out


def sample(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Nearest pixel of an (H, W, C) picture at each UV (origin top-left)."""
    height, width = image.shape[:2]
    column = np.clip((uv[:, 0] * width).astype(int), 0, width - 1)
    row = np.clip((uv[:, 1] * height).astype(int), 0, height - 1)
    return image[row, column]


def sample_linear(image: np.ndarray, column: np.ndarray, row: np.ndarray) -> np.ndarray:
    """An (H, W, C) picture between its pixels, at pixel positions (a pixel's middle is at +0.5); float32."""
    height, width = image.shape[:2]
    x = np.clip(np.asarray(column, dtype=np.float64) - 0.5, 0, width - 1)
    y = np.clip(np.asarray(row, dtype=np.float64) - 0.5, 0, height - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = (x - x0)[:, None].astype(np.float32), (y - y0)[:, None].astype(np.float32)
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy
