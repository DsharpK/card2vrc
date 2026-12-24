"""Outfits made from drawings instead of a game card.

A "sheet" is a set of pictures of an outfit drawn straight on (orthographic) over the avatar's own body:
front and back, and the two sides if there are any, one set per layer of clothing (underwear, leotard,
dress ...). The pictures are locked to the avatar: `templates()` writes the body as the pictures must show
it, and a pixel of a layer picture is a known place on that body. Because of that the 3D step needs no
guessing and no AI:

  * cloth that follows the body (underwear, leotards, stockings, gloves, fitted tops) is lifted off the
    body's own surface where the layer is painted, a little above the skin, and takes the body's skinning;
  * cloth that hangs away from the body below the waist (a skirt) is lofted from the outline the layer has
    in the front (and side) pictures;
  * cloth drawn beside the body (the ends of a scarf, a panel of a dress) becomes flat pieces standing where
    they were drawn; long ones sway on a short chain of bones and hang from the chest or the hips;
  * shoes (a layer of kind "footwear") are shaped as shoes: a closed upper over the toes, a sole, and the
    heel or wedge the side picture shows under the foot;
  * the pictures themselves become the texture: every part of the cloth takes the front or the back picture by
    the direction it faces, the flanks neither of them sees squarely are filled in between them, and a side
    picture is laid over where it agrees with them.

What cannot come out of such pictures: anything whose shape is not an outline around the body (bows,
frills that stand off, hair, bags), and the look of surfaces no picture shows.

Layout of a sheet folder:
    sheet.json                    {"name": "...", "profile": "sample_avatar", "layers": [{"folder": "01_leotard", ...}]}
    01_leotard/front.png          RGBA, transparent where this layer has no cloth
    01_leotard/back.png           (left.png and right.png are optional)
Layers are listed from the skin outwards. What a layer's entry in sheet.json may say besides its folder:
    "kind": "footwear"            the layer is shoes (without "kind": taken for shoes if it is named so and
                                  covers feet and lower legs only); "shoe": false makes them plain cloth on the foot
    "side": "left" | "right"      worn on that side only (the wearer's): nothing is made on the other half
    "hang_from": "chest" | "body" what a long piece drawn beside the arm hangs from (default: the chest when the
                                  layer is worn on the trunk, "kind": "neckwear" included)
    "hang": false, "loose": ..., "extra_mm": ..., "blend": ..., "label": ...   as before
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageFilter

from . import geometry as geo, raster
from .fit import SEGMENTS, FittedBone, FittedMesh, FittedOutfit, Fitter
from .glb import Primitive
from .profile import Profile

VIEW_NAMES = ("front", "back", "left", "right")
SKIN_GAP = 0.0015     # the innermost layer sits this far over the skin
LAYER_GAP = 0.0015    # and each further layer this much further out
PAINTED = 0.5         # alpha from which a pixel counts as cloth
ARMS_DOWN = 45.0      # degrees below the horizontal the arms hang in a turnaround sheet ("A-pose")
SIDE_REACH = 0.30     # metres a side picture of a turnaround sheet shows in front of and behind the middle


class SheetBundle:
    """What the rest of the program asks a game bundle about materials, answered for a sheet."""

    def __init__(self, name: str, folder: Path):
        self.name, self.folder = name, Path(folder)
        self.materials: dict[str, dict] = {}
        self._files: dict[str, str] = {}

    def add(self, material: str, file: str, blend: str = "cutout") -> None:
        self.materials[material] = {"id": material, "shader": "sheet", "blend_mode": blend, "role": "cloth",
                                    "colors": {}, "floats": {}, "textures": []}
        self._files[material] = file

    def texture(self, material: str, variant: str | None = "light", role: str = "main") -> str | None:
        return self._files.get(material) if variant in ("light", None) and role == "main" else None


@dataclass
class Layer:
    name: str
    images: dict[str, np.ndarray]          # view -> (H, W, 4) uint8
    options: dict = field(default_factory=dict)
    windows: dict = field(default_factory=dict)   # view -> what part of the world its picture shows


def _posed(fitter: Fitter, arms_down: float) -> tuple[np.ndarray, np.ndarray]:
    """The avatar's vertices and normals with the arms lowered by so many degrees."""
    from .verify import node_moves

    moves = node_moves(fitter.profile, {"left_upper_arm": ("z", -arms_down), "right_upper_arm": ("z", arms_down)})
    count = len(fitter.av_vertices)
    homogeneous = np.concatenate([fitter.av_vertices, np.ones((count, 1))], axis=1)
    vertices, normals = np.zeros((count, 3)), np.zeros((count, 3))
    for k in range(fitter.av_bone_nodes.shape[1]):
        matrix = moves[fitter.av_bone_nodes[:, k]]
        weight = fitter.av_bone_weights[:, k:k + 1]
        vertices += weight * np.einsum("nij,nj->ni", matrix, homogeneous)[:, :3]
        normals += weight * np.einsum("nij,nj->ni", matrix[:, :3, :3], fitter.av_normals)
    total = fitter.av_bone_weights.sum(axis=1, keepdims=True)
    vertices = np.where(total > 1e-6, vertices / np.maximum(total, 1e-6), fitter.av_vertices)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return vertices, normals


GROUPS = ("trunk", "left_leg", "right_leg", "left_arm", "right_arm")


def _group(segment: str) -> int:
    """Which of GROUPS a segment of the body (fit.SEGMENTS) belongs to."""
    if segment in ("torso", "neck", "head"):
        return 0
    right = 0 if segment.startswith("left") else 1
    return (1 if any(word in segment for word in ("leg", "foot", "toes")) else 3) + right


class Body:
    """The avatar's body as the views see it.

    `vertices` is the body as it stands in the avatar (arms straight out); `drawn` is the body as the sheet's
    pictures show it, which for a turnaround sheet has the arms lowered. Pictures are read through `drawn`,
    cloth is made on `vertices`."""

    def __init__(self, fitter: Fitter, arms_down: float = 0.0):
        self.fitter, self.arms_down = fitter, float(arms_down)
        keep = ~fitter.av_is_head[fitter.av_triangles].any(axis=1)
        self.triangles = fitter.av_triangles[keep]
        self.vertices, self.normals = fitter.av_vertices, fitter.av_normals
        self.drawn, self.drawn_normals = _posed(fitter, self.arms_down) if self.arms_down else (self.vertices, self.normals)
        self._seen: dict[tuple, raster.Seen] = {}
        self.joints = fitter.av          # where the body's joints are in the pictures
        self.average = geo.adjacency(len(self.vertices), self.triangles)
        names = np.array(SEGMENTS)[fitter.av_vertex_segment]
        # Trunk and legs: what a skirt hangs around. (The arms are held out sideways and are never under it.)
        self.lower = np.array([n == "torso" or "leg" in n or "foot" in n or "toes" in n for n in names]) & ~fitter.av_is_head
        # The parts of the body that are looked at one at a time from the sides (see _side_chart): seen alone, a
        # leg does not hide the other leg and an arm does not hide the trunk.
        self.vertex_group = np.array([_group(name) for name in SEGMENTS])[fitter.av_vertex_segment]
        first, second, third = (self.vertex_group[self.triangles[:, k]] for k in range(3))
        self.triangle_group = np.where((first == second) | (first == third), first, second)
        self._seen_group: dict[tuple, raster.Seen] = {}

    def seen(self, view: str, window: raster.Window) -> raster.Seen:
        key = (view, window.width, window.height, round(window.half_width, 5))
        if key not in self._seen:
            # Everything of the avatar hides what is behind it, the head included.
            self._seen[key] = raster.render(view, window, self.drawn, self.fitter.av_triangles)
        return self._seen[key]

    def seen_group(self, view: str, window: raster.Window, group: int) -> raster.Seen:
        """One part of the body (GROUPS) seen alone; `triangle` counts in self.triangles."""
        key = (view, window.width, window.height, round(window.half_width, 5), group)
        if key not in self._seen_group:
            which = np.nonzero(self.triangle_group == group)[0]
            seen = raster.render(view, window, self.drawn, self.triangles[which])
            seen.triangle = np.where(seen.triangle >= 0, which[np.maximum(seen.triangle, 0)], -1)
            self._seen_group[key] = seen
        return self._seen_group[key]

    def windows(self, height: int) -> dict[str, raster.Window]:
        """What each view's picture of this height shows. A turnaround sheet's pictures are cut close around
        the figure, so that front, side and back fit side by side in one picture."""
        if not self.arms_down:
            return {view: raster.window_for(view, height) for view in VIEW_NAMES}
        standard = raster.window_for("front", 1024)
        reach = float(np.abs(self.drawn[:, 0]).max()) + 0.07
        out = {}
        for view in VIEW_NAMES:
            half = reach if view in ("front", "back") else SIDE_REACH
            width = int(np.ceil(2 * half * standard.scale / 16)) * 16          # at 1024 high; a multiple of 16
            out[view] = raster.Window(width / 2 / standard.scale, standard.bottom, standard.top, int(round(width * height / 1024)), height)
        return out

    def facing(self, view: str, normals: np.ndarray) -> np.ndarray:
        _, _, towards, near = raster.VIEWS[view]
        return normals[:, towards] * near


# ---- templates -------------------------------------------------------------------------------------

def templates(profile: Profile, folder: str | Path, height: int = 2048, arms_down: float = ARMS_DOWN, log=print) -> Path:
    """Write the pictures a sheet is drawn over: the avatar's body from each side, as a shaded figure and as
    a depth map, and an empty sheet.json. Returns the folder.

    `arms_down`: degrees the arms hang below the horizontal (0 = straight out, as the avatar stands)."""
    folder = Path(folder)
    (folder / "template").mkdir(parents=True, exist_ok=True)
    fitter = Fitter.avatar_only(profile, log=lambda text: None)
    body = Body(fitter, arms_down)
    views = {}
    windows = body.windows(height)
    for view in VIEW_NAMES:
        window = windows[view]
        seen = body.seen(view, window)
        hit = seen.triangle >= 0
        corners = fitter.av_triangles[np.maximum(seen.triangle, 0)]
        normal = (body.drawn_normals[corners] * seen.bary[..., None]).sum(axis=2)
        _, _, towards, near = raster.VIEWS[view]
        shade = np.clip(normal[..., towards] * near, 0.0, 1.0)
        figure = np.where(hit, 90 + 150 * shade, 255).astype(np.uint8)
        Image.fromarray(figure).save(folder / "template" / f"body_{view}.png")
        depth = seen.depth.copy()
        low, high = depth[hit].min(), depth[hit].max()
        Image.fromarray(np.where(hit, 60 + 195 * (depth - low) / max(high - low, 1e-6), 0).astype(np.uint8)).save(
            folder / "template" / f"depth_{view}.png")
        Image.fromarray((hit * 255).astype(np.uint8)).save(folder / "template" / f"mask_{view}.png")
        views[view] = {"width": window.width, "height": window.height, "half_width_m": window.half_width,
                       "bottom_m": window.bottom, "top_m": window.top}
    info = folder / "sheet.json"
    if not info.exists():
        info.write_text(json.dumps({
            "name": folder.name, "profile": profile.config["name"], "arms_down": arms_down,
            "layers": [{"folder": "01_layer", "label": "의상", "blend": "cutout"}],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / "template" / "views.json").write_text(json.dumps(views, indent=2), encoding="utf-8")
    log(f"Templates written to {folder / 'template'}")
    return folder


def load(folder: str | Path) -> tuple[dict, list[Layer]]:
    folder = Path(folder)
    info = json.loads((folder / "sheet.json").read_text(encoding="utf-8"))
    layers = []
    for entry in info["layers"]:
        images = {}
        for view in VIEW_NAMES:
            path = folder / entry["folder"] / f"{view}.png"
            if path.exists():
                images[view] = np.asarray(Image.open(path).convert("RGBA"))
        if "front" not in images and "back" not in images:
            raise ValueError(f"Layer '{entry['folder']}' has neither front.png nor back.png")
        layers.append(Layer(entry["folder"], images, entry))
    return info, layers


# ---- 3D ---------------------------------------------------------------------------------------------

def _window(body: "Body", view: str, image: np.ndarray) -> raster.Window:
    standard = body.windows(image.shape[0])[view]
    if abs(standard.width - image.shape[1]) > 2:
        raise ValueError(f"A {view} picture {image.shape[1]}x{image.shape[0]} does not have the template's proportions "
                         f"({standard.width}x{standard.height})")
    return standard.scaled(image.shape[1], image.shape[0])


def _no_outlines(body: "Body", view: str, window: raster.Window, image: np.ndarray) -> np.ndarray:
    """The picture without the drawn outlines along the body's edges.

    A drawing has a dark line where the body ends against the background and where one limb passes in front
    of another. Cloth that turns away from the picture is textured from exactly those pixels and would show
    the line as a smear, so there the colour from a little further inside is used instead."""
    from scipy import ndimage

    seen = body.seen(view, window)
    hit = seen.triangle >= 0
    depth = np.where(hit, seen.depth, 0.0)
    edge = np.zeros_like(hit)
    edge[:, :-1] |= (hit[:, :-1] != hit[:, 1:]) | (hit[:, :-1] & hit[:, 1:] & (np.abs(depth[:, :-1] - depth[:, 1:]) > 0.012))
    edge[:-1] |= (hit[:-1] != hit[1:]) | (hit[:-1] & hit[1:] & (np.abs(depth[:-1] - depth[1:]) > 0.012))
    band = ndimage.binary_dilation(edge, iterations=max(int(round(0.003 * window.scale)), 2)) & hit
    good = hit & ~band & (image[..., 3] >= 128)
    if not good.any() or not band.any():
        return image
    distance, (rows, columns) = ndimage.distance_transform_edt(~good, return_indices=True)
    out = image.copy()
    fix = band & (image[..., 3] >= 128)
    out[fix, :3] = image[rows[fix], columns[fix], :3]
    # A drawn limb is often a little thinner than the body's: cloth that comes this close to the body's edge
    # goes on to the edge, or a strip of skin would show along the limb.
    wide = ndimage.binary_dilation(edge, iterations=max(int(round(0.007 * window.scale)), 3)) & hit
    may = wide & (image[..., 3] < 128) & (distance <= 0.010 * window.scale)
    # Only outwards, towards the edge: the cloth copied from lies further in from the same edge. (Without this
    # the top of a stocking grew a little tab upwards along the leg's edge, and so did every strap's end.)
    _, (edge_rows, edge_columns) = ndimage.distance_transform_edt(~edge, return_indices=True)
    here_rows, here_columns = np.indices(hit.shape)
    inward = np.stack([here_rows - edge_rows, here_columns - edge_columns], axis=-1).astype(np.float32)
    to_cloth = np.stack([rows - here_rows, columns - here_columns], axis=-1).astype(np.float32)
    off_edge = np.linalg.norm(inward, axis=-1)
    along = (inward * to_cloth).sum(axis=-1) >= 0.7 * off_edge * np.linalg.norm(to_cloth, axis=-1)
    more = may & along & (off_edge >= 1.5)
    # The edge's own pixels have no direction: they follow their neighbours.
    more |= may & (off_edge < 1.5) & ndimage.binary_dilation(more, iterations=2)
    out[more] = image[rows[more], columns[more]]
    return out


F_LOW = 0.33         # a picture is believed where it looks at the surface at least this squarely (19 degrees off grazing)
SIDE_FROM, SIDE_FULL = 0.70, 0.90   # a side picture comes in from where the surface faces sideways this much, and is all there is from here
AGREE_WINDOW = 0.04  # metres: the size of the region in which a side picture must agree with front and back to be used
AGREE_MOST = 0.35    # it does when it differs on less than this share of what both see there


def _smooth(low: float, high: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _shelves(sizes: dict[str, tuple[int, int]], limit: int) -> tuple[dict[str, tuple[int, int]], int, int, float]:
    """Place rectangles {name: (width, height)} in one picture, tallest first in rows. Returns ({name: (x, y)},
    width, height, shrink)."""
    if not sizes:
        return {}, 4, 4, 1.0
    gap = 4
    area = sum((w + gap) * (h + gap) for w, h in sizes.values())
    across = max(max(w for w, _ in sizes.values()) + gap, int(np.sqrt(area) * 1.15))
    place, x, y, tall, width = {}, 0, 0, 0, 0
    for name in sorted(sizes, key=lambda n: -sizes[n][1]):
        w, h = sizes[name]
        if x and x + w + gap > across:
            x, y, tall = 0, y + tall, 0
        place[name] = (x, y)
        x += w + gap
        tall = max(tall, h + gap)
        width = max(width, x)
    height = y + tall
    return place, width, height, min(1.0, limit / max(width, height, 1))


class _Atlas:
    """A layer's texture: its front and back pictures and the charts made for it (see _side_chart) side by side,
    and what its pictures know about the body.

    Meshes say where their vertices lie in a chart (`later`); the charts are placed and the UVs written by `finish`."""

    def __init__(self, layer: Layer, bundle: SheetBundle, textures: Path, body: "Body"):
        self.layer = layer
        self.views = [v for v in VIEW_NAMES if v in layer.images]
        self.windows = {v: _window(body, v, layer.images[v]) for v in self.views}
        self.alpha = {v: layer.images[v][..., 3].astype(np.float32) / 255.0 for v in self.views}
        # A part worn on one side only: +1 the wearer's left (x > 0), -1 the right, 0 both.
        self.half = {"left": 1.0, "right": -1.0}.get(layer.options.get("side"), 0.0)
        # What each picture knows about each vertex of the body: how squarely it looks at it (-1 = not at all),
        # and whether it has cloth there.
        count = len(body.drawn)
        self.score = np.full((len(self.views), count), -1.0)
        self.painted = np.zeros((len(self.views), count), dtype=bool)
        self.about = np.zeros((len(self.views), count), dtype=bool)      # cloth thereabouts (a net's holes count as cloth)
        self.colour = np.zeros((len(self.views), count, 3), dtype=np.int32)   # the colour each picture has there
        from scipy import ndimage
        for i, view in enumerate(self.views):
            near = ndimage.uniform_filter(self.alpha[view], size=2 * int(0.006 * self.windows[view].scale) + 1)
            self.about[i] = raster.sample(near[..., None], self.windows[view].to_uv(view, body.drawn))[:, 0] >= 0.2
            facing = body.facing(view, body.drawn_normals)
            shown = raster.visible(view, self.windows[view], body.seen(view, self.windows[view]), body.drawn) & (facing > 0.05)
            if self.half and view in ("left", "right"):
                shown &= body.drawn[:, 0] * self.half > 0      # a side picture shows the leg on its own side
            self.score[i] = np.where(shown, facing, -1.0)
            self.painted[i] = raster.sample(self.alpha[view][..., None], self.windows[view].to_uv(view, body.drawn))[:, 0] >= PAINTED
            self.colour[i] = raster.sample(layer.images[view][..., :3], self.windows[view].to_uv(view, body.drawn))
        self.usable, self.dropped = self._usable(body)
        for i, view in enumerate(self.views):
            self.score[i][~self.usable[view]] = -1.0
        # The pictures without the outlines drawn along the body's edges, and the same as colour times opacity
        # (0..1), which is what may be mixed.
        self.clean = {v: _no_outlines(body, v, self.windows[v], layer.images[v]) for v in self.views}
        self.pre = {}
        for view in self.views:
            picture = self.clean[view].astype(np.float32) / 255.0
            picture[..., :3] *= picture[..., 3:4]
            self.pre[view] = picture
        # Charts: the front and back pictures as they are (their painted part), others are added as they are made.
        self.charts: dict[str, tuple[np.ndarray, tuple[int, int, int, int]]] = {}
        for view in ("front", "back"):
            if view not in self.views:
                continue
            rows, columns = np.nonzero(self.alpha[view] > 0.02)
            if len(rows):
                box = (max(columns.min() - 2, 0), max(rows.min() - 2, 0),
                       min(columns.max() + 3, self.alpha[view].shape[1]), min(rows.max() + 3, self.alpha[view].shape[0]))
                self.charts[view] = (self.clean[view], box)
        self.pending: list[tuple[np.ndarray, np.ndarray, str, np.ndarray]] = []
        self.material = f"sheet_{layer.name}"
        self.file = textures / f"{self.material}.png"
        self.size = (4, 4)
        bundle.add(self.material, f"{textures.name}/{self.material}.png", layer.options.get("blend", "cutout"))

    def _usable(self, body: "Body") -> tuple[dict[str, np.ndarray], list[str]]:
        """Where each picture may be used. Front and back: everywhere. A side picture: not on the arms (they
        hang in front of the trunk there and are rarely drawn where the body has them), and not on a part of
        a leg where it shows other cloth than front and back do — as when the side picture of one leg is
        mirrored onto the other and the two legs wear different things."""
        count = len(body.drawn)
        usable = {view: np.ones(count, dtype=bool) for view in self.views}
        dropped = []
        names = np.array(SEGMENTS)[body.fitter.av_vertex_segment]
        straight = [i for i, view in enumerate(self.views) if view in ("front", "back")]
        for i, view in enumerate(self.views):
            if view in ("front", "back"):
                continue
            usable[view] &= body.lower
            if not straight:
                continue
            best = np.array(straight)[self.score[straight].argmax(axis=0)]
            other_score = self.score[straight].max(axis=0)
            other_painted = self.about[best, np.arange(count)]
            for segment in sorted(set(names[body.lower]) - {"torso"}):
                part = names == segment
                both = part & (self.score[i] > 0.2) & (other_score > 0.2)
                if both.sum() >= 30 and (self.about[i][both] == other_painted[both]).mean() < 0.85:
                    usable[view] &= ~part
                    dropped.append(f"{view}:{segment}")
                    continue
                # Cloth in both, but other cloth: a black stocking in the side picture on the leg that front and
                # back show in a fishnet one.
                same = both & self.painted[i] & self.painted[best, np.arange(count)]
                if same.sum() >= 30:
                    apart = np.abs(self.colour[i][same] - self.colour[best[same], np.nonzero(same)[0]]).sum(axis=1)
                    if (apart > 150).mean() > 0.35:
                        usable[view] &= ~part
                        dropped.append(f"{view}:{segment} (other colours)")
        return usable, dropped

    def pixels(self, view: str, points: np.ndarray) -> np.ndarray:
        """(column, row) of world points in a picture of the layer."""
        window = self.windows[view]
        return window.to_uv(view, points) * [window.width, window.height]

    def side_window(self, body: "Body", view: str) -> raster.Window:
        """What a chart seen from a side shows: the same as a side picture of the layer would."""
        if view in self.windows:
            return self.windows[view]
        height = next(self.windows[v].height for v in ("front", "back") if v in self.windows)
        return body.windows(height)[view]

    def add(self, name: str, image: np.ndarray) -> None:
        """A chart made for this layer: an RGBA picture whose pixels the meshes point at."""
        self.charts[name] = (image, (0, 0, image.shape[1], image.shape[0]))

    def later(self, uv: np.ndarray, rows, chart: str, pixels: np.ndarray) -> None:
        """Rows of a mesh's UV array lie at these pixels of a chart; written when the charts are placed."""
        self.pending.append((uv, np.asarray(rows), chart, np.asarray(pixels, dtype=np.float64)))

    def finish(self) -> None:
        """Place the charts in one picture, write it, and give every waiting vertex its UV."""
        sizes = {name: (box[2] - box[0], box[3] - box[1]) for name, (_, box) in self.charts.items()}
        place, width, height, shrink = _shelves(sizes, 4096)
        atlas = Image.new("RGBA", (max(int(width * shrink), 4), max(int(height * shrink), 4)), (0, 0, 0, 0))
        for name, (x, y) in place.items():
            image, (x0, y0, x1, y1) = self.charts[name]
            piece = Image.fromarray(_bleed(image[y0:y1, x0:x1]) if name in ("front", "back") else image[y0:y1, x0:x1])
            if shrink < 1.0:
                piece = piece.resize((max(int((x1 - x0) * shrink), 1), max(int((y1 - y0) * shrink), 1)), Image.LANCZOS)
            atlas.paste(piece, (int(x * shrink), int(y * shrink)))
        self.size = atlas.size
        self.file.parent.mkdir(parents=True, exist_ok=True)
        atlas.save(self.file)
        for uv, rows, chart, pixels in self.pending:
            if chart not in place:
                uv[rows] = 0.0
                continue
            box = self.charts[chart][1]
            uv[rows] = ((pixels - [box[0], box[1]]) + place[chart]) * shrink / list(self.size)
        self.pending = []


def _front_back(body: "Body", atlas: _Atlas, points: np.ndarray, normals: np.ndarray, clamp=None) -> tuple[np.ndarray, np.ndarray]:
    """What the front and back pictures show at points of a surface: (colour times opacity and opacity, 0..1; known).
    Known is where one of them looks at the surface squarely enough and nothing of the body is in the way.

    `clamp(view, column, row)` may move where the picture is read (a skirt reads inside its own outline)."""
    count = len(points)
    out, known, best = np.zeros((count, 4), dtype=np.float32), np.zeros(count, dtype=bool), np.full(count, F_LOW)
    for view in ("front", "back"):
        if view not in atlas.views:
            continue
        window = atlas.windows[view]
        facing = body.facing(view, normals)
        column, row, _ = window.to_pixels(view, points)
        take = (facing >= best) & raster.visible(view, window, body.seen(view, window), points)
        take &= (column >= 0) & (column < window.width) & (row >= 0) & (row < window.height)
        if clamp is not None:
            column = clamp(view, column, row)
        out[take] = raster.sample_linear(atlas.pre[view], column[take], row[take])
        known[take] = True
        best[take] = facing[take]
    return out, known


def _fill_rows(image: np.ndarray, known: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Fill the holes of a chart from what lies beside them.

    image: (H, W, 4) colour and opacity (not multiplied), valid where `known`; wanted: where a value is needed.
    A hole between two known stretches of a row (the strip of a flank that neither the front nor the back picture
    sees) takes what lies next to it on either side, mirrored into it, the two sides fading into each other, so
    the cloth's pattern goes on instead of one stretched pixel. Its opacity runs from one side's to the other's:
    cloth on both sides is cloth in between. What is left takes the nearest filled pixel."""
    from scipy import ndimage

    height, width = known.shape
    out = image.copy()
    alpha = np.where(known, image[..., 3], 0.0)
    # Every pixel's colour, also where it is transparent or unknown: that of the nearest cloth.
    solid = known & (alpha >= 0.3)
    if not solid.any():
        return np.where(wanted[..., None], out, 0.0)
    _, (near_row, near_column) = ndimage.distance_transform_edt(~solid, return_indices=True)
    colour = image[near_row, near_column, :3]
    weight = ndimage.gaussian_filter(known.astype(np.float32), 2.0)
    soft = ndimage.gaussian_filter(alpha, 2.0) / np.maximum(weight, 1e-6)      # opacity thereabouts
    columns = np.broadcast_to(np.arange(width), (height, width))
    left = np.maximum.accumulate(np.where(known, columns, -1), axis=1)
    right = np.minimum.accumulate(np.where(known, columns, 2 * width)[:, ::-1], axis=1)[:, ::-1]
    hole = wanted & ~known
    rows, cols = np.nonzero(hole)
    filled = known.copy()
    if len(rows):
        l, r = left[rows, cols], right[rows, cols]
        has_l, has_r = l >= 0, r < width
        l, r = np.clip(l, 0, width - 1), np.clip(r, 0, width - 1)
        mirror_l, mirror_r = np.clip(2 * l - cols, 0, width - 1), np.clip(2 * r - cols, 0, width - 1)
        mirror_l = np.where(known[rows, mirror_l], mirror_l, l)
        mirror_r = np.where(known[rows, mirror_r], mirror_r, r)
        share = np.where(has_l & has_r, (cols - l) / np.maximum(r - l, 1), np.where(has_r, 1.0, 0.0))
        share = (share * share * (3 - 2 * share)).astype(np.float32)
        some = has_l | has_r
        edge_l, edge_r = soft[rows, l], soft[rows, r]
        across = edge_l * (1 - share) + edge_r * share
        mirrored = alpha[rows, mirror_l] * (1 - share) + alpha[rows, mirror_r] * share
        # Cloth on both sides: the mirrored opacity keeps a net's or a sheer cloth's own look, unless the mirror
        # reached past the end of the cloth.
        beyond = (soft[rows, mirror_l] < 0.3) | (soft[rows, mirror_r] < 0.3)
        both = has_l & has_r & (edge_l >= 0.5) & (edge_r >= 0.5)
        opacity = np.where(both & ~beyond, mirrored, np.where(both, np.maximum(across, 0.5), across))
        value = colour[rows, mirror_l] * (1 - share[:, None]) + colour[rows, mirror_r] * share[:, None]
        out[rows[some], cols[some], :3] = value[some]
        out[rows[some], cols[some], 3] = opacity[some]
        filled[rows[some], cols[some]] = True
    rest = wanted & ~filled
    if rest.any() and filled.any():
        _, (near_row, near_column) = ndimage.distance_transform_edt(~filled, return_indices=True)
        out[rest] = out[near_row[rest], near_column[rest]]
    return out


def _over(body: "Body", atlas: _Atlas, view: str, base: np.ndarray, known: np.ndarray, points: np.ndarray, normals: np.ndarray,
          mask: np.ndarray, allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The layer's own side picture laid over what front and back gave a chart, where it can be believed.

    base: (H, W, 4) the chart so far (colour, opacity), `known` where front or back saw it themselves; points and
    normals: (H, W, 3) the surface at each pixel; mask: where the chart has surface.
    The side picture is used region by region: in each neighbourhood of AGREE_WINDOW it must say the same as
    front and back about where there is cloth, and in roughly the same colour, on what both see. Where it does,
    it comes in softly from where the surface starts to face sideways. Returns (the chart, how much of the side
    picture went into each pixel)."""
    from scipy import ndimage

    window = atlas.windows[view]
    flat_points, flat_normals = points[mask], normals[mask]
    facing = body.facing(view, flat_normals)
    column, row, _ = window.to_pixels(view, flat_points)
    shown = (facing >= F_LOW) & raster.visible(view, window, body.seen(view, window), flat_points)
    shown &= (column >= 0) & (column < window.width) & (row >= 0) & (row < window.height)
    if allowed is not None:
        shown &= allowed[mask]
    sample = raster.sample_linear(atlas.pre[view], column, row)
    side = np.zeros(base.shape, dtype=np.float32)
    side[mask] = np.concatenate([sample[:, :3] / np.maximum(sample[:, 3:4], 1e-4), sample[:, 3:4]], axis=1)
    reliable = np.zeros(mask.shape, dtype=bool)
    reliable[mask] = shown
    turn = np.zeros(mask.shape, dtype=np.float32)
    turn[mask] = _smooth(SIDE_FROM, SIDE_FULL, facing)
    both = reliable & known
    cloth_side, cloth_base = side[..., 3] >= 0.5, base[..., 3] >= 0.5
    differ = both & ((cloth_side != cloth_base) | (cloth_side & cloth_base & (np.abs(side[..., :3] - base[..., :3]).mean(axis=2) > 0.24)))
    size = 2 * int(AGREE_WINDOW * window.scale / 2) + 1
    evidence = ndimage.uniform_filter(both.astype(np.float32), size=size)
    share = ndimage.uniform_filter(differ.astype(np.float32), size=size) / np.maximum(evidence, 1e-6)
    agree = np.where(evidence > 0.02, share < AGREE_MOST, True).astype(np.float32)
    agree = ndimage.uniform_filter(agree, size=size // 2 * 2 + 1)
    amount = turn * agree * reliable
    out = base.copy()
    out[..., :3] = base[..., :3] * (1 - amount[..., None]) + side[..., :3] * amount[..., None]
    # Where only one of the two has cloth, the colour is that one's.
    only_side, only_base = (amount > 0) & cloth_side & ~cloth_base, (amount > 0) & cloth_base & ~cloth_side
    out[only_side, :3], out[only_base, :3] = side[only_side, :3], base[only_base, :3]
    out[..., 3] = base[..., 3] * (1 - amount) + side[..., 3] * amount
    return out, amount


def _to_bytes(chart: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A chart (colour and opacity 0..1) as an RGBA picture; pixels without surface repeat the nearest one, so
    that nothing else shows along the chart's edge when the texture is scaled."""
    from scipy import ndimage

    if mask.any() and not mask.all():
        _, (near_row, near_column) = ndimage.distance_transform_edt(~mask, return_indices=True)
        chart = chart[near_row, near_column]
    return (np.clip(chart, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _side_chart(body: "Body", atlas: _Atlas, group: int, view: str, box: tuple[int, int, int, int]) -> np.ndarray:
    """One part of the body seen from a side, painted with the layer: the chart for the cloth on its flank.

    The front and back pictures show a flank only as a squeezed strip, and a texture read from there is a few
    pixels pulled wide. This chart is a picture taken from the side instead: every pixel is a place on the body;
    it takes the front or back picture's colour where one of them looks at that place squarely enough, the strip
    in between that neither sees is filled from both sides (_fill_rows), and the layer's own side picture, where
    there is one and it agrees with front and back, is laid over it (_over).
    box: (x0, y0, x1, y1) the part of the side view to make. Returns an RGBA picture of that size."""
    window = atlas.side_window(body, view)
    x0, y0, x1, y1 = box
    seen = body.seen_group(view, window, group)
    triangle = seen.triangle[y0:y1, x0:x1]
    mask = triangle >= 0
    corners = body.triangles[np.maximum(triangle, 0)]
    weight = seen.bary[y0:y1, x0:x1][..., None].astype(np.float64)
    points = (body.drawn[corners] * weight).sum(axis=2)
    normals = (body.drawn_normals[corners] * weight).sum(axis=2)
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-12)
    chart = np.zeros(mask.shape + (4,), dtype=np.float32)
    known = np.zeros(mask.shape, dtype=bool)
    sample, sure = _front_back(body, atlas, points[mask], normals[mask])
    chart[mask] = np.concatenate([sample[:, :3] / np.maximum(sample[:, 3:4], 1e-4), sample[:, 3:4]], axis=1)
    known[mask] = sure
    chart = _fill_rows(chart, known, mask)
    if view in atlas.views and group < 3:      # (a side picture is not used on the arms, see _usable)
        allowed = atlas.usable[view][corners[..., 0]]
        if atlas.half:
            allowed &= points[..., 0] * atlas.half > 0
        chart, _ = _over(body, atlas, view, chart, known, points, normals, mask, allowed)
    return _to_bytes(chart, mask)


def _shell(body: Body, layer: Layer, depth: int, atlas: _Atlas, skirt: tuple[float, float] | None = None, spare: np.ndarray | None = None):
    """The part of a layer that lies on the body, as a mesh; None if nothing of it does.

    `skirt`: (top, hem) heights of the layer's skirt; trunk and legs between them are left to the skirt.
    `spare`: vertices of the body that get no cloth here because it is made otherwise."""
    fitter = body.fitter
    vertices, normals = body.vertices, body.normals
    drawn, drawn_normals = body.drawn, body.drawn_normals     # the body as the pictures show it
    count = len(vertices)
    views, windows, alpha = atlas.views, atlas.windows, atlas.alpha

    # 1. Which vertices are under paint: each asks the view that sees it best.
    score, painted = atlas.score, atlas.painted
    best = score.argmax(axis=0)
    known = score.max(axis=0) > 0.3
    covered = np.where(known, painted[best, np.arange(count)], False).astype(np.float64)
    # Vertices no view sees well (between the legs, under the arms, along the top of an arm) take what their
    # neighbours have.
    weight = known.astype(np.float64)
    for _ in range(12):
        spread = body.average @ (covered * np.maximum(weight, 1e-3))
        total = body.average @ np.maximum(weight, 1e-3)
        covered = np.where(known, covered, spread / np.maximum(total, 1e-9))
        weight = np.where(known, 1.0, np.minimum(1.0, total))
    covered = covered >= 0.5
    if skirt is not None:
        covered &= ~body.lower | (vertices[:, 1] >= skirt[0]) | (vertices[:, 1] < skirt[1])
    covered[fitter.av_is_head] = False
    # Hands and fingers are small and rarely drawn where the body has them: a hand is gloved all over or not
    # at all, by what most of it says.
    names = np.array(SEGMENTS)[fitter.av_vertex_segment]
    for side in ("left", "right"):
        hand = np.array([n == f"{side}_hand" or (n.startswith(side) and any(f in n for f in ("thumb", "index", "middle", "ring", "little"))) for n in names])
        hand &= ~fitter.av_is_head
        if hand.any():
            fingers = hand & (names != f"{side}_hand")
            covered[fingers] = covered[fingers].mean() >= 0.6 if fingers.any() else False
            palm = hand & ~fingers
            if palm.any() and covered[palm].mean() < 0.3:   # scraps of a hand drawn beside the body's hand
                covered[palm] = False
    # Scraps: a few vertices of cloth on their own are leftovers of the cutting-out, not a garment.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    sides = np.concatenate([body.triangles[:, [0, 1]], body.triangles[:, [1, 2]], body.triangles[:, [0, 2]]])
    sides = sides[covered[sides].all(axis=1)]
    count = len(vertices)
    _, island = connected_components(coo_matrix((np.ones(len(sides)), (sides[:, 0], sides[:, 1])), shape=(count, count)), directed=False)
    size = np.bincount(island[covered], minlength=island.max() + 1)
    covered &= size[island] >= 25
    if atlas.half:
        covered &= vertices[:, 0] * atlas.half > -0.002      # worn on one side only
    if spare is not None:
        covered &= ~spare                                    # made otherwise (a shoe around the foot)
    # One ring more than what is painted: the picture's own edge cuts the cloth, not the body's triangles.
    picked = np.nonzero(covered[body.triangles].any(axis=1))[0]
    faces = body.triangles[picked]
    if len(faces) < 4:
        return None

    # 2. Which picture each triangle is textured from: the front or back picture where it faces them, a chart
    # of its part of the body seen from the side (_side_chart) where it faces sideways.
    centre = drawn[faces].mean(axis=1)
    face_normal = np.cross(drawn[faces[:, 1]] - drawn[faces[:, 0]], drawn[faces[:, 2]] - drawn[faces[:, 0]])
    face_normal /= np.maximum(np.linalg.norm(face_normal, axis=1, keepdims=True), 1e-12)
    straight = [view for view in ("front", "back") if view in views]
    charts = list(straight)
    choice = [np.full(len(faces), -2.0) for _ in straight]
    for i, view in enumerate(straight):
        facing = body.facing(view, face_normal)
        shown = raster.visible(view, windows[view], body.seen(view, windows[view]), centre)
        # Front and back also take what nothing shows.
        choice[i] = np.where(shown, facing, facing - 1.0)
    group = body.triangle_group[picked]
    boxes = {}
    for view in ("left", "right"):
        window = atlas.side_window(body, view)
        facing = body.facing(view, face_normal)
        column, row, _ = window.to_pixels(view, drawn[faces].reshape(-1, 3))
        column, row = column.reshape(-1, 3), row.reshape(-1, 3)
        inside = (column.min(axis=1) >= 1) & (column.max(axis=1) < window.width - 1) & (row.min(axis=1) >= 1) & (row.max(axis=1) < window.height - 1)
        for g in range(len(GROUPS)):
            mine = (group == g) & inside
            if not mine.any():
                continue
            shown = mine & raster.visible(view, window, body.seen_group(view, window, g), centre)
            name = f"{GROUPS[g]}_{view}"
            charts.append(name)
            choice.append(np.where(shown, facing, -2.0))
            boxes[name] = (g, view, window, column, row)
    chart = np.array(choice).argmax(axis=0)

    # 3. Vertices: one per (body vertex, picture), a little above the skin.
    keys = chart[:, None] * count + faces
    unique, inverse = np.unique(keys.ravel(), return_inverse=True)
    source, view_of = unique % count, unique // count
    indices = inverse.reshape(-1, 3)
    offset = SKIN_GAP + LAYER_GAP * depth + float(layer.options.get("extra_mm", 0.0)) / 1000.0
    positions = vertices[source] + normals[source] * offset
    uv = np.zeros((len(source), 2))
    for i, name in enumerate(charts):
        mine = np.nonzero(view_of == i)[0]
        if not len(mine):
            continue
        if name in straight:
            atlas.later(uv, mine, name, atlas.pixels(name, drawn[source[mine]]))
            continue
        g, view, window, column, row = boxes[name]
        used = chart == i
        # The part of the side view these triangles lie in, and a little around it.
        edge = 6
        box = (max(int(column[used].min()) - edge, 0), max(int(row[used].min()) - edge, 0),
               min(int(column[used].max()) + edge + 1, window.width), min(int(row[used].max()) + edge + 1, window.height))
        atlas.add(name, _side_chart(body, atlas, g, view, box))
        atlas.later(uv, mine, name, window.to_uv(view, drawn[source[mine]]) * [window.width, window.height] - [box[0], box[1]])
    nodes = np.unique(fitter.av_bone_nodes[source][fitter.av_bone_weights[source] > 0])
    column = {int(node): i for i, node in enumerate(nodes)}
    weights = np.zeros((len(source), len(nodes)))
    for k in range(fitter.av_bone_nodes.shape[1]):
        node, value = fitter.av_bone_nodes[source, k], fitter.av_bone_weights[source, k]
        used = value > 0
        np.add.at(weights, (np.nonzero(used)[0], [column[int(n)] for n in node[used]]), value[used])
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    stats = {"vertices": int(len(source)), "triangles": int(len(indices)),
             "pictures": {name: int((chart == i).sum()) for i, name in enumerate(charts) if (chart == i).any()}}
    return FittedMesh(
        name=layer.name, kind="clothes", slot=layer.options.get("label", layer.name), attach="",
        positions=positions, normals=normals[source].copy(), uvs=[uv],
        primitives=[Primitive(atlas.material, indices.astype(np.int64))],
        bone_names=[f"avatar:{int(node)}" for node in nodes], weights=weights, rigid=False, stats=stats,
        game_offset=np.full(len(source), offset), unpushed=None)


RING = 48            # points around a skirt
CHAINS = 8           # sway chains around it
RING_STEP = 0.008    # metres between rings
FLARE = 0.012        # the cloth must stand this far off the body's outline to count as hanging


def _runs(flags: np.ndarray, bridge: int) -> tuple[int, int] | None:
    """The longest run of True, after closing gaps of up to `bridge`."""
    best, start, gap = None, None, 0
    for index, flag in enumerate(list(flags) + [False] * (bridge + 1)):
        if flag:
            start = index if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap > bridge:
                end = index - gap
                if best is None or end - start > best[1] - best[0]:
                    best = (start, end)
                start, gap = None, 0
    return best


def _all_runs(flags, bridge: int) -> list[tuple[int, int]]:
    """Every run of True from the top down, after closing gaps of up to `bridge`."""
    runs, start, gap = [], None, 0
    for index, flag in enumerate(list(flags) + [False] * (bridge + 1)):
        if flag:
            start = index if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap > bridge:
                runs.append((start, index - gap))
                start, gap = None, 0
    return runs


def _skirt_chart(body: Body, atlas: _Atlas, name: str, view: str, points: np.ndarray, faces: np.ndarray, outward: np.ndarray, clamp=None):
    """A strip of a lofted surface seen from a side, painted with the layer, like _side_chart does for the body.

    Returns (chart name, RGBA picture, where each of `points` lies in it in pixels)."""
    window = atlas.side_window(body, view)
    normal = geo.vertex_normals(points, faces)
    if (np.einsum("ni,ni->n", normal, outward) < 0).mean() > 0.5:
        normal = -normal
    column, row, near = window.to_pixels(view, points)
    edge = 6
    x0, y0 = int(np.floor(column.min())) - edge, int(np.floor(row.min())) - edge
    width, height = int(np.ceil(column.max())) + edge + 1 - x0, int(np.ceil(row.max())) + edge + 1 - y0
    seen = raster.render_pixels(column - x0, row - y0, near, faces, width, height)
    mask = seen.triangle >= 0
    corners = faces[np.maximum(seen.triangle, 0)]
    weight = seen.bary[..., None].astype(np.float64)
    where = (points[corners] * weight).sum(axis=2)
    facing = (normal[corners] * weight).sum(axis=2)
    facing /= np.maximum(np.linalg.norm(facing, axis=2, keepdims=True), 1e-12)
    chart = np.zeros(mask.shape + (4,), dtype=np.float32)
    known = np.zeros(mask.shape, dtype=bool)
    sample, sure = _front_back(body, atlas, where[mask], facing[mask], clamp)
    chart[mask] = np.concatenate([sample[:, :3] / np.maximum(sample[:, 3:4], 1e-4), sample[:, 3:4]], axis=1)
    known[mask] = sure
    chart = _fill_rows(chart, known, mask)
    if view in atlas.views:
        chart, _ = _over(body, atlas, view, chart, known, where, facing, mask)
    return name, _to_bytes(chart, mask), np.stack([column - x0, row - y0], axis=1)


def _loose(body: Body, layer: Layer, depth: int, atlas: _Atlas):
    """A skirt: the part of a layer that hangs away from the body below the waist, lofted from its outline.

    Returns (mesh, bones, sway settings, colliders, height of its top) or None."""
    mode = layer.options.get("loose", "auto")
    if "front" not in atlas.views or mode == "none":
        return None
    fitter = body.fitter
    window = atlas.windows["front"]
    scale, middle = window.scale, window.width / 2
    paint = atlas.alpha["front"] >= PAINTED
    seen = body.seen("front", window)
    owner = fitter.av_triangles[np.maximum(seen.triangle, 0), 0]
    mine = body.lower[owner] & (seen.triangle >= 0)
    arms_low = body.vertices[~body.lower & ~fitter.av_is_head][:, 1].min() if (~body.lower & ~fitter.av_is_head).any() else 9.0
    limit = arms_low - 0.02
    if body.arms_down:
        # The arms hang beside the hips: what is painted on and around them is sleeve or glove, not skirt.
        arms = (seen.triangle >= 0) & ~body.lower[owner] & ~fitter.av_is_head[owner]
        arms = np.asarray(Image.fromarray((arms * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * int(0.025 * scale) + 1))) > 127
        paint = paint & ~arms
        limit = float(fitter.av["hips"][1]) + 0.12
    rows = np.arange(window.height)
    heights = window.top - (rows + 0.5) / scale
    skirt_from = float(fitter.av["hips"][1]) - 0.02
    reach, bridge = int(0.40 * scale), max(int(0.006 * scale), 2)
    left, right, body_left, body_right, wide, full = (np.zeros(window.height) for _ in range(6))
    # Where the skirt still goes right across the body, by the front picture or the back one (which, mirrored,
    # lies on the front): down to there it is a skirt; what hangs lower at the sides is panels and tails.
    hem = np.zeros(window.height, dtype=bool)
    both = paint
    if "back" in atlas.views and atlas.alpha["back"].shape == paint.shape:
        behind = atlas.alpha["back"][:, ::-1] >= PAINTED
        both = paint | (behind & ~arms if body.arms_down else behind)
    for row in rows:
        columns = np.nonzero(mine[row])[0]
        if not len(columns) or heights[row] > limit:
            continue
        low, high = columns.min(), columns.max()
        start = max(low - reach, 0)
        painted = np.nonzero(paint[row, start:min(high + reach + 1, window.width)])[0] + start
        if not len(painted):
            continue
        # The cloth around the body: what is painted from the body's outline outwards without a break. (A
        # scarf's tail or a ribbon hanging apart from the body is not part of it.)
        outer = painted[painted < low][::-1]
        steps = np.nonzero(np.diff(np.concatenate([[low], outer])) < -bridge)[0]
        outer = outer[:steps[0]] if len(steps) else outer
        left[row] = outer[-1] if len(outer) else painted[painted >= low].min() if (painted >= low).any() else low
        outer = painted[painted > high]
        steps = np.nonzero(np.diff(np.concatenate([[high], outer])) > bridge)[0]
        outer = outer[:steps[0]] if len(steps) else outer
        right[row] = outer[-1] if len(outer) else painted[painted <= high].max() if (painted <= high).any() else high
        if right[row] <= left[row]:
            left[row] = right[row] = 0
            continue
        body_left[row], body_right[row] = low, high
        gap = ~mine[row, low:high + 1]
        between = gap.any() and paint[row, low:high + 1][gap].mean() > 0.7   # the space between the legs is filled
        wide[row] = max(low - left[row], right[row] - high) > FLARE * scale or between
        # "skirt": the layer is known to be a dress or skirt, so cloth right across both legs is one too, even
        # where it lies close to them.
        if mode == "skirt" and heights[row] < skirt_from and paint[row, low:high + 1].mean() > 0.7:
            wide[row] = True
        # A skirt begins as cloth all the way across; two ribbons hanging at the sides are not one.
        full[row] = wide[row] and paint[row, int(left[row]):int(right[row]) + 1].mean() > 0.75
        span = both[row, low:high + 1]
        hem[row] = span.mean() > 0.7 and (not gap.any() or span[gap].mean() > 0.5)
    # A skirt hangs from the hips: the longest run of such rows that begins there. Cloth right across the legs
    # that only begins further down is something else (stockings between a scarf's hanging ends), and is left
    # to the cloth on the body.
    block = max((run for run in _all_runs(full > 0, int(0.012 * scale))
                 if (run[1] - run[0]) / scale >= 0.04 and heights[run[0]] >= skirt_from - 0.14),
                key=lambda run: run[1] - run[0], default=None)
    if block is None:
        return None
    top_row, bottom_row = block
    # Further down it may open into slits: it goes on for as long as cloth goes right across the body.
    quiet = 0
    for row in range(bottom_row + 1, window.height):
        quiet = 0 if hem[row] else quiet + 1
        if quiet > int(0.012 * scale):
            break
        if hem[row]:
            bottom_row = row
    # A hem may be ragged (a frill, scallops, points): a little further while cloth still hangs beside the body.
    quiet = 0
    for row in range(bottom_row + 1, min(bottom_row + int(0.04 * scale), window.height)):
        quiet = 0 if wide[row] else quiet + 1
        if quiet > int(0.012 * scale):
            break
        if wide[row]:
            bottom_row = row
    # The skirt starts where the cloth leaves the body: a little above the first row that hangs.
    top_row = max(top_row - int(0.015 * scale), 0)
    while not (left[top_row] or right[top_row]):
        top_row += 1
    count = max(int((bottom_row - top_row) / scale / RING_STEP), 3)
    picked = np.linspace(top_row, bottom_row, count + 1).round().astype(int)

    def smooth(values):
        kernel = np.ones(5) / 5
        return np.convolve(np.pad(values, 2, mode="edge"), kernel, mode="valid")

    valid = (left[picked] + right[picked]) > 0
    for values in (left, right):
        values[picked] = np.interp(picked, picked[valid], values[picked][valid])
    x_low = smooth((left[picked] - middle) / scale)
    x_high = smooth((right[picked] + 1 - middle) / scale)
    y = heights[picked]
    # Front to back: from a side picture if there is one, otherwise the body's own depth widened like the front.
    lower_points = body.vertices[body.lower]
    z_low, z_high = np.zeros(len(picked)), np.zeros(len(picked))
    side = next((v for v in ("left", "right") if v in atlas.views), None)
    for k, row in enumerate(picked):
        band = lower_points[np.abs(lower_points[:, 1] - y[k]) < 0.01]
        back, front = (band[:, 2].min(), band[:, 2].max()) if len(band) else (-0.08, 0.08)
        extra = max(((body_left[row] - left[row]) + (right[row] - body_right[row])) / 2 / scale, 0.0) if body_right[row] else 0.0
        z_low[k], z_high[k] = back - extra, front + extra
        if side:
            side_window = atlas.windows[side]
            side_row = min(int((side_window.top - y[k]) * side_window.scale), side_window.height - 1)
            columns = np.nonzero(atlas.alpha[side][side_row] >= PAINTED)[0]
            if len(columns):
                # Only what is joined to the body's own span: a scarf flying behind is not the skirt.
                middle_column = int(side_window.width / 2)
                breaks = np.nonzero(np.diff(columns) > max(int(0.02 * side_window.scale), 3))[0]
                groups = np.split(columns, breaks + 1)
                columns = min(groups, key=lambda g: 0 if g[0] <= middle_column <= g[-1] else min(abs(g[0] - middle_column), abs(g[-1] - middle_column)))
                a = (columns.min() - side_window.width / 2) / side_window.scale
                b = (columns.max() + 1 - side_window.width / 2) / side_window.scale
                a, b = (-b, -a) if side == "left" else (a, b)   # in the left picture the front is on the left
                # A skirt flares about as much to the front and back as to the sides: what the side picture
                # shows further out (a bow on the back, a scarf's tail hanging there) is not the skirt.
                allow = extra + 0.03
                z_low[k], z_high[k] = max(min(a, back - 0.004), back - allow), min(max(b, front + 0.004), front + allow)
    body_back, body_front = z_low[0], z_high[0]
    if side is None:
        first = picked[0]
        spread = max(((body_left[first] - left[first]) + (right[first] - body_right[first])) / 2 / scale, 0.0)
        body_back, body_front = body_back + spread, body_front - spread
    z_low, z_high = smooth(z_low), smooth(z_high)
    # The top ring lies on the body itself, so that the skirt is closed where it begins.
    first = picked[0]
    if body_right[first]:
        x_low[0], x_high[0] = (body_left[first] - middle) / scale - 0.003, (body_right[first] + 1 - middle) / scale + 0.003
        band = lower_points[np.abs(lower_points[:, 1] - y[0]) < 0.01]
        if len(band):
            z_low[0], z_high[0] = band[:, 2].min() - 0.003, band[:, 2].max() + 0.003
    centre = np.stack([(x_low + x_high) / 2, y, (z_low + z_high) / 2], axis=1)
    radius_x, radius_z = (x_high - x_low) / 2 + LAYER_GAP * depth, (z_high - z_low) / 2 + LAYER_GAP * depth

    # How far the body reaches from each ring's centre in every direction: the skirt goes around that, since a
    # body is not an ellipse (the buttocks would come through one).
    bins = 72
    reach_of_body = np.zeros((len(picked), bins))
    for k in range(len(picked)):
        band = lower_points[np.abs(lower_points[:, 1] - y[k]) < 0.012]
        if len(band):
            away = band[:, [0, 2]] - centre[k, [0, 2]]
            which = (np.arctan2(away[:, 1], away[:, 0]) % (2 * np.pi) / (2 * np.pi) * bins).astype(int) % bins
            np.maximum.at(reach_of_body[k], which, np.linalg.norm(away, axis=1))
        reach_of_body[k] = np.maximum(reach_of_body[k], np.maximum(np.roll(reach_of_body[k], 1), np.roll(reach_of_body[k], -1)))
    clearance = 0.005 + LAYER_GAP * depth

    def ring_point(k, angle):
        away = np.stack([radius_x[k] * np.cos(angle), np.zeros_like(angle), radius_z[k] * np.sin(angle)], axis=-1)
        distance = np.maximum(np.linalg.norm(away, axis=-1), 1e-6)
        direction = np.arctan2(away[..., 2], away[..., 0]) % (2 * np.pi) / (2 * np.pi) * bins
        low_bin = np.floor(direction).astype(int) % bins
        share = direction - np.floor(direction)
        needed = reach_of_body[k][low_bin] * (1 - share) + reach_of_body[k][(low_bin + 1) % bins] * share + clearance
        return centre[k] + away * np.maximum(1.0, needed / distance)[..., None]

    # The tube in strips, each textured from what looks at it: the front and back pictures for the quarters that
    # face them, and for the two side quarters a chart of the skirt seen from that side (_skirt_chart), since the
    # front and back pictures show those only as squeezed strips. (Angle 0 is the avatar's left, 90 degrees its front.)
    quarter = np.pi / 4
    if "back" in atlas.views:
        strips = [("left", -quarter, quarter), ("front", quarter, 3 * quarter), ("right", 3 * quarter, 5 * quarter), ("back", 5 * quarter, 7 * quarter)]
    else:
        strips = [("front", 0.0, np.pi), ("front", np.pi, 2 * np.pi)]
    inset = 2.0 / scale   # the texture is read a little inside the outline, where the paint is solid
    back_too = "back" in atlas.alpha and atlas.alpha["back"].shape == paint.shape

    # The skirt's rings are not exactly as wide as the picture's skirt (they go around the body, and are smoothed):
    # what a side chart reads from the front and back pictures is read at the same share of the way across.
    dense = np.linspace(0.0, 2 * np.pi, 97)
    ring_low = np.array([middle + ring_point(k, dense)[:, 0].min() * scale for k in range(len(picked))])
    ring_high = np.array([middle + ring_point(k, dense)[:, 0].max() * scale for k in range(len(picked))])
    paint_low, paint_high = left[picked] + 1.5, np.maximum(right[picked] - 1.5, left[picked] + 2.5)

    def clamp(view, column, row):
        if view == "back" and not back_too:
            return column
        at = np.clip(row, picked[0], picked[-1])
        low, high = np.interp(at, picked, ring_low), np.interp(at, picked, ring_high)
        to_low, to_high = np.interp(at, picked, paint_low), np.interp(at, picked, paint_high)
        if view == "back":
            column = window.width - column
        share = np.clip((column - low) / np.maximum(high - low, 1.0), 0.0, 1.0)
        column = to_low + share * (to_high - to_low)
        return window.width - column if view == "back" else column

    positions, uv_parts, angles, levels, faces = [], [], [], [], []
    for view, start, end in strips:
        steps = max(int(round(RING * (end - start) / (2 * np.pi))), 2)
        theta = np.linspace(start, end, steps + 1)
        base = sum(len(p) for p in positions)
        strip, inner = [], []
        for k in range(len(picked)):
            points = ring_point(k, theta)
            strip.append(points)
            inner.append(centre[k] + (points - centre[k]) * np.clip(1.0 - inset / np.maximum(np.linalg.norm(points - centre[k], axis=1, keepdims=True), 1e-6), 0.5, 1.0))
            angles.append(theta)
            levels.append(np.full(steps + 1, k))
        own = []
        for k in range(len(picked) - 1):
            for j in range(steps):
                a, b = k * (steps + 1) + j, k * (steps + 1) + j + 1
                c, d = a + steps + 1, b + steps + 1
                own += [(a, b, c), (b, d, c)]
        strip, own = np.concatenate(strip), np.array(own, dtype=np.int64)
        if view in ("front", "back"):
            uv_parts.append((base, len(strip), view, atlas.pixels(view, np.concatenate(inner))))
        else:
            outward = strip - centre[np.repeat(np.arange(len(picked)), steps + 1)]
            name, image, pixels = _skirt_chart(body, atlas, f"skirt_{view}", view, strip, own, outward, clamp)
            atlas.add(name, image)
            uv_parts.append((base, len(strip), name, pixels))
        positions.append(strip)
        faces.append(own + base)
    positions, faces = np.concatenate(positions), np.concatenate(faces)
    uv = np.zeros((len(positions), 2))
    for base, size, name, pixels in uv_parts:
        atlas.later(uv, np.arange(base, base + size), name, pixels)
    angles, levels = np.concatenate(angles) % (2 * np.pi), np.concatenate(levels)
    normals = geo.vertex_normals(positions, faces)
    outward = positions - centre[levels]
    if (np.einsum("ni,ni->n", normals, outward) < 0).mean() > 0.5:
        faces, normals = faces[:, [0, 2, 1]], -normals

    # Sway: chains of bones from the waist down, hanging on the hips.
    hips = fitter.profile.humanoid["hips"]
    joints = max(int(np.ceil((y[0] - y[-1]) / 0.09)), 2)
    joint_level = np.linspace(0, len(picked) - 1, joints + 1)
    bones, names = [], [[None] * (joints + 1) for _ in range(CHAINS)]
    for c in range(CHAINS):
        angle = 2 * np.pi * c / CHAINS
        for j in range(joints + 1):
            k = int(round(joint_level[j]))
            matrix = np.eye(4)
            matrix[:3, 3] = ring_point(k, np.array([angle]))[0]
            source = f"{layer.name}_sway{c}_{j}"
            names[c][j] = "KK_" + source
            bones.append(FittedBone(name="KK_" + source, parent=names[c][j - 1] if j else None, avatar_parent=hips,
                                    matrix=matrix, source=source))
    bone_names = [name for chain in names for name in chain]
    column = {name: i for i, name in enumerate(bone_names)}
    weights = np.zeros((len(positions), len(bone_names)))
    along = np.interp(levels, joint_level, np.arange(joints + 1))
    j0 = np.minimum(along.astype(int), joints - 1)
    t = along - j0
    around = angles / (2 * np.pi) * CHAINS
    c0 = around.astype(int) % CHAINS
    s_ = around - np.floor(around)
    index = np.arange(len(positions))
    for chain, share in ((c0, 1 - s_), ((c0 + 1) % CHAINS, s_)):
        for joint, part in ((j0, 1 - t), (j0 + 1, t)):
            np.add.at(weights, (index, [column[names[c][j]] for c, j in zip(chain, joint)]), share * part)
    sway = [{"root": names[c][0], "where": "skirt", "pull": 0.2, "spring": 0.3, "gravity": 0.12, "gravity_falloff": 1.0,
             "immobile": 0.3, "radius": 0.025, "limit_angle": 70.0, "colliders": [f"{layer.name}_leg_L", f"{layer.name}_leg_R"],
             "ignore": [], "bones": joints + 1} for c in range(CHAINS)]
    colliders = {}
    for side_name, tag in (("left", "L"), ("right", "R")):
        upper, lower = fitter.av.get(f"{side_name}_upper_leg"), fitter.av.get(f"{side_name}_lower_leg")
        if upper is None or lower is None:
            continue
        axis = lower - upper
        length = np.linalg.norm(axis)
        axis /= length
        thigh = body.vertices[(np.array(SEGMENTS)[fitter.av_vertex_segment] == f"{side_name}_upper_leg")]
        away = thigh - upper
        radius = float(np.median(np.linalg.norm(away - np.outer(away @ axis, axis), axis=1))) if len(thigh) else 0.06
        mid = (upper + lower) / 2
        colliders[f"{layer.name}_leg_{tag}"] = {
            "name": f"{layer.name}_leg_{tag}", "segment": "upper_leg",
            "avatar_parent": fitter.profile.nodes[fitter.profile.humanoid[f"{side_name}_upper_leg"]]["path"],
            "position": [-float(mid[0]), float(mid[1]), float(mid[2])], "axis": [-float(axis[0]), float(axis[1]), float(axis[2])],
            "radius": round(radius, 5), "height": round(float(length + 2 * radius), 5), "capsule": True}
    for setting in sway:
        setting["colliders"] = [name for name in setting["colliders"] if name in colliders]
    mesh = FittedMesh(
        name=f"{layer.name}_skirt", kind="clothes", slot=layer.options.get("label", layer.name), attach="",
        positions=positions, normals=normals, uvs=[uv], primitives=[Primitive(atlas.material, faces)],
        bone_names=bone_names, weights=weights, rigid=False,
        stats={"vertices": int(len(positions)), "triangles": int(len(faces)), "rings": int(len(picked)),
               "from_m": round(float(y[0]), 3), "to_m": round(float(y[-1]), 3), "depth_from": side or "the body's own depth"},
        game_offset=None, unpushed=None)
    return mesh, bones, sway, colliders, float(y[0])


# ---- cloth that hangs beside the body ---------------------------------------------------------------

HANG_OFF = 0.010      # metres from the body's outline from which paint counts as hanging free
HANG_REACH = 0.025    # a hanging piece stands at least this far off the outline somewhere
HANG_CELL = 0.006     # metres between the points of a hanging piece
HANG_LONG = 0.10      # from this length a hanging piece sways on a chain of bones
HANG_JOINT = 0.07     # metres between the bones of such a chain, as long as that makes no more than HANG_BONES
HANG_BONES = 5        # bones in a chain at most. Every bone of a chain answers a motion a little late, and the lateness
#                       adds up along the chain: a scarf's end on eleven bones was left behind by a whole step when the
#                       avatar walked ("trails" in the sway check); on five it follows and still bends smoothly.
# How a hanging piece sways (VRChat PhysBone), for a short chain and for one of HANG_SLOW metres or more; between
# them by length. Found by playing sample_a's scarf and dress panels in the sway check (walk 0.6 m in half a second;
# a tip left behind by more than 0.7 of a short chain's length, or 0.36 m of a long one, "trails"):
#   pull 0.15, immobile 0.2 (as it was): every chain trails, tips left behind by their whole length;
#   pull 0.3 / immobile 0.3-0.5: the 0.6 m ends 0.21 m (fine), the 0.1-0.25 m pieces just over their limit;
#   pull 0.4-0.45 / immobile 0.3-0.4: the short pieces 0.04-0.15 m, within their limit, still swinging.
# So a short piece is pulled back harder (it has little length to trail by), a long one is held more to its place.
HANG_SWAY = {"pull": (0.45, 0.3), "spring": (0.3, 0.3), "gravity": (0.15, 0.15), "immobile": (0.4, 0.5), "limit_angle": (60.0, 50.0)}
HANG_SLOW = 0.6


def _hanging(body: Body, layer: Layer, depth: int, atlas: _Atlas, skirt: tuple[float, float] | None = None):
    """Cloth the front picture shows beside the body (the tails of a scarf, a wide sleeve, a ribbon, a panel of a
    dress), as flat pieces standing in the plane of the picture; None if there is none.

    What it is: the picture itself, cut along its outline and stood up where it was drawn, at the depth of the
    body's edge next to it, seen alike from both sides. It has no thickness and no folds of its own. A short
    piece moves with the part of the body it is on; a long one hangs on a chain of bones and sways.
    `skirt`: (hem, top) heights of the layer's skirt, which is made otherwise."""
    if "front" not in atlas.views or layer.options.get("hang", True) is False:
        return None
    from scipy import ndimage
    from scipy.spatial import cKDTree

    from .verify import node_moves

    view, fitter = "front", body.fitter
    window = atlas.windows[view]
    scale = window.scale
    paint = atlas.alpha[view] >= PAINTED
    outline = body.seen(view, window).triangle >= 0
    away = ndimage.distance_transform_edt(~outline) / scale       # metres outside the body's outline
    within = ndimage.distance_transform_edt(outline) / scale      # metres inside it
    core = paint & (away >= HANG_OFF)
    if skirt:
        rows = window.top - (np.arange(window.height) + 0.5) / scale
        core[(rows >= skirt[0]) & (rows <= skirt[1])] = False
    labels, found = ndimage.label(core)
    if not found:
        return None
    across, sign, towards, near = raster.VIEWS[view]
    drawn = body.drawn
    edge = np.abs(body.facing(view, body.drawn_normals)) < 0.35          # the body's vertices along its outline
    edge_tree = cKDTree(np.stack([drawn[edge][:, across] * sign, drawn[edge][:, 1]], axis=1))
    edge_depth = drawn[edge][:, towards]
    body_tree = cKDTree(drawn)
    names = np.array(SEGMENTS)[fitter.av_vertex_segment]
    # How each vertex of the body got from where the avatar has it to where the pictures show it (arms lowered).
    count = len(drawn)
    blend = np.tile(np.eye(4), (count, 1, 1))
    if body.arms_down:
        moves = node_moves(fitter.profile, {"left_upper_arm": ("z", -body.arms_down), "right_upper_arm": ("z", body.arms_down)})
        total = fitter.av_bone_weights.sum(axis=1)
        mixed = np.zeros((count, 4, 4))
        for k in range(fitter.av_bone_nodes.shape[1]):
            mixed += fitter.av_bone_weights[:, k, None, None] * moves[fitter.av_bone_nodes[:, k]]
        good = total > 1e-6
        blend[good] = mixed[good] / total[good, None, None]
    back = np.linalg.inv

    cell = max(int(round(HANG_CELL * scale)), 3)
    grow = int((HANG_OFF + 0.008) * scale) + 2
    least = (0.012 * scale) ** 2
    positions, uvs, faces, bone_of, weight_of = [], [], [], [], []
    bones, sway, built = [], [], np.zeros_like(paint)
    pieces = swaying = 0
    hips = fitter.profile.humanoid["hips"]
    humanoid = fitter.profile.humanoid
    chest = int(humanoid.get("upper_chest", humanoid.get("chest", humanoid.get("spine", hips))))
    # Does the layer's cloth belong to the trunk (a scarf, a collar, a dress without sleeves)? Then what hangs from
    # it hangs from the chest, also where the picture shows it beside the lowered arm. sheet.json can say so itself:
    # "hang_from": "chest", or "body" for "from whatever it touches in the picture".
    wish = layer.options.get("hang_from")
    worn = atlas.painted[atlas.score.argmax(axis=0), np.arange(count)] & (atlas.score.max(axis=0) > 0.3) & ~fitter.av_is_head
    on_arms = body.vertex_group >= 3
    spine = {int(humanoid[key]) for key in ("hips", "spine", "chest", "upper_chest", "neck") if key in humanoid}
    from_chest = wish == "chest" or wish is None and (layer.options.get("kind") == "neckwear" or
                                                      int((worn & ~on_arms).sum()) >= 30 and float(on_arms[worn].mean()) < 0.25)
    for label, area in enumerate(ndimage.sum(core, labels, np.arange(1, found + 1)), start=1):
        if area < least:
            continue
        ys, xs = np.nonzero(labels == label)
        if away[ys, xs].max() < HANG_REACH:
            continue
        # The piece, and a little of what joins it to the body (under the body's edge, where it is not seen).
        y0, y1 = max(ys.min() - grow, 0), min(ys.max() + grow + 1, paint.shape[0])
        x0, x1 = max(xs.min() - grow, 0), min(xs.max() + grow + 1, paint.shape[1])
        mine = (labels[y0:y1, x0:x1] == label)
        mask = (ndimage.distance_transform_edt(~mine) <= grow) & paint[y0:y1, x0:x1] & (within[y0:y1, x0:x1] <= 0.008)
        parts, _ = ndimage.label(mask | mine)
        mask = np.isin(parts, np.unique(parts[mine]))
        my, mx = np.nonzero(mask)
        # Where it hangs from: where its upper part touches the body.
        touch = mask & (away[y0:y1, x0:x1] * scale <= 2.0)
        ty, tx = np.nonzero(touch)
        if len(ty):
            top = ty <= ty.min() + max(0.2 * (my.max() - my.min()), 0.02 * scale)
            root_px = np.array([tx[top].mean() + x0, ty[top].mean() + y0])
        else:
            first = my.argmin()
            root_px = np.array([mx[first] + x0, my[first] + y0], dtype=np.float64)

        def world(columns, rows_):
            flat = np.stack([(columns - window.width / 2) / scale, window.top - rows_ / scale], axis=1)
            _, nearest = edge_tree.query(flat)
            out = np.zeros((len(flat), 3))
            out[:, across], out[:, 1], out[:, towards] = flat[:, 0] * sign, flat[:, 1], edge_depth[nearest]
            return out

        root = world(root_px[:1], root_px[1:])[0]
        _, root_vertex = body_tree.query(root)
        if fitter.av_is_head[root_vertex]:
            continue      # what hangs from the head belongs to the hair
        if "foot" in names[root_vertex] or "toes" in names[root_vertex]:
            continue      # a sole or a heel under the foot: a flat card would stand under the floor
        # A grid of points over the piece; the picture's own transparency cuts its outline.
        height_cells, width_cells = -(-mask.shape[0] // cell), -(-mask.shape[1] // cell)
        padded = np.zeros((height_cells * cell, width_cells * cell), dtype=bool)
        padded[:mask.shape[0], :mask.shape[1]] = mask
        used = padded.reshape(height_cells, cell, width_cells, cell).any(axis=(1, 3))
        gy, gx = np.mgrid[0:height_cells + 1, 0:width_cells + 1]
        grid = world((gx.ravel() * cell + x0).astype(np.float64), (gy.ravel() * cell + y0).astype(np.float64))
        deep = ndimage.gaussian_filter(grid[:, towards].reshape(height_cells + 1, width_cells + 1), 2.0)
        grid[:, towards] = deep.ravel()
        ci, cj = np.nonzero(used)
        a = ci * (width_cells + 1) + cj
        quads = np.stack([a, a + 1, a + width_cells + 1, a + width_cells + 2], axis=1)
        keep, compact = np.unique(quads.ravel(), return_inverse=True)
        quads = compact.reshape(-1, 4)
        points = grid[keep]
        triangles = np.concatenate([quads[:, [0, 2, 1]], quads[:, [1, 2, 3]]])
        _, nearest = body_tree.query(points)
        reach = float(np.linalg.norm(points - root, axis=1).max())
        base = sum(len(p) for p in positions)
        if reach < HANG_LONG:
            # Short: each point goes with the body next to it.
            rest = np.einsum("nij,nj->ni", back(blend[nearest]), np.concatenate([points, np.ones((len(points), 1))], axis=1))[:, :3]
            for k in range(fitter.av_bone_nodes.shape[1]):
                value = fitter.av_bone_weights[nearest, k]
                on = value > 0
                bone_of.append(np.nonzero(on)[0] + base)
                weight_of.append(([f"avatar:{int(n)}" for n in fitter.av_bone_nodes[nearest[on], k]], value[on]))
        else:
            # Long: it hangs from where it touches the body, on a chain of bones down to its far end.
            node = int(fitter.av_bone_nodes[root_vertex, fitter.av_bone_weights[root_vertex].argmax()])
            undo = back(blend[root_vertex])
            if "upper_leg" in names[root_vertex] or names[root_vertex] == "torso" and root[1] < fitter.profile.position(hips)[1]:
                node, undo = int(hips), np.eye(4)      # beside the thighs: a panel of the skirt, which hangs from the hips
            elif from_chest and (on_arms[root_vertex] or node not in spine):
                # The long end of a scarf drawn beside the lowered arm touches the arm in the picture, but it hangs
                # from the neck: on the arm's bone it stood out sideways like a wing as soon as the arm was raised.
                # It stays where it was drawn and goes with the chest.
                node, undo = chest, np.eye(4)
            rest = (np.concatenate([points, np.ones((len(points), 1))], axis=1) @ undo.T)[:, :3]
            start = (np.append(root, 1.0) @ undo.T)[:3]
            far = rest[np.linalg.norm(rest - start, axis=1).argmax()]
            axis = (far - start) / max(np.linalg.norm(far - start), 1e-9)
            length = max(float(np.max((rest - start) @ axis)), 1e-6)
            joints = int(np.clip(np.ceil(length / HANG_JOINT), 2, HANG_BONES - 1))
            chain = []
            for j in range(joints + 1):
                matrix = np.eye(4)
                matrix[:3, 3] = start + axis * length * j / joints
                source = f"{layer.name}_hang{pieces}_{j}"
                chain.append("KK_" + source)
                bones.append(FittedBone(name="KK_" + source, parent=chain[j - 1] if j else None, avatar_parent=node, matrix=matrix, source=source))
            along = np.clip((rest - start) @ axis / length, 0.0, 1.0) * joints
            j0 = np.minimum(along.astype(int), joints - 1)
            t = along - j0
            index = np.arange(len(rest)) + base
            for joint, part in ((j0, 1 - t), (j0 + 1, t)):
                bone_of.append(index)
                weight_of.append(([chain[j] for j in joint], part))
            share = float(np.clip((length - HANG_LONG) / max(HANG_SLOW - HANG_LONG, 1e-6), 0.0, 1.0))
            values = {key: round(low + (high - low) * share, 3) for key, (low, high) in HANG_SWAY.items()}
            sway.append({"root": chain[0], "where": "hanging cloth", "gravity_falloff": 1.0, "radius": 0.02, "colliders": [], "ignore": [],
                         "bones": joints + 1, "length": round(length, 3), "hangs_from": fitter.profile.nodes[node]["name"], **values})
            swaying += 1
        positions.append(rest)
        uvs.append(points)
        faces.append(triangles + base)
        built[y0:y1, x0:x1] |= mask
        pieces += 1
    if not pieces:
        return None
    # From behind a piece shows the back picture, where that has it too (nearly all of it painted there).
    rear_of = []
    for drawn_points in uvs:
        rear = view
        if "back" in atlas.views and "back" in atlas.charts:
            window = atlas.windows["back"]
            pixel = np.floor(window.to_uv("back", drawn_points) * [window.width, window.height]).astype(int)
            inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < window.width) & (pixel[:, 1] >= 0) & (pixel[:, 1] < window.height)
            there = np.zeros(len(drawn_points), dtype=bool)
            there[inside] = atlas.alpha["back"][pixel[inside, 1], pixel[inside, 0]] >= PAINTED
            if there.mean() >= 0.9:
                rear = "back"
        rear_of.append(rear)
    half = sum(len(drawn_points) for drawn_points in uvs)
    uv, start = np.zeros((2 * half, 2)), 0
    for drawn_points, rear in zip(uvs, rear_of):
        rows = np.arange(start, start + len(drawn_points))
        atlas.later(uv, rows, view, atlas.pixels(view, drawn_points))
        atlas.later(uv, rows + half, rear, atlas.pixels(rear, drawn_points))
        start += len(drawn_points)
    positions, faces = np.concatenate(positions), np.concatenate(faces)
    normals = geo.vertex_normals(positions, faces)
    if normals[:, towards].mean() * near < 0:
        faces, normals = faces[:, [0, 2, 1]], -normals
    # Seen alike from behind: the same points again, facing the other way, a hair's breadth apart.
    total = len(positions)
    lift = np.zeros(3)
    lift[towards] = 0.0004 * near
    positions = np.concatenate([positions + lift, positions - lift])
    normals = np.concatenate([normals, -normals])
    faces = np.concatenate([faces, faces[:, [0, 2, 1]] + total])
    bone_names = sorted({name for names_, _ in weight_of for name in names_})
    column = {name: i for i, name in enumerate(bone_names)}
    weights = np.zeros((total, len(bone_names)))
    for rows_, (names_, values) in zip(bone_of, weight_of):
        np.add.at(weights, (rows_, [column[name] for name in names_]), values)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    weights = np.concatenate([weights, weights])
    mesh = FittedMesh(
        name=f"{layer.name}_hang", kind="clothes", slot=layer.options.get("label", layer.name), attach="",
        positions=positions, normals=normals, uvs=[uv], primitives=[Primitive(atlas.material, faces.astype(np.int64))],
        bone_names=bone_names, weights=weights, rigid=False,
        stats={"vertices": int(len(positions)), "triangles": int(len(faces)), "pieces": pieces, "swaying": swaying, "flat": True},
        game_offset=None, unpushed=None)
    return mesh, bones, sway, built


# ---- shoes ------------------------------------------------------------------------------------------

SHOE_CELL = 0.002     # metres between the points of the grid a shoe is shaped in
SHOE_COARSE = 2       # its surface is taken from a grid this many times coarser
SHOE_SKIN = 0.003     # the upper lies this far off the foot (and no closer than the cloth on the leg above it)
SHOE_ROUND = 0.008    # creases of the foot narrower than about this are closed: between the toes, under them
SHOE_BIAS = 0.9      # (grid) where between two grid points the upper's surface lies
SHOE_WELT = 0.004     # the sole stands this far out around the foot
SHOE_ABOVE = 0.03     # the shoe goes on this far above the ankle joint; higher up the cloth lies on the leg
SHOE_WORDS = ("shoe", "boot", "sandal", "heel", "pump", "sneaker", "loafer", "slipper", "footwear", "geta", "zori",
              "신발", "구두", "부츠", "샌들", "힐", "운동화", "靴", "ブーツ", "サンダル", "ヒール", "パンプス", "スニーカー")


def _is_footwear(layer: Layer, atlas: _Atlas, body: Body) -> bool:
    """Is this layer shoes? sheet.json says so with "kind": "footwear"; a layer without a kind is taken for shoes
    when it is called so (folder, label, words) and covers feet and lower legs only."""
    kind = layer.options.get("kind")
    if kind:
        return kind == "footwear"
    text = " ".join(str(layer.options.get(key, "")) for key in ("folder", "label", "words", "name", "prompt")).lower() + " " + layer.name.lower()
    if not any(word in text for word in SHOE_WORDS):
        return False
    count = len(body.drawn)
    painted = atlas.painted[atlas.score.argmax(axis=0), np.arange(count)] & (atlas.score.max(axis=0) > 0.3)
    names = np.array(SEGMENTS)[body.fitter.av_vertex_segment]
    low = np.array([any(word in name for word in ("lower_leg", "foot", "toes")) for name in names])
    return bool(painted.sum() >= 30 and low[painted].mean() >= 0.9)


def _surface_nets(field: np.ndarray, level: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """The surface where a field on a grid passes `level`, as a mesh: one vertex in every cell of the grid the
    surface goes through, at the middle of where it crosses the cell's edges. Returns (vertices in grid units,
    triangles turned so that they face away from the higher values' side)."""
    inside = field > level
    n = field.shape

    def part(array, offset):
        return array[offset[0]:n[0] - 1 + offset[0], offset[1]:n[1] - 1 + offset[1], offset[2]:n[2] - 1 + offset[2]]

    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    count = sum(part(inside, corner).astype(np.int8) for corner in corners)
    active = (count > 0) & (count < 8)
    index = np.full(active.shape, -1, dtype=np.int64)
    index[active] = np.arange(int(active.sum()))
    total = np.zeros(active.shape + (3,), dtype=np.float32)
    crossings = np.zeros(active.shape, dtype=np.float32)
    for first in corners:
        for axis in range(3):
            if first[axis]:
                continue
            second = list(first)
            second[axis] = 1
            one, two = part(field, first), part(field, second)
            cross = (one > level) != (two > level)
            along = np.where(cross, (level - one) / np.where(cross, two - one, 1.0), 0.0)
            point = np.array(first, dtype=np.float32) * cross[..., None]
            point[..., axis] += along
            total += point
            crossings += cross
    vertices = np.stack(np.nonzero(active), axis=1) + total[active] / np.maximum(crossings[active], 1.0)[:, None]
    triangles = []
    for axis in range(3):
        first, second = (axis + 1) % 3, (axis + 2) % 3

        def cut(array, along, one, two):
            slices = [None] * 3
            slices[axis], slices[first], slices[second] = along, one, two
            return array[tuple(slices)]

        cross = cut(inside, slice(0, -1), slice(1, -1), slice(1, -1)) != cut(inside, slice(1, None), slice(1, -1), slice(1, -1))
        low, high = slice(0, -1), slice(1, None)
        quad = np.stack([cut(index, slice(None), a, b)[cross] for a, b in ((low, low), (high, low), (high, high), (low, high))], axis=1)
        quad = quad[(quad >= 0).all(axis=1)]
        triangles += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
    triangles = np.concatenate(triangles) if triangles else np.zeros((0, 3), dtype=np.int64)
    if len(triangles):
        gradient = np.stack(np.gradient(field.astype(np.float32)), axis=-1)
        centre = vertices[triangles].mean(axis=1)
        at = np.clip(np.round(centre).astype(int), 0, np.array(n) - 1)
        normal = np.cross(vertices[triangles[:, 1]] - vertices[triangles[:, 0]], vertices[triangles[:, 2]] - vertices[triangles[:, 0]])
        wrong = (normal * -gradient[at[:, 0], at[:, 1], at[:, 2]]).sum(axis=1) < 0
        triangles[wrong] = triangles[wrong][:, [0, 2, 1]]
    return vertices, triangles


def _shoe_volume(body: Body, atlas: _Atlas, side: str, skin: float, rim_skin: float) -> dict | None:
    """The shape of the shoe on one foot, in the pose the pictures show: {"points", "faces", "sole" (per point: part
    of the sole or heel), "top", "view" (the side picture used), numbers for the log}; None if the layer has no
    shoe on that foot.

    A shoe is not cloth on the skin: it closes over the toes and has a sole. Its shape is made in a grid of points:
      * the upper: at every height the outline of the foot with its hollows closed (the convex hull of the body's
        cut at that height, which joins the toes), a little off the skin, creases rounded;
      * the sole and the heel: what the layer's side picture shows under the foot, as wide as the foot seen from
        above plus a welt; under the heel as wide as the back (or front) picture shows it, which makes a block heel
        or a thin one. Without a side picture: a wedge down to a flat floor under the lowest point of the foot.
    The grid's surface is then taken as a mesh (_surface_nets) and smoothed."""
    from PIL import ImageDraw
    from scipy import ndimage
    from scipy.spatial import ConvexHull, QhullError

    fitter, drawn = body.fitter, body.drawn
    if atlas.half and atlas.half != (1.0 if side == "left" else -1.0):
        return None
    count = len(drawn)
    names = np.array(SEGMENTS)[fitter.av_vertex_segment]
    group = 1 if side == "left" else 2
    foot = np.isin(names, [f"{side}_foot", f"{side}_toes"]) & ~fitter.av_is_head
    known = atlas.score.max(axis=0) > 0.2
    painted = atlas.painted[atlas.score.argmax(axis=0), np.arange(count)] & known
    if (foot & known).sum() < 20 or painted[foot & known].mean() < 0.35:
        return None
    ankle = body.joints[f"{side}_foot"]
    leg = (body.vertex_group == group) & ~fitter.av_is_head
    lowest = float(drawn[foot][:, 1].min())
    top = min(float(ankle[1]) + SHOE_ABOVE, float(drawn[leg & painted][:, 1].max()) + 0.004)
    if top < lowest + 0.025:
        return None
    cell = SHOE_CELL
    bottom = min(atlas.windows[view].bottom for view in atlas.views)
    low = np.array([drawn[foot][:, 0].min() - 0.022, max(lowest - 0.09, bottom + cell), drawn[foot][:, 2].min() - 0.05])
    high = np.array([drawn[foot][:, 0].max() + 0.022, top, drawn[foot][:, 2].max() + 0.035])
    nx, ny, nz = (np.floor((high - low) / cell).astype(int) + 1).tolist()
    xs, ys, zs = (low[k] + np.arange(size) * cell for k, size in enumerate((nx, ny, nz)))

    # 1. The foot with its hollows closed, level by level.
    corners = drawn[body.triangles[body.triangle_group == group]]
    corners = corners[corners[:, :, 1].min(axis=1) < top + cell]
    last = np.zeros((nx, ny, nz), dtype=bool)
    for j, y in enumerate(ys):
        cut = corners[(corners[:, :, 1].min(axis=1) < y) & (corners[:, :, 1].max(axis=1) >= y)]
        points = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = cut[:, a], cut[:, b]
            cross = (p[:, 1] < y) != (q[:, 1] < y)
            share = (y - p[cross, 1]) / (q[cross, 1] - p[cross, 1])
            points.append(p[cross] + share[:, None] * (q[cross] - p[cross]))
        points = np.concatenate(points)[:, [0, 2]] if points else np.zeros((0, 2))
        if len(points) < 3:
            continue
        try:
            hull = ConvexHull(points)
        except QhullError:
            continue
        outline = (points[hull.vertices] - low[[0, 2]]) / cell
        image = Image.new("L", (nz, nx), 0)
        ImageDraw.Draw(image).polygon([(float(z), float(x)) for x, z in outline], fill=1)
        last[:, j, :] = np.asarray(image) > 0
    if not last.any():
        return None
    foot_only = last.copy()
    wide = ndimage.distance_transform_edt(~last, sampling=cell) <= SHOE_ROUND
    # (towards its top the upper comes in to where the cloth on the leg lies, so that no ledge shows there)
    off = np.interp(ys, [top - 0.03, top], [skin, min(skin, rim_skin)])
    # (as a share per grid point, 1 inside and 0 outside, so that the surface can lie between two points)
    soft_last = np.clip((ndimage.distance_transform_edt(wide, sampling=cell) - (SHOE_ROUND - off[None, :, None])) / cell + SHOE_BIAS, 0.0, 1.0).astype(np.float32)
    # Near its top the upper follows the leg itself and no longer its closed outline (which bridges the hollows
    # beside the tendon at the back of the ankle): at the rim it is the leg, as far off it as the cloth above.
    near_top = np.nonzero(ys > top - 0.03)[0]
    if len(near_top):
        block = soft_last[:, near_top, :]
        ix, iy, iz = np.nonzero(block > 0)
        spots = np.stack([xs[ix], ys[near_top[iy]], zs[iz]], axis=1)
        mine = body.triangles[body.triangle_group == group]
        mine = mine[(drawn[mine][:, :, 1].max(axis=1) > top - 0.06) & (drawn[mine][:, :, 1].min(axis=1) < top + 0.03)]
        distance = geo.Surface(drawn, mine, body.drawn_normals).signed(spots)[0]
        allowed = rim_skin + 0.012 * np.clip((top - 0.008 - spots[:, 1]) / 0.022, 0.0, 1.0)     # (the last 8 mm: flush)
        block[ix, iy, iz] = np.minimum(block[ix, iy, iz], np.clip((allowed - distance) / cell + 0.5, 0.0, 1.0))
        soft_last[:, near_top, :] = block
    last = soft_last >= 0.5

    # 2. Sole and heel.
    rows = np.arange(ny)
    has = last.any(axis=1)                                         # (nx, nz): is the foot over this place
    under = np.where(has, last.argmax(axis=1), ny)                 # its lowest level there
    lowest_at = under.min(axis=0)                                  # (nz,)
    with_foot = np.nonzero(lowest_at < ny)[0]
    lowest_at = lowest_at[with_foot][np.abs(np.arange(nz)[:, None] - with_foot[None, :]).argmin(axis=1)]
    rim = lowest_at + int(round(0.006 / cell))                     # beside the foot the sole comes up this far
    below = rows[None, :, None] < np.where(has, under, rim[None, :])[:, None, :]
    ankle_row = int(np.clip((float(ankle[1]) - low[1]) / cell, 2, ny))
    ankle_column = int(np.clip((float(ankle[2]) - low[2]) / cell, 1, nz - 2))
    footprint = last[:, :ankle_row, :].any(axis=1)
    footprint = ndimage.distance_transform_edt(~footprint, sampling=cell) <= SHOE_WELT
    view = side if side in atlas.views else next((v for v in ("left", "right") if v in atlas.views), None)
    info = {"heel_mm": 0.0, "ball_mm": 0.0, "kind": "no sole", "tilt": 0.0}
    if view is not None:
        window = atlas.windows[view]
        grid_z, grid_y = np.meshgrid(zs, ys, indexing="ij")
        spots = np.stack([np.zeros(grid_z.size), grid_y.ravel(), grid_z.ravel()], axis=1)
        column, row, _ = window.to_pixels(view, spots)
        shown = raster.sample(atlas.alpha[view][..., None], np.stack([column / window.width, row / window.height], axis=1))[:, 0] >= PAINTED
        shown &= (column >= 0) & (column < window.width) & (row >= 0) & (row < window.height)
        silhouette = shown.reshape(nz, ny).T                       # (ny, nz)
        # The drawn shoe may be longer than the foot (a toe cap, a heel that stands out behind): the outline seen
        # from above is stretched to it, by up to 3 cm at either end.
        drawn_at = np.nonzero(silhouette[:ankle_row].any(axis=0))[0]
        foot_at = np.nonzero(footprint.any(axis=0))[0]
        if len(drawn_at) and len(foot_at):
            reach = int(0.03 / cell)
            f0, f1 = foot_at[0], foot_at[-1]
            t0, t1 = min(f0, max(drawn_at[0], f0 - reach)), max(f1, min(drawn_at[-1], f1 + reach // 3))
            k = np.arange(nz)
            source = np.where(k >= ankle_column, ankle_column + (k - ankle_column) * (f1 - ankle_column) / max(t1 - ankle_column, 1),
                              ankle_column - (ankle_column - k) * (ankle_column - f0) / max(ankle_column - t0, 1))
            footprint = footprint[:, np.clip(np.round(source).astype(int), 0, nz - 1)]
        # Where the drawn shoe goes on behind the heel (a boot's thick back), it is part of the shoe there too, at
        # any height up to the ankle. (Not so before the toes: there the side picture also shows the other foot.)
        profile = last.any(axis=0)                                 # (ny, nz): the foot seen from the side
        first = np.where(profile.any(axis=1), profile.argmax(axis=1), 0)
        behind = (np.arange(nz)[None, :] < first[:, None]) & (rows < ankle_row)[:, None]
        # (by up to 3 cm low down, and less and less towards the ankle, where the shoe closes in on the leg)
        behind &= ndimage.distance_transform_edt(~profile, sampling=cell) <= 0.03 * np.clip((ankle_row - rows) * cell / 0.04, 0.0, 1.0)[:, None]
        sole = silhouette[None, :, :] & footprint[:, None, :] & (below | behind[None, :, :])
        # Under the heel: as wide as the back and front pictures show it at each height.
        across = np.zeros((nx, ny), dtype=bool)
        grid_x, grid_h = np.meshgrid(xs, ys, indexing="ij")
        spots = np.stack([grid_x.ravel(), grid_h.ravel(), np.zeros(grid_x.size)], axis=1)
        for other in ("back", "front"):
            if other in atlas.views:
                w = atlas.windows[other]
                column, row, _ = w.to_pixels(other, spots)
                there = raster.sample(atlas.alpha[other][..., None], np.stack([column / w.width, row / w.height], axis=1))[:, 0] >= PAINTED
                across |= (there & (column >= 0) & (column < w.width) & (row >= 0) & (row < w.height)).reshape(nx, ny)
        heel_zone = np.arange(nz) < ankle_column + int(0.015 / cell)
        heel_rows = np.nonzero(sole[:, :, heel_zone].any(axis=(0, 2)))[0]
        middle = int(np.clip((float(ankle[0]) - low[0]) / cell, 0, nx - 1))
        spans = {}
        for j in heel_rows:
            runs = _all_runs(across[:, j], 1)
            if runs:
                spans[j] = min(runs, key=lambda run: 0 if run[0] <= middle <= run[1] else min(abs(run[0] - middle), abs(run[1] - middle)))
        if len(spans) >= 3:
            at = np.array(sorted(spans))
            left = ndimage.median_filter(np.interp(heel_rows, at, [spans[j][0] for j in at]), size=5, mode="nearest")
            right = ndimage.median_filter(np.interp(heel_rows, at, [spans[j][1] for j in at]), size=5, mode="nearest")
            least = 0.008 / cell
            thin = right - left < least
            left[thin], right[thin] = (left[thin] + right[thin] - least) / 2, (left[thin] + right[thin] + least) / 2
            wide_enough = np.ones((nx, ny), dtype=bool)
            for j, a, b in zip(heel_rows, left, right):
                wide_enough[:, j] = (np.arange(nx) >= a - 1) & (np.arange(nx) <= b + 1)
            sole[:, :, heel_zone] &= wide_enough[:, :, None]
    else:
        floor = max(int(under.min()) - int(round(0.010 / cell)), 0)
        sole = np.broadcast_to(footprint[:, None, :], below.shape) & below & (rows >= floor)[None, :, None]
    solid = last | sole
    labels, _ = ndimage.label(solid, structure=np.ones((3, 3, 3)))
    solid = np.isin(labels, np.unique(labels[last]))
    sole = sole & solid & ~last
    if sole.any():
        # What stands under the heel and under the ball of the foot, and whether there is air between them.
        under_foot = np.where(foot_only.any(axis=1), foot_only.argmax(axis=1), ny)            # (nx, nz), the skin itself
        deep = sole.any(axis=0)                                                               # (ny, nz)
        floor_at = np.where(deep.any(axis=0), deep.argmax(axis=0), ny)                        # (nz,)
        skin_at = under_foot.min(axis=0)
        both = np.nonzero((floor_at < ny) & (skin_at < ny))[0]
        if len(both):
            heel_part, ball_part = both[both < ankle_column + int(0.02 / cell)], both[both > ankle_column + int(0.05 / cell)]
            if len(heel_part):
                info["heel_mm"] = round(float((skin_at[heel_part] - floor_at[heel_part]).max()) * cell * 1000, 1)
            if len(ball_part):
                info["ball_mm"] = round(float(np.median(skin_at[ball_part] - floor_at[ball_part])) * cell * 1000, 1)
            # A heel stands apart from the sole's front: under the arch between them there is air.
            floor_row = int(floor_at[both].min())
            bottom_at = np.where(solid.any(axis=(0, 1)), solid.any(axis=0).argmax(axis=0), ny)
            arch = np.arange(ankle_column + int(0.02 / cell), ankle_column + int(0.05 / cell) + 1)
            arch = arch[(arch < nz) & (bottom_at[np.minimum(arch, nz - 1)] < ny)]
            gap = bool(len(arch)) and float((bottom_at[arch] - floor_row).max()) * cell >= 0.008
            rise = info["heel_mm"] - info["ball_mm"]
            info["kind"] = ("heel" if gap else "wedge") if rise >= 15 else "flat sole"
            if len(heel_part) and len(ball_part):      # how much the drawn sole's underside slopes (0 = it stands flat)
                run = (np.median(ball_part) - np.median(heel_part)) * cell
                info["tilt"] = round(float(np.degrees(np.arctan2((floor_at[heel_part].min() - np.median(floor_at[ball_part])) * cell, max(run, 1e-6)))), 1)

    # 3. The surface.
    coarse = SHOE_COARSE
    padding = ((coarse, coarse), (coarse, 0), (coarse, coarse))
    soft = ndimage.gaussian_filter(np.pad(np.maximum(soft_last * solid, sole), padding), 1.0, mode="nearest")
    part_of_sole = ndimage.gaussian_filter(np.pad(sole, padding).astype(np.float32), 1.0, mode="nearest")
    sizes = [size // coarse for size in soft.shape]
    spare_rows = soft.shape[1] - sizes[1] * coarse     # (the grid is cut at the bottom of its height, so that the top level stays)

    def pooled(array):
        array = array[:sizes[0] * coarse, spare_rows:, :sizes[2] * coarse]
        return array.reshape(sizes[0], coarse, sizes[1], coarse, sizes[2], coarse).mean(axis=(1, 3, 5))

    field, sole_share = pooled(soft), pooled(part_of_sole)
    points, faces = _surface_nets(field, 0.5)
    if len(faces) < 20:
        return None
    at = np.clip(np.round(points).astype(int), 0, np.array(field.shape) - 1)
    is_sole = sole_share[at[:, 0], at[:, 1], at[:, 2]] >= 0.5 * np.maximum(field[at[:, 0], at[:, 1], at[:, 2]], 1e-3)
    origin = low - coarse * cell + np.array([0.0, spare_rows * cell, 0.0]) + (coarse - 1) / 2 * cell
    points = origin + points * (coarse * cell)
    # Smoothed a little; the open rim at the top stays where it is.
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    pairs, uses = np.unique(edges, axis=0, return_counts=True)
    rim_points = np.zeros(len(points), dtype=bool)
    rim_points[pairs[uses == 1].ravel()] = True
    average = geo.adjacency(len(points), faces)
    for _ in range(2):
        moved = 0.5 * points + 0.5 * (average @ points)
        points = np.where(rim_points[:, None], points, moved)
    # Smoothing takes a little off where the foot is sharp (the tips of the toes): no point of the shoe may lie
    # under the skin, or closer to it than the cloth beneath the shoe.
    mine = body.triangles[body.triangle_group == group]
    mine = mine[drawn[mine][:, :, 1].min(axis=1) < top + 0.03]
    distance, _, normal, _, _ = geo.Surface(drawn, mine, body.drawn_normals).signed(points)
    short = np.clip(rim_skin - distance, 0.0, 0.004) * (np.abs(distance) < 0.006)
    points = points + normal * short[:, None]
    return {"points": points, "faces": faces, "sole": is_sole, "top": top, "view": view, "side": side, "group": group,
            "floor": float(points[:, 1].min()), **info}


# The six sides a shoe is looked at from for its texture: name -> (towards the eye, across the picture, up the picture).
SHOE_SIDES = {"left": ((1, 0, 0), (0, 0, -1), (0, 1, 0)), "right": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
              "front": ((0, 0, 1), (1, 0, 0), (0, 1, 0)), "back": ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
              "top": ((0, 1, 0), (1, 0, 0), (0, 0, -1)), "under": ((0, -1, 0), (1, 0, 0), (0, 0, 1))}


def _shoe_charts(body: Body, atlas: _Atlas, shoe: dict, scale: float) -> tuple[np.ndarray, np.ndarray, list]:
    """The texture of a shoe: charts of it seen from six sides, painted from the layer's pictures.

    Where each chart's colour comes from: what faces the front or the back takes the front or back picture; all
    else - the two sides, and the top and the underside, which no picture shows - takes the side picture, read
    straight through the shoe (so a strap drawn on the side goes on over the instep, and the underside of the sole
    has the colour of its edge). What the pictures do not have is filled from what lies next to it. The sole and
    the heel are solid; the upper is there where the pictures have it, small gaps closed (the toes the front
    picture may show are covered), so a low shoe stays open where the foot goes in.
    Returns (which triangles are kept, every triangle's chart, [(chart name, picture, pixels of all points in it, chart number)])."""
    from scipy import ndimage

    points, faces, name = shoe["points"], shoe["faces"], shoe["side"]
    normals = geo.vertex_normals(points, faces)
    face_normal = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    face_normal /= np.maximum(np.linalg.norm(face_normal, axis=1, keepdims=True), 1e-12)
    centre = points[faces].mean(axis=1)
    renders, scores = {}, []
    for which, (towards, across, up) in SHOE_SIDES.items():
        towards, across, up = (np.array(v, dtype=np.float64) for v in (towards, across, up))
        column, row, near = points @ across * scale, -(points @ up) * scale, points @ towards
        column, row = column - np.floor(column.min()) + 4, row - np.floor(row.min()) + 4
        width, height = int(column.max()) + 6, int(row.max()) + 6
        facing = face_normal @ towards
        front_faces = np.nonzero(facing > 0)[0]
        seen = raster.render_pixels(column, row, near, faces[front_faces], width, height)
        seen.triangle = np.where(seen.triangle >= 0, front_faces[np.maximum(seen.triangle, 0)], -1)
        at_column = np.clip(column[faces].mean(axis=1).astype(int), 0, width - 1)
        at_row = np.clip(row[faces].mean(axis=1).astype(int), 0, height - 1)
        shown = (centre @ towards) >= seen.depth[at_row, at_column] - 0.0025
        renders[which] = (seen, column, row)
        scores.append(np.where(shown & (facing > 0), facing, -2.0))
    scores = np.array(scores)
    plain = np.array([face_normal @ np.array(SHOE_SIDES[which][0], dtype=np.float64) for which in SHOE_SIDES])
    scores = np.where((scores.max(axis=0) < -1.0)[None, :], plain, scores)       # seen from nowhere: by its direction
    chart_of = scores.argmax(axis=0)

    # The shoe as the front and back pictures see it, to know what of it they show.
    real = {}
    for view in ("front", "back"):
        if view in atlas.views:
            window = atlas.windows[view]
            column, row, near = window.to_pixels(view, points)
            x0, y0 = int(np.floor(column.min())) - 2, int(np.floor(row.min())) - 2
            real[view] = (raster.render_pixels(column - x0, row - y0, near, faces, int(column.max()) - x0 + 4, int(row.max()) - y0 + 4), x0, y0)
    side_view = shoe["view"]
    made, opaque_of = [], {}
    for number, which in enumerate(SHOE_SIDES):
        used = chart_of == number
        if not used.any():
            continue
        seen, column, row = renders[which]
        corner_columns, corner_rows = column[faces[used]], row[faces[used]]
        x0, y0 = max(int(corner_columns.min()) - 3, 0), max(int(corner_rows.min()) - 3, 0)
        x1, y1 = min(int(corner_columns.max()) + 4, seen.triangle.shape[1]), min(int(corner_rows.max()) + 4, seen.triangle.shape[0])
        triangle = seen.triangle[y0:y1, x0:x1]
        mask = triangle >= 0
        corners = faces[np.maximum(triangle, 0)]
        weight = seen.bary[y0:y1, x0:x1][..., None].astype(np.float64)
        where = (points[corners] * weight).sum(axis=2)[mask]
        facing = (normals[corners] * weight).sum(axis=2)[mask]
        facing /= np.maximum(np.linalg.norm(facing, axis=1, keepdims=True), 1e-12)
        on_sole = (shoe["sole"][corners] * weight[..., 0]).sum(axis=2)[mask] >= 0.5
        colour, total = np.zeros((len(where), 3), dtype=np.float32), np.zeros(len(where), dtype=np.float32)
        straight_low, straight_high = (0.45, 0.75) if side_view else (0.12, 0.4)
        for view, (render, rx, ry) in real.items():
            window = atlas.windows[view]
            c, r, near = window.to_pixels(view, where)
            inside = (c - rx >= 0) & (c - rx < render.depth.shape[1]) & (r - ry >= 0) & (r - ry < render.depth.shape[0])
            ci = np.clip((c - rx).astype(int), 0, render.depth.shape[1] - 1)
            ri = np.clip((r - ry).astype(int), 0, render.depth.shape[0] - 1)
            sample = raster.sample_linear(atlas.pre[view], c, r)
            share = _smooth(straight_low, straight_high, body.facing(view, facing)) * (inside & (near >= render.depth[ri, ci] - 0.003)) * (sample[:, 3] >= 0.5)
            colour += share[:, None] * sample[:, :3] / np.maximum(sample[:, 3:4], 1e-4)
            total += share
        if side_view:
            window = atlas.windows[side_view]
            c, r, _ = window.to_pixels(side_view, where - facing * [0.0, 1.0, 1.0] * 0.003)
            sample = raster.sample_linear(atlas.pre[side_view], c, r)
            share = np.clip(1.0 - total, 0.0, 1.0) * (sample[:, 3] >= 0.5)
            colour += share[:, None] * sample[:, :3] / np.maximum(sample[:, 3:4], 1e-4)
            total += share
        chart = np.zeros(mask.shape + (4,), dtype=np.float32)
        known = np.zeros(mask.shape, dtype=bool)
        chart[mask] = np.concatenate([colour / np.maximum(total, 1e-4)[:, None], np.ones((len(where), 1), dtype=np.float32)], axis=1)
        known[mask] = total > 0.05
        chart = _fill_rows(chart, known, mask)
        # Opacity: what the pictures have, with gaps of a few millimetres closed; sole and heel all of it.
        size = 3.0 * scale / 1000.0
        cover = ndimage.gaussian_filter(known.astype(np.float32), size) / np.maximum(ndimage.gaussian_filter(mask.astype(np.float32), size), 1e-4)
        solid = np.zeros(mask.shape, dtype=bool)
        solid[mask] = on_sole | (facing[:, 1] < -0.3)        # nobody looks into a shoe from below
        chart[..., 3] = ((cover >= 0.4) | solid) & mask
        made.append((f"shoe_{name}_{which}", _to_bytes(chart, mask), np.stack([column - x0, row - y0], axis=1), number))
        opaque_of[number] = (chart[..., 3] > 0.5, column - x0, row - y0)
    # Triangles the pictures have nothing for (a low shoe's instep) are left out.
    keep = np.zeros(len(faces), dtype=bool)
    for number, (opaque, column, row) in opaque_of.items():
        mine = np.nonzero(chart_of == number)[0]
        spots_c = np.concatenate([column[faces[mine]], column[faces[mine]].mean(axis=1, keepdims=True)], axis=1)
        spots_r = np.concatenate([row[faces[mine]], row[faces[mine]].mean(axis=1, keepdims=True)], axis=1)
        there = opaque[np.clip(spots_r.astype(int), 0, opaque.shape[0] - 1), np.clip(spots_c.astype(int), 0, opaque.shape[1] - 1)]
        keep[mine] = there.any(axis=1)
    return keep, chart_of, made


def _shoes(body: Body, layer: Layer, depth: int, atlas: _Atlas, log=print):
    """The shoes of a footwear layer: (mesh, the body's vertices that get no cloth of this layer because the shoe
    is there instead, what was made of each shoe); None if the layer has no shoe on either foot."""
    from scipy.spatial import cKDTree

    fitter = body.fitter
    offset = SKIN_GAP + LAYER_GAP * depth + float(layer.options.get("extra_mm", 0.0)) / 1000.0
    scale = next(atlas.windows[view].scale for view in ("front", "back") if view in atlas.windows)
    spare = np.zeros(len(body.drawn), dtype=bool)
    positions, normals, uv_total, faces_total, weights_total, shoes, pending, start = [], [], [], [], [], [], [], 0
    nodes_all = np.unique(fitter.av_bone_nodes[fitter.av_bone_weights > 0])
    column_of = {int(node): i for i, node in enumerate(nodes_all)}
    for side in ("left", "right"):
        shoe = _shoe_volume(body, atlas, side, max(SHOE_SKIN, offset + 0.001), offset + 0.0003)
        if shoe is None:
            continue
        keep, chart_of, charts = _shoe_charts(body, atlas, shoe, scale)
        faces, chart_of = shoe["faces"][keep], chart_of[keep]
        if len(faces) < 20:
            continue
        points = shoe["points"]
        count = len(points)
        # The shoe goes with the foot: every point takes the bones of the skin next to it.
        leg = np.nonzero((body.vertex_group == shoe["group"]) & ~fitter.av_is_head & (body.drawn[:, 1] < shoe["top"] + 0.06))[0]
        distance, near = cKDTree(body.drawn[leg]).query(points, k=4)
        share = 1.0 / (distance + 0.002) ** 2
        share /= share.sum(axis=1, keepdims=True)
        weights = np.zeros((count, len(nodes_all)))
        for k in range(near.shape[1]):
            vertex = leg[near[:, k]]
            for slot in range(fitter.av_bone_nodes.shape[1]):
                value = fitter.av_bone_weights[vertex, slot] * share[:, k]
                on = value > 0
                np.add.at(weights, (np.nonzero(on)[0], [column_of[int(n)] for n in fitter.av_bone_nodes[vertex[on], slot]]), value[on])
        # A shoe does not bend with each toe: what the skin gives to the bones of single toes goes to the toes' bone.
        toes = fitter.avatar_joint_node.get(f"{side}_toes")
        if toes is not None and int(toes) in column_of:
            for i, node in enumerate(nodes_all):
                parent = fitter.profile.nodes[int(node)]["parent"]
                while parent >= 0 and parent != toes:
                    parent = fitter.profile.nodes[parent]["parent"]
                if parent == toes and weights[:, i].any():
                    weights[:, column_of[int(toes)]] += weights[:, i]
                    weights[:, i] = 0.0
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        placed = points      # (the legs are drawn as the avatar stands: only the arms are lowered in the pictures)
        normal = geo.vertex_normals(placed, shoe["faces"])
        keys = chart_of[:, None] * count + faces
        unique, inverse = np.unique(keys.ravel(), return_inverse=True)
        source, chart = unique % count, unique // count
        for label, image, pixels, number in charts:
            mine = np.nonzero(chart == number)[0]
            if len(mine):
                atlas.add(label, image)
                pending.append((start + mine, label, pixels[source[mine]]))
        positions.append(placed[source])
        normals.append(normal[source])
        weights_total.append(weights[source])
        faces_total.append(inverse.reshape(-1, 3) + start)
        start += len(source)
        spare |= (body.vertex_group == shoe["group"]) & (body.drawn[:, 1] < shoe["top"] - 0.004)
        shoe["triangles"] = int(len(faces))
        shoe["floor"] = float(placed[source][:, 1].min())
        shoes.append(shoe)
        log(f"  layer {layer.name}: a shoe on the {side} foot, {len(faces)} triangles: {shoe['kind']}, {shoe['ball_mm']:.0f} mm under the ball of the foot, "
            f"{shoe['heel_mm']:.0f} mm under the heel" + (f" (from the {shoe['view']} picture)" if shoe["view"] else " (no side picture: a wedge down to a flat floor)")
            + f", lowest point {shoe['floor'] * 1000:+.0f} mm")
    if not shoes:
        return None
    uv = np.zeros((start, 2))
    for rows, label, pixels in pending:
        atlas.later(uv, rows, label, pixels)
    weights = np.concatenate(weights_total)
    used = weights.sum(axis=0) > 0
    weights = weights[:, used]
    faces = np.concatenate(faces_total)
    mesh = FittedMesh(
        name=f"{layer.name}_shoe", kind="clothes", slot=layer.options.get("label", layer.name), attach="",
        positions=np.concatenate(positions), normals=np.concatenate(normals), uvs=[uv],
        primitives=[Primitive(atlas.material, faces.astype(np.int64))],
        bone_names=[f"avatar:{int(node)}" for node in nodes_all[used]], weights=weights, rigid=False,
        stats={"vertices": int(start), "triangles": int(len(faces)),
               "shoes": [{k: shoe[k] for k in ("side", "kind", "heel_mm", "ball_mm", "tilt", "floor", "view", "triangles")} for shoe in shoes]},
        game_offset=None, unpushed=None)
    return mesh, spare, shoes


def _bleed(image: np.ndarray, rounds: int = 6) -> np.ndarray:
    """Spread the colour of painted pixels into the transparent ones next to them, so that the edge of the
    cloth does not show the colour of nothing when the texture is scaled."""
    out = image.astype(np.float32).copy()
    solid = out[..., 3] > 8
    colour, known = out[..., :3] * solid[..., None], solid.astype(np.float32)
    for _ in range(rounds):
        total, weight = np.zeros_like(colour), np.zeros_like(known)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            total += np.roll(colour, (dy, dx), axis=(0, 1))
            weight += np.roll(known, (dy, dx), axis=(0, 1))
        grow = (known == 0) & (weight > 0)
        colour[grow] = total[grow] / weight[grow][:, None]
        known[grow] = 1.0
        colour[known > 0] = np.where(solid[known > 0][:, None], out[..., :3][known > 0], colour[known > 0])
    out[..., :3] = np.where(solid[..., None], out[..., :3], colour)
    return out.astype(np.uint8)


def _one_side(layer: Layer, log=print) -> Layer:
    """A layer whose sheet.json entry says "side": "left" or "right" (the wearer's) is worn on that side only: one
    sock, a strap around one thigh. Its front and back pictures count on that half alone (the wearer's left is the
    right half of the front picture and the left half of the back picture), and the side picture of the other
    side - a mirrored copy, if there is one - is not used at all."""
    side = layer.options.get("side")
    if side not in ("left", "right"):
        return layer
    images = {}
    for view, image in layer.images.items():
        if view in ("left", "right"):
            if view == side:
                images[view] = image
            continue
        image = image.copy()
        middle = image.shape[1] // 2
        on_the_right = (side == "left") == (view == "front")      # of the picture
        if on_the_right:
            image[:, :middle, 3] = 0
        else:
            image[:, middle:, 3] = 0
        images[view] = image
    log(f"  layer {layer.name}: worn on the wearer's {side} side only")
    return Layer(layer.name, images, layer.options, layer.windows)


def build(fitter: Fitter, layers: list[Layer], bundle: SheetBundle, textures: Path, log=print, arms_down: float = 0.0) -> FittedOutfit:
    """All layers of a sheet as one outfit on the avatar. `arms_down`: how the sheet's pictures show the arms."""
    body = Body(fitter, arms_down)
    meshes, bones, sway, colliders = [], [], [], {}
    for depth, layer in enumerate(layers):
        layer = _one_side(layer, log)
        atlas = _Atlas(layer, bundle, textures, body)
        loose = _loose(body, layer, depth, atlas)
        skirt_top = None
        if loose:
            skirt, skirt_bones, skirt_sway, skirt_colliders, skirt_top = loose
            bones += skirt_bones
            sway += skirt_sway
            colliders.update(skirt_colliders)
            log(f"  layer {layer.name}: a skirt from {skirt.stats['from_m']:.2f} m down to {skirt.stats['to_m']:.2f} m "
                f"({skirt.stats['rings']} rings, depth from {skirt.stats['depth_from']})")
        shoes = None
        if _is_footwear(layer, atlas, body) and layer.options.get("shoe", True) is not False:
            try:
                shoes = _shoes(body, layer, depth, atlas, log)
            except Exception as error:   # the layer is still made as cloth on the foot
                log(f"  layer {layer.name}: the shoes could not be shaped ({type(error).__name__}: {error}); made as cloth on the foot")
        # The cloth on the body goes on a little under the skirt's top, so that no gap opens between them.
        mesh = _shell(body, layer, depth, atlas, skirt=None if skirt_top is None else (skirt_top - 0.03, loose[0].stats["to_m"] + 0.01),
                      spare=shoes[1] if shoes else None)
        if mesh is not None:
            log(f"  layer {layer.name}: {mesh.stats['triangles']} triangles on the body, pictures used {mesh.stats['pictures']}")
            if atlas.dropped:
                log(f"  layer {layer.name}: side pictures not used where they disagree with front and back: {', '.join(atlas.dropped)}")
            meshes.append(mesh)
        if loose:
            meshes.append(loose[0])
        if shoes:
            meshes.append(shoes[0])
        band = None if not loose else (loose[0].stats["to_m"], loose[0].stats["from_m"])
        hang = None
        try:
            hang = _hanging(body, layer, depth, atlas, band)
        except Exception as error:   # the rest of the outfit is still worth having
            log(f"  layer {layer.name}: the cloth hanging beside the body could not be made ({type(error).__name__}: {error})")
        if hang:
            meshes.append(hang[0])
            bones += hang[1]
            sway += hang[2]
            log(f"  layer {layer.name}: {hang[0].stats['pieces']} flat pieces beside the body ({hang[0].stats['swaying']} of them swaying), "
                f"{hang[0].stats['triangles']} triangles")
        if mesh is None and not loose and not hang and not shoes:
            log(f"  layer {layer.name}: nothing of it could be built")
        lost = _off_body(body, atlas, band, hang[3] if hang else None, max(shoe["top"] for shoe in shoes[2]) if shoes else None)
        if lost >= 0.05:
            log(f"  layer {layer.name}: {lost:.0%} of what is drawn stands off the body and is NOT built "
                f"(small frills and ribbons, what hangs from the head — cloth on the body, skirts and flat hanging pieces are made)")
        if mesh is not None:
            mesh.stats["not_built"] = round(lost, 3)
        atlas.finish()
    outfit = SimpleNamespace(index=0, colliders={}, bones={}, meshes=[])
    fitted = FittedOutfit(fitter=fitter, outfit=outfit, meshes=meshes, bones=bones, chains=[])
    fitted.more_sway, fitted.more_colliders = sway, colliders
    return fitted


def _off_body(body: Body, atlas: _Atlas, skirt: tuple[float, float] | None, built: np.ndarray | None = None,
              shoe_top: float | None = None) -> float:
    """The share of a layer's front paint that lies outside the body's outline, outside its skirt, outside the
    flat pieces made of it (`built`) and above its shoes (`shoe_top`: they are made with their soles)."""
    if "front" not in atlas.views:
        return 0.0
    window = atlas.windows["front"]
    paint = atlas.alpha["front"] >= PAINTED
    if not paint.any():
        return 0.0
    outline = body.seen("front", window).triangle >= 0
    near = np.asarray(Image.fromarray((outline * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * max(int(0.006 * window.scale), 1) + 1))) > 127
    off = paint & ~near
    if built is not None:
        off &= ~built
    rows = window.top - (np.arange(window.height) + 0.5) / window.scale
    if skirt:
        off[(rows >= skirt[0]) & (rows <= skirt[1])] = False
    if shoe_top is not None:
        off[rows <= shoe_top] = False
    return float(off.sum() / paint.sum())


def _groups(fitted: FittedOutfit) -> list[dict]:
    """One menu switch per layer: its cloth on the body and its skirt go together."""
    groups: dict[str, dict] = {}
    for mesh in fitted.meshes:
        layer = mesh.name[:-6] if mesh.name.endswith("_skirt") else mesh.name[:-5] if mesh.name.endswith(("_hang", "_shoe")) else mesh.name
        group = groups.setdefault(layer, {"key": "clothes:" + layer, "label": mesh.slot, "meshes": [], "hide_avatar": []})
        group["meshes"].append(mesh.name)
    return list(groups.values())


def _feet(fitted: FittedOutfit, groups: list[dict], log=print) -> dict | None:
    """The foot under the outfit's shoes, as recipe.write and the Unity builder take it (see heel.py); None if the
    outfit has no shoes.

    The pictures are drawn over the avatar's foot as it stands, and the shoes are shaped around that foot. An avatar
    made for dress-up has blend shapes that turn the foot at the ankle for flat shoes or high heels; while these
    shoes are worn, all of them are held at the value of the foot the pictures show (group "set_shapes", a Modular
    Avatar Shape Changer), so that a foot switched to another heel height elsewhere does not stand through them.
    The ground is put under the soles ("floor", a Modular Avatar Floor Adjuster)."""
    from . import heel

    shoes = [mesh for mesh in fitted.meshes if mesh.name.endswith("_shoe")]
    if not shoes:
        return None
    fitter = fitted.fitter
    profile = fitter.profile
    states = heel.states(fitter)
    lowest = min(shoes, key=lambda mesh: float(mesh.positions[:, 1].min()))
    ground = {"y": round(float(lowest.positions[:, 1].min()), 4), "mesh": lowest.name}
    made = [shoe for mesh in shoes for shoe in mesh.stats.get("shoes", [])]
    drawn = next((name for name, entry in states.items() if not entry["shapes"]), None)
    flat = min(states, key=lambda name: abs(states[name]["angle"])) if states else None
    foot = {"state": drawn, "shapes": {}, "states": states, "wanted": "auto", "raised": bool(drawn and drawn != flat),
            "shoes": {"mesh": lowest.name, "kind": ", ".join(sorted({shoe["kind"] for shoe in made})),
                      "heel_mm": max((shoe["heel_mm"] for shoe in made), default=0.0), "ball_mm": max((shoe["ball_mm"] for shoe in made), default=0.0)},
            "floor": ground, "adjust_floor": abs(ground["y"]) >= 0.003}
    pinned = 0
    if states and drawn is not None:
        config = profile.config["foot_states"]
        path = profile.nodes[profile.mesh_node(config["mesh"])]["path"]
        every = sorted({shape for entry in states.values() for shape in entry["shapes"]})
        entries = [{"mesh": path, "shape": shape, "value": float(states[drawn]["shapes"].get(shape, 0.0))} for shape in every]
        names = {mesh.name for mesh in shoes}
        for group in groups:
            if entries and names.intersection(group["meshes"]):
                group["set_shapes"] = [dict(entry) for entry in entries]
                pinned += 1
        foot["note"] = (f"shoes made for the avatar's foot as the pictures show it ('{drawn}', sole at {states[drawn]['angle']:.0f} degrees); "
                        + (f"{len(every)} heel shapes held there while they are worn" if pinned else "the avatar has no heel shapes to hold"))
    else:
        foot["note"] = "shoes made for the avatar's foot as it is (the profile names no foot states)"
    log(f"  feet: {foot['note']}; soles {ground['y'] * 1000:+.0f} mm from the floor"
        + (" -> the floor is put under them" if foot["adjust_floor"] else ""))
    return foot


def _shoes_stay(fitted: FittedOutfit, made: dict[str, np.ndarray], log=print) -> None:
    """After the pose check: shoes get back the shape they were made in, and the cloth worn inside a shoe that the
    check moved stays inside it. `made`: every mesh's points before the check.

    The pose check moves cloth outwards where skin touches it from below. That is right for a sock, but between
    separate toes it has no end (the skin of one toe faces the next toe, and counts as skin above the cloth), and a
    shoe is one closed cap over all the toes: pushed about there its tip came out ragged, and a sock pushed out
    between the toes would stand through the cap. The numbers the check reports for a shoe are those it measured
    on the shape it had moved."""
    for shoe in fitted.meshes:
        if not shoe.name.endswith("_shoe") or shoe.name not in made:
            continue
        moved = float(np.linalg.norm(shoe.positions - made[shoe.name], axis=1).max())
        shoe.positions = made[shoe.name]
        surface = geo.Surface(shoe.positions, np.concatenate([part.indices for part in shoe.primitives]), shoe.normals)
        top, held = float(shoe.positions[:, 1].max()), 0
        for mesh in fitted.meshes:
            if mesh.name not in made or mesh.kind != "clothes" or mesh.stats.get("flat") or mesh.name.endswith(("_skirt", "_shoe")):
                continue
            rows = np.nonzero((mesh.positions[:, 1] < top - 0.004) & (np.linalg.norm(mesh.positions - made[mesh.name], axis=1) > 0.0003))[0]
            if not len(rows):
                continue
            distance, point, normal, _, _ = surface.signed(mesh.positions[rows])
            out = (distance > -0.0008) & (np.abs(distance) < 0.02)
            mesh.positions[rows[out]] = point[out] - normal[out] * 0.0008
            held += int(out.sum())
        if moved > 0.0005 or held:
            log(f"  {shoe.name}: keeps the shape it was made in (the pose check had moved it by up to {moved * 1000:.1f} mm); "
                f"{held} points of the cloth inside it held under its surface")


# ---- the whole way ---------------------------------------------------------------------------------

def fit(folder: str | Path, recipe_dir: str | Path, *, log=print, pose_check: bool = True) -> dict:
    """Sheet folder -> recipe folder (what the Unity builder is given), without Unity.
    Returns {"info", "name", "profile", "fitted", "groups", "checked" (None without the pose check), "foot"}."""
    from . import recipe, verify
    from .pipeline import DEFAULT_OVERRIDES, ROOT, load_settings, safe_name

    folder, recipe_dir = Path(folder), Path(recipe_dir)
    settings = load_settings()
    info, layers = load(folder)
    name = safe_name(info.get("name") or folder.name)
    profile = Profile(ROOT / "profiles" / (info.get("profile") or settings["default_profile"]))
    bundle = SheetBundle(name, recipe_dir)
    fitter = Fitter.avatar_only(profile, bundle, log=lambda text: None)
    log(f"Sheet: {name} — {len(layers)} layers")
    fitted = build(fitter, layers, bundle, recipe_dir / "textures", log, arms_down=float(info.get("arms_down", 0.0)))
    if not fitted.meshes:
        raise RuntimeError("No layer of this sheet produced any cloth.")
    groups = _groups(fitted)
    foot = _feet(fitted, groups, log)
    made = {mesh.name: mesh.positions.copy() for mesh in fitted.meshes}
    checked = verify.run(fitted, log) if pose_check else None
    if checked is not None:
        _shoes_stay(fitted, made, log)
    recipe.write(fitted, recipe_dir, dict(DEFAULT_OVERRIDES), groups=groups, checked=checked.summary() if checked else None, foot=foot)
    return {"info": info, "name": name, "profile": profile, "fitted": fitted, "groups": groups, "checked": checked, "foot": foot}


def convert(folder: str | Path, out_dir: str | Path, *, previews: bool = True, log=print) -> dict:
    """Sheet folder -> .unitypackage. Returns {"package", "folder", "recipe", "checked"}."""
    import shutil
    import subprocess
    import time

    from . import unity_build
    from .pipeline import ROOT, load_settings, safe_name

    started = time.time()
    folder = Path(folder)
    settings = load_settings()
    info = json.loads((folder / "sheet.json").read_text(encoding="utf-8"))
    name = safe_name(info.get("name") or folder.name)
    work = Path(settings["work_dir"]) / f"sheet_{name}"
    recipe_dir = work / "fit" / "outfit_00"
    if recipe_dir.exists():
        shutil.rmtree(recipe_dir)
    recipe_dir.mkdir(parents=True)
    made = fit(folder, recipe_dir, log=log)
    info, name, profile, fitted, checked = made["info"], made["name"], made["profile"], made["fitted"], made["checked"]
    out = Path(out_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    if previews:
        command = [settings["blender_exe"], "-b", "--factory-startup", "--python", str(ROOT / "blender" / "preview_fit.py"),
                   "--", str(recipe_dir), str(profile.folder), str(out / "preview"), "900", "clothes,hair,accessory", "brief"]
        try:
            subprocess.run(command, capture_output=True, timeout=600, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            log(f"Preview was not rendered: {error}")
    package = out / f"{name}.unitypackage"
    job = {
        "package_root": f"{settings.get('package_root', 'Assets/_KK2VRC')}/{name}", "output": str(package),
        "texture_max": 4096, "look": "avatar",
        "outfits": [{"name": name, "label": info.get("name") or name, "recipe": str(recipe_dir)}],
        "reference": {"cloth": unity_build.reference_look(profile, "cloth"), "hair": unity_build.reference_look(profile, "hair")},
    }
    result = unity_build.run_builder(settings, job, work / "unity", log)
    from . import sway

    def rebuild() -> None:
        nonlocal result
        result = unity_build.run_builder(settings, job, work / "unity", log)

    swayed = sway.for_package(settings, result, {name: str(recipe_dir)}, work / "sway", rebuild, log, out, info.get("profile"))
    unity_build.stable_guids(package, name)
    report_path = _report(out, name, info, fitted, checked, made["foot"])
    report_path.write_text(report_path.read_text(encoding="utf-8") + sway.report_html(swayed or None, (swayed or {}).get("picture")),
                           encoding="utf-8")
    log(f"Done in {time.time() - started:.0f} s: {package}")
    return {"package": package, "folder": out, "recipe": recipe_dir, "checked": checked, "warnings": result.get("warnings", [])}


def _report(out: Path, name: str, info: dict, fitted: FittedOutfit, checked, foot: dict | None = None) -> Path:
    """A short page of what was built from the sheet and what was not."""
    import html

    rows = []
    for mesh in fitted.meshes:
        worst = checked.worst.get(mesh.name, {})
        lost = mesh.stats.get("not_built")
        rows.append(f"<tr><td>{html.escape(mesh.slot)}</td><td>{html.escape(mesh.name)}</td><td>{mesh.stats['triangles']:,}</td>"
                    f"<td>{'—' if lost is None else f'{lost:.0%}'}</td>"
                    f"<td>{html.escape(str(worst.get('grade', '')))} · {worst.get('through', 0)}곳 · {worst.get('depth_mm', 0)} mm · {html.escape(str(worst.get('pose', '')))}</td></tr>")
    feet = ""
    if foot:
        made = [shoe for mesh in fitted.meshes for shoe in mesh.stats.get("shoes", [])]
        words = {"heel": "굽", "wedge": "웨지(통굽)", "flat sole": "평평한 밑창", "no sole": "밑창 없음"}
        feet = ("<h2>신발</h2><ul>" + "".join(
            f"<li>{'왼발' if shoe['side'] == 'left' else '오른발'}: {words.get(shoe['kind'], shoe['kind'])}, 뒤꿈치 아래 {shoe['heel_mm']:.0f} mm, 앞꿈치 아래 {shoe['ball_mm']:.0f} mm "
            f"({'옆 그림의 윤곽으로 만듦' if shoe['view'] else '옆 그림이 없어 바닥까지 통굽으로 채움'})</li>" for shoe in made)
            + f"<li>발 모양: 그림이 그려진 아바타 발 상태 그대로({html.escape(str(foot.get('state') or '기본'))}) — 신발을 신는 동안 굽 높이 셰이프를 그 값에 고정합니다.</li>"
            + (f"<li>바닥: 밑창이 원점보다 {foot['floor']['y'] * 1000:+.0f} mm — 바닥 높이를 밑창에 맞춥니다(MA Floor Adjuster).</li>" if foot.get("adjust_floor") else "")
            + "</ul>")
    pictures = "".join(f'<img src="preview/{view}.png" style="height:420px">' for view in ("front", "left", "back") if (out / "preview" / f"{view}.png").exists())
    page = f"""<!doctype html><meta charset="utf-8"><title>{html.escape(name)} — 시트로 만든 의상</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;margin:24px;max-width:1100px}}td,th{{border:1px solid #ccc;padding:4px 8px}}table{{border-collapse:collapse}}</style>
<h1>{html.escape(info.get('name') or name)} — 그림 시트로 만든 의상</h1>
<p>패키지: <code>{html.escape(name)}.unitypackage</code> · 임포트 후 프리팹을 아바타에 끌어다 놓습니다.</p>
<div>{pictures}</div>
<h2>레이어별 결과</h2>
<table><tr><th>스위치</th><th>메시</th><th>삼각형</th><th>만들지 못한 그림 비율</th><th>자세 검증 (가장 나쁜 자세)</th></tr>{''.join(rows)}</table>
{feet}
<h2>이 방식이 만들 수 있는 것과 없는 것</h2>
<ul><li>만듦: 몸에 붙는 천(속옷·레오타드·스타킹·장갑·몸에 맞는 상의), 허리 아래로 퍼지는 치마, 몸 옆으로 늘어진 천(납작한 판), 신발(발가락을 덮는 겉과 밑창·굽 — 단순한 형태).</li>
<li>못 만듦: 몸에서 떨어져 선 입체 형태 — 넓은 소매, 리본·매듭, 프릴, 머리카락, 소품. 위 표의 "만들지 못한 그림 비율"이 그 양입니다.</li>
<li>옆면은 표면이 향한 방향에 따라 앞·뒤 그림을 섞고, 어느 그림에도 제대로 보이지 않는 옆선의 띠는 양쪽 그림을 이어 채운 것입니다(그 띠의 무늬는 지어낸 것). left.png / right.png가 있으면 앞·뒤 그림과 맞는 곳에만 그 그림을 씁니다.</li>
<li>한쪽에만 있는 파츠는 sheet.json 레이어에 "side": "left" 또는 "right"(입은 사람 기준)를 적으면 그쪽에만 만듭니다.</li>
<li>고치려면 시트 폴더의 PNG를 그림 도구로 수정하고 다시 만들면 됩니다(약 1분, AI 불필요).</li></ul>"""
    (out / "report.html").write_text(page, encoding="utf-8")
    return out / "report.html"
