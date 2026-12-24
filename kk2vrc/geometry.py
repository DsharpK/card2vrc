"""Mesh geometry helpers: closest points on triangle meshes, smoothing over a mesh, similarity fits."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def closest_on_triangles(p, a, b, c):
    """Closest point on each triangle (a, b, c) to p; all arrays broadcast to (..., 3). Returns barycentrics."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    bp = p - b
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    cp = p - c
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(np.abs(denom) > 1e-30, vb / denom, 0.0)
        w = np.where(np.abs(denom) > 1e-30, vc / denom, 0.0)
        bary = np.stack([1 - v - w, v, w], axis=-1)

        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = np.where(m, (d4 - d3) / np.where(m, (d4 - d3) + (d5 - d6), 1.0), 0.0)
        bary = np.where(m[..., None], np.stack([np.zeros_like(t), 1 - t, t], axis=-1), bary)

        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = np.where(m, d2 / np.where(m, d2 - d6, 1.0), 0.0)
        bary = np.where(m[..., None], np.stack([1 - t, np.zeros_like(t), t], axis=-1), bary)

        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = np.where(m, d1 / np.where(m, d1 - d3, 1.0), 0.0)
        bary = np.where(m[..., None], np.stack([1 - t, t, np.zeros_like(t)], axis=-1), bary)

    one, zero = np.ones_like(d1), np.zeros_like(d1)
    m = (d6 >= 0) & (d5 <= d6)
    bary = np.where(m[..., None], np.stack([zero, zero, one], axis=-1), bary)
    m = (d3 >= 0) & (d4 <= d3)
    bary = np.where(m[..., None], np.stack([zero, one, zero], axis=-1), bary)
    m = (d1 <= 0) & (d2 <= 0)
    bary = np.where(m[..., None], np.stack([one, zero, zero], axis=-1), bary)
    bary = np.nan_to_num(bary, nan=1.0 / 3)
    return bary


def vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = vertices[triangles[:, 0]], vertices[triangles[:, 1]], vertices[triangles[:, 2]]
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, triangles[:, k], face)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(length, 1e-20)


class Weld:
    """Vertices at the same place (UV seams, hard edges) treated as one."""

    def __init__(self, positions: np.ndarray, tolerance: float = 2e-5):
        keys = np.round(positions / tolerance).astype(np.int64)
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        self.first = first                    # welded -> one of its original vertices
        self.inverse = inverse.reshape(-1)    # original -> welded
        self.count = len(first)
        self._ones = np.bincount(self.inverse, minlength=self.count).astype(np.float64)

    def down(self, values: np.ndarray) -> np.ndarray:
        """Per-original values averaged per welded vertex."""
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 1:
            return np.bincount(self.inverse, weights=values, minlength=self.count) / self._ones
        out = np.zeros((self.count,) + values.shape[1:])
        np.add.at(out, self.inverse, values)
        return out / self._ones.reshape((-1,) + (1,) * (values.ndim - 1))

    def up(self, values: np.ndarray) -> np.ndarray:
        return values[self.inverse]

    def triangles(self, triangles: np.ndarray) -> np.ndarray:
        t = self.inverse[triangles]
        return t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]


def adjacency(count: int, triangles: np.ndarray) -> sp.csr_matrix:
    """Row-normalised neighbour averaging matrix of a mesh (a vertex with no neighbour keeps itself)."""
    i = np.concatenate([triangles[:, 0], triangles[:, 1], triangles[:, 2], triangles[:, 1], triangles[:, 2], triangles[:, 0]])
    j = np.concatenate([triangles[:, 1], triangles[:, 2], triangles[:, 0], triangles[:, 0], triangles[:, 1], triangles[:, 2]])
    a = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(count, count)).tocsr()
    a.data[:] = 1.0
    degree = np.asarray(a.sum(axis=1)).reshape(-1)
    lonely = degree == 0
    a = a + sp.diags(lonely.astype(np.float64))
    degree[lonely] = 1.0
    return sp.diags(1.0 / degree) @ a


def smooth(values: np.ndarray, average: sp.csr_matrix, iterations: int, strength: float = 0.5, weights: np.ndarray | None = None) -> np.ndarray:
    """Diffuse values over the mesh. With weights, vertices of weight 0 only receive."""
    values = np.asarray(values, dtype=np.float64)
    if weights is None:
        for _ in range(iterations):
            values = (1 - strength) * values + strength * (average @ values)
        return values
    w = weights.astype(np.float64)
    wide = w if values.ndim == 1 else w[:, None]
    numerator = values * wide
    for _ in range(iterations):
        numerator = (1 - strength) * numerator + strength * (average @ numerator)
        w = (1 - strength) * w + strength * (average @ w)
    wide = w if values.ndim == 1 else w[:, None]
    return numerator / np.maximum(wide, 1e-12)


class Surface:
    """A triangle mesh that answers closest-point and inside/outside questions."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray, normals: np.ndarray | None = None):
        self.vertices = np.asarray(vertices, dtype=np.float64)
        self.triangles = np.asarray(triangles, dtype=np.int64)
        self.normals = normals if normals is not None else vertex_normals(self.vertices, self.triangles)
        self.corners = self.vertices[self.triangles]
        # Sample each triangle at its centre and corners' midpoints so large triangles are found too.
        a, b, c = self.corners[:, 0], self.corners[:, 1], self.corners[:, 2]
        samples = [(a + b + c) / 3, (4 * a + b + c) / 6, (a + 4 * b + c) / 6, (a + b + 4 * c) / 6]
        self._sample_triangle = np.tile(np.arange(len(self.triangles)), len(samples))
        self._tree = cKDTree(np.concatenate(samples))

    def closest(self, points: np.ndarray, k: int = 10, chunk: int = 20000):
        """Closest surface point of each query: (point, triangle index, barycentrics, distance)."""
        points = np.asarray(points, dtype=np.float64)
        n = len(points)
        out_point = np.zeros((n, 3))
        out_triangle = np.zeros(n, dtype=np.int64)
        out_bary = np.zeros((n, 3))
        out_distance = np.zeros(n)
        k = min(k, len(self._sample_triangle))
        for start in range(0, n, chunk):
            p = points[start:start + chunk]
            _, sample = self._tree.query(p, k=k)
            if k == 1:
                sample = sample[:, None]
            triangle = self._sample_triangle[sample]
            corners = self.corners[triangle]
            bary = closest_on_triangles(p[:, None, :], corners[:, :, 0], corners[:, :, 1], corners[:, :, 2])
            candidate = np.einsum("nkc,nkcd->nkd", bary, corners)
            distance = np.linalg.norm(candidate - p[:, None, :], axis=2)
            best = np.argmin(distance, axis=1)
            rows = np.arange(len(p))
            out_point[start:start + chunk] = candidate[rows, best]
            out_triangle[start:start + chunk] = triangle[rows, best]
            out_bary[start:start + chunk] = bary[rows, best]
            out_distance[start:start + chunk] = distance[rows, best]
        return out_point, out_triangle, out_bary, out_distance

    def interpolate(self, values: np.ndarray, triangle: np.ndarray, bary: np.ndarray) -> np.ndarray:
        corner_values = values[self.triangles[triangle]]
        return np.einsum("nc,nc...->n...", bary, corner_values)

    def signed(self, points: np.ndarray, k: int = 10):
        """(signed distance, closest point, surface normal there, triangle, barycentrics); positive is outside."""
        point, triangle, bary, distance = self.closest(points, k)
        normal = self.interpolate(self.normals, triangle, bary)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
        offset = points - point
        sign = np.where(_dot(offset, normal) >= 0, 1.0, -1.0)
        return distance * sign, point, normal, triangle, bary


def similarity_fit(source: np.ndarray, target: np.ndarray, rotation: bool = True, weights: np.ndarray | None = None) -> np.ndarray:
    """4x4 transform (uniform scale, rotation, translation) taking source points onto target points."""
    w = np.ones(len(source)) if weights is None else weights
    w = w / w.sum()
    cs, ct = (w[:, None] * source).sum(0), (w[:, None] * target).sum(0)
    a, b = source - cs, target - ct
    variance = (w * _dot(a, a)).sum()
    if rotation:
        covariance = (w[:, None, None] * np.einsum("ni,nj->nij", b, a)).sum(0)
        u, s, vt = np.linalg.svd(covariance)
        d = np.sign(np.linalg.det(u @ vt))
        fix = np.diag([1, 1, d])
        r = u @ fix @ vt
        scale = (s * np.diag(fix)).sum() / max(variance, 1e-30)
    else:
        r = np.eye(3)
        scale = (w * _dot(a, b)).sum() / max(variance, 1e-30)
    m = np.eye(4)
    m[:3, :3] = scale * r
    m[:3, 3] = ct - scale * r @ cs
    return m


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction a to direction b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)
