"""Element size from the curvature of the domain surface.

The size at a surface point is ``curvature_scale`` times the smaller principal
radius of curvature there.  Away from the surface it grows with the slope
``grading`` per unit of distance, up to ``h_max``.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .domain import Domain

CURVATURE_SCALE = 0.3   # default edge length relative to the radius of curvature
# The background grid has at most about this many points.  A finer request gets
# a coarser grid, on which surface details below the grid spacing can be missed.
MAX_GRID_POINTS = 2_000_000
# Surface samples are grouped by size; sizes in one group differ by this factor.
_GROUP_RATIO = 1.1
_CHUNK = 200_000
_AXIS = np.eye(3)


def _surface_points(axes, d):
    """Points where the distance changes sign along an edge of the grid."""
    inside = d < 0
    found = []
    for k in range(3):
        a = np.argwhere(np.diff(inside, axis=k))
        b = a + _AXIS[k].astype(int)
        da, db = d[tuple(a.T)], d[tuple(b.T)]
        p = np.stack([axes[j][a[:, j]] for j in range(3)], axis=1)
        # An infinite distance on one side puts the point on the other side.
        with np.errstate(invalid="ignore"):
            t = np.where(np.isinf(da), 1.0, np.where(np.isinf(db), 0.0, da / (da - db)))
        p[:, k] += t * (axes[k][b[:, k]] - axes[k][a[:, k]])
        found.append(p)
    return np.vstack(found)


def _max_curvature(domain: Domain, p, step):
    """Largest principal curvature (absolute value) of the level sets at ``p``.

    Central differences over ``step`` see a sharp edge as a round one with a
    radius of about ``step``.
    """
    def f(offset):
        d = domain.sdf(p + step * offset)
        if not np.all(np.isfinite(d)):
            raise ValueError("sizes from curvature need a finite sdf up to a distance of "
                             f"{2 * step:g} from the surface; use curvature_scale=None "
                             "to ignore the curvature")
        return d

    f0 = f(np.zeros(3))
    grad = np.empty((len(p), 3))
    hess = np.empty((len(p), 3, 3))
    for i, u in enumerate(_AXIS):
        plus, minus = f(u), f(-u)
        grad[:, i] = (plus - minus) / (2 * step)
        hess[:, i, i] = (plus - 2 * f0 + minus) / step ** 2
        for j, v in enumerate(_AXIS[:i]):
            hess[:, i, j] = hess[:, j, i] = (
                f(u + v) + f(-u - v) - f(u - v) - f(v - u)) / (4 * step ** 2)
    # Dividing by the slope makes the result independent of the sdf scale.
    slope = np.maximum(np.linalg.norm(grad, axis=1), 1e-30)
    n = grad / slope[:, None]
    tangent = np.eye(3) - n[:, :, None] * n[:, None, :]
    shape = tangent @ hess @ tangent / slope[:, None, None]
    return np.max(np.abs(np.linalg.eigvalsh(shape)), axis=1)


def curvature_size(domain: Domain, h0: float, h_min: float, h_max: float,
                   curvature_scale: float, grading: float):
    """Return a size function ``fn(p)`` with values in ``[h_min, h_max]``.

    ``h0`` is the spacing of the background grid that samples the surface and
    stores the sizes.
    """
    lo, hi = (np.array(b, dtype=float) for b in domain.bbox)
    dx = max(h0, float(np.prod(hi - lo) / MAX_GRID_POINTS) ** (1.0 / 3.0))
    # Half a cell outside the bbox, so that no grid plane lies on a box face.
    axes = [lo[k] + dx * (np.arange(np.ceil((hi[k] - lo[k]) / dx) + 2) - 0.5) for k in range(3)]
    shape = tuple(len(a) for a in axes)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    d = np.concatenate([domain.sdf(grid[i:i + _CHUNK]) for i in range(0, len(grid), _CHUNK)])

    s = _surface_points(axes, d.reshape(shape))
    kappa = np.concatenate([_max_curvature(domain, s[i:i + _CHUNK], dx)
                            for i in range(0, len(s), _CHUNK)]) if len(s) else np.empty(0)
    with np.errstate(divide="ignore"):
        hs = np.maximum(curvature_scale / kappa, h_min)

    # Size at x: the minimum over all surface samples of hs + grading * distance.
    size = np.full(len(grid), float(h_max))
    group = np.floor(np.log(hs / h_min) / np.log(_GROUP_RATIO))
    for g in np.unique(group[hs < h_max]):
        member = group == g
        base = float(np.min(hs[member]))
        todo = np.flatnonzero(size > base)      # this group cannot lower the others
        dist, _ = cKDTree(s[member]).query(grid[todo], workers=-1,
                                           distance_upper_bound=(h_max - base) / grading)
        size[todo] = np.minimum(size[todo], base + grading * dist)
    size = size.reshape(shape)

    def fn(p):
        return map_coordinates(size, ((p - lo) / dx + 0.5).T, order=1, mode="nearest")
    return fn
