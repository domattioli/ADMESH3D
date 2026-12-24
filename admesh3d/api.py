"""Public API: Mesh, tetrahedralize() and extrude()."""
from __future__ import annotations

import numbers
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .distmesh3d import distmesh3d
from .domain import (Box, Cylinder, Difference, Domain, FunctionDomain, Intersection,
                     Sphere, Union)
from .errors import ConvergenceWarning
from .extrude import sigma_extrude
from .quality import (QualityReport, make_report, tet_quality, tet_signed_volumes,
                      wedge_quality, wedge_signed_volumes)
from .sizing import CURVATURE_SCALE, curvature_size
from . import vtu

_K = {"tetra": 4, "wedge": 6}


def _as_indices(values) -> np.ndarray:
    """Return ``values`` as a numeric array of whole numbers, or raise."""
    arr = np.asarray(values)
    if arr.dtype.kind == "O":
        arr = np.array(arr.ravel().tolist()).reshape(arr.shape)
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"elements must be integer node indices, got dtype {arr.dtype}")
    if arr.dtype.kind == "f":
        bad = arr[~(np.isfinite(arr) & (arr == np.floor(arr)))]
        if len(bad):
            raise ValueError(f"elements must be integer node indices, got {bad[0]:g}")
    return arr


@dataclass
class Mesh:
    """Volume mesh of tetrahedra or wedges with strictly positive volumes.

    ``nodes`` and ``elements`` are copied, so later changes to the arrays of
    the caller do not affect the mesh.
    """
    nodes: np.ndarray
    elements: np.ndarray
    element_type: str

    def __post_init__(self):
        if self.element_type not in _K:
            raise ValueError(f"element_type must be 'tetra' or 'wedge', got {self.element_type!r}")
        self.nodes = np.array(self.nodes, dtype=np.float64, order="C")
        elements = _as_indices(self.elements)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError("nodes must have shape (N, 3)")
        k = _K[self.element_type]
        if elements.ndim != 2 or elements.shape[1] != k:
            raise ValueError(f"elements must have shape (E, {k}) for {self.element_type}")
        bad = np.flatnonzero(~np.isfinite(self.nodes).all(axis=1))
        if len(bad):
            raise ValueError(f"node {bad[0]} has a non-finite coordinate")
        # Before the cast to int64, which a huge unsigned or float index overflows.
        if elements.size and (elements.min() < 0 or elements.max() >= len(self.nodes)):
            raise ValueError("element indices out of range")
        self.elements = np.array(elements, dtype=np.int64, order="C")
        with np.errstate(over="ignore", invalid="ignore"):
            volumes = self.volumes
        bad = np.flatnonzero(~((volumes > 0) & np.isfinite(volumes)))
        if len(bad):
            v = volumes[bad[0]]
            raise ValueError(f"element {bad[0]} has non-positive volume {v:g}" if np.isfinite(v)
                             else f"element {bad[0]} is too large: its volume overflows")

    def __eq__(self, other):
        if not isinstance(other, Mesh):
            return NotImplemented
        return (self.element_type == other.element_type
                and np.array_equal(self.nodes, other.nodes)
                and np.array_equal(self.elements, other.elements))

    __hash__ = None       # the arrays are mutable

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def volumes(self) -> np.ndarray:
        """Volume of each element, computed from the current nodes."""
        if self.element_type == "tetra":
            return tet_signed_volumes(self.nodes, self.elements)
        return wedge_signed_volumes(self.nodes, self.elements)

    @property
    def quality(self) -> np.ndarray:
        """Per-element quality in [0, 1]."""
        if self.element_type == "tetra":
            return tet_quality(self.nodes, self.elements)
        return wedge_quality(self.nodes, self.elements)

    def quality_report(self) -> QualityReport:
        return make_report(self.nodes, self.elements, self.element_type)

    def to_vtu(self, path) -> None:
        vtu.write_vtu(path, self.nodes, self.elements, self.element_type, self.quality)

    @classmethod
    def from_vtu(cls, path) -> "Mesh":
        nodes, elements, etype, _ = vtu.read_vtu(path)
        return cls(nodes, elements, etype)


def read_vtu(path) -> Mesh:
    """Read an ASCII .vtu file written by :meth:`Mesh.to_vtu`."""
    return Mesh.from_vtu(path)


# ---------------------------------------------------------------- validation

def _finite_pos(value, name):
    number = np.nan
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:       # an int or Fraction beyond the float range
            number = np.inf
    if not (np.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return number


def _integer(value, name, minimum):
    if (isinstance(value, bool) or not isinstance(value, numbers.Integral)
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _optional_callable(value, name):
    if value is not None and not callable(value):
        raise TypeError(f"{name} must be callable, got {type(value).__name__}")


# The sdf of these types never writes to the points it is given: the first three do
# not modify them, the others hand a copy to user code or to their operands.
_READ_ONLY_DOMAINS = (Box, Sphere, Cylinder, Union, Intersection, Difference, FunctionDomain)
# Coordinates beyond this overflow in cubes of lengths, and Qhull then crashes.
_MAX_COORDINATE = 1e90


class _CheckedDomain(Domain):
    """Pass-through domain that checks the sdf values of every call.

    The mesher also evaluates the sdf between and outside the points of the
    sample grid, where a bad value would silently give a wrong mesh.
    """

    def __init__(self, domain: Domain):
        self._domain = domain
        # The mesher passes its own node array, so user code gets a copy.  The
        # seed lattice is large: do not copy it when nobody writes to it.
        self._copy = type(domain) not in _READ_ONLY_DOMAINS

    def sdf(self, p):
        n = len(p)
        d = np.asarray(self._domain.sdf(p.copy() if self._copy else p), dtype=float)
        if d.shape != (n,):
            raise ValueError("sdf returned an array of the wrong shape "
                             f"{d.shape}, expected ({n},)")
        bad = ~np.isfinite(d)
        if np.any(bad):
            lo, hi = self.bbox
            if np.any(np.all((p[bad] >= lo) & (p[bad] <= hi), axis=1)):
                raise ValueError("sdf returned non-finite values inside the bbox")
            # The domain lies in its bbox, so these points are outside the domain.
            d = np.where(bad, np.inf, d)
        return d

    @property
    def bbox(self):
        return self._domain.bbox

    @property
    def volume(self):
        return self._domain.volume

    def fixed_points(self):
        return self._domain.fixed_points()


def _sample_grid(domain: Domain):
    bbox = domain.bbox
    try:
        lo, hi = (np.array(b, dtype=float) for b in bbox)
    except (TypeError, ValueError):
        lo = hi = np.empty(0)
    if lo.shape != (3,) or hi.shape != (3,):
        raise ValueError("bbox must be ((xmin, ymin, zmin), (xmax, ymax, zmax))")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("bbox is not finite")
    if not np.all(hi > lo):
        raise ValueError("domain is empty or its bbox is degenerate "
                         "(needs hi > lo in every coordinate)")
    axes = [np.linspace(lo[k], hi[k], 33) for k in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    pts = np.vstack([pts, 0.5 * (lo + hi)])
    d = domain.sdf(pts)
    if not np.any(d < 0):
        raise ValueError("domain has no interior (sdf is never negative on the sample grid)")
    return lo, hi, pts, d


def _checked_size_fn(size_fn):
    def wrapped(p):
        # A copy, because p can be the node array of the mesher itself.
        h = np.asarray(size_fn(p.copy()), dtype=float)
        if h.shape != (len(p),) or not np.all(np.isfinite(h)) or np.any(h <= 0):
            raise ValueError("size_fn returned invalid values "
                             "(need a finite positive array of shape (n,))")
        return h
    return wrapped


def _smaller_size(fn, other):
    return other if fn is None else lambda p: np.minimum(fn(p), other(p))


def estimate_nodes(domain, pts, d, h_min, h_max, size_fn, h0=None) -> float:
    """Estimated node count (research R9).

    ``h0`` is the spacing of the seed lattice.  It defaults to the requested
    size; pass it when it is capped below that size, because the node count
    follows the lattice.
    """
    if h0 is None:
        h0 = h_max if size_fn is None else h_min
    lo, hi = (np.array(b, dtype=float) for b in domain.bbox)
    inside = d < 0
    vol = domain.volume
    # Work with ratios: the cube of a very large or small length overflows.
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        cells = float(np.prod((hi - lo) / h0))
        fill = np.nan if vol is None else float(np.squeeze(vol) / np.prod(hi - lo))
    if not (np.isfinite(fill) and fill > 0):
        fill = float(np.mean(inside))      # no usable volume: use the sample grid
    tets = cells * fill * 6 * np.sqrt(2)
    if size_fn is not None:
        h = np.clip(size_fn(pts[inside]), h_min, h_max)
        tets *= float(np.mean((h_min / h) ** 3))
    return float(tets / 5.5)


def tetrahedralize(domain: Domain, *, h_max: float, h_min: float | None = None,
                   size_fn: Callable[[np.ndarray], np.ndarray] | None = None,
                   curvature_scale: float | str | None = "auto", grading: float = 0.2,
                   max_nodes: int = 1_000_000, max_iter: int = 1000,
                   ttol: float = 0.1, dptol: float = 0.001, seed: int = 0,
                   callback: Callable[[int, np.ndarray], None] | None = None,
                   callback_every: int = 10) -> Mesh:
    """Tetrahedralize an SDF domain with 3D DistMesh.

    With ``h_max`` alone the target edge length is ``h_max`` everywhere.  With a
    smaller ``h_min`` too, elements get smaller where the surface curves more:
    the edge length there is ``curvature_scale`` times the smaller radius of
    curvature, kept in ``[h_min, h_max]``.  The scale is 0.3 unless given, about
    21 edges around a circle.  A sharp edge gets ``h_min``.  Away from there the
    size grows by ``grading`` (default 0.2) per unit of distance.  Use
    ``curvature_scale=None`` to ignore the curvature.

    ``size_fn`` sets the sizes itself, clipped to ``[h_min, h_max]``, so give
    ``h_min`` too: it defaults to ``h_max``, which leaves ``size_fn`` no effect.
    The curvature then counts only if ``curvature_scale`` is a number, and the
    smaller of both sizes is used.  The seed spacing is capped at a quarter of
    the smallest bbox side, with a warning.

    ``max_nodes`` (default 1,000,000) limits the estimated node count, not the
    exact one.  At most ``max_iter`` (default 1000) iterations run.  The nodes
    are triangulated again after a move of ``ttol`` (default 0.1) and the run
    ends when no interior node moves more than ``dptol`` (default 0.001) in one
    iteration, both relative to the seed spacing.  The same ``seed`` (default 0)
    gives the same mesh.  ``callback(iteration, nodes)`` runs before the first
    iteration and then every ``callback_every`` (default 10) iterations.

    ``domain.sdf`` must be finite in the bbox and, where the bbox touches the
    domain, also a little outside it.  The domain is first sampled on a
    33 x 33 x 33 grid over its bbox, so any domain thinner than bbox/32
    everywhere may be rejected as having no interior.
    Never returns an element with non-positive volume.
    """
    if not isinstance(domain, Domain):
        raise TypeError("domain must be an admesh3d Domain")
    domain = _CheckedDomain(domain)
    _optional_callable(size_fn, "size_fn")
    _optional_callable(callback, "callback")
    h_max = _finite_pos(h_max, "h_max")
    grading = _finite_pos(grading, "grading")
    auto_scale = isinstance(curvature_scale, str) and curvature_scale == "auto"
    if curvature_scale is not None and not auto_scale:
        curvature_scale = _finite_pos(curvature_scale, "curvature_scale")
        if h_min is None:
            raise ValueError("curvature_scale needs h_min, the smallest edge length")
    if size_fn is not None and h_min is None:
        warnings.warn("size_fn has no effect without h_min: sizes are clipped to "
                      "[h_min, h_max] and h_min defaults to h_max",
                      UserWarning, stacklevel=2)
    h_min = h_max if h_min is None else _finite_pos(h_min, "h_min")
    if h_min > h_max:
        raise ValueError(f"h_min ({h_min}) > h_max ({h_max})")
    if auto_scale:
        curvature_scale = CURVATURE_SCALE if h_min < h_max and size_fn is None else None
    max_iter = _integer(max_iter, "max_iter", 1)
    max_nodes = _integer(max_nodes, "max_nodes", 1)
    seed = _integer(seed, "seed", 0)
    callback_every = _integer(callback_every, "callback_every", 1)
    ttol = _finite_pos(ttol, "ttol")
    dptol = _finite_pos(dptol, "dptol")
    fn = _checked_size_fn(size_fn) if size_fn is not None else None

    lo, hi, pts, d = _sample_grid(domain)
    if max(np.max(np.abs(lo)), np.max(np.abs(hi))) > _MAX_COORDINATE:
        raise ValueError(f"bbox has a coordinate beyond {_MAX_COORDINATE:g}")
    h_base = h_min if fn is not None or curvature_scale is not None else h_max
    cap = float(np.min(hi - lo)) / 4.0
    h0 = min(h_base, cap)
    if curvature_scale is not None:
        fn = _smaller_size(fn, curvature_size(domain, h0, h_min, h_max, curvature_scale, grading))
    est = estimate_nodes(domain, pts, d, h_min, h_max, fn, h0)
    if est > max_nodes:
        # A larger h_max does not help once the cap sets the spacing.
        sizes = ("h_max" if fn is None else
                 "h_min, size_fn" if curvature_scale is None else "h_min, curvature_scale")
        hint = (f"increase {sizes} or max_nodes" if h0 == h_base else
                f"increase max_nodes (seed spacing is capped at {cap:g}, a quarter "
                "of the smallest bbox side)")
        raise ValueError(f"estimated {est:.0f} nodes exceeds max_nodes={max_nodes}; {hint}")
    if h0 < h_base:
        warnings.warn(f"element size {h_base} exceeds a quarter of the smallest bbox "
                      f"side; seed spacing capped at {cap:g}", UserWarning, stacklevel=2)

    # Without size_fn the mesher only uses ratios of h_max to itself, so h0 can
    # stand in for an extreme h_max whose cube would overflow there.
    h_top = h0 if fn is None and h_max > 1e90 else h_max
    res = distmesh3d(domain, h0, h_min, h_top, size_fn=fn, max_iter=max_iter,
                     ttol=ttol, dptol=dptol, seed=seed,
                     callback=callback, callback_every=callback_every)
    if len(res.tets) == 0:
        name = "h_max" if fn is None else "h_min"
        raise ValueError(f"meshing produced no elements at seed spacing {h0:g}; use a "
                         f"smaller {name}, or check that sdf returns a true distance")
    if not res.converged:
        warnings.warn(f"max_iter={max_iter} reached before node movement fell below "
                      "dptol*h0", ConvergenceWarning, stacklevel=2)
    if res.guard_dropped:
        warnings.warn("final guard dropped interior elements with non-positive volume",
                      ConvergenceWarning, stacklevel=2)
    if res.slivers_kept:
        warnings.warn(f"{res.slivers_kept} sliver element(s) below the quality floor "
                      "were kept", ConvergenceWarning, stacklevel=2)
    return Mesh(res.nodes, res.tets, "tetra")


def extrude(mesh2d=None, *, nodes=None, triangles=None, depth=None, layers: int) -> Mesh:
    """Extrude a 2D triangle mesh into sigma-layer wedges (z from -depth to 0)."""
    layers = _integer(layers, "layers", 1)
    sign_hint = ""
    if mesh2d is not None:
        if nodes is not None or triangles is not None:
            raise ValueError("pass either mesh2d or nodes/triangles, not both")
        try:
            nodes, triangles = mesh2d.nodes, mesh2d.elements
        except AttributeError:
            raise ValueError("mesh2d needs .nodes and .elements attributes")
        if depth is None:
            if getattr(mesh2d, "depth", None) is not None:
                depth = mesh2d.depth
            elif getattr(mesh2d, "bathymetry", None) is not None:
                depth = -np.asarray(mesh2d.bathymetry, dtype=float)
                sign_hint = "; depth is -bathymetry, so bathymetry must be negative"
    if nodes is None or triangles is None:
        raise ValueError("nodes and triangles are required")
    if depth is None:
        raise ValueError("depth is required (argument, mesh2d.depth or mesh2d.bathymetry)")
    nodes = np.asarray(nodes, dtype=float)
    triangles = np.asarray(triangles)
    if nodes.ndim != 2 or nodes.shape[1] not in (2, 3):
        raise ValueError("nodes must have shape (N, 2) or (N, 3)")
    if triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0:
        raise ValueError("triangles must have shape (T, 3) with T >= 1")
    if not np.issubdtype(triangles.dtype, np.integer):
        raise ValueError("triangles must be integer indices")
    triangles = triangles.astype(np.int64)
    n = len(nodes)
    depth = np.asarray(depth, dtype=float)
    if depth.ndim == 0:
        depth = np.full(n, float(depth))
    if depth.shape != (n,):
        raise ValueError(f"shape mismatch: depth has shape {depth.shape}, expected ({n},)")
    if triangles.min() < 0 or triangles.max() >= n:
        raise ValueError("triangle indices out of range")
    bad = np.flatnonzero(~(depth > 0) | ~np.isfinite(depth))
    if len(bad):
        i = int(bad[0])
        raise ValueError(f"node {i} has depth {depth[i]:g} <= 0{sign_hint}"
                         if np.isfinite(depth[i]) else
                         f"node {i} has depth {depth[i]:g}, which is not finite")
    xy = nodes[:, :2]
    bad = np.flatnonzero(~np.isfinite(xy).all(axis=1))
    if len(bad):
        raise ValueError(f"node {bad[0]} has a non-finite x or y coordinate")
    a, b, c = (xy[triangles[:, j]] for j in range(3))
    with np.errstate(over="ignore", invalid="ignore"):
        area2 = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                 - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    bad = np.flatnonzero((area2 == 0) | ~np.isfinite(area2))
    if len(bad):
        i = int(bad[0])
        raise ValueError(f"triangle {i} is degenerate" if area2[i] == 0 else
                         f"triangle {i} is too large: its area overflows")
    cw = area2 < 0
    triangles = triangles.copy()
    triangles[cw] = triangles[cw][:, [0, 2, 1]]
    n3, el = sigma_extrude(xy, triangles, depth, layers)
    return Mesh(n3, el, "wedge")
