"""Signed-distance domains for 3D meshing.

A domain has a signed distance function (negative inside), a bounding box and
an optional analytic volume.  Domains can be combined with ``|`` (union),
``&`` (intersection) and ``-`` (difference).

Limits of the set operations
----------------------------
A set operation takes the smaller or larger of the two distances.  The result
is zero on every surface that both operands share, also where that surface
does not bound the result.  The mesher then leaves out elements next to this
false surface, or keeps nodes on it, and gives no warning: two half cubes that
only touch lose 5 % of the volume at ``h_max=0.2``.  Do not let surfaces
coincide.  Below, ``h`` is ``h_min`` if a ``size_fn`` is given, else ``h_max``.

* Union: let the operands overlap by at least ``0.2 * h``.  In measurements at
  ``h`` 0.1 and 0.2, with and without a ``size_fn``, this recovered the full
  volume; ``0.15 * h`` did not.
* Difference: let the cutter extend past the surface of the first operand by at
  least ``0.5 * h``.  ``0.2 * h`` was not enough in every measurement.

A set operation has no fixed points, so the corners of a ``Box`` operand and
new corners where surfaces cross are not guaranteed to be nodes of the mesh.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


def _vec3(value, name: str) -> np.ndarray:
    # Copy, so a later change to the caller's array does not move the domain.
    arr = np.array(value, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have 3 components, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _positive(value, name: str) -> float:
    arr = np.asarray(value)
    # Kinds i, u and f only: bool, str, None and lists are not a length.
    number = float(arr) if arr.ndim == 0 and arr.dtype.kind in "iuf" else np.nan
    if not (np.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return number


def _as_bbox(lo: np.ndarray, hi: np.ndarray):
    return (tuple(float(v) for v in lo), tuple(float(v) for v in hi))


def _is_empty_bbox(bbox) -> bool:
    lo, hi = bbox
    return bool(np.any(np.less_equal(hi, lo)))


class Domain(ABC):
    """Abstract 3D domain described by a signed distance function."""

    @abstractmethod
    def sdf(self, p: np.ndarray) -> np.ndarray:
        """Signed distance (negative inside) for points ``p`` of shape (n, 3)."""

    @property
    @abstractmethod
    def bbox(self):
        """Bounding box ``((xmin, ymin, zmin), (xmax, ymax, zmax))``.

        A box with max <= min in some coordinate means that the domain is
        empty, for example the intersection of two balls far apart.
        """

    @property
    def volume(self):
        """Analytic volume if known, else ``None``."""
        return None

    def fixed_points(self) -> np.ndarray:
        """Points that must be nodes of the mesh, shape (m, 3).

        Empty by default, and always empty for a set operation.
        """
        return np.empty((0, 3))

    def __or__(self, other: "Domain") -> "Domain":
        if not isinstance(other, Domain):
            return NotImplemented
        return Union(self, other)

    def __and__(self, other: "Domain") -> "Domain":
        if not isinstance(other, Domain):
            return NotImplemented
        return Intersection(self, other)

    def __sub__(self, other: "Domain") -> "Domain":
        if not isinstance(other, Domain):
            return NotImplemented
        return Difference(self, other)


class Box(Domain):
    """Axis-aligned box from ``lo`` to ``hi``."""

    def __init__(self, lo, hi):
        self.lo = _vec3(lo, "lo")
        self.hi = _vec3(hi, "hi")
        if not np.all(self.hi > self.lo):
            raise ValueError("Box requires hi > lo in every coordinate")

    def sdf(self, p):
        p = np.asarray(p, dtype=float)
        center = 0.5 * (self.lo + self.hi)
        half = 0.5 * (self.hi - self.lo)
        q = np.abs(p - center) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    @property
    def bbox(self):
        return _as_bbox(self.lo, self.hi)

    @property
    def volume(self):
        return float(np.prod(self.hi - self.lo))

    def fixed_points(self):
        corners = [[x, y, z] for x in (self.lo[0], self.hi[0])
                   for y in (self.lo[1], self.hi[1])
                   for z in (self.lo[2], self.hi[2])]
        return np.array(corners, dtype=float)


class Sphere(Domain):
    """Ball with the given center and radius."""

    def __init__(self, center, radius):
        self.center = _vec3(center, "center")
        self.radius = _positive(radius, "radius")

    def sdf(self, p):
        return np.linalg.norm(np.asarray(p, dtype=float) - self.center, axis=1) - self.radius

    @property
    def bbox(self):
        return _as_bbox(self.center - self.radius, self.center + self.radius)

    @property
    def volume(self):
        return 4.0 / 3.0 * np.pi * self.radius ** 3


class Cylinder(Domain):
    """Solid cylinder centered at ``center`` with its axis along x, y or z."""

    def __init__(self, center, radius, height, axis: str = "z"):
        self.center = _vec3(center, "center")
        self.radius = _positive(radius, "radius")
        self.height = _positive(height, "height")
        if axis not in ("x", "y", "z"):
            raise ValueError("axis must be 'x', 'y' or 'z'")
        self.axis = axis

    @property
    def _k(self) -> int:
        """Coordinate index of the axis, read each time so ``axis`` can change."""
        return ("x", "y", "z").index(self.axis)

    def sdf(self, p):
        q = np.asarray(p, dtype=float) - self.center
        along = q[:, self._k]
        radial = np.linalg.norm(np.delete(q, self._k, axis=1), axis=1)
        d = np.stack([radial - self.radius, np.abs(along) - 0.5 * self.height], axis=1)
        outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
        inside = np.minimum(np.max(d, axis=1), 0.0)
        return outside + inside

    @property
    def bbox(self):
        half = np.full(3, self.radius)
        half[self._k] = 0.5 * self.height
        return _as_bbox(self.center - half, self.center + half)

    @property
    def volume(self):
        return float(np.pi * self.radius ** 2 * self.height)


class _Binary(Domain):
    def __init__(self, a: Domain, b: Domain):
        self.a, self.b = a, b

    def _operand_sdfs(self, p):
        """Distances of both operands; each gets its own copy of the points.

        An sdf that writes to its input would otherwise move the points that
        the other operand and the caller see.
        """
        return (self.a.sdf(np.array(p, dtype=float)), self.b.sdf(np.array(p, dtype=float)))


class Union(_Binary):
    def sdf(self, p):
        return np.minimum(*self._operand_sdfs(p))

    @property
    def bbox(self):
        a, b = self.a.bbox, self.b.bbox
        # An empty operand adds nothing, and its inverted bbox would stretch
        # the union.  When both are empty the bbox of ``a`` keeps it empty.
        if _is_empty_bbox(b):
            b = a
        elif _is_empty_bbox(a):
            a = b
        (alo, ahi), (blo, bhi) = a, b
        return (tuple(np.minimum(alo, blo).tolist()), tuple(np.maximum(ahi, bhi).tolist()))


class Intersection(_Binary):
    def sdf(self, p):
        return np.maximum(*self._operand_sdfs(p))

    @property
    def bbox(self):
        (alo, ahi), (blo, bhi) = self.a.bbox, self.b.bbox
        return (tuple(np.maximum(alo, blo).tolist()), tuple(np.minimum(ahi, bhi).tolist()))


class Difference(_Binary):
    def sdf(self, p):
        a, b = self._operand_sdfs(p)
        return np.maximum(a, -b)

    @property
    def bbox(self):
        return self.a.bbox


class FunctionDomain(Domain):
    """Domain defined by a user supplied signed distance function and bbox.

    ``sdf`` gets its own copy of the points, shape (n, 3), and must return n
    distances, shape (n,).

    ``sdf`` must be a real distance or steeper: near the surface its value must
    change by at least 1 per unit of length.  If it changes more slowly, the
    mesher leaves out elements at the surface and gives no warning.  Measured
    on a ball, a cube and a drilled ball at coarse ``h_max`` with a true
    distance times 0.7, 0.5 and 0.3, the volume was up to 1.5 %, 15 % and 29 %
    too small.  Factors from 2 to 100 kept it within 1.5 %.
    """

    def __init__(self, sdf: Callable[[np.ndarray], np.ndarray], bbox):
        if not callable(sdf):
            raise TypeError(f"sdf must be callable, got {type(sdf).__name__}")
        try:
            lo, hi = bbox
            lo = np.asarray(lo, dtype=float)
            hi = np.asarray(hi, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("bbox must be ((xmin, ymin, zmin), (xmax, ymax, zmax))")
        if lo.shape != (3,) or hi.shape != (3,) or not (
                np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("bbox must be finite with 3 components per corner")
        if not np.all(hi > lo):
            raise ValueError("bbox is degenerate (needs hi > lo in every coordinate)")
        self._sdf = sdf
        self._bbox = _as_bbox(lo, hi)

    def sdf(self, p):
        # Copy, so an in-place operation in the user function cannot move the
        # caller's points (the mesher passes its own node array).
        pts = np.array(p, dtype=float)
        expected = (len(pts),)
        d = np.asarray(self._sdf(pts), dtype=float)
        # Check here: a set operation would broadcast a wrong shape silently.
        if d.shape != expected:
            raise ValueError("sdf returned an array of the wrong shape "
                             f"{d.shape}, expected {expected}")
        return d

    @property
    def bbox(self):
        return self._bbox
