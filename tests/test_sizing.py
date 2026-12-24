import numpy as np
import pytest

from admesh3d import Box, Cylinder, FunctionDomain, Sphere, sizing, tetrahedralize
from admesh3d.distmesh3d import boundary_faces
from admesh3d.sizing import _max_curvature, curvature_size

RADII = np.array([1.0, 0.5, 0.35])


def _ellipsoid(scale=1.0):
    def sdf(p):
        k0 = np.linalg.norm(p / RADII, axis=1)
        k1 = np.maximum(np.linalg.norm(p / RADII ** 2, axis=1), 1e-12)
        return scale * np.where(k0 > 1e-9, k0 * (k0 - 1.0) / k1, -RADII.min())
    return FunctionDomain(sdf, (tuple(-RADII), tuple(RADII)))


def _ellipsoid_points(n):
    v = np.random.default_rng(0).normal(size=(n, 3))
    return v / np.linalg.norm(v / RADII, axis=1)[:, None]


def _ellipsoid_curvature(p):
    """Larger principal curvature from the closed forms of mean and Gauss curvature."""
    support = 1.0 / np.linalg.norm(p / RADII ** 2, axis=1)
    volume2 = np.prod(RADII) ** 2
    gauss = support ** 4 / volume2
    mean = (np.sum(RADII ** 2) - np.sum(p ** 2, axis=1)) * support ** 3 / (2 * volume2)
    return mean + np.sqrt(np.maximum(mean ** 2 - gauss, 0.0))


def _surface_edges(m):
    f = boundary_faces(m.elements)
    e = np.unique(np.sort(f[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1), axis=0)
    a, b = m.nodes[e[:, 0]], m.nodes[e[:, 1]]
    return np.linalg.norm(a - b, axis=1), 0.5 * (a + b)


@pytest.mark.parametrize("scale", [1.0, 0.01, 50.0])
def test_curvature_matches_the_exact_ellipsoid(scale):
    p = _ellipsoid_points(2000)
    found = _max_curvature(_ellipsoid(scale), p, 0.03)
    np.testing.assert_allclose(found, _ellipsoid_curvature(p), rtol=0.06)


@pytest.mark.parametrize("offset", [(0.0, 0.0, 0.0), (5e5, 4e6, 0.0)])
def test_curvature_of_primitives(offset):
    c = np.array(offset)
    # Off the axes of the ball, on the side and on the flat end of the cylinder.
    ball, side, end = np.array([0.48, 0.6, 0.64]), np.array([0.3, 0.4, 0.1]), np.array([0.1, 0, 1])
    step = 0.02
    assert _max_curvature(Sphere(c, 1.0), (c + ball)[None], step) == pytest.approx(1.0, rel=0.01)
    tube = Cylinder(c, 0.5, 2.0)
    assert _max_curvature(tube, (c + side)[None], step) == pytest.approx(2.0, rel=0.01)
    assert _max_curvature(tube, (c + end)[None], step) == pytest.approx(0.0, abs=1e-4)


def test_size_is_the_scaled_radius_of_curvature():
    # The tip of the ellipsoid has the radius 0.35 ** 2 / 1; no smaller one is near.
    fn = curvature_size(_ellipsoid(), 0.02, 0.02, 0.3, curvature_scale=0.4, grading=0.2)
    assert fn(np.array([[1.0, 0.0, 0.0]])) == pytest.approx(0.4 * 0.35 ** 2, rel=0.12)


def test_size_respects_limits_and_grading():
    h_min, h_max, grading = 0.04, 0.25, 0.2
    fn = curvature_size(_ellipsoid(), h_min, h_min, h_max, 0.3, grading)
    p = np.random.default_rng(1).uniform(-RADII, RADII, size=(3000, 3))
    h = fn(p)
    assert h.min() >= h_min and h.max() <= h_max
    dist = np.linalg.norm(p[:, None] - p[None], axis=2)
    # The size is linear between grid points, so allow one grid cell.
    assert np.all(np.abs(h[:, None] - h[None]) <= grading * (dist + np.sqrt(3) * h_min) + 1e-12)
    assert np.ptp(h) > 0.05


def test_sharp_edge_gets_h_min_and_flat_face_does_not():
    fn = curvature_size(Box((0, 0, 0), (1, 1, 1)), 0.05, 0.05, 0.4, 0.3, 0.2)
    edge, corner, face = fn(np.array([[0.5, 0, 0], [1, 1, 1], [0.5, 0.5, 0]]))
    assert edge < 0.06 and corner < 0.06
    # 0.5 away from the nearest edge, with one grid cell of tolerance.
    assert face == pytest.approx(0.05 + 0.2 * 0.5, abs=0.2 * 0.05 * np.sqrt(3))


def test_coarse_grid_for_a_tiny_h_min(monkeypatch):
    monkeypatch.setattr(sizing, "MAX_GRID_POINTS", 30_000)
    fn = curvature_size(Sphere((0, 0, 0), 1.0), 1e-4, 1e-4, 0.5, 0.3, 0.2)
    assert fn(np.array([[0.0, 0.0, 1.0]])) == pytest.approx(0.3, rel=0.15)


def test_mesh_edges_follow_the_curvature():
    h_min, h_max, scale = 0.05, 0.25, 0.4
    m = tetrahedralize(_ellipsoid(), h_min=h_min, h_max=h_max, curvature_scale=scale)
    length, mid = _surface_edges(m)
    assert np.all(m.volumes > 0)
    tip = np.abs(mid[:, 0]) > 0.9
    side = np.linalg.norm(mid[:, :2], axis=1) < 0.25
    assert tip.sum() > 20 and side.sum() > 20
    assert np.median(length[tip]) < 0.5 * np.median(length[side])
    want = curvature_size(_ellipsoid(), h_min, h_min, h_max, scale, 0.2)(mid)
    for part in (tip, side):
        assert np.median(length[part] / want[part]) == pytest.approx(1.0, abs=0.25)


def test_smaller_of_size_fn_and_curvature_counts():
    def mesh(**kw):
        return tetrahedralize(Sphere((0, 0, 0), 1.0), h_min=0.2, h_max=0.5, curvature_scale=0.25, **kw)

    only = mesh()
    coarse = mesh(size_fn=lambda p: np.full(len(p), 0.5))
    fine = mesh(size_fn=lambda p: np.full(len(p), 0.2))
    np.testing.assert_array_equal(coarse.nodes, only.nodes)
    assert fine.n_nodes > only.n_nodes


def _same(a, b):
    return np.array_equal(a.nodes, b.nodes) and np.array_equal(a.elements, b.elements)


def test_curvature_counts_by_default_only_with_a_range_of_sizes():
    def mesh(**kw):
        return tetrahedralize(Sphere((0, 0, 0), 0.6), **kw)

    one_size = mesh(h_max=0.3)
    graded = mesh(h_min=0.15, h_max=0.3)
    assert _same(graded, mesh(h_min=0.15, h_max=0.3, curvature_scale=0.3))
    assert graded.n_nodes > 1.5 * one_size.n_nodes
    assert _same(one_size, mesh(h_min=0.15, h_max=0.3, curvature_scale=None))
    assert _same(one_size, mesh(h_min=0.3, h_max=0.3))


def test_size_fn_alone_is_not_changed_by_the_curvature():
    kw = {"h_min": 0.15, "h_max": 0.3, "size_fn": lambda p: np.full(len(p), 0.3)}
    ball = Sphere((0, 0, 0), 0.6)
    assert _same(tetrahedralize(ball, **kw), tetrahedralize(ball, curvature_scale=None, **kw))


def test_curvature_scale_needs_h_min():
    with pytest.raises(ValueError, match="curvature_scale needs h_min"):
        tetrahedralize(Sphere((0, 0, 0), 1.0), h_max=0.3, curvature_scale=0.3)


@pytest.mark.parametrize("name", ["curvature_scale", "grading"])
@pytest.mark.parametrize("bad", ["0.3", "Auto", True, 0, -1, np.nan, np.inf])
def test_bad_curvature_arguments(name, bad):
    kw = {"curvature_scale": 0.3, name: bad}
    with pytest.raises(ValueError, match=f"{name} must be a finite number > 0"):
        tetrahedralize(Sphere((0, 0, 0), 1.0), h_min=0.1, h_max=0.3, **kw)


def test_node_limit_counts_the_refined_elements():
    with pytest.raises(ValueError, match="increase h_min, curvature_scale or max_nodes"):
        tetrahedralize(Sphere((0, 0, 0), 1.0), h_min=0.05, h_max=0.5, curvature_scale=0.05,
                       max_nodes=1000)


def test_sdf_must_be_finite_next_to_the_surface():
    ball = Sphere((0, 0, 0), 1.0)
    cut = FunctionDomain(lambda p: np.where(np.any(np.abs(p) > 1, axis=1), np.nan, ball.sdf(p)),
                         ball.bbox)
    with pytest.raises(ValueError, match="need a finite sdf.*curvature_scale=None"):
        tetrahedralize(cut, h_min=0.1, h_max=0.3, curvature_scale=0.3)
