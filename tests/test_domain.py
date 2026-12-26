import operator

import numpy as np
import pytest
from scipy.spatial import cKDTree

from admesh3d.api import tetrahedralize
from admesh3d.domain import (Box, Cylinder, Domain, FunctionDomain, Sphere)


def test_box_sdf_sign_and_bbox():
    b = Box((0, 0, 0), (1, 2, 3))
    d = b.sdf(np.array([[0.5, 1, 1.5], [2, 1, 1], [1, 2, 3]]))
    assert d[0] < 0 and d[1] > 0 and abs(d[2]) < 1e-12
    assert b.bbox == ((0, 0, 0), (1, 2, 3))
    assert b.volume == pytest.approx(6.0)


def test_box_fixed_points_are_corners():
    fp = Box((0, 0, 0), (1, 1, 1)).fixed_points()
    assert fp.shape == (8, 3)
    assert len({tuple(r) for r in fp}) == 8
    assert Sphere((0, 0, 0), 1).fixed_points().shape == (0, 3)
    assert Cylinder((0, 0, 0), 1, 2).fixed_points().shape == (0, 3)


def test_sphere_and_cylinder():
    s = Sphere((1, 1, 1), 2.0)
    assert s.sdf(np.array([[1, 1, 1]]))[0] == pytest.approx(-2.0)
    assert s.sdf(np.array([[3, 1, 1]]))[0] == pytest.approx(0.0)
    assert s.volume == pytest.approx(4 / 3 * np.pi * 8)
    c = Cylinder((0, 0, 0), 1.0, 2.0)
    assert c.sdf(np.array([[0, 0, 0]]))[0] < 0
    assert c.sdf(np.array([[0, 0, 1.5]]))[0] > 0
    assert c.sdf(np.array([[2, 0, 0]]))[0] > 0
    assert c.volume == pytest.approx(2 * np.pi)
    assert c.bbox == ((-1, -1, -1), (1, 1, 1))
    cx = Cylinder((0, 0, 0), 1.0, 4.0, axis="x")
    assert cx.bbox == ((-2, -1, -1), (2, 1, 1))


def test_set_operations():
    a = Sphere((0, 0, 0), 1.0)
    b = Sphere((1, 0, 0), 1.0)
    p = np.array([[-0.9, 0, 0], [0.5, 0, 0], [1.9, 0, 0], [5, 0, 0]])
    assert ((a | b).sdf(p) < 0).tolist() == [True, True, True, False]
    assert ((a & b).sdf(p) < 0).tolist() == [False, True, False, False]
    assert ((a - b).sdf(p) < 0).tolist() == [True, False, False, False]
    assert (a | b).bbox == ((-1, -1, -1), (2, 1, 1))
    assert (a & b).bbox == ((0, -1, -1), (1, 1, 1))
    assert (a - b).bbox == a.bbox
    assert (a - b).fixed_points().shape == (0, 3)


def test_function_domain():
    d = FunctionDomain(lambda p: np.linalg.norm(p, axis=1) - 1,
                       ((-1, -1, -1), (1, 1, 1)))
    assert d.sdf(np.zeros((1, 3)))[0] == pytest.approx(-1)
    assert d.volume is None


BALL_BBOX = ((-1, -1, -1), (1, 1, 1))


def test_function_domain_sdf_cannot_modify_the_points():
    def in_place(p):
        p -= 0.25
        return np.linalg.norm(p, axis=1) - 0.5

    p = np.array([[0.25, 0.25, 0.25], [1.25, 0.25, 0.25]])
    before = p.copy()
    d = FunctionDomain(in_place, BALL_BBOX)
    assert d.sdf(p).tolist() == [-0.5, 0.5]
    assert (d | Sphere((9, 9, 9), 1)).sdf(p).tolist() == [-0.5, 0.5]
    assert np.array_equal(p, before)


def test_function_domain_in_place_sdf_meshes_like_a_pure_one():
    scale = np.array([1, 1, 0.9])

    def in_place(p):
        p /= scale
        return (np.linalg.norm(p, axis=1) - 1) * 0.9

    def pure(p):
        return (np.linalg.norm(p / scale, axis=1) - 1) * 0.9

    bbox = ((-1, -1, -0.9), (1, 1, 0.9))
    a, b = (tetrahedralize(FunctionDomain(f, bbox), h_max=0.4, max_iter=50)
            for f in (in_place, pure))
    assert np.array_equal(a.nodes, b.nodes)
    assert np.array_equal(a.elements, b.elements)


@pytest.mark.parametrize("bbox", [
    ((1, 1, 1), (-1, -1, -1)), ((-1, -1, 1), (1, 1, -1)), ((0, 0, 0), (1, 1, 0)),
])
def test_function_domain_rejects_bbox_without_volume(bbox):
    with pytest.raises(ValueError, match="bbox is degenerate"):
        FunctionDomain(lambda p: np.linalg.norm(p, axis=1) - 1, bbox)


@pytest.mark.parametrize("sdf", [
    lambda p: float(np.linalg.norm(p) - 1),
    lambda p: np.linalg.norm(p, axis=1, keepdims=True) - 1,
    lambda p: np.zeros(len(p) + 1),
    lambda p: None,
], ids=["scalar", "column", "too long", "none"])
def test_function_domain_rejects_wrong_sdf_shape(sdf):
    d = FunctionDomain(sdf, BALL_BBOX)
    p = np.zeros((4, 3))
    ball = Sphere((0, 0, 0), 1)
    for combined in (d, d | ball, ball & d, ball - d):
        with pytest.raises(ValueError, match="wrong shape"):
            combined.sdf(p)


def test_function_domain_rejects_non_callable_sdf():
    with pytest.raises(TypeError, match="sdf must be callable"):
        FunctionDomain(5, BALL_BBOX)


def test_validation():
    with pytest.raises(ValueError, match="radius"):
        Sphere((0, 0, 0), 0)
    with pytest.raises(ValueError, match="radius"):
        Cylinder((0, 0, 0), -1, 1)
    with pytest.raises(ValueError, match="height"):
        Cylinder((0, 0, 0), 1, 0)
    with pytest.raises(ValueError, match="hi"):
        Box((0, 0, 0), (1, 0, 1))
    with pytest.raises(ValueError, match="finite"):
        Box((0, 0, 0), (1, np.inf, 1))
    with pytest.raises(ValueError, match="bbox"):
        FunctionDomain(lambda p: p[:, 0], ((0, 0, 0), (np.inf, 1, 1)))
    with pytest.raises(ValueError, match="axis"):
        Cylinder((0, 0, 0), 1, 1, axis="w")


def test_primitives_do_not_share_the_callers_arrays():
    lo, hi, center = np.zeros(3), np.ones(3), np.zeros(3)
    box, ball, cyl = Box(lo, hi), Sphere(center, 1), Cylinder(center, 1, 2)
    lo += 5
    hi += 7
    center += 9
    assert box.bbox == ((0, 0, 0), (1, 1, 1))
    assert box.volume == 1.0
    assert ball.bbox == cyl.bbox == ((-1, -1, -1), (1, 1, 1))


@pytest.mark.parametrize("bad", [
    True, np.True_, "1", None, [1.0], np.array([1.0]), np.array([1.0, 2.0]), 1 + 0j,
    0, -1, np.nan, np.inf,
], ids=repr)
def test_radius_and_height_must_be_positive_numbers(bad):
    with pytest.raises(ValueError, match="radius must be finite and > 0"):
        Sphere((0, 0, 0), bad)
    with pytest.raises(ValueError, match="radius must be finite and > 0"):
        Cylinder((0, 0, 0), bad, 1)
    with pytest.raises(ValueError, match="height must be finite and > 0"):
        Cylinder((0, 0, 0), 1, bad)


@pytest.mark.parametrize("good", [
    2, 2.0, np.int32(2), np.uint8(2), np.float32(2), np.float64(2), np.array(2), np.array(2.0),
], ids=lambda v: type(v).__name__)
def test_radius_and_height_accept_numpy_scalars(good):
    c = Cylinder((0, 0, 0), good, good)
    assert (Sphere((0, 0, 0), good).radius, c.radius, c.height) == (2.0, 2.0, 2.0)
    assert type(c.radius) is type(c.height) is float


def test_cylinder_follows_a_changed_axis():
    c = Cylinder((0, 0, 0), 1.0, 4.0)
    c.axis = "x"
    assert c.bbox == ((-2, -1, -1), (2, 1, 1))
    assert c.sdf(np.array([[1.5, 0, 0], [0, 0, 1.5]])).tolist() == [-0.5, 0.5]


SOLID = Box((-1, -1, -1), (1, 1, 1))
EMPTY_X = Sphere((0, 0, 0), 1) & Sphere((5, 0, 0), 1)
EMPTY_X_FAR = Sphere((8, 0, 0), 1) & Sphere((13, 0, 0), 1)
EMPTY_Y = Sphere((0, 0, 0), 1) & Sphere((0, 5, 0), 1)
EMPTY_TOUCHING = Box((0, 0, 0), (1, 1, 1)) & Box((1, 0, 0), (2, 1, 1))


@pytest.mark.parametrize("empty", [
    EMPTY_X, EMPTY_TOUCHING, EMPTY_X | EMPTY_X_FAR, EMPTY_X | EMPTY_Y, EMPTY_Y - SOLID,
], ids=["disjoint", "touching", "union, same axis", "union, two axes", "difference"])
def test_union_bbox_ignores_an_empty_operand(empty):
    small = Box((-100, 0, 0), (-99, 1, 1))
    assert (empty | small).bbox == (small | empty).bbox == small.bbox
    assert (empty | small | empty | SOLID).bbox == ((-100, -1, -1), (1, 1, 1))
    assert (small - empty).bbox == small.bbox


@pytest.mark.parametrize("empty", [
    EMPTY_X | EMPTY_X_FAR, EMPTY_X_FAR | EMPTY_X, EMPTY_X | EMPTY_Y, EMPTY_X | EMPTY_TOUCHING,
    EMPTY_X & SOLID, SOLID & EMPTY_X, EMPTY_X & EMPTY_Y, EMPTY_X - SOLID, EMPTY_X - EMPTY_X,
    (EMPTY_X | EMPTY_Y) & SOLID, (EMPTY_X | EMPTY_X_FAR) | (EMPTY_Y - SOLID),
], ids=["a|b", "b|a", "two axes", "touching", "empty & solid", "solid & empty", "empty & empty",
        "empty - solid", "empty - empty", "nested &", "nested |"])
def test_operations_on_empty_domains_stay_empty(empty):
    lo, hi = np.array(empty.bbox)
    assert np.any(hi <= lo)
    with pytest.raises(ValueError, match="degenerate"):
        tetrahedralize(empty, h_max=0.5)


def test_union_with_an_empty_operand_meshes_like_the_solid_alone():
    ball = Sphere((-100, 0, 0), 1)
    a, b = (tetrahedralize(d, h_max=0.4, max_iter=50) for d in (EMPTY_X | ball, ball))
    assert np.array_equal(a.nodes, b.nodes)
    assert np.array_equal(a.elements, b.elements)


@pytest.mark.parametrize("other", [3, None, "x", np.zeros(2), Sphere], ids=repr)
def test_set_operations_reject_other_types(other):
    for op in (operator.or_, operator.and_, operator.sub):
        with pytest.raises(TypeError, match="unsupported operand"):
            op(SOLID, other)
        with pytest.raises(TypeError):
            op(other, SOLID)


# ------------------------------------------- sdf values against independent oracles

def _box_surface(b, n=81):
    """Grid on the six faces, and the largest distance from a face point to the grid."""
    axes = [np.linspace(b.lo[k], b.hi[k], n) for k in range(3)]
    faces = []
    for k in range(3):
        ends = [axes[i] if i != k else np.array([b.lo[k], b.hi[k]]) for i in range(3)]
        faces.append(np.stack(np.meshgrid(*ends), axis=-1).reshape(-1, 3))
    return np.vstack(faces), 0.5 * np.linalg.norm((b.hi - b.lo) / (n - 1))


def _cylinder_surface(c, n=81):
    """Grid on the side and both caps, rims included, and its covering distance."""
    angle = np.linspace(0, 2 * np.pi, 4 * n, endpoint=False)
    along = np.linspace(-0.5 * c.height, 0.5 * c.height, n)
    r = np.linspace(0, c.radius, n)
    side = [g.ravel() for g in np.meshgrid(angle, along, [c.radius])]
    caps = [g.ravel() for g in np.meshgrid(angle, [along[0], along[-1]], r)]
    t, h, r = (np.concatenate(pair) for pair in zip(side, caps))
    u, v = r * np.cos(t), r * np.sin(t)
    columns = {"x": (h, u, v), "y": (u, h, v), "z": (u, v, h)}[c.axis]
    steps = (c.radius * 2 * np.pi / (4 * n), max(c.height, c.radius) / (n - 1))
    return np.stack(columns, axis=1) + c.center, 0.5 * np.linalg.norm(steps)


def _sphere_surface(s, n=101):
    """Latitude-longitude grid and its covering distance."""
    polar, angle = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n))
    unit = np.stack([np.sin(polar) * np.cos(angle), np.sin(polar) * np.sin(angle),
                     np.cos(polar)], axis=-1).reshape(-1, 3)
    return s.center + s.radius * unit, 0.5 * np.sqrt(2) * s.radius * np.pi / (n - 1)


PRIMITIVES = [
    (Box((-1, 0, 2), (0.5, 3, 2.4)), _box_surface),
    (Sphere((1, -2, 3), 0.7), _sphere_surface),
    (Cylinder((1, 2, -1), 0.6, 1.7, axis="x"), _cylinder_surface),
    (Cylinder((1, 2, -1), 0.6, 1.7, axis="y"), _cylinder_surface),
    (Cylinder((1, 2, -1), 0.6, 1.7, axis="z"), _cylinder_surface),
    (Cylinder((0, 0, 0), 2.0, 0.2, axis="y"), _cylinder_surface),
]
PRIMITIVE_IDS = ["box", "sphere", "cylinder x", "cylinder y", "cylinder z", "disc y"]


def _points_around(domain, n, seed):
    """Half of the points in the bbox, half in a box 2.2 times as large."""
    lo, hi = np.array(domain.bbox)
    rng, margin = np.random.default_rng(seed), 0.6 * (hi - lo)
    return np.vstack([rng.uniform(lo, hi, (n // 2, 3)),
                      rng.uniform(lo - margin, hi + margin, (n // 2, 3))])


def _is_inside(domain, p):
    """Membership from the definition of each solid, without its sdf."""
    if isinstance(domain, Box):
        return np.all((p > domain.lo) & (p < domain.hi), axis=1)
    q = p - domain.center
    if isinstance(domain, Sphere):
        return np.sum(q ** 2, axis=1) < domain.radius ** 2
    k = "xyz".index(domain.axis)
    i, j = (m for m in range(3) if m != k)
    return ((q[:, i] ** 2 + q[:, j] ** 2 < domain.radius ** 2)
            & (np.abs(q[:, k]) < 0.5 * domain.height))


@pytest.mark.parametrize("domain,surface", PRIMITIVES, ids=PRIMITIVE_IDS)
def test_primitive_sdf_matches_brute_force_distance(domain, surface):
    samples, cover = surface(domain)
    assert np.abs(domain.sdf(samples)).max() < 1e-12
    p = _points_around(domain, 4000, seed=1)
    d = domain.sdf(p)
    inside = _is_inside(domain, p)
    assert inside.sum() > 1000 and (~inside).sum() > 1000
    assert np.array_equal(d < 0, inside)
    # The nearest sample is never closer than the surface, and at most `cover` farther.
    excess = cKDTree(samples).query(p)[0] - np.abs(d)
    assert excess.min() > -1e-12
    assert excess.max() < cover


def test_box_sdf_at_faces_edges_and_corners():
    b = Box((0, 0, 0), (1, 2, 3))
    expected = {
        (0.5, 1, 3.5): 0.5, (1.3, 2.4, 1): 0.5, (-0.3, 1, -0.4): 0.5,
        (1.2, 2.3, 3.6): 0.7, (-0.2, -0.3, -0.6): 0.7,
        (0.5, 1, 1.5): -0.5, (0.9, 1.8, 2.7): -0.1, (0.5, 0.2, 1.5): -0.2,
        (1, 2, 3): 0, (1, 2, 1): 0, (0, 1, 1): 0,
    }
    assert b.sdf(list(expected)) == pytest.approx(list(expected.values()), abs=1e-14)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_cylinder_sdf_at_side_cap_and_rim(axis):
    c = Cylinder((0, 0, 0), 1.0, 4.0, axis=axis)
    # (distance along the axis, distance from the axis): expected sdf
    expected = {
        (0, 1.5): 0.5, (2.5, 0): 0.5, (2.4, 1.3): 0.5, (-2.4, 1.3): 0.5,
        (0, 0): -1.0, (0, 0.75): -0.25, (1.75, 0): -0.25, (1.9, 0.8): -0.1,
        (2, 1): 0, (2, 0.5): 0, (1, 1): 0,
    }
    k = "xyz".index(axis)
    for direction in (0.0, 1.0, 4.0):
        p = np.empty((len(expected), 3))
        along, radial = np.array(list(expected)).T
        p[:, k] = along
        p[:, (k + 1) % 3] = radial * np.cos(direction)
        p[:, (k + 2) % 3] = radial * np.sin(direction)
        assert c.sdf(p) == pytest.approx(list(expected.values()), abs=1e-14)


def _off_medial_axis(domain, p, tol):
    """True where the nearest surface point is unique by a margin ``tol``."""
    if isinstance(domain, Sphere):
        return np.linalg.norm(p - domain.center, axis=1) > tol
    if isinstance(domain, Box):
        depth = np.sort(np.hstack([p - domain.lo, domain.hi - p]), axis=1)
        return ~_is_inside(domain, p) | (depth[:, 1] - depth[:, 0] > tol)
    q = p - domain.center
    k = "xyz".index(domain.axis)
    radial = np.hypot(*(q[:, i] for i in range(3) if i != k))
    side, cap = domain.radius - radial, 0.5 * domain.height - np.abs(q[:, k])
    return ~_is_inside(domain, p) | (
        (np.abs(side - cap) > tol) & ((radial > tol) | (cap < side))
        & ((np.abs(q[:, k]) > tol) | (side < cap)))


@pytest.mark.parametrize("domain", [d for d, _ in PRIMITIVES], ids=PRIMITIVE_IDS)
def test_primitive_sdf_gradient_has_unit_length(domain):
    p = _points_around(domain, 4000, seed=2)
    keep = _off_medial_axis(domain, p, tol=0.01)
    assert keep.mean() > 0.9
    p, step = p[keep], 1e-6
    grad = [(domain.sdf(p + e) - domain.sdf(p - e)) / (2 * step) for e in step * np.eye(3)]
    assert np.linalg.norm(grad, axis=0) == pytest.approx(1.0, abs=1e-4)


def _random_tree(rng, p, depth):
    """Random nested set operation, its membership at ``p`` and the operators used."""
    if depth == 0:
        c, kind = rng.uniform(-1, 1, 3), rng.integers(3)
        if kind == 0:
            d = Box(c - rng.uniform(0.3, 1, 3), c + rng.uniform(0.3, 1, 3))
        elif kind == 1:
            d = Sphere(c, rng.uniform(0.4, 1.2))
        else:
            d = Cylinder(c, rng.uniform(0.3, 1), rng.uniform(0.4, 2), axis="xyz"[rng.integers(3)])
        return d, _is_inside(d, p), set()
    a, in_a, ops_a = _random_tree(rng, p, depth - 1)
    b, in_b, ops_b = _random_tree(rng, p, rng.integers(depth))
    op = "|&-"[rng.integers(3)]
    d, inside = {"|": (a | b, in_a | in_b), "&": (a & b, in_a & in_b),
                 "-": (a - b, in_a & ~in_b)}[op]
    return d, inside, ops_a | ops_b | {op}


def test_nested_set_operations_match_boolean_membership():
    rng = np.random.default_rng(3)
    p = rng.uniform(-2.5, 2.5, (4000, 3))
    solids, mixed = 0, 0
    for i in range(200):
        d, inside, ops = _random_tree(rng, p, depth=1 + i % 4)
        assert np.array_equal(d.sdf(p) < 0, inside), f"tree {i}"
        if inside.any():
            lo, hi = np.array(d.bbox)
            assert np.all((p[inside] >= lo) & (p[inside] <= hi)), f"bbox of tree {i}"
            solids += 1
            mixed += len(ops) == 3
    assert solids > 100 and mixed > 20


@pytest.mark.parametrize("domain", [
    SOLID, Sphere((0, 0, 0), 1), Cylinder((0, 0, 0), 1, 2, axis="x"),
    FunctionDomain(lambda p: np.linalg.norm(p, axis=1) - 1, BALL_BBOX),
    SOLID | Sphere((1, 0, 0), 1), SOLID & Sphere((0, 0, 0), 1), SOLID - Sphere((5, 0, 0), 1),
], ids=["box", "sphere", "cylinder", "function", "union", "intersection", "difference"])
def test_sdf_accepts_a_list_and_an_empty_array(domain):
    d = domain.sdf([[0, 0, 0], [0, 3, 0]])
    assert isinstance(d, np.ndarray)
    assert d == pytest.approx([-1, 2])
    assert domain.sdf(np.empty((0, 3))).shape == (0,)


def test_overlapping_operands_recover_the_full_volume():
    """The two workarounds in the module docstring for surfaces that coincide."""
    h = 0.2
    halves = Box((0, 0, 0), (0.5 + 0.25 * h, 1, 1)) | Box((0.5, 0, 0), (1, 1, 1))
    assert tetrahedralize(halves, h_max=h).volumes.sum() == pytest.approx(1.0, rel=2e-3)
    past = 0.5 * h
    cut = Box((0, 0, 0), (1, 1, 1)) - Box((0.5, -past, -past), (1 + past, 1 + past, 1 + past))
    assert tetrahedralize(cut, h_max=h).volumes.sum() == pytest.approx(0.5, rel=1e-2)


class _InPlaceBall(Domain):
    """Unit ball at (5, 5, 5) whose sdf overwrites the points it is given."""
    bbox = ((4.0, 4.0, 4.0), (6.0, 6.0, 6.0))

    def sdf(self, p):
        p -= 5.0
        return np.linalg.norm(p, axis=1) - 1.0


@pytest.mark.parametrize("combine", [lambda a, b: a | b, lambda a, b: a & b, lambda a, b: a - b],
                         ids=["union", "intersection", "difference"])
def test_operand_that_writes_to_the_points_does_not_disturb_the_other(combine):
    ball, other = Sphere((5, 5, 5), 1.0), Sphere((5.8, 5, 5), 1.0)
    points = np.random.default_rng(0).uniform(4, 7, size=(200, 3))
    before = points.copy()
    for first, second, expected in ((_InPlaceBall(), other, combine(ball, other)),
                                    (other, _InPlaceBall(), combine(other, ball))):
        np.testing.assert_allclose(combine(first, second).sdf(points), expected.sdf(before))
        assert np.array_equal(points, before)
