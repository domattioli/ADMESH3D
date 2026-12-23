import operator

import numpy as np
import pytest

from admesh3d.api import tetrahedralize
from admesh3d.domain import (Box, Cylinder, FunctionDomain, Sphere)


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
