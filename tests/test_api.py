import re
import warnings
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import admesh3d as am
from admesh3d import Box, Domain, FunctionDomain, Mesh, Sphere, tetrahedralize
from admesh3d.api import estimate_nodes, _sample_grid

U = Box((0, 0, 0), (1, 1, 1))


@pytest.mark.parametrize("kw,msg", [
    (dict(h_max=0), "h_max"), (dict(h_max=-1), "h_max"),
    (dict(h_max=float("nan")), "h_max"), (dict(h_max=float("inf")), "h_max"),
    (dict(h_max=0.1, h_min=0), "h_min"), (dict(h_max=0.1, h_min=0.2), "h_min"),
    (dict(h_max=0.1, max_iter=0), "max_iter"),
    (dict(h_max=0.1, ttol=0), "ttol"), (dict(h_max=0.1, dptol=-1), "dptol"),
])
def test_bad_scalars(kw, msg):
    with pytest.raises(ValueError, match=msg):
        tetrahedralize(U, **kw)


NOT_A_SIZE = [None, "0.3", True, np.True_, 1j, [0.3], 0, -1, np.nan, np.inf, 10 ** 400]
NOT_AN_INTEGER = [None, "3", True, np.True_, 1.5, 2.0, np.float64(2), np.nan, np.inf, [1], -1]


@pytest.mark.parametrize("name,bad", [
    ("h_max", NOT_A_SIZE), ("h_min", NOT_A_SIZE[1:]),      # h_min=None is the default
    ("ttol", NOT_A_SIZE), ("dptol", NOT_A_SIZE),
    ("max_iter", [*NOT_AN_INTEGER, 0]), ("max_nodes", [*NOT_AN_INTEGER, 0]),
    ("callback_every", [*NOT_AN_INTEGER, 0]), ("seed", NOT_AN_INTEGER),
], ids=lambda v: v if isinstance(v, str) else "")
def test_error_names_the_argument_and_its_value(name, bad):
    for value in bad:
        with pytest.raises(ValueError) as err:
            tetrahedralize(U, **{"h_max": 0.3, name: value})
        assert str(err.value).startswith(f"{name} must be a")
        assert str(err.value).endswith(f"got {value!r}")


@pytest.mark.parametrize("name", ["size_fn", "callback"])
def test_functions_must_be_callable(name):
    with pytest.raises(TypeError, match=f"{name} must be callable, got float"):
        tetrahedralize(U, h_min=0.3, h_max=0.3, **{name: 0.2})


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_numpy_scalars_and_fractions_are_accepted():
    plain = {"h_max": 0.25, "h_min": 0.125, "ttol": 0.125, "dptol": 0.0625, "max_iter": 20,
             "max_nodes": 5000, "seed": 3, "callback_every": 5}
    want = tetrahedralize(U, size_fn=_uniform(0.25), **plain)
    for real in (np.float16, np.float32, np.float64, np.longdouble, Fraction):
        for integer in (np.int16, np.int64, np.uint16):
            kw = {k: (real if isinstance(v, float) else integer)(v) for k, v in plain.items()}
            assert _same_mesh(tetrahedralize(U, size_fn=_uniform(0.25), **kw), want)
    square = am.extrude(nodes=SQUARE, triangles=SQUARE_TRIS, depth=np.float32(2),
                        layers=np.int16(3))
    assert square.n_elements == 6 and square.volumes.sum() == pytest.approx(2.0)


@pytest.mark.parametrize("fn", [
    lambda p: np.full(len(p), np.nan), lambda p: np.full(len(p), -1.0),
    lambda p: np.ones(len(p) + 1), lambda p: np.ones((len(p), 2)),
])
def test_bad_size_fn(fn):
    with pytest.raises(ValueError, match="size_fn"):
        tetrahedralize(U, h_min=0.1, h_max=0.2, size_fn=fn)


def test_bad_domains():
    box = ((-1, -1, -1), (1, 1, 1))
    with pytest.raises(ValueError, match="no interior"):
        tetrahedralize(FunctionDomain(lambda p: np.ones(len(p)), box), h_max=0.3)
    with pytest.raises(ValueError, match="non-finite"):
        tetrahedralize(FunctionDomain(lambda p: np.full(len(p), np.nan), box), h_max=0.3)
    with pytest.raises(ValueError, match="non-finite"):
        tetrahedralize(FunctionDomain(lambda p: np.full(len(p), -np.inf), box), h_max=0.3)
    with pytest.raises(ValueError, match="degenerate"):
        tetrahedralize(FunctionDomain(lambda p: -np.ones(len(p)),
                                      ((0, 0, 0), (1, 1, 0))), h_max=0.3)
    with pytest.raises(ValueError, match="bbox"):
        FunctionDomain(lambda p: -np.ones(len(p)), ((0, 0, 0), (1, 1, np.nan)))


def _nan_where(mask, sdf, value=np.nan):
    return lambda p: np.where(mask(p), value, sdf(p))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_sdf_not_finite_outside_bbox_is_rejected(value):
    # The sample grid stays inside the bbox, seeds and nodes do not.
    cube = Box((-1, -1, -1), (1, 1, 1))
    sdf = _nan_where(lambda p: np.any(np.abs(p) > 1, axis=1), cube.sdf, value)
    with pytest.raises(ValueError, match="non-finite.*a little outside"):
        tetrahedralize(FunctionDomain(sdf, cube.bbox), h_max=0.5)


def test_sdf_not_finite_between_sample_points_is_rejected():
    ball = Sphere((0, 0, 0), 1.0)
    sdf = _nan_where(lambda p: np.abs(p[:, 0] - 0.03) < 0.02, ball.sdf)
    with pytest.raises(ValueError, match="non-finite"):
        tetrahedralize(FunctionDomain(sdf, ball.bbox), h_max=0.4)


class _CustomBall(Domain):
    """Unit ball around (5, 5, 5) whose sdf can write to its input."""

    bbox = ((4.0, 4.0, 4.0), (6.0, 6.0, 6.0))

    def __init__(self, in_place):
        self.in_place = in_place

    def sdf(self, p):
        if self.in_place:
            p -= 5.0
        else:
            p = p - 5.0
        return np.linalg.norm(p, axis=1) - 1.0


def _same_mesh(a, b):
    return np.array_equal(a.nodes, b.nodes) and np.array_equal(a.elements, b.elements)


@pytest.mark.parametrize("wrap", [
    lambda ball: ball, lambda ball: FunctionDomain(ball.sdf, ball.bbox),
])
def test_sdf_that_writes_to_its_input_gives_the_same_mesh(wrap):
    want = tetrahedralize(wrap(_CustomBall(in_place=False)), h_max=0.4)
    assert _same_mesh(tetrahedralize(wrap(_CustomBall(in_place=True)), h_max=0.4), want)


def test_size_fn_that_writes_to_its_input_gives_the_same_mesh():
    def in_place(p):
        p -= 0.5
        return 0.15 + 0.2 * np.linalg.norm(p, axis=1)

    kw = {"h_min": 0.15, "h_max": 0.3}
    want = tetrahedralize(U, size_fn=lambda p: in_place(p.copy()), **kw)
    assert _same_mesh(tetrahedralize(U, size_fn=in_place, **kw), want)


def test_size_fn_without_h_min_warns_and_changes_nothing():
    fn = lambda p: np.where(p[:, 0] < 0.5, 0.1, 0.25)
    with pytest.warns(UserWarning, match="no effect without h_min"):
        m = tetrahedralize(U, h_max=0.25, size_fn=fn)
    assert _same_mesh(m, tetrahedralize(U, h_max=0.25))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tetrahedralize(U, h_min=0.25, h_max=0.25, size_fn=fn)


def test_fixed_points_and_volume_of_the_domain_are_used():
    m = tetrahedralize(U, h_max=0.25)
    assert all((m.nodes == corner).all(axis=1).any() for corner in U.fixed_points())
    # 1000 instead of 4.19: the estimate follows the reported volume.
    with pytest.raises(ValueError, match=r"estimated 57\d\d\d nodes"):
        tetrahedralize(_BallWithVolume(1000.0), h_max=0.3, max_nodes=10)


def test_node_cap_message_has_estimate():
    with pytest.raises(ValueError, match=r"estimated \d+ nodes"):
        tetrahedralize(U, h_max=0.1, max_nodes=100)


def test_node_estimate_close():
    _, _, pts, d = _sample_grid(U)
    est = estimate_nodes(U, pts, d, 0.1, 0.1, None)
    actual = tetrahedralize(U, h_max=0.1).n_nodes
    assert 0.5 * actual <= est <= 2 * actual


class _StopError(Exception):
    """Raised from a callback to end a run once the seeds are known."""


def _seed_count(domain, **kw):
    seen = []

    def stop(it, p):
        seen.append(len(p))
        raise _StopError

    with warnings.catch_warnings(), pytest.raises(_StopError):
        warnings.simplefilter("ignore", UserWarning)
        tetrahedralize(domain, callback=stop, **kw)
    return seen[0]


SLAB = Box((0, 0, 0), (1, 1, 0.1))


def _uniform(h):
    return lambda p: np.full(len(p), h)


@pytest.mark.parametrize("kw", [
    {"h_max": 0.2}, {"h_max": 0.3, "h_min": 0.2, "size_fn": _uniform(0.2)},
])
def test_max_nodes_holds_when_seed_spacing_is_capped(kw):
    # The slab is 0.1 thick, so the seed spacing is capped at 0.025.
    seeds = _seed_count(SLAB, **kw)
    with pytest.raises(ValueError, match="capped at 0.025") as err:
        tetrahedralize(SLAB, max_nodes=1000, **kw)
    est = int(re.search(r"estimated (\d+) nodes", str(err.value)).group(1))
    assert 0.5 * seeds <= est <= 2 * seeds
    assert "increase h_max" not in str(err.value)


class _BallWithVolume(Sphere):
    """Unit ball that reports a given analytic volume."""

    volume = None

    def __init__(self, volume):
        super().__init__((0, 0, 0), 1.0)
        self.volume = volume


@pytest.mark.parametrize("volume", [np.nan, np.inf, 0.0, -5.0])
def test_unusable_volume_falls_back_to_sampled_estimate(volume):
    # The exact volume gives 239 nodes, the sample grid a little less.
    with pytest.raises(ValueError, match=r"estimated 2\d\d nodes"):
        tetrahedralize(_BallWithVolume(volume), h_max=0.3, max_nodes=10)


@pytest.mark.parametrize("h_max", [1e103, 1e300])
def test_h_max_whose_cube_overflows_gives_coarse_mesh(h_max):
    with pytest.warns(UserWarning, match="capped") as record:
        m = tetrahedralize(U, h_max=h_max)
    assert not [w for w in record if issubclass(w.category, RuntimeWarning)]
    # Any h_max above the cap means a seed spacing of 0.25.
    same = tetrahedralize(U, h_max=0.25)
    np.testing.assert_allclose(m.nodes, same.nodes, atol=1e-9)


@pytest.mark.filterwarnings("ignore:overflow")      # from Box.volume itself
@pytest.mark.parametrize("side", [1e-120, 1e120])
def test_node_estimate_does_not_depend_on_length_unit(side):
    box = Box((0, 0, 0), (side, side, side))
    _, _, pts, d = _sample_grid(box)
    assert estimate_nodes(box, pts, d, 0.1 * side, 0.1 * side, None) == pytest.approx(1543, rel=0.2)


def test_huge_h_max_gives_coarse_mesh():
    with pytest.warns(UserWarning):
        m = tetrahedralize(U, h_max=5.0)
    assert m.n_nodes >= 8 and np.all(m.volumes > 0)
    assert abs(m.volumes.sum() - 1.0) < 0.1


def test_keyword_only():
    with pytest.raises(TypeError):
        tetrahedralize(U, 0.1)
    with pytest.raises(TypeError):
        am.extrude(np.zeros((3, 2)), np.array([[0, 1, 2]]), np.ones(3), 5)


@pytest.mark.parametrize("bbox,msg", [
    (None, "bbox must be"), (5, "bbox must be"), ("ab", "bbox must be"),
    (((-1, -1), (1, 1)), "bbox must be"), (((-1,) * 4, (1,) * 4), "bbox must be"),
    (((-1,) * 3, (1,) * 3, (2,) * 3), "bbox must be"),
    (((-1,) * 3, (1, 1, np.inf)), "bbox is not finite"),
    (((1,) * 3, (-1,) * 3), "domain is empty or its bbox is degenerate"),
])
def test_bbox_of_a_custom_domain_is_checked(bbox, msg):
    ball = _CustomBall(in_place=False)
    ball.bbox = bbox
    with pytest.raises(ValueError, match=msg):
        tetrahedralize(ball, h_max=0.3)


def test_no_elements_message_names_the_cause():
    ball = Sphere((0, 0, 0), 1.0)
    scaled = FunctionDomain(lambda p: 0.01 * ball.sdf(p), ball.bbox)
    with pytest.raises(ValueError, match="spacing 0.4; use a smaller h_max, or.*true distance"):
        tetrahedralize(scaled, h_max=0.4)
    with pytest.raises(ValueError, match="spacing 0.3; use a smaller h_min"):
        tetrahedralize(scaled, h_min=0.3, h_max=0.4, size_fn=_uniform(0.3))


def test_node_cap_hint_names_the_size_that_counts():
    with pytest.raises(ValueError, match="increase h_max or max_nodes"):
        tetrahedralize(U, h_max=0.1, max_nodes=10)
    with pytest.raises(ValueError, match="increase h_min, size_fn or max_nodes"):
        tetrahedralize(U, h_min=0.1, h_max=0.2, size_fn=_uniform(0.1), max_nodes=10)


def test_non_domain_rejected():
    with pytest.raises(TypeError):
        tetrahedralize("box", h_max=0.1)


TET_NODES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
TET = np.array([[0, 1, 2, 3]])


def test_mesh_is_independent_of_the_callers_arrays():
    nodes, elements = TET_NODES.copy(), TET.astype(np.int64)
    m = Mesh(nodes, elements, "tetra")
    nodes *= -1
    elements[0, 3] = 99
    assert np.array_equal(m.nodes, TET_NODES) and np.array_equal(m.elements, TET)
    assert m.volumes == pytest.approx(1 / 6)


def test_volumes_follow_the_nodes_of_the_mesh():
    m = Mesh(TET_NODES, TET, "tetra")
    m.nodes *= 2
    assert m.volumes.sum() == pytest.approx(8 / 6)
    assert m.volumes.sum() == m.quality_report().total_volume
    m.volumes[0] = -5.0
    assert m.volumes.sum() == pytest.approx(8 / 6)


@pytest.mark.parametrize("bad", [
    [[0.9, 1.2, 2.7, 3.1]], [[0, 1, 2, np.nan]], [[0, 1, 2, np.inf]],
    [["0", "1", "2", "3"]], np.array([[0, 1, 2, 3]], complex), [[False, True, True, True]],
])
def test_mesh_rejects_indices_that_are_not_integers(bad):
    with pytest.raises(ValueError, match="elements must be integer node indices"):
        Mesh(TET_NODES, bad, "tetra")


@pytest.mark.parametrize("dtype", [float, np.float32, np.uint8, np.int32, object])
def test_mesh_accepts_whole_number_indices_of_any_type(dtype):
    m = Mesh(TET_NODES, TET.astype(dtype), "tetra")
    assert m.elements.dtype == np.int64 and np.array_equal(m.elements, TET)


@pytest.mark.parametrize("index", [4, -1, np.uint64(2 ** 64 - 1), 1e300])
def test_mesh_rejects_indices_out_of_range(index):
    with pytest.raises(ValueError, match="out of range"):
        Mesh(TET_NODES, np.array([[0, 1, 2, index]]), "tetra")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_mesh_rejects_nodes_that_are_not_finite(value):
    nodes = TET_NODES.copy()
    nodes[3, 2] = value
    with pytest.raises(ValueError, match="node 3 has a non-finite coordinate"):
        Mesh(nodes, TET, "tetra")
    unused = np.vstack([TET_NODES, [0, value, 0]])
    with pytest.raises(ValueError, match="node 4 has a non-finite coordinate"):
        Mesh(unused, TET, "tetra")


def test_mesh_rejects_volume_overflow_and_non_positive_volume():
    with pytest.raises(ValueError, match="element 0 is too large"):
        Mesh(TET_NODES * 1e150, TET, "tetra")
    for flat_or_inverted in ([0, 1, 2, 2], [0, 2, 1, 3]):
        with pytest.raises(ValueError, match="element 1 has non-positive volume"):
            Mesh(TET_NODES, [[0, 1, 2, 3], flat_or_inverted], "tetra")


def test_mesh_equality_compares_arrays():
    m = Mesh(TET_NODES, TET, "tetra")
    assert m == Mesh(TET_NODES, TET, "tetra")
    assert m != Mesh(TET_NODES * 2, TET, "tetra")
    assert m != Mesh(TET_NODES, TET[:, [1, 2, 0, 3]], "tetra")
    assert m != Mesh(TET_NODES, np.vstack([TET, TET]), "tetra")
    assert m != "tetra"
    empty = np.empty((0, 4), int), np.empty((0, 6), int)
    assert Mesh(TET_NODES, empty[0], "tetra") != Mesh(TET_NODES, empty[1], "wedge")
    with pytest.raises(TypeError, match="unhashable"):
        hash(m)


SQUARE = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
SQUARE_TRIS = np.array([[0, 1, 2], [0, 2, 3]])


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("axis", [0, 1])
def test_extrude_names_the_node_that_is_not_finite(value, axis):
    nodes = SQUARE.copy()
    nodes[2, axis] = value
    with pytest.raises(ValueError, match="node 2 has a non-finite x or y"):
        am.extrude(nodes=nodes, triangles=SQUARE_TRIS, depth=1.0, layers=2)
    unused = np.vstack([SQUARE, nodes[2]])
    with pytest.raises(ValueError, match="node 4 has a non-finite x or y"):
        am.extrude(nodes=unused, triangles=SQUARE_TRIS, depth=1.0, layers=2)


def test_extrude_ignores_the_third_node_column():
    nodes = np.c_[SQUARE, np.full(4, np.nan)]
    m = am.extrude(nodes=nodes, triangles=SQUARE_TRIS, depth=1.0, layers=2)
    assert m.volumes.sum() == pytest.approx(1.0)


def test_extrude_names_the_bad_triangle():
    with pytest.raises(ValueError, match="triangle 0 is too large"):
        am.extrude(nodes=SQUARE * 1e200, triangles=SQUARE_TRIS, depth=1.0, layers=1)
    with pytest.raises(ValueError, match="triangle 1 is degenerate"):
        am.extrude(nodes=SQUARE, triangles=[[0, 1, 2], [0, 2, 2]], depth=1.0, layers=1)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_extrude_depth_that_is_not_finite(value):
    with pytest.raises(ValueError, match="node 1 has depth .*not finite") as err:
        am.extrude(nodes=SQUARE, triangles=SQUARE_TRIS, depth=[1, value, 1, 1], layers=1)
    assert "<= 0" not in str(err.value)


def test_extrude_sign_hint_only_for_bathymetry():
    mesh2d = SimpleNamespace(nodes=SQUARE, elements=SQUARE_TRIS, bathymetry=np.full(4, 4.0))
    with pytest.raises(ValueError, match="node 0 has depth -4 <= 0; .*bathymetry must be neg"):
        am.extrude(mesh2d, layers=1)
    with pytest.raises(ValueError, match="node 0 has depth -4 <= 0$"):
        am.extrude(mesh2d, depth=-4.0, layers=1)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_sdf_may_be_non_finite_clear_of_the_domain(value):
    # The seed lattice reaches a little outside the bbox, but no node does here.
    def sdf(p):
        d = np.linalg.norm(p, axis=1) - 1.0
        return np.where(np.any(np.abs(p) > 1.2, axis=1), value, d)

    bbox = ((-1.2,) * 3, (1.2,) * 3)
    m = tetrahedralize(FunctionDomain(sdf, bbox), h_max=0.35, max_iter=300)
    clean = tetrahedralize(FunctionDomain(lambda p: np.linalg.norm(p, axis=1) - 1.0, bbox),
                           h_max=0.35, max_iter=300)
    assert m == clean


def test_huge_bbox_is_refused_before_it_overflows():
    side = 1e120
    with pytest.raises(ValueError, match="bbox has a coordinate beyond 1e"):
        tetrahedralize(Box((0, 0, 0), (side,) * 3), h_max=0.25 * side)


def test_custom_volume_may_be_a_one_element_array():
    class Ball(Sphere):
        volume = np.array([4.19])

    m = tetrahedralize(Ball((0, 0, 0), 1.0), h_max=0.5)
    assert np.all(m.volumes > 0)
