import re
import warnings

import numpy as np
import pytest

import admesh3d as am
from admesh3d import Box, Domain, FunctionDomain, Sphere, tetrahedralize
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


def test_non_domain_rejected():
    with pytest.raises(TypeError):
        tetrahedralize("box", h_max=0.1)
