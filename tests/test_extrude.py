import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

import admesh3d as am

NODES = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
TRIS = np.array([[0, 1, 2], [0, 2, 3]])


def test_counts_and_volume():
    m = am.extrude(nodes=NODES, triangles=TRIS, depth=np.full(4, 10.0), layers=5)
    assert m.n_nodes == 4 * 6 and m.n_elements == 2 * 5
    assert np.all(m.volumes > 0)
    assert m.volumes.sum() == pytest.approx(10.0)
    assert m.nodes[:, 2].min() == pytest.approx(-10.0) and m.nodes[:, 2].max() == 0.0
    assert m.element_type == "wedge"


def test_cw_triangles_are_reoriented():
    m = am.extrude(nodes=NODES, triangles=TRIS[:, ::-1], depth=np.full(4, 2.0), layers=2)
    assert np.all(m.volumes > 0)


def test_variable_depth_volume():
    depth = np.array([1.0, 2.0, 3.0, 2.0])
    m = am.extrude(nodes=NODES, triangles=TRIS, depth=depth, layers=3)
    assert m.volumes.sum() == pytest.approx(2.0)  # mean depth over unit square


def test_surface_nodes_have_positive_zero_z(tmp_path):
    m = am.extrude(nodes=NODES, triangles=TRIS, depth=np.array([1.0, 2.0, 3.0, 2.0]), layers=2)
    surface = m.nodes[:4, 2]
    assert np.all(surface == 0.0) and not np.any(np.signbit(surface))
    f = tmp_path / "m.vtu"
    m.to_vtu(f)
    assert "-0" not in f.read_text().split()


def test_errors():
    with pytest.raises(ValueError, match="node 2 has depth"):
        am.extrude(nodes=NODES, triangles=TRIS, depth=np.array([1, 1, 0, -1.0]), layers=2)
    for bad in (0, 1.5, "3", True):
        with pytest.raises(ValueError, match="layers"):
            am.extrude(nodes=NODES, triangles=TRIS, depth=np.ones(4), layers=bad)
    with pytest.raises(ValueError, match="shape"):
        am.extrude(nodes=NODES, triangles=TRIS, depth=np.ones(3), layers=2)
    with pytest.raises(ValueError, match="depth"):
        am.extrude(nodes=NODES, triangles=TRIS, layers=2)


def test_duck_typed_mesh():
    n3 = np.c_[NODES, np.zeros(4)]
    m = am.extrude(SimpleNamespace(nodes=n3, elements=TRIS, depth=np.full(4, 4.0)), layers=2)
    assert m.volumes.sum() == pytest.approx(4.0)
    m = am.extrude(SimpleNamespace(nodes=NODES, elements=TRIS, bathymetry=np.full(4, -4.0)),
                   layers=2)
    assert m.volumes.sum() == pytest.approx(4.0)
    with pytest.raises(ValueError):
        am.extrude(SimpleNamespace(nodes=NODES, elements=TRIS, depth=None), layers=2)
    with pytest.raises(ValueError):
        am.extrude(SimpleNamespace(nodes=NODES, elements=TRIS), layers=2)


def test_sc006_large_extrusion():
    n = 75
    xs, ys = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float))
    nodes = np.c_[xs.ravel(), ys.ravel()]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    tris = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3),
                           np.stack([a, c, d], -1).reshape(-1, 3)])
    assert len(tris) >= 10_000
    t = time.time()
    m = am.extrude(nodes=nodes, triangles=tris, depth=np.full(len(nodes), 5.0), layers=10)
    assert time.time() - t < 5
    assert m.volumes.sum() == pytest.approx((n - 1) ** 2 * 5.0, rel=1e-3)


def test_node_numbering_and_layer_depths():
    # Node k*N + i sits below 2D node i, at k thirds of that node's own depth.
    m = am.extrude(nodes=np.array([[0, 0], [2, 0], [0, 1]], float),
                   triangles=np.array([[0, 1, 2]]), depth=np.array([3.0, 6.0, 9.0]), layers=3)
    np.testing.assert_allclose(m.nodes, [
        [0, 0, 0], [2, 0, 0], [0, 1, 0],
        [0, 0, -1], [2, 0, -2], [0, 1, -3],
        [0, 0, -2], [2, 0, -4], [0, 1, -6],
        [0, 0, -3], [2, 0, -6], [0, 1, -9]], rtol=1e-15)


def test_element_row_and_node_order():
    # Row k*T + t; lower triangle first.
    m = am.extrude(nodes=NODES, triangles=TRIS, depth=np.ones(4), layers=2)
    assert m.elements.tolist() == [[4, 5, 6, 0, 1, 2], [4, 6, 7, 0, 2, 3],
                                   [8, 9, 10, 4, 5, 6], [8, 10, 11, 4, 6, 7]]


def test_unused_2d_nodes_keep_their_numbers():
    nodes = np.vstack([[9.0, 9.0], NODES])
    m = am.extrude(nodes=nodes, triangles=TRIS + 1, depth=np.ones(5), layers=2)
    assert m.n_nodes == 15
    assert set(range(15)) - set(m.elements.ravel().tolist()) == {0, 5, 10}


def test_sloped_bed_volume_matches_exact_integral():
    # Depth 2 + x + 3y over the triangle (0,0), (2,0), (0,1), integrated by hand:
    # 2*1 + 2/3 + 3*(1/3) = 11/3, shared equally by the layers.
    nodes = np.array([[0, 0], [2, 0], [0, 1]], float)
    m = am.extrude(nodes=nodes, triangles=np.array([[0, 1, 2]]),
                   depth=2 + nodes[:, 0] + 3 * nodes[:, 1], layers=4)
    np.testing.assert_allclose(m.volumes, np.full(4, 11 / 12), rtol=1e-14)


def test_neighbouring_wedges_share_whole_faces():
    # A 4 x 4 grid of squares, each cut into two triangles: 32 triangles, 16 boundary edges.
    side, layers = 5, 3
    xs, ys = np.meshgrid(np.arange(side, dtype=float), np.arange(side, dtype=float))
    a = (np.arange(side - 1)[:, None] * side + np.arange(side - 1)).ravel()
    tris = np.vstack([np.c_[a, a + 1, a + side + 1], np.c_[a, a + side + 1, a + side]])
    depth = 1.0 + np.random.default_rng(0).uniform(size=side * side)
    m = am.extrude(nodes=np.c_[xs.ravel(), ys.ravel()], triangles=tris, depth=depth, layers=layers)
    count = Counter()
    for wedge in m.elements:
        for face in ((0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)):
            count[frozenset(wedge[list(face)].tolist())] += 1
    assert set(count.values()) == {1, 2}
    boundary = [face for face, n in count.items() if n == 1]
    assert sum(len(face) == 3 for face in boundary) == 2 * 32
    assert sum(len(face) == 4 for face in boundary) == 16 * layers
