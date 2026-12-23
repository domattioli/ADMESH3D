import numpy as np
import pytest

import admesh3d as am
from admesh3d import vtu


def _check(m, tmp_path):
    f = tmp_path / "m.vtu"
    m.to_vtu(f)
    r = am.read_vtu(f)
    assert r.element_type == m.element_type
    assert r.n_nodes == m.n_nodes and r.n_elements == m.n_elements
    assert np.array_equal(r.elements, m.elements)
    assert np.allclose(r.nodes, m.nodes, rtol=0, atol=1e-15)
    assert 'Name="quality"' in f.read_text()
    return r


def test_tetra_roundtrip(tmp_path):
    _check(am.tetrahedralize(am.Box((0, 0, 0), (1, 1, 1)), h_max=0.3), tmp_path)


def test_wedge_roundtrip_and_vtk_orientation(tmp_path):
    nodes = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    m = am.extrude(nodes=nodes, triangles=np.array([[0, 1, 2], [0, 2, 3]]),
                   depth=np.full(4, 2.0), layers=2)
    r = _check(m, tmp_path)
    p = r.nodes[r.elements]
    # VTK parametric Jacobian det[p1-p0, p2-p0, p3-p0] must be positive
    det = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                    p[:, 3] - p[:, 0])
    assert np.all(det > 0)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert np.all(np.einsum("ij,ij->i", n, p[:, 3] - p[:, 0]) > 0)


CORNERS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)


@pytest.mark.parametrize("nodes, elements, quality, cause", [
    pytest.param(np.zeros((6, 2)), [[0, 1, 2, 3]], None, r"nodes must have shape \(N, 3\)",
                 id="nodes in 2D"),
    pytest.param(CORNERS.ravel(), [[0, 1, 2, 3]], None, r"nodes must have shape \(N, 3\)",
                 id="flat nodes"),
    pytest.param(CORNERS, [[0, 1, 2]], None, r"elements must have shape \(E, 4\) for tetra",
                 id="three nodes per tetrahedron"),
    pytest.param(CORNERS, [0, 1, 2, 3], None, r"elements must have shape \(E, 4\) for tetra",
                 id="flat elements"),
    pytest.param(CORNERS, [[0.9, 1.9, 2.9, 3.9]], None, "integer indices, got dtype float64",
                 id="fractional indices"),
    pytest.param(CORNERS, [[0, 1, 2, np.nan]], None, "fractional or NaN value", id="NaN index"),
    pytest.param(CORNERS, [[0, 1, 2, np.inf]], None, "indices out of range", id="infinite index"),
    pytest.param(CORNERS, [["0", "1", "2", "3"]], None, "integer indices, got dtype",
                 id="indices as text"),
    pytest.param(CORNERS, np.array([[0, 1, 2, None]]), None, "integer indices, got dtype object",
                 id="missing index"),
    pytest.param(CORNERS, [[0, 1, 2, 4]], None, "indices out of range", id="index too high"),
    pytest.param(CORNERS, [[0, 1, 2, -1]], None, "indices out of range", id="index negative"),
    pytest.param(CORNERS, np.array([[0, 1, 2, 2**64 - 1]], np.uint64), None,
                 "indices out of range", id="unsigned index over 63 bits"),
    pytest.param(CORNERS, [[0, 1, 2, 3]], [0.1, 0.2], r"quality must have shape \(1,\)",
                 id="quality too long"),
    pytest.param(CORNERS, [[0, 1, 2, 3]], [], r"quality must have shape \(1,\)",
                 id="quality empty"),
])
def test_writer_refuses_invalid_input_and_keeps_old_file(tmp_path, nodes, elements, quality,
                                                         cause):
    f = tmp_path / "mesh.vtu"
    f.write_text("earlier result")
    with pytest.raises(ValueError, match=cause):
        vtu.write_vtu(f, nodes, elements, "tetra", quality)
    assert f.read_text() == "earlier result"


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64, object])
def test_writer_accepts_whole_number_indices_of_any_numeric_type(tmp_path, dtype):
    elements = np.array([[0, 1, 2, 3]])
    vtu.write_vtu(tmp_path / "int.vtu", CORNERS, elements, "tetra")
    vtu.write_vtu(tmp_path / "other.vtu", CORNERS, elements.astype(dtype), "tetra")
    assert (tmp_path / "other.vtu").read_bytes() == (tmp_path / "int.vtu").read_bytes()


def test_bad_file(tmp_path):
    f = tmp_path / "x.vtu"
    f.write_text("<VTKFile type='PolyData'/>")
    with pytest.raises(ValueError):
        am.read_vtu(f)
