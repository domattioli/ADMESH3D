import io
import xml.etree.ElementTree as ET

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


# Two tetrahedra on five nodes; each test below changes one thing in this file.
GOOD = """<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
<UnstructuredGrid><Piece NumberOfPoints="5" NumberOfCells="2">
<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">
0 0 0 1 0 0 0 1 0 0 0 1 1 1 1</DataArray></Points>
<Cells><DataArray type="Int64" Name="connectivity" format="ascii">0 1 2 3 1 2 3 4</DataArray>
<DataArray type="Int64" Name="offsets" format="ascii">4 8</DataArray>
<DataArray type="UInt8" Name="types" format="ascii">10 10</DataArray></Cells>
<CellData><DataArray type="Float64" Name="quality" format="ascii">0.5 0.25</DataArray></CellData>
</Piece></UnstructuredGrid></VTKFile>
"""
PIECE = GOOD[GOOD.index("<Piece"):GOOD.index("</UnstructuredGrid>")]
POINTS = GOOD[GOOD.index("<Points>"):GOOD.index("<Cells>")]
CELLS = GOOD[GOOD.index("<Cells>"):GOOD.index("<CellData>")]
OFFSETS = '<DataArray type="Int64" Name="offsets" format="ascii">4 8</DataArray>'
EMPTY_PIECE = '<Piece NumberOfPoints="0" NumberOfCells="0"/>'
QUALITY = GOOD[GOOD.index("<CellData>") + 10:GOOD.index("</CellData>")]


def _edited(tmp_path, old, new):
    assert old in GOOD
    f = tmp_path / "edited.vtu"
    f.write_text(GOOD.replace(old, new, 1))
    return f


@pytest.mark.parametrize("old, new, cause", [
    pytest.param(PIECE, PIECE + PIECE, "2 Piece elements", id="two pieces"),
    pytest.param('NumberOfPoints="5"', "", "NumberOfPoints", id="no point count"),
    pytest.param('NumberOfPoints="5"', 'NumberOfPoints="9"', "Points array has 15 values",
                 id="point count too high"),
    pytest.param('NumberOfCells="2"', "", "NumberOfCells", id="no cell count"),
    pytest.param('NumberOfCells="2"', 'NumberOfCells="two"', "NumberOfCells .*'two'",
                 id="cell count is text"),
    pytest.param('NumberOfCells="2"', 'NumberOfCells="-2"', "NumberOfCells .*'-2'",
                 id="cell count is negative"),
    pytest.param(POINTS, "", "one Points in Piece, found 0", id="no Points"),
    pytest.param(POINTS, POINTS + POINTS, "one Points in Piece, found 2", id="two Points"),
    pytest.param("0 0 1 1 1 1", "0 0 1", "Points array has 12 values", id="last node missing"),
    pytest.param("0 0 1 1 1 1", "0 0 1 1 1 x", "Points array holds an invalid value.*'x'",
                 id="coordinate is text"),
    pytest.param(CELLS, "", "one Cells in Piece, found 0", id="no Cells"),
    pytest.param(OFFSETS, "", "'offsets' in Cells, found 0", id="no offsets"),
    pytest.param(OFFSETS, OFFSETS + OFFSETS, "'offsets' in Cells, found 2", id="two offsets"),
    pytest.param(">4 8<", ">3 8<", "offsets array does not match", id="offsets off by one"),
    pytest.param(">4 8<", ">8 4<", "offsets array does not match", id="offsets reversed"),
    pytest.param(">4 8<", ">4<", "offsets array has 1 values", id="offsets too short"),
    pytest.param(">10 10<", ">10<", "types array has 1 values", id="types too short"),
    pytest.param(">10 10<", ">10 10 10<", "types array has 3 values", id="types too long"),
    pytest.param("1 2 3 4<", "1 2 3<", "connectivity array has 7 values",
                 id="connectivity too short"),
    pytest.param("1 2 3 4<", "1 2 3 5<", r"node index outside 0\.\.4", id="index too high"),
    pytest.param("1 2 3 4<", "1 2 3 -1<", r"node index outside 0\.\.4", id="index negative"),
    pytest.param("1 2 3 4<", "1 2 3 99999999999999999999<", "connectivity array holds an invalid",
                 id="index over 64 bits"),
    pytest.param(GOOD, "", "cannot parse the file as XML", id="empty file"),
    pytest.param(GOOD, "hello", "cannot parse the file as XML", id="not XML"),
    pytest.param("</Piece>", "", "cannot parse the file as XML", id="broken XML"),
    pytest.param('version="1.0"', 'version="1.0" encoding="nonsense"',
                 "cannot parse the file as XML", id="unknown text encoding"),
])
def test_malformed_file_raises_value_error_with_cause(tmp_path, old, new, cause):
    f = _edited(tmp_path, old, new)
    with pytest.raises(ValueError, match=cause):
        am.read_vtu(f)


@pytest.mark.parametrize("fmt", ["binary", "appended"])
def test_encoded_file_is_refused_as_not_ascii(tmp_path, fmt):
    f = _edited(tmp_path, GOOD, GOOD.replace('format="ascii"', f'format="{fmt}"'))
    with pytest.raises(ValueError, match=f"{fmt}.*only ASCII .vtu files are supported"):
        am.read_vtu(f)


def test_raw_appended_file_is_refused_as_not_ascii(tmp_path):
    f = tmp_path / "raw.vtu"
    raw = b'<AppendedData encoding="raw">_\x00\x01\xff<</AppendedData></VTKFile>'
    f.write_bytes(GOOD.encode().replace(b"</VTKFile>", raw))
    with pytest.raises(ValueError, match="only ASCII .vtu files are supported"):
        am.read_vtu(f)


@pytest.mark.parametrize("old, new", [
    pytest.param('NumberOfComponents="3"', 'Name="Points" NumberOfComponents="3"',
                 id="points array named by VTK"),
    pytest.param('NumberOfComponents="3" format="ascii"', 'NumberOfComponents="3"',
                 id="format left at its default"),
    pytest.param("1 1 1</DataArray>", '1 1 1<InformationKey name="L2_NORM_RANGE"/></DataArray>',
                 id="VTK information key"),
    pytest.param(OFFSETS, OFFSETS + '<DataArray Name="faces" format="binary">AA==</DataArray>',
                 id="extra array in Cells"),
    pytest.param(QUALITY, QUALITY + '<DataArray Name="id" format="ascii">7</DataArray>',
                 id="extra array in CellData"),
    pytest.param(POINTS, '<PointData><DataArray Name="quality">1</DataArray></PointData>' + POINTS,
                 id="extra PointData"),
    pytest.param('NumberOfComponents="3" format="ascii"', 'NumberOfComponents="3" format=" ASCII "',
                 id="format in capitals"),
    pytest.param(PIECE, PIECE + EMPTY_PIECE, id="second piece without cells"),
    pytest.param(PIECE, EMPTY_PIECE + PIECE, id="first piece without cells"),
])
def test_valid_file_from_another_writer_is_read(tmp_path, old, new):
    nodes, elements, element_type, quality = vtu.read_vtu(_edited(tmp_path, old, new))
    assert np.array_equal(nodes, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    assert np.array_equal(elements, [[0, 1, 2, 3], [1, 2, 3, 4]])
    assert element_type == "tetra"
    assert np.array_equal(quality, [0.5, 0.25])


@pytest.mark.parametrize("stored", [
    pytest.param(QUALITY.replace('type="Float64"', 'type="Float64" NumberOfComponents="3"')
                 .replace("0.5 0.25", "1 2 3 4 5 6"), id="vector"),
    pytest.param(QUALITY.replace("ascii", "binary"), id="binary"),
    pytest.param(QUALITY.replace("Float64", "String").replace("0.5 0.25", "98 0"), id="string"),
    pytest.param(QUALITY.replace("0.5 0.25", "0.5"), id="too short"),
    pytest.param(QUALITY.replace("0.5 0.25", "0.5 abc"), id="text"),
    pytest.param(QUALITY + QUALITY, id="two arrays"),
])
def test_quality_that_is_not_one_number_per_cell_is_ignored(tmp_path, stored):
    # Mesh computes quality itself, so such an array must not block the file.
    f = _edited(tmp_path, QUALITY, stored)
    assert vtu.read_vtu(f)[3] is None
    assert am.read_vtu(f).n_elements == 2


def test_file_without_quality_is_read(tmp_path):
    assert vtu.read_vtu(_edited(tmp_path, QUALITY, ""))[3] is None


def test_missing_file_stays_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        am.read_vtu(tmp_path / "missing.vtu")


def _tetra_mesh():
    return am.Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
                   [[0, 1, 2, 3], [1, 2, 3, 4]], "tetra")


def _wedge_mesh():
    nodes = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    return am.extrude(nodes=nodes, triangles=np.array([[0, 1, 2], [0, 2, 3]]),
                      depth=np.array([2.0, 3.0, 1 / 3, 0.1]), layers=3)


def _bits(values):
    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


def test_floats_survive_round_trip_bit_for_bit(tmp_path):
    special = [5e-324, -5e-324, 2.2250738585072014e-308, -0.0, 0.0, 1e300, -1e300,
               np.finfo(float).max, 0.1, 1 / 3, np.nextafter(1.0, 2.0), -1e-300]
    patterns = np.random.default_rng(0).integers(0, 2**64, 3000, dtype=np.uint64)
    random = patterns.view(np.float64)
    values = np.concatenate([special, random[np.isfinite(random)]])
    nodes = values[:len(values) // 3 * 3].reshape(-1, 3)
    f = tmp_path / "bits.vtu"
    vtu.write_vtu(f, nodes, [[0, 1, 2, 3]], "tetra", quality=[5e-324])
    read_nodes, _, _, quality = vtu.read_vtu(f)
    assert np.array_equal(_bits(read_nodes), _bits(nodes))
    assert np.array_equal(_bits(quality), _bits([5e-324]))


@pytest.mark.parametrize("make, cell_type, k", [(_tetra_mesh, 10, 4), (_wedge_mesh, 13, 6)],
                         ids=["tetra", "wedge"])
def test_written_arrays_match_header_and_mesh(tmp_path, make, cell_type, k):
    m = make()
    f = tmp_path / "m.vtu"
    m.to_vtu(f)
    root = ET.parse(f).getroot()
    assert root.attrib == {"type": "UnstructuredGrid", "version": "0.1",
                           "byte_order": "LittleEndian"}
    piece = root.find("UnstructuredGrid/Piece")
    assert piece.attrib == {"NumberOfPoints": str(m.n_nodes), "NumberOfCells": str(m.n_elements)}
    points = piece.find("Points/DataArray")
    assert points.get("NumberOfComponents") == "3"
    assert len(points.text.split()) == 3 * m.n_nodes
    cells = {el.get("Name"): [int(v) for v in el.text.split()]
             for el in piece.findall("Cells/DataArray")}
    assert cells["connectivity"] == m.elements.ravel().tolist()
    assert cells["offsets"] == [k * (i + 1) for i in range(m.n_elements)]
    assert cells["types"] == [cell_type] * m.n_elements
    quality = [float(v) for v in piece.find("CellData/DataArray[@Name='quality']").text.split()]
    assert quality == m.quality.tolist()
    assert {el.get("format") for el in root.iter("DataArray")} == {"ascii"}


def test_binary_stream_round_trip():
    m = _tetra_mesh()
    stream = io.BytesIO()
    m.to_vtu(stream)
    stream.seek(0)
    r = am.read_vtu(stream)
    assert np.array_equal(r.nodes, m.nodes) and np.array_equal(r.elements, m.elements)


@pytest.mark.parametrize("as_type", [str, lambda p: p], ids=["str", "Path"])
def test_non_ascii_file_name(tmp_path, as_type):
    f = as_type(tmp_path / "Fl\u00e4che \u7db2.vtu")
    _tetra_mesh().to_vtu(f)
    assert am.read_vtu(f).n_elements == 2


def test_mesh_without_cells_is_written_but_refused_by_reader(tmp_path):
    # The file cannot record the element type of a mesh that has no elements.
    f = tmp_path / "empty.vtu"
    am.Mesh(np.eye(3), np.empty((0, 4), int), "tetra").to_vtu(f)
    assert ET.parse(f).getroot().find("UnstructuredGrid/Piece").get("NumberOfCells") == "0"
    with pytest.raises(ValueError, match="vtu file has no cells"):
        am.read_vtu(f)
