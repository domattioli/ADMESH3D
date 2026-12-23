"""ASCII VTK XML unstructured grid (.vtu) writer and reader.

Only tetrahedra (VTK_TETRA = 10) and wedges (VTK_WEDGE = 13) are supported.
Wedges are written in the internal node order, which already matches the VTK
wedge convention, so no permutation is applied.
"""
from __future__ import annotations

import io
import xml.etree.ElementTree as ET

import numpy as np

VTK_TETRA = 10
VTK_WEDGE = 13
_TYPE_TO_VTK = {"tetra": VTK_TETRA, "wedge": VTK_WEDGE}
_VTK_TO_TYPE = {v: k for k, v in _TYPE_TO_VTK.items()}
_NODES_PER_CELL = {"tetra": 4, "wedge": 6}


def _text(arr: np.ndarray, fmt: str) -> str:
    buf = io.StringIO()
    np.savetxt(buf, np.atleast_2d(arr), fmt=fmt)
    return "\n" + buf.getvalue()


def _array(parent, name, dtype, values, fmt, components=None):
    attrs = {"type": dtype, "format": "ascii"}
    if name:
        attrs["Name"] = name
    if components:
        attrs["NumberOfComponents"] = str(components)
    el = ET.SubElement(parent, "DataArray", attrs)
    el.text = _text(values, fmt)
    return el


def write_vtu(path, nodes, elements, element_type, quality=None) -> None:
    """Write a mesh as an ASCII .vtu file.

    Invalid input raises ValueError before the file is opened.
    """
    if element_type not in _TYPE_TO_VTK:
        raise ValueError(f"unsupported element_type {element_type!r}")
    k = _NODES_PER_CELL[element_type]
    nodes = np.asarray(nodes, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError(f"nodes must have shape (N, 3), got {nodes.shape}")
    elements = np.asarray(elements)
    if elements.ndim != 2 or elements.shape[1] != k:
        raise ValueError(f"elements must have shape (E, {k}) for {element_type}, "
                         f"got {elements.shape}")
    if elements.dtype.kind == "O":
        elements = np.array(elements.ravel().tolist()).reshape(elements.shape)
    if elements.size:
        if elements.dtype.kind not in "iuf":
            raise ValueError(f"elements must be integer indices, got dtype {elements.dtype}")
        if elements.dtype.kind == "f" and not np.all(elements == np.floor(elements)):
            raise ValueError(f"elements must be integer indices, got dtype {elements.dtype} "
                             "with a fractional or NaN value")
        # Checked before the cast: a large uint64 index would wrap to a negative one.
        if elements.min() < 0 or elements.max() >= len(nodes):
            raise ValueError("element indices out of range")
    elements = elements.astype(np.int64, copy=False)
    if quality is not None:
        quality = np.asarray(quality, dtype=float)
        if quality.shape != (len(elements),):
            raise ValueError(f"quality must have shape ({len(elements)},), got {quality.shape}")
    root = ET.Element("VTKFile", {"type": "UnstructuredGrid", "version": "0.1",
                                  "byte_order": "LittleEndian"})
    grid = ET.SubElement(root, "UnstructuredGrid")
    piece = ET.SubElement(grid, "Piece", {"NumberOfPoints": str(len(nodes)),
                                          "NumberOfCells": str(len(elements))})
    points = ET.SubElement(piece, "Points")
    _array(points, None, "Float64", nodes, "%.17g", components=3)
    cells = ET.SubElement(piece, "Cells")
    _array(cells, "connectivity", "Int64", elements.reshape(-1), "%d")
    offsets = np.arange(1, len(elements) + 1, dtype=np.int64) * k
    _array(cells, "offsets", "Int64", offsets, "%d")
    types = np.full(len(elements), _TYPE_TO_VTK[element_type], dtype=np.int64)
    _array(cells, "types", "UInt8", types, "%d")
    if quality is not None:
        cell_data = ET.SubElement(piece, "CellData", {"Scalars": "quality"})
        _array(cell_data, "quality", "Float64", quality, "%.17g")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _only(parent, tag, name=None):
    """Return the single child ``tag`` (with that ``Name``, if given) the reader needs."""
    found = [el for el in parent.findall(tag) if name is None or el.get("Name") == name]
    if len(found) != 1:
        label = f"{tag} {name!r}" if name else tag
        raise ValueError(f"vtu file needs exactly one {label} in {parent.tag}, "
                         f"found {len(found)}")
    return found[0]


def _count(piece, name):
    text = piece.get(name)
    try:
        value = int(text)
    except (TypeError, ValueError):
        value = -1
    if value < 0:
        raise ValueError(f"vtu Piece needs {name} as an integer >= 0, got {text!r}")
    return value


def _values(el, label, dtype, size):
    # VTK treats a DataArray without a format attribute as ASCII.
    fmt = el.get("format", "ascii")
    if fmt.strip().lower() != "ascii":
        raise ValueError(f"vtu {label} array has format {fmt!r}; "
                         "only ASCII .vtu files are supported")
    try:
        values = np.array((el.text or "").split(), dtype=dtype)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"vtu {label} array holds an invalid value: {exc}") from exc
    if len(values) != size:
        raise ValueError(f"vtu {label} array has {len(values)} values, expected {size}")
    return values


def _quality(piece, n_cells):
    """Return the stored quality, or None unless it is one number per cell."""
    found = piece.findall("CellData/DataArray[@Name='quality']")
    if (len(found) != 1 or found[0].get("type") == "String"
            or found[0].get("NumberOfComponents", "1").strip() != "1"):
        return None
    try:
        return _values(found[0], "quality", float, n_cells)
    except ValueError:
        return None


def read_vtu(path):
    """Read an ASCII .vtu file; returns (nodes, elements, element_type, quality).

    A malformed or unsupported file raises ValueError.  Arrays the mesh does
    not need are ignored.  ``quality`` is None unless the file has one cell
    array of that name with one number per cell.
    """
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, LookupError) as exc:
        # Raw appended data also ends up here, because it is not valid XML.
        raise ValueError(f"cannot parse the file as XML ({exc}); "
                         "only ASCII .vtu files are supported") from exc
    pieces = root.findall("./UnstructuredGrid/Piece")
    if not pieces:
        raise ValueError("not an UnstructuredGrid .vtu file")
    filled = [piece for piece in pieces if _count(piece, "NumberOfCells") > 0]
    if len(filled) > 1:
        raise ValueError(f"vtu file has {len(filled)} Piece elements with cells; "
                         "only one is supported")
    piece = (filled or pieces)[0]
    n_nodes = _count(piece, "NumberOfPoints")
    n_cells = _count(piece, "NumberOfCells")
    # Other VTK writers name this array "Points"; write_vtu leaves it unnamed.
    points = _only(_only(piece, "Points"), "DataArray")
    nodes = _values(points, "Points", float, 3 * n_nodes).reshape(-1, 3)
    cells = _only(piece, "Cells")
    types = _values(_only(cells, "DataArray", "types"), "types", np.int64, n_cells)
    if n_cells == 0:
        raise ValueError("vtu file has no cells")
    unique = set(types.tolist())
    if len(unique) != 1 or next(iter(unique)) not in _VTK_TO_TYPE:
        raise ValueError(f"unsupported or mixed cell types {sorted(unique)}")
    element_type = _VTK_TO_TYPE[next(iter(unique))]
    k = _NODES_PER_CELL[element_type]
    offsets = _values(_only(cells, "DataArray", "offsets"), "offsets", np.int64, n_cells)
    if not np.array_equal(offsets, np.arange(1, n_cells + 1) * k):
        raise ValueError(f"vtu offsets array does not match {k} nodes per {element_type}")
    conn = _values(_only(cells, "DataArray", "connectivity"), "connectivity", np.int64,
                   k * n_cells)
    if conn.min() < 0 or conn.max() >= n_nodes:
        raise ValueError(f"vtu connectivity array has a node index outside 0..{n_nodes - 1}")
    elements = conn.reshape(n_cells, k)
    return nodes, elements, element_type, _quality(piece, n_cells)
