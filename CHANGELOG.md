# Changelog

All notable changes to this project will be documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-26

### Added
- `tetrahedralize` can size elements by curvature, with the new arguments `curvature_scale` (default 0.3) and `grading` (default 0.2). The edge length is `curvature_scale` times the smaller radius of curvature, kept in `[h_min, h_max]`, and grows by `grading` per unit of distance. Sharp edges get `h_min`.

### Changed
- With `h_min` below `h_max` and no `size_fn`, `tetrahedralize` now sizes elements by curvature. Before, `h_min` had no effect there. `curvature_scale=None` gives the old mesh. Calls with `h_max` alone or with a `size_fn` are unchanged.
- Minimum Python is now 3.11. Python 3.10 reached end of life in October 2026.
- `Mesh` copies its input arrays and computes `volumes` on each access. It refuses fractional node indices and non-finite nodes.
- `tetrahedralize` checks the type and range of every argument. `seed` must be an integer >= 0 and `callback_every` an integer >= 1.
- The initial node spacing is at most a quarter of the smallest side of the bounding box. `max_nodes` now counts with this limit, so some thin domains that used to mesh slowly now raise `ValueError`; increase `max_nodes` to mesh them.
- `size_fn` without `h_min` gives a `UserWarning`: it has no effect.
- Set operations accept only `Domain` operands. `FunctionDomain` refuses a bounding box without volume, and a function that returns an array of the wrong shape.
- `read_vtu` refuses malformed files with `ValueError`, among them files with more than one non-empty `Piece`.
- Building from source needs `setuptools` 77.0.1 or later.
- `LICENSE` is now the PolyForm Noncommercial License 1.0.0 without added text. The terms that forbid AI training are in `LICENSE-AI.md`; unlike before, they let you use your own AI tools on the software, under the conditions stated there. Both apply.

### Fixed
- Meshes far from the origin: a unit ball at map coordinates (5e5, 4e6, 0) lost most of its nodes without a warning. Node order inside elements can differ from 0.1.1.
- An `sdf` or `size_fn` that changes its input array no longer moves mesh nodes.
- An `sdf` that is NaN or infinite between sample points, or where a mesh node needs its value, raises `ValueError` instead of giving a wrong mesh.
- A union with an empty operand meshes the other operand.
- The volume of a wedge with non-planar sides no longer depends on its node numbering. `Mesh` can therefore accept or refuse strongly twisted wedges that it treated differently before.
- `read_vtu` accepts files whose point array has a name, as VTK writes them.
- Tetrahedron quality never exceeds 1, small quality values are no longer printed as 0.0000, and the quality report of an empty mesh gives a clear error.
- `extrude` names the bad node or triangle in its errors and writes the surface at 0, not -0.

### Documentation
- The README now states that union, intersection and difference of solids with coinciding faces can lose volume without a warning, and how to avoid this.

## [0.1.1] - 2026-11-07

### Changed
- Zenodo concept DOI 10.5281/zenodo.24043645 added to `CITATION.cff`, `.zenodo.json` and the README badge and BibTeX.

### Added
- `tests/test_release_metadata.py`: guard that the concept DOI agrees across metadata files.

## [0.1.0] - 2026-11-07

### Added
- `tetrahedralize`: tetrahedral meshes of signed-distance-function domains (3D DistMesh) with `Box`, `Sphere`, `Cylinder` and union, intersection and difference.
- `extrude`: sigma-layer prism extrusion of a 2D triangle mesh.
- `Mesh.quality_report` and ASCII `.vtu` output (`Mesh.to_vtu`, `read_vtu`).
- DistMesh progress callback and denser size-function seeding.

### Changed
- License changed from Apache-2.0 to PolyForm Noncommercial 1.0.0.
