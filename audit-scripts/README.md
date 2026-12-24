# Audit scripts (work in progress, not for merging)

Helper scripts from the audit of 2026-12-23. They are kept as a record and are not part of the
package. Many contain absolute paths of the container they ran in (`/tmp/claude-0/...`), so change
those paths before you run them.

- `pictures/`: before/after pictures and curvature pictures. `gen.py` and `gen2.py` make the
  meshes with the old and the new code, `draw.py` draws them. `g3.py` and `draw3.py` do the same
  for curvature sizing. `t2.py` checks the sizes against the exact curvature of an ellipsoid.
  Needs `matplotlib`.
- `comparison/`: `b.py` meshes two shapes with admesh3D, Gmsh, TetGen, fTetWild and CGAL and
  prints quality, accuracy and time. `c.cpp` is the CGAL part. The other meshers are only called
  through their public interfaces.
- `mesher-bugs/`: measurements of the mesher. `repro.py <case>` has one short case per finding.
  Not fixed at commit fae3159: `flag` (reported as converged too early), `nointerior` (stops when no
  interior node is left), `dent` (dents from sliver cleanup), `outside` (nodes outside at creases),
  `empty` (raw numpy error without seeds). Trial fixes, not reviewed: `15_fixtrial.py`,
  `16_fixtrial_good.py`, `17_ratio.py`, `19_jitterfix.py`.
