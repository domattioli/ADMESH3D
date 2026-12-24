## TL;DR (human)
- Done: audit fixes and curvature sizing are merged into `development` (pull request 6, last commit fae3159).
- State: 366 tests passed, 1 skipped on fae3159; helper scripts are on `wip/audit-scripts`.
- Next: fix the five known mesher bugs, if the operator wants that.
- Blocker: none.

## Machine state
- caveman ultra
- Repo/branch: domattioli/ADMESH3D, `wip/audit-scripts` (not for merging). Start new work from `development`.
- Phase: audit finished.

### In flight
- none

### Decisions
- Curvature sizing is on by default when `h_min` is below `h_max` and no `size_fn` is given (operator). `curvature_scale=None` turns it off.
- The Zenodo text now describes 0.1.1 (b485fb1).
- issues: none

### Open Questions
- May the README BibTeX title change to match `CITATION.cff`? Asked, not answered.

### Next Steps
1. Ask the operator whether to fix the mesher bugs. Short reproductions: `audit-scripts/mesher-bugs/repro.py`, cases `flag`, `nointerior`, `dent`, `outside`, `empty`.
2. If yes, start with `flag`: a cube with `max_iter=20` gives volume 0.970 without a warning.
3. Get a second reader for `admesh3d/sizing.py`; its author knows of no independent review.

### Lessons
- keep: compare meshes with exact geometry and other meshers, not only with tests [verified] (rec: none)
- keep: centre points before Delaunay; far coordinates silently lost nodes [verified] (rec: none)
- avoid: lint counts from another working directory; the first baseline was wrong [verified] (rec: none)
- try: removing flat tets as a separate final step, as CGAL does [inferred] (rec: none)
