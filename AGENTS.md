# admesh3D

Experimental 3D mesher in the ADMESH family. Published as `admesh3D`, imported as `admesh3d`. Layout, install, test commands and related repositories are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Hard rules

1. Runtime dependencies stay `numpy` and `scipy`. `admesh2D` is an optional extra (`admesh3D[admesh2d]`) covered only by a smoke test.
2. Output is ASCII `.vtu` only. No ADCIRC 3D format is written.
3. Feature branches need `CLAUDE_BRANCH_OVERRIDE=1`.
