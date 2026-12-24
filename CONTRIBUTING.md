# Contributing to admesh3D

## Layout

- `admesh3d/`: package (`api`, `distmesh3d`, `domain`, `errors`, `extrude`, `quality`, `sizing`, `vtu`).
- `tests/`: one test file per module except `errors`, plus version, release-metadata, README and `admesh2D` smoke tests.

## Install and test

```bash
pip install -e ".[test]"
pytest -q          # slow tests excluded by default
pytest -q -m slow
```

## Branches

The working branch is `development`. Releases go through a pull request from `development` to `main`. Never push directly to `main` and never force-push.

## Related repositories

ADMESH (`admesh2D`, 2D generator, optional dependency), CHILmesh, QuADMESH.
