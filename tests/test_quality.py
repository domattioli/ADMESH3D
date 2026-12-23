from itertools import permutations

import numpy as np
import pytest

from admesh3d.quality import (tet_quality, tet_signed_volumes, wedge_quality,
                              wedge_signed_volumes)

UNIT_TET = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
UNIT_WEDGE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                       [0, 0, 1], [1, 0, 1], [0, 1, 1]], float)


def test_tet_signed_volume_sign():
    e = np.array([[0, 1, 2, 3]])
    assert tet_signed_volumes(UNIT_TET, e)[0] == pytest.approx(1 / 6)
    mirror = UNIT_TET * np.array([1, 1, -1])
    assert tet_signed_volumes(mirror, e)[0] == pytest.approx(-1 / 6)


def test_wedge_signed_volume_sign():
    e = np.array([[0, 1, 2, 3, 4, 5]])
    assert wedge_signed_volumes(UNIT_WEDGE, e)[0] == pytest.approx(0.5)
    mirror = UNIT_WEDGE * np.array([1, 1, -1])
    assert wedge_signed_volumes(mirror, e)[0] == pytest.approx(-0.5)


def regular_tet():
    return np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)


def test_regular_tet_quality_is_one():
    p = regular_tet()
    if tet_signed_volumes(p, np.array([[0, 1, 2, 3]]))[0] < 0:
        p = p[[0, 2, 1, 3]]
    assert tet_quality(p, np.array([[0, 1, 2, 3]]))[0] == pytest.approx(1.0)


def test_sliver_tet_quality_near_zero():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.5, 1e-4]], float)
    assert tet_quality(p, np.array([[0, 1, 2, 3]]))[0] < 0.01


def test_regular_prism_quality_is_one():
    s = 1.0
    tri = np.array([[0, 0], [s, 0], [s / 2, s * np.sqrt(3) / 2]])
    p = np.vstack([np.c_[tri, np.zeros(3)], np.c_[tri, np.full(3, s)]])
    q = wedge_quality(p, np.array([[0, 1, 2, 3, 4, 5]]))
    assert q[0] == pytest.approx(1.0)


def test_inverted_wedge_quality_zero():
    mirror = UNIT_WEDGE * np.array([1, 1, -1])
    assert wedge_quality(mirror, np.array([[0, 1, 2, 3, 4, 5]]))[0] == 0.0


def _cleaned(domain_h, domain):
    import warnings
    from admesh3d import ConvergenceWarning, tetrahedralize
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return tetrahedralize(domain, h_max=domain_h)


def test_report_fields_and_str():
    import admesh3d as am
    m = am.tetrahedralize(am.Box((0, 0, 0), (1, 1, 1)), h_max=0.5)
    r = m.quality_report()
    q = np.sort(m.quality)
    assert r.q_min == pytest.approx(q.min()) and r.q_mean == pytest.approx(q.mean())
    k = max(1, int(np.ceil(0.05 * len(q))))
    assert r.q_worst5 == pytest.approx(q[:k].mean())
    assert r.total_volume == pytest.approx(1.0)
    assert 0 <= r.q_mean <= 1 and r.element_type == "tetra"
    assert "q_mean" in str(r)
    with pytest.raises(Exception):
        r.q_min = 0.0


def test_sc003_cube_and_sphere():
    import admesh3d as am
    for m in (_cleaned(0.1, am.Box((0, 0, 0), (1, 1, 1))),
              _cleaned(0.15, am.Sphere((0, 0, 0), 1.0))):
        r = m.quality_report()
        assert r.q_min > 0.05 and r.q_mean >= 0.6


def test_wedge_report_sc007():
    import admesh3d as am
    m = am.extrude(nodes=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float),
                   triangles=np.array([[0, 1, 2], [0, 2, 3]]),
                   depth=np.full(4, 10.0), layers=5)
    r = m.quality_report()
    assert r.element_type == "wedge" and r.q_min >= 0.1


def _radius_ratio(p):
    """3 r/R from the barycentric gradients (r) and the circumcentre equations (R)."""
    inverse = np.linalg.inv(np.c_[np.ones(4), p])
    inradius = 1.0 / np.linalg.norm(inverse[1:], axis=0).sum()
    edges = p[1:] - p[0]
    centre = np.linalg.solve(2.0 * edges, np.sum(edges ** 2, axis=1))
    return 3.0 * inradius / np.linalg.norm(centre)


def test_corner_tet_quality_closed_form():
    # Unit corner tet: r = 1 / (3 + sqrt 3) and R = sqrt(3) / 2, so 3 r/R = sqrt(3) - 1.
    assert tet_quality(UNIT_TET, np.array([[0, 1, 2, 3]]))[0] == pytest.approx(np.sqrt(3) - 1)


def test_tet_quality_matches_independent_radius_ratio():
    rng = np.random.default_rng(1)
    tets = rng.uniform(-1, 1, size=(200, 4, 3))
    tets[100:150] *= [1, 1, 1e-3]    # flat
    tets[150:] *= [1e3, 1, 1]        # needles
    expected = [_radius_ratio(p) for p in tets]
    q = tet_quality(tets.reshape(-1, 3), np.arange(800).reshape(-1, 4))
    np.testing.assert_allclose(q, expected, rtol=1e-8)


@pytest.mark.parametrize("p", [
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
    [[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]],
    [[1, 2, 3]] * 4,
], ids=["coplanar", "collinear", "coincident"])
def test_tet_without_volume_has_zero_quality(p):
    assert tet_quality(np.array(p, float), np.array([[0, 1, 2, 3]]))[0] == 0.0


def _prism(height, side=1.0):
    tri = side * np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    return np.vstack([np.c_[tri, np.zeros(3)], np.c_[tri, np.full(3, height)]])


WEDGE_NUMBERINGS = np.array([[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3], [2, 0, 1, 5, 3, 4],
                             [3, 5, 4, 0, 2, 1], [5, 4, 3, 2, 1, 0], [4, 3, 5, 1, 0, 2]])


@pytest.mark.parametrize("height,expected", [(0.25, 0.25), (1.0, 1.0), (4.0, 0.25)])
def test_equilateral_prism_quality_is_its_aspect_ratio(height, expected):
    q = wedge_quality(_prism(height), WEDGE_NUMBERINGS)
    np.testing.assert_allclose(q, expected, rtol=1e-14)


def test_wedge_quality_uses_the_worse_triangle():
    # Lower triangle: equilateral, side 1.  Upper triangle: apex at half height, so its
    # other two sides are sqrt(7)/4 and its shape quality is 0.8.
    p = _prism(1.0)
    p[5, 1] /= 2
    side_edge = (2 + np.sqrt(1 + 3 / 16)) / 3
    triangle_edge = (4 + np.sqrt(7) / 2) / 6
    q = wedge_quality(p, WEDGE_NUMBERINGS)
    np.testing.assert_allclose(q, 0.8 * triangle_edge / side_edge, rtol=1e-14)


def _upright_wedge_quality(side_edges):
    """Quality from edge lengths alone: unit equilateral base, upright side edges."""
    top = np.sqrt(1 + (side_edges - np.roll(side_edges, 1)) ** 2)
    s = top.sum() / 2
    area = np.sqrt(s * np.prod(s - top))     # Heron
    shape = 4 * np.sqrt(3) * area / np.sum(top ** 2)
    aspect = side_edges.mean() / ((3 + top.sum()) / 6)
    return shape * min(aspect, 1 / aspect)


def test_quality_is_invariant_under_similarity_and_renumbering():
    rng = np.random.default_rng(2)
    tet_numberings = np.array(list(permutations(range(4))))
    for _ in range(20):
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        turn *= np.linalg.det(turn)      # a rotation, not a reflection
        shift, scale = rng.uniform(-10, 10, size=3), 10 ** rng.uniform(-4, 4)

        tet = rng.uniform(-1, 1, size=(4, 3))
        q = tet_quality(scale * (tet @ turn + shift), tet_numberings)
        np.testing.assert_allclose(q, _radius_ratio(tet), rtol=1e-8)

        side_edges = rng.uniform(0.2, 3.0, size=3)
        wedge = _prism(0.0)
        wedge[3:, 2] = side_edges
        q = wedge_quality(scale * (wedge @ turn + shift), WEDGE_NUMBERINGS)
        np.testing.assert_allclose(q, _upright_wedge_quality(side_edges), rtol=1e-10)


@pytest.mark.parametrize("n_elements,worst5", [(20, 0.01), (21, 0.015), (40, 0.015), (41, 0.02)])
def test_q_worst5_is_mean_of_worst_five_percent_rounded_up(n_elements, worst5):
    # Equilateral prisms of height 0.01, 0.02, ... have exactly these qualities.
    import admesh3d as am
    heights = 0.01 * np.random.default_rng(3).permutation(np.arange(1, n_elements + 1))
    m = am.Mesh(np.vstack([_prism(h) for h in heights]),
                np.arange(6 * n_elements).reshape(-1, 6), "wedge")
    assert m.quality_report().q_worst5 == pytest.approx(worst5)


def test_report_text():
    # Unit corner tet: quality sqrt(3) - 1, volume 1/6.
    import admesh3d as am
    m = am.Mesh(UNIT_TET, np.array([[0, 1, 2, 3]]), "tetra")
    assert str(m.quality_report()).splitlines() == [
        "element type  tetra",
        "nodes         4",
        "elements      1",
        "q_min         0.7321",
        "q_mean        0.7321",
        "q_worst5      0.7321",
        "total volume  0.166667",
    ]
