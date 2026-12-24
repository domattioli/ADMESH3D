import re
f='admesh3d/distmesh3d.py'; s=open(f).read()
s=s.replace('''        tets = Delaunay(p).simplices.astype(np.int64)
''','''        # Qhull works with squared coordinates, so far from the origin it loses
        # the digits that separate neighbouring nodes unless p is centred.
        tets = Delaunay(p - p.mean(axis=0)).simplices.astype(np.int64)
''')
s=s.replace('''ANNEAL_HALF_LIFE = 0.1
''','''ANNEAL_HALF_LIFE = 0.1
# Smallest finite-difference step in units of coordinate spacing (ulp).  Shorter
# steps would measure rounding error in the distance function, not its slope.
MIN_STEP_ULPS = 1e3
''')
s=s.replace('''    deps = np.sqrt(np.finfo(float).eps) * h0
    q = p[out]
''','''    q = p[out]
    deps = max(np.sqrt(np.finfo(float).eps) * h0,
               MIN_STEP_ULPS * np.spacing(np.max(np.abs(q))))
''')
open(f,'w').write(s)
f='tests/test_distmesh3d.py'; s=open(f).read()
s+='''

def _summary(m):
    return m.n_nodes, m.n_elements, m.volumes.sum(), m.quality.min()


def _cover_count(m, points):
    """How many tets of ``m`` contain each point (points near a face excluded)."""
    t = m.nodes[m.elements]
    inv = np.linalg.inv(np.swapaxes(t[:, 1:] - t[:, :1], 1, 2))
    lam = np.einsum("eij,nej->nei", inv, points[:, None] - t[None, :, 0])
    lam = np.concatenate([lam, 1.0 - lam.sum(axis=2, keepdims=True)], axis=2)
    near_face = np.any((np.abs(lam) < 1e-6) & np.all(lam > -1e-6, axis=2, keepdims=True),
                       axis=(1, 2))
    return np.sum(np.all(lam > 0, axis=2), axis=1)[~near_face]


@pytest.mark.parametrize("offset", [(1e6, 1e6, 1e6), (5e5, 4e6, 0.0), (-1e7, 0.0, 1e7)])
@pytest.mark.parametrize("shape", ["cube", "sphere"])
def test_mesh_is_the_same_far_from_the_origin(shape, offset):
    def domain(o):
        if shape == "cube":
            return Box(o, o + 1.0)
        return Sphere(o, 0.6)

    offset = np.array(offset)
    here = tetrahedralize(domain(np.zeros(3)), h_max=0.25)
    there = tetrahedralize(domain(offset), h_max=0.25)
    n0, e0, vol0, q0 = _summary(here)
    n1, e1, vol1, q1 = _summary(there)
    assert (n1, e1) == (n0, e0)
    assert vol1 == pytest.approx(vol0, rel=1e-5)
    assert q1 == pytest.approx(q0, rel=0.02)


def test_no_overlapping_tets_far_from_the_origin():
    offset = np.full(3, 1e6)
    m = tetrahedralize(Box(offset, offset + 1.0), h_max=0.25)
    points = offset + np.random.default_rng(0).uniform(0.01, 0.99, size=(2000, 3))
    count = _cover_count(m, points)
    assert len(count) > 1900 and np.all(count == 1)
'''
open(f,'w').write(s)
