"""Shared mesh checker for the core lane. Run from the core worktree root."""
import sys, time, warnings
import numpy as np
sys.path.insert(0, '/tmp/claude-0/s/655504766887/scratchpad/wt/core')
import admesh3d as am
from admesh3d import distmesh3d as D
from admesh3d import Box, Sphere, Cylinder, tetrahedralize
from admesh3d.domain import FunctionDomain
from admesh3d.quality import tet_quality, tet_signed_volumes
assert '/wt/core/' in am.__file__, am.__file__

def stats(p, t, dom, h, fixed=None):
    f = np.sort(t[:, D._TET_FACES].reshape(-1, 3), axis=1)
    u, c = np.unique(f, axis=0, return_counts=True)
    bf = u[c == 1]
    e = np.sort(bf[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1)
    ue, ec = np.unique(e, axis=0, return_counts=True)
    b = np.unique(bf)
    sd = dom.sdf(p[b])
    fx = dom.fixed_points() if fixed is None else fixed
    miss = 0
    if len(fx):
        dd = np.min(np.linalg.norm(p[:, None] - fx[None], axis=2), axis=0)
        miss = int((dd > 1e-6 * h).sum())
    from scipy.spatial import cKDTree
    nn = cKDTree(p).query(p, k=2)[0][:, 1].min()
    q = tet_quality(p, t)
    return dict(n=len(p), e=len(t), vol=float(tet_signed_volumes(p, t).sum()), vmin=float(tet_signed_volumes(p, t).min()),
                qmin=round(float(q.min()), 4), qmean=round(float(q.mean()), 3), orphan=len(p) - len(np.unique(t)),
                face3=int((c > 2).sum()), badedge=int((ec != 2).sum()), fixmiss=miss,
                sdin=round(float(-sd.min() / h), 4), sdout=float('%.3g' % (sd.max() / h)), nn=round(float(nn / h), 3))

def run(name, dom, h, quiet=False, fixed=None, exact=None, **k):
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            m = tetrahedralize(dom, h_max=h, **k)
        except Exception as ex:
            print(f"{name}: EXC {type(ex).__name__}: {str(ex)[:140]}", flush=True)
            return None, None
    s = stats(m.nodes, m.elements, dom, h, fixed)
    if exact: s['volerr%'] = round(100 * (s['vol'] / exact - 1), 3)
    if not quiet:
        print(name, s, f"t={time.time()-t0:.1f}", [str(x.message)[:52] for x in w], flush=True)
    return m, s
