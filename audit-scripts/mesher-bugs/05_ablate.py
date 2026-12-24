"""Offset cube/sphere: which of three absolute-precision spots breaks the mesh? Monkeypatch each alone and together."""
from chk import *
o_tri, o_proj, o_mask = D.triangulate, D._project, D._fixed_mask
import scipy.spatial as ss
class CDel:                       # Delaunay on centred coordinates
    def __init__(self, p): self.simplices = ss.Delaunay(p - p.mean(0)).simplices
def proj2(p, domain, h0):         # gradient step no smaller than 1e3 coordinate ulps
    d = domain.sdf(p); out = d > 0
    if not np.any(out): return p
    deps = max(np.sqrt(np.finfo(float).eps) * h0, 1e3*np.spacing(np.abs(p).max()))
    q = p[out]; dq = d[out]; g = np.empty_like(q)
    for k in range(3):
        st = np.zeros(3); st[k] = deps
        g[:, k] = (domain.sdf(q+st) - dq) / deps
    g2 = np.maximum((g**2).sum(1), 1e-30)
    p = p.copy(); p[out] = q - (dq/g2)[:, None]*g
    return p
def mask2(p, domain):
    f = np.asarray(domain.fixed_points(), float).reshape(-1, 3)
    if not len(f): return np.zeros(len(p), bool)
    d = np.min(np.linalg.norm(p[:, None]-f[None], axis=2), axis=1)
    return d < 1e-6*np.ptp(np.array(domain.bbox), axis=0).min()
for o in (1e6, 1e7, 1e8):
    for nm, a, b, c in (('base',0,0,0),('delaunay',1,0,0),('project',0,1,0),('mask',0,0,1),('del+proj',1,1,0),('all',1,1,1)):
        D.Delaunay = CDel if a else ss.Delaunay
        D._project = proj2 if b else o_proj
        D._fixed_mask = mask2 if c else o_mask
        for lab, dom, h, ex in (('cube', Box((o,)*3,(o+1,)*3), .25, 1), ('sph', Sphere((o,)*3,1), .3, 4/3*np.pi)):
            m, s = run('', dom, h, quiet=True, exact=ex)
            if m is None: continue
            fm = D._fixed_mask(m.nodes, dom).sum()
            print(f"{lab} off {o:g} {nm:9s} n={s['n']} e={s['e']} volerr%={s['volerr%']} qmin={s['qmin']} qmean={s['qmean']} sdin={s['sdin']} sdout={s['sdout']} badedge={s['badedge']} fixed-mask hits={fm}", flush=True)
