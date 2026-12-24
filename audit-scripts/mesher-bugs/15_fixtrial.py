"""Trial fixes by monkeypatch, to learn whether output changes for good inputs. Nothing here touches the repo."""
from chk import *
from scipy.spatial import Delaunay
import sys
B=Box
o_t, o_p = D.triangulate, D._project
def tri(rule):
    def f(p, domain, h0, geps):
        if len(p) < 4: return np.empty((0,4), np.int64)
        try: t = Delaunay(p).simplices.astype(np.int64)
        except Exception: return np.empty((0,4), np.int64)
        c = domain.sdf(p[t].mean(1))
        t = t[rule(p, t, c, h0, geps)]
        t, v = D._orient(p, t)
        return t[v > 1e-12*h0**3]
    return f
rules = {'now': None,
 'eps 1e-3': lambda p,t,c,h0,g: c < -1e-3*h0,
 'good q>=.3': lambda p,t,c,h0,g: (c < -g) | ((c < -1e-3*h0) & (tet_quality(p,t) >= .3))}
def proj_iter(p, domain, h0):
    for _ in range(5):
        d = domain.sdf(p)
        if not np.any(d > 1e-3*h0) and _ > 0: break
        p = o_p(p, domain, h0)
    return p
doms = {'cube.25': (B((0,0,0),(1,1,1)), .25, 1), 'sphere.3': (Sphere((0,0,0),1), .3, 4/3*np.pi), 'cyl.3': (Cylinder((0,0,0),1,2), .3, 2*np.pi),
 'L.2': (B((0,0,0),(1,1,1))-B((.5,.5,-1),(2,2,2)), .2, .75), 'box|box': (B((0,0,0),(1,1,1))|B((.5,.5,.5),(1.5,1.5,1.5)), .25, 1.875),
 'ball-cyl': (Sphere((0,0,0),1)-Cylinder((0,0,0),.4,3), .25, None), 'shell.2': (Sphere((0,0,0),1)-Sphere((0,0,0),.8), .2, 4/3*np.pi*(1-.512))}
base = {}
for rn, rule in rules.items():
    for pn, pj in (('', o_p), ('+projiter', proj_iter)):
        if pn and rn == 'eps 1e-3': continue
        D.triangulate = o_t if rule is None else tri(rule); D._project = pj
        for n,(d,h,ex) in doms.items():
            R = [run(n,d,h,quiet=True,seed=s) for s in range(4)]
            S = [s for m,s in R if m]
            if not S: print(rn+pn, n, 'EXC'); continue
            key = [m.nodes.tobytes()+m.elements.tobytes() for m,_ in R if m]
            base.setdefault(n, key)
            print(f"{rn+pn:22s}{n:9s} identical to now={sum(a==b for a,b in zip(key,base[n]))}/4 vol={np.mean([s['vol'] for s in S]):.5f} exact={ex if ex is None else round(ex,5)} qmin={min(s['qmin'] for s in S)} qmean={np.mean([s['qmean'] for s in S]):.3f} deep={max(s['sdin'] for s in S)} out={max(s['sdout'] for s in S):.2g} badedge={[s['badedge'] for s in S]}", flush=True)
