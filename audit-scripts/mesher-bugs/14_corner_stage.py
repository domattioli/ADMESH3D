"""At which stage does the fixed corner leave the mesh?"""
from chk import *
b = Box([0.1,0.8,0.7],[1.2,1.6,1.8]); h0 = .2; f = b.fixed_points()
def have(p, t):
    if len(t) == 0: return -1
    u = p[np.unique(t)]; return int((np.min(np.linalg.norm(u[:,None]-f[None],axis=2),axis=0) < 1e-6).sum())
o_r, o_t, o_c = D._remove_boundary_slivers, D.triangulate, D._cleanup
inclean = [False]
def r(p, t, h0, **k):
    out = o_r(p, t, h0, **k)
    a, c = have(p, t), have(p, out)
    if c < a:
        gone = {tuple(sorted(x)) for x in t.tolist()} - {tuple(sorted(x)) for x in out.tolist()}
        ci = np.flatnonzero(np.min(np.linalg.norm(p[:,None]-f[None],axis=2),axis=1) < 1e-6)
        for g in gone:
            if set(g) & set(ci.tolist()) and not (set(g)&set(ci.tolist())) <= set(np.unique(out)):
                print('    removed tet with corner: q=%.4f vol/h0^3=%.4g; other tets at the corner before removal=%d' % (tet_quality(p, np.array([g]))[0], abs(tet_signed_volumes(p, np.array([g]))[0])/h0**3, sum((t == c).any(1).sum() for c in set(g)&set(ci.tolist()))))
    print(f'  _remove_boundary_slivers: corners used {a} then {c}, tets {len(t)} then {len(out)}'); return out
def tr(p, *a):
    t = o_t(p, *a)
    if inclean[0]: print('  cleanup triangulate: corners used', have(p, t))
    return t
def c(p, t, *a):
    inclean[0] = True; print('  into cleanup: corners used', have(p, t)); return o_c(p, t, *a)
D._remove_boundary_slivers, D.triangulate, D._cleanup = r, tr, c
m, s = run('box', b, .25, seed=8, max_iter=10)
inclean[0] = False
