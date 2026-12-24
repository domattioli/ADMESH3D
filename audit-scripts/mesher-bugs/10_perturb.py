"""Dents on a convex cube: boundary nodes jittered by _cleanup and never put back on the surface."""
from chk import *
cube = Box((0,0,0),(1,1,1))
orig = D._cleanup
rec = {}
def spy(p, tets, domain, h0, geps, fm, rng):
    b = np.unique(D.boundary_faces(tets)); rec['before'] = -domain.sdf(p[b]).min()/h0
    rec['sl'] = len(D._slivers(p, tets)); rec['vol0'] = tet_signed_volumes(p, tets).sum()
    return orig(p, tets, domain, h0, geps, fm, rng)
D._cleanup = spy
for h, N in ((.25, 40), (.15, 8)):
    for s in range(N):
        m, st = run('', cube, h, quiet=True, seed=s)
        if st['sdin'] > .001 or abs(st['vol']-1) > 1e-6:
            print(f"h={h} seed={s}: slivers before cleanup={rec['sl']} deepest boundary node before={rec['before']:.2g}h after={st['sdin']}h; volume before={rec['vol0']:.6f} after={st['vol']:.6f}", flush=True)
