"""Trial: after the jitter in _cleanup put former surface nodes back on the surface (both signs)."""
from chk import *
cube = Box((0,0,0),(1,1,1)); o_c, o_p = D._cleanup, D._project
def c2(p, t, domain, h0, geps, fm, rng):
    on = [np.abs(domain.sdf(p)) < 1e-3*h0]
    def pj(q, dom, h):
        q = o_p(q, dom, h)
        if len(on[0]) != len(q): return q
        d = dom.sdf(q); deps = 1.5e-8*h; m = on[0]; g = np.stack([(dom.sdf(q[m]+deps*np.eye(3)[k])-d[m])/deps for k in range(3)],1)
        q = q.copy(); q[m] -= (d[m]/np.maximum((g**2).sum(1),1e-30))[:,None]*g; return q
    D._project = pj
    try: return o_c(p, t, domain, h0, geps, fm, rng)
    finally: D._project = o_p
for h, seeds in ((.25, (0, 13, 18, 39)), (.15, (0, 1, 3))):
    for s in seeds:
        D._cleanup = o_c; m, a = run('', cube, h, quiet=True, seed=s)
        D._cleanup = c2; m2, b = run('', cube, h, quiet=True, seed=s)
        print(f"h={h} seed={s}: now vol={a['vol']:.6f} dent={a['sdin']}h qmin={a['qmin']} | trial vol={b['vol']:.6f} dent={b['sdin']}h qmin={b['qmin']} identical={np.array_equal(m.nodes,m2.nodes)}", flush=True)
