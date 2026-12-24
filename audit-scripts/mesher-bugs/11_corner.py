"""Corner lost: _project nudges a fixed node by ~1e-9, _fixed_mask (1e-12) misses it, _cleanup jitters it away."""
from chk import *
rng = np.random.default_rng(1)
o_mask = D._fixed_mask
def rel(p, dom):
    f = dom.fixed_points(); 
    return np.min(np.linalg.norm(p[:, None]-f[None], axis=2), axis=1) < 1e-6*.25
hits = 0; tot = 0; first = None
for mi in (10, 1000, 3):
    lost = lostfix = 0; N = 12 if mi < 1000 else 40
    for i in range(N):
        lo = np.round(rng.uniform(0, 1, 3), 1); hi = np.round(lo + rng.uniform(.7, 1.2, 3), 1)
        b = Box(lo, hi)
        D._fixed_mask = o_mask; m, s = run('', b, .25, quiet=True, seed=i, max_iter=mi)
        D._fixed_mask = rel;    m2, s2 = run('', b, .25, quiet=True, seed=i, max_iter=mi)
        lost += s['fixmiss'] > 0; lostfix += s2['fixmiss'] > 0
        if s['fixmiss'] and (first is None or mi == 1000):
            first = 1; f = b.fixed_points(); dd = np.min(np.linalg.norm(m.nodes[:, None]-f[None], axis=2), axis=0)
            print(f"  e.g. Box({lo.tolist()},{hi.tolist()}) seed={i} max_iter={mi}: nearest node to each corner /h = {np.round(dd/.25,3).tolist()} vol {s['vol']:.5f} exact {b.volume:.5f}", flush=True)
    print(f"max_iter={mi}: boxes={N} with a missing corner: now={lost}, with relative mask tolerance={lostfix}", flush=True)
D._fixed_mask = o_mask
