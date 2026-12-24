"""Do fixed corner nodes move, and does _fixed_mask still find them? Random boxes, plus corner presence."""
from chk import *
rng = np.random.default_rng(0)
rows = []
seen = {}
orig = D._fixed_mask
def spy(p, dom):
    m = orig(p, dom); seen['hits'] = int(m.sum()); return m
D._fixed_mask = spy
for off in (0, 1, 1e2, 1e4, 1e5):
    lost = moved = missc = 0; worst = 0
    N = 12
    for i in range(N):
        lo = rng.uniform(-1, 1, 3) + off; hi = lo + rng.uniform(.7, 1.3, 3)
        b = Box(lo, hi)
        m, s = run('', b, .3, quiet=True, seed=i)
        f = b.fixed_points()
        dd = np.min(np.linalg.norm(m.nodes[:, None]-f[None], axis=2), axis=0)
        exact = [any(np.array_equal(n, c) for n in m.nodes) for c in f]
        moved += sum(not e for e in exact); worst = max(worst, dd.max()); lost += (seen['hits'] < 8); missc += s['fixmiss']
    print(f"off {off:g}: boxes={N} runs where _fixed_mask finds <8 corners={lost}; corners not bit-exact={moved}/{8*N}; max corner drift={worst:.3g}; corners missing (>1e-6h)={missc}", flush=True)
