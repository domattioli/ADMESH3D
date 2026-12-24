"""Which filter removes the tets behind each boundary face that has a deep node?"""
from chk import *
from scipy.spatial import Delaunay
B=Box
cases = {
 'cyl s0': (Cylinder((0,0,0),1,2), .3, 0),
 'box|box': (B((0,0,0),(1,1,1))|B((.5,.5,.5),(1.5,1.5,1.5)), .25, 0),
 'box-box': (B((0,0,0),(1,1,1))-B((.5,.5,.5),(2,2,2)), .2, 0),
 'L': (B((0,0,0),(1,1,1))-B((.5,.5,-1),(2,2,2)), .2, 0),
}
log = []
orig = D._remove_boundary_slivers
def spy(p, tets, h0, **k):
    out = orig(p, tets, h0, **k)
    a = {tuple(sorted(t)) for t in tets.tolist()}; b = {tuple(sorted(t)) for t in out.tolist()}
    log.append((p, a - b, D._closed_shell(tets), int((tet_quality(p,tets)<D.Q_MIN).sum())))
    return out
D._remove_boundary_slivers = spy
for name, (dom, h, seed) in cases.items():
    log.clear()
    m, s = run(name, dom, h, seed=seed)
    p, t = m.nodes, m.elements
    print('  cleanup calls: (removed, shell closed before, slivers before)', [(len(r), c, k) for _, r, c, k in log])
    full = Delaunay(p).simplices
    have = {tuple(sorted(x)) for x in t.tolist()}
    h0 = min(h, min(np.array(dom.bbox[1])-np.array(dom.bbox[0]))/4)
    sd = dom.sdf(p)
    bf = D.boundary_faces(t)
    deep = [tuple(f) for f in bf.tolist() if sd[f].min() < -.05*h0]
    ds = set(deep)
    miss = np.array([x for x in full.tolist() if tuple(sorted(x)) not in have])
    vol = np.abs(tet_signed_volumes(p, miss)); q = tet_quality(p, miss); cs = dom.sdf(p[miss].mean(1))
    print('  deep boundary faces', len(deep), ' dropped hull tets', len(miss))
    n = 0
    for i, x in enumerate(miss):
        fs = [tuple(sorted(np.delete(x, k))) for k in range(4)]
        if any(f in ds for f in fs):
            n += 1
            if n <= 8:
                print('   dropped tet: vol/h0^3=%.3g q=%.3g cen sdf/h0=%.3g node sdf/h0=%s' % (vol[i]/h0**3, q[i], cs[i]/h0, np.round(sd[x]/h0, 3)))
    print('   n', n)
