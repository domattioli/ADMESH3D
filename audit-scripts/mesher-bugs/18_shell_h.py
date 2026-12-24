"""Overlapping boxes: is the non-manifold shell a coarse-h artefact, and where are the bad edges?"""
from chk import *
dom = Box((0,0,0),(1,1,1))|Box((.5,.5,.5),(1.5,1.5,1.5))
for h in (.25, .2, .15, .12):
    out = []
    for s in range(4 if h > .12 else 2):
        m, st = run('', dom, h, quiet=True, seed=s, exact=1.875)
        bf = D.boundary_faces(m.elements); e = np.sort(bf[:, [[0,1],[1,2],[0,2]]].reshape(-1,2),axis=1)
        ue, c = np.unique(e, axis=0, return_counts=True); mid = m.nodes[ue[c!=2]].mean(1)
        # distance of the midpoint to the surfaces of both boxes: both ~0 on the re-entrant curve
        r = np.max([np.abs(dom.a.sdf(mid)), np.abs(dom.b.sdf(mid))], axis=0)/h if len(mid) else []
        out.append((st['badedge'], st['volerr%'], np.round(r, 2).tolist()))
    print(f"h={h}: (bad edges, volerr%, distance/h of each bad edge from the re-entrant curve) {out}", flush=True)
