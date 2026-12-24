"""Convergence flag against max_iter; seeds left unprojected at small max_iter."""
from chk import *
for dom, h, nm, ex in ((Box((0,0,0),(1,1,1)), .15, 'cube.15', 1), (Sphere((0,0,0),1), .3, 'sphere.3', 4/3*np.pi)):
    for mi in (1, 2, 3, 5, 10, 20, 50, 100, 300, 1000, 3000):
        res = D.distmesh3d(dom, h, h, h, max_iter=mi)
        s = stats(res.nodes, res.tets, dom, h)
        cool = .5**(max(res.iterations-.4*mi,0)/(.1*mi))
        print(f"{nm} max_iter={mi}: converged={res.converged} it={res.iterations} last_move={res.move_history[-1]:.2g} move/cooling={res.move_history[-1]/cool:.2g} n={s['n']} volerr%={100*(s['vol']/ex-1):.3f} qmin={s['qmin']} qmean={s['qmean']} sdin/h={s['sdin']} sdout/h={s['sdout']} badedge={s['badedge']} kept={res.slivers_kept}", flush=True)
