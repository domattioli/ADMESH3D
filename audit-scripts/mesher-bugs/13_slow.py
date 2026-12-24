"""Where time goes in a sliver-heavy cleanup, and the zero-interior convergence exit."""
from chk import *
import cProfile, pstats
for nm, dom, h in (('shell t=.1', Sphere((0,0,0),1)-Sphere((0,0,0),.9), .2), ('shell t=.12', Sphere((0,0,0),1)-Sphere((0,0,0),.88), .2), ('shell t=.2', Sphere((0,0,0),1)-Sphere((0,0,0),.8), .2), ('ball .3', FunctionDomain(lambda p: np.linalg.norm(p,axis=1)-.3, ((-1,)*3,(1,)*3)), .4)):
    r = D.distmesh3d(dom, h, h, h); print(nm, 'iterations', r.iterations, 'converged', r.converged, 'last moves', ['%.2g' % x for x in r.move_history[-3:]], flush=True)
b = Box((.3,.1,.9),(1.1,.9,1.8))
for mi in (3, 10, 1000):
    pr = cProfile.Profile(); t = time.time(); pr.enable(); r = D.distmesh3d(b, .2, .25, .25, max_iter=mi, seed=0); pr.disable()
    st = pstats.Stats(pr); calls = {k[2]: v[0] for k, v in st.stats.items() if 'distmesh3d.py' in k[0]}
    cum = {k[2]: round(v[3], 2) for k, v in st.stats.items() if 'distmesh3d.py' in k[0]}
    print(f"max_iter={mi}: {time.time()-t:.1f}s n={len(r.nodes)} _closed_shell calls={calls.get('_closed_shell')} time={cum.get('_closed_shell')}s _remove_boundary_slivers={cum.get('_remove_boundary_slivers')}s", flush=True)
