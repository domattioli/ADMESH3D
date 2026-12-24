"""Instant 'converged' with no interior nodes, projection residual, max_nodes bypass, ignored size_fn."""
from chk import *
print('--- iterations when few or no interior nodes')
for nm, dom, h in (('shell t=.1', Sphere((0,0,0),1)-Sphere((0,0,0),.9), .2), ('shell t=.12', Sphere((0,0,0),1)-Sphere((0,0,0),.88), .2), ('shell t=.2', Sphere((0,0,0),1)-Sphere((0,0,0),.8), .2),
                   ('ball .3 in bbox 2', FunctionDomain(lambda p: np.linalg.norm(p,axis=1)-.3, ((-1,)*3,(1,)*3)), .4), ('ball .5 in bbox 2', FunctionDomain(lambda p: np.linalg.norm(p,axis=1)-.5, ((-1,)*3,(1,)*3)), .4)):
    tr = []
    h0 = min(h, min(np.ptp(np.array(dom.bbox),axis=0))/4)
    r = D.distmesh3d(dom, h0, h, h, callback=lambda it, p: tr.append(int((dom.sdf(p) < -.1*h0).sum())), callback_every=1)
    s = stats(r.nodes, r.tets, dom, h)
    print(f"{nm}: iterations={r.iterations} converged={r.converged} interior nodes at each iteration={tr[:6]} n={s['n']} e={s['e']} qmin={s['qmin']} qmean={s['qmean']} badedge={s['badedge']} kept={r.slivers_kept}")
print('--- nodes outside the domain (one Newton step), largest sdf/h over all nodes')
B = Box
for nm, dom, h in (('L', B((0,0,0),(1,1,1))-B((.5,.5,-1),(2,2,2)), .2), ('sphere&box', Sphere((0,0,0),1)&B((0,0,0),(2,2,2)), .2), ('lens', Sphere((0,0,0),1)&Sphere((1.2,0,0),1), .2), ('ball-cyl', Sphere((0,0,0),1)-Cylinder((0,0,0),.4,3), .25)):
    for s in range(3):
        m, _ = run('', dom, h, quiet=True, seed=s)
        d = dom.sdf(m.nodes); print(f"{nm} seed={s}: max sdf/h={d.max()/h:.4f}  nodes with sdf>0.001h: {(d>.001*h).sum()} of {m.n_nodes}", flush=True)
print('--- max_iter=1 leaves seeds outside?')
for s in range(5):
    m, st = run('', Sphere((0,0,0),1), .3, quiet=True, seed=s, max_iter=1); print(s, st['sdout'], st['sdin'], st['vol'])
print('--- api lane: max_nodes guard uses h_max, not the capped h0')
run('Box(1,1,.1) h=.2 max_nodes=100', Box((0,0,0),(1,1,.2)), .2, max_nodes=100, max_iter=3)
print('--- api lane: size_fn without h_min')
m, s = run('size_fn 0.1..', Box((0,0,0),(1,1,1)), .25, size_fn=lambda p: np.where(p[:,0]<.5,.1,.25), max_iter=50)
