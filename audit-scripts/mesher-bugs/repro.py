"""python repro.py <case>: one short reproduction per finding. Run from the core worktree root."""
from chk import *
B, S, C = Box, Sphere, Cylinder
def show(nm, dom, h, ex=None, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m = tetrahedralize(dom, h_max=h, **k)
        except Exception as e: print(f"{nm}: {type(e).__name__}: {e}"); return
    s = stats(m.nodes, m.elements, dom, h)
    print(f"{nm}: n={s['n']} e={s['e']} vol={s['vol']:.5f}" + (f" exact={ex:.5f}" if ex else '') + f" qmin={s['qmin']} dent={s['sdin']}h outside={s['sdout']}h badedge={s['badedge']} warnings={[str(x.message)[:45] for x in w]}")
def offset():
    for o in (0, 1e6, 1e7, 1e8): show(f'cube at {o:g}', B((o,)*3,(o+1,)*3), .25, 1)
    show('cube at (1e6,1e6,0)', B((1e6,1e6,0),(1e6+1,1e6+1,1)), .25, 1)
    for o in (0, 1e7, 1e8): show(f'sphere at {o:g}', S((o,)*3,1), .3, 4/3*np.pi)
def filter():
    show('box|box', B((0,0,0),(1,1,1))|B((.5,.5,.5),(1.5,1.5,1.5)), .25, 1.875)
    show('L', B((0,0,0),(1,1,1))-B((.5,.5,-1),(2,2,2)), .2, .75)
    show('shell t=.1', S((0,0,0),1)-S((0,0,0),.9), .2, 4/3*np.pi*(1-.729))
    show('cube seed 29', B((0,0,0),(1,1,1)), .25, 1, seed=29)
    show('box corner lost', B((.1,.8,.7),(1.2,1.6,1.8)), .25, .968, seed=8, max_iter=10)
def flag():
    for mi in (20, 50, 100, 1000): show(f'cube max_iter={mi}', B((0,0,0),(1,1,1)), .15, 1, max_iter=mi)
def nointerior():
    d = S((0,0,0),1)-S((0,0,0),.8); r = D.distmesh3d(d, .2, .2, .2)
    print('shell t=.2: iterations', r.iterations, 'converged', r.converged, 'last three moves/h0', ['%.3g' % x for x in r.move_history[-3:]], 'dptol 0.001')
def dent():
    for s in (0, 13, 18): show(f'cube seed={s}', B((0,0,0),(1,1,1)), .25, 1, seed=s)
def outside():
    show('sphere&box', S((0,0,0),1)&B((0,0,0),(2,2,2)), .2, np.pi/6); show('L', B((0,0,0),(1,1,1))-B((.5,.5,-1),(2,2,2)), .2, .75, seed=1)
def empty():
    show('r=.02 ball in a 2x2x2 bbox', FunctionDomain(lambda p: np.linalg.norm(p-.0625,axis=1)-.02, ((-1,)*3,(1,)*3)), .5)
def scaled():
    for k in (.01, .1, .3, 1, 10): show(f'sdf x{k}', FunctionDomain((lambda k: lambda p: k*(np.linalg.norm(p,axis=1)-1))(k), ((-1,)*3,(1,)*3)), .3, 4/3*np.pi)
def centred():
    import scipy.spatial as ss
    class CD:
        def __init__(s, p): s.simplices = ss.Delaunay(p-p.mean(0)).simplices
    for d, h in ((B((0,0,0),(1,1,1)), .25), (S((0,0,0),1), .3)):
        D.Delaunay = ss.Delaunay; a, _ = run('', d, h, quiet=True); D.Delaunay = CD; b, _ = run('', d, h, quiet=True)
        print('centred Delaunay at the origin, nodes bit-identical:', a.nodes.shape == b.nodes.shape and np.array_equal(a.nodes, b.nodes), a.n_elements, b.n_elements)
globals()[sys.argv[1]]()
