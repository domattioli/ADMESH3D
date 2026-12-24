import sys, warnings, pickle, time
tag = sys.argv[1]
sys.path.insert(0, f"/tmp/claude-0/s/655504766887/scratchpad/viz/{tag}")
import numpy as np, admesh3d as am
from admesh3d import tetrahedralize as tz, Box, Sphere, FunctionDomain, Mesh
from admesh3d.domain import Domain
assert f"/viz/{tag}/" in am.__file__
out = {}
def case(name, f):
    t = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m = f()
            out[name] = dict(nodes=m.nodes, elements=m.elements, vol=float(m.volumes.sum()), warn=[str(x.message) for x in w])
            print(f"{tag} {name}: nodes {m.n_nodes} tets {m.n_elements} vol {m.volumes.sum():.4f} qmin {m.quality.min():.3f} warn {len(w)} {[str(x.message)[:90] for x in w]} {time.time()-t:.1f}s")
        except Exception as e:
            out[name] = dict(error=f"{type(e).__name__}: {e}"); print(f"{tag} {name}: {type(e).__name__}: {e}")
o = (5e5, 4e6, 0.)
case("ball_origin", lambda: tz(Sphere((0,0,0),1.), h_max=.3))
case("ball_far", lambda: tz(Sphere(o,1.), h_max=.3))
case("cube_origin", lambda: tz(Box((0,0,0),(1,1,1)), h_max=.2))
case("cube_far", lambda: tz(Box(o,(o[0]+1,o[1]+1,1.)), h_max=.2))
cube = Box((-1,)*3,(1,)*3)
nanout = lambda p: np.where(np.any(np.abs(p)>1,axis=1), np.nan, cube.sdf(p))
case("cube_ok", lambda: tz(cube, h_max=.5))
case("cube_nan", lambda: tz(FunctionDomain(nanout, cube.bbox), h_max=.5))
case("cube_nan3", lambda: tz(FunctionDomain(nanout, cube.bbox), h_max=.3))
class Ball(Domain):
    bbox = ((4.,)*3,(6.,)*3)
    def __init__(s, ip): s.ip = ip
    def sdf(s, p):
        if s.ip: p -= 5.
        else: p = p-5.
        return np.linalg.norm(p,axis=1)-1.
case("ball_plain", lambda: tz(Ball(False), h_max=.3))
case("ball_inplace", lambda: tz(Ball(True), h_max=.3))
class Shift(Domain):
    bbox = ((-1.,)*3,(1.,)*3)
    def sdf(s,p):
        p *= 1.0; p[:,2] *= 1.5
        return np.linalg.norm(p,axis=1)-1.
case("ellipsoid_inplace", lambda: tz(Shift(), h_max=.25))
case("slab_cap", lambda: tz(Box((0,0,0),(1,1,.1)), h_max=.2, max_nodes=1000))
empty = Sphere((0,0,0),1.) & Sphere((5,0,0),1.)
case("union_empty", lambda: tz(Sphere((0,0,0),1.) | empty, h_max=.3))
case("early_stop", lambda: tz(Box((0,0,0),(1,1,1)), h_max=.15, max_iter=20))
case("cube15", lambda: tz(Box((0,0,0),(1,1,1)), h_max=.15))
pickle.dump(out, open(f"{tag}.pkl","wb"))
