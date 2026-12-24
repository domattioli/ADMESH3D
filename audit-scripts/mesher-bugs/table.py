"""python table.py <root of a source tree> <label>: before/after rows for the standard cases, saved as npz for bit comparison."""
import sys, time, warnings, hashlib, json, os
root, label = sys.argv[1], sys.argv[2]
only = sys.argv[3].split(',') if len(sys.argv) > 3 else None
sys.path.insert(0, root)
import numpy as np, admesh3d as am
assert os.path.realpath(am.__file__).startswith(os.path.realpath(root)), am.__file__
from admesh3d import Box, Sphere, Cylinder, tetrahedralize
from admesh3d.domain import FunctionDomain
B, S = Box, Sphere
o = 1e6
cases = {
 'cube h=.1': (B((0,0,0),(1,1,1)), dict(h_max=.1)),
 'sphere h=.15': (S((0,0,0),1), dict(h_max=.15)),
 'README ball': (S((0,0,0),1)-Cylinder((0,0,0),.3,3.), dict(h_min=.1,h_max=.15)),
 'graded cube': (B((0,0,0),(1,1,1)), dict(h_min=.1,h_max=.25,size_fn=lambda p: np.where(p[:,0]<.5,.1,.25))),
 'cube at 1e6': (B((o,)*3,(o+1,)*3), dict(h_max=.25)),
 'sphere at 1e8': (S((1e8,)*3,1), dict(h_max=.3)),
 'cube h=.15 max_iter=20': (B((0,0,0),(1,1,1)), dict(h_max=.15,max_iter=20)),
 'shell t=.2 h=.2': (S((0,0,0),1)-S((0,0,0),.8), dict(h_max=.2)),
 'cube h=.25 seed 18': (B((0,0,0),(1,1,1)), dict(h_max=.25,seed=18)),
 'sphere&box h=.2': (S((0,0,0),1)&B((0,0,0),(2,2,2)), dict(h_max=.2)),
 'box|box h=.25': (B((0,0,0),(1,1,1))|B((.5,.5,.5),(1.5,1.5,1.5)), dict(h_max=.25)),
 'tiny ball in big bbox': (FunctionDomain(lambda p: np.linalg.norm(p-.0625,axis=1)-.02, ((-1,)*3,(1,)*3)), dict(h_max=.5)),
}
out = {}
for n, (d, k) in cases.items():
    if only and n not in only: continue
    t = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: m = tetrahedralize(d, **k)
        except Exception as e: out[n] = dict(err=f"{type(e).__name__}: {e}"); print(label, '|', n, '|', out[n]['err'], flush=True); continue
    hh = hashlib.sha1(m.nodes.tobytes()+m.elements.tobytes()).hexdigest()[:10]
    out[n] = dict(n=m.n_nodes, e=m.n_elements, vol=round(float(m.volumes.sum()),6), qmin=round(float(m.quality.min()),4), qmean=round(float(m.quality.mean()),4), warn=[str(x.message)[:60] for x in w], sha=hh)
    print(label, '|', n, '|', ' | '.join(str(v) for v in out[n].values()), f'| {time.time()-t:.1f}s', flush=True)
p = f'/tmp/claude-0/s/655504766887/scratchpad/tmp-core/table_{label}.json'
old = json.load(open(p)) if os.path.exists(p) else {}
old.update(out); json.dump(old, open(p,'w'), indent=1)
