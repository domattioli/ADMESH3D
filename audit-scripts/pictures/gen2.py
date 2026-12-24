import sys, pickle, importlib.util; tag = sys.argv[1]
sys.path.insert(0, f"/tmp/claude-0/s/655504766887/scratchpad/viz/{tag}")
import numpy as np, admesh3d as am
assert f"/viz/{tag}/" in am.__file__
from admesh3d import read_vtu
from admesh3d.quality import wedge_signed_volumes
out = {}
for f in ("a","b","two"):
    try: m = read_vtu(f"{f}.vtu"); out[f] = dict(nodes=m.nodes, elements=m.elements, vol=float(m.volumes.sum())); print(tag, f, m.n_nodes, m.n_elements, m.volumes.sum())
    except Exception as e: out[f] = dict(error=f"{type(e).__name__}: {e}"); print(tag, f, out[f])
W = np.array([[0,0,0],[1,0,0],[0,1,0],[.3,-.2,1],[1.1,.5,1.2],[-.4,.8,.9]])
R = np.array([[0,1,2,3,4,5],[1,2,0,4,5,3],[2,0,1,5,3,4],[3,5,4,0,2,1],[5,4,3,2,1,0],[4,3,5,1,0,2]])
v = wedge_signed_volumes(W, R); out["wedge"] = v; print(tag, "wedge", v)
pickle.dump(out, open(f"{tag}2.pkl","wb"))
