import sys, os, pickle, warnings
root, out = sys.argv[1:3]; sys.path.insert(0, root)
import numpy as np, admesh3d as am
from admesh3d import Box as B, Sphere as S, Cylinder as C, tetrahedralize
warnings.simplefilter('ignore')
u=B((0,0,0),(1,1,1)); R={}
def go(k,d,**kw):
    m=tetrahedralize(d,**kw); R[k]=(m.nodes,m.elements)
for s in range(6):
    go(f'cube.25 {s}',u,h_max=.25,seed=s); go(f'sph.3 {s}',S((0,0,0),1),h_max=.3,seed=s); go(f'cyl.3 {s}',C((0,0,0),1,2),h_max=.3,seed=s)
    go(f'L {s}',u-B((.5,.5,-1),(2,2,2)),h_max=.2,seed=s); go(f'bb {s}',u|B((.5,)*3,(1.5,)*3),h_max=.25,seed=s)
go('cube.1',u,h_max=.1); go('sph.15',S((0,0,0),1),h_max=.15); go('ball',S((0,0,0),1)-C((0,0,0),.3,3.),h_min=.1,h_max=.15)
go('graded',u,h_min=.1,h_max=.25,size_fn=lambda p: np.where(p[:,0]<.5,.1,.25))
pickle.dump(R,open(out,'wb'))
