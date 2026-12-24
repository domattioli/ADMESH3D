import sys,pickle,warnings; sys.path[:0]=["/home/user/ADMESH3D","/tmp/claude-0/s/655504766887/scratchpad/viz"]; warnings.simplefilter("ignore")
from shapes import *; from admesh3d.distmesh3d import boundary_faces, seed_points
D={"pear":(pear(),.04,.25,.3),"egg":(egg(),.04,.25,.3),"drilled":(drilled,.05,.3,.3)}
for nm in sys.argv[1:]:
    d,h0,hM,c=D[nm]; m=tetrahedralize(d,h_min=h0,h_max=hM,curvature_scale=c); lo,hi=.03,.4
    for _ in range(9):
        h=(lo*hi)**.5; lo,hi=(h,hi) if len(seed_points(d,h,h,h,None,0))>m.n_nodes else (lo,h)
    u=tetrahedralize(d,h_max=h); o={}
    for k,x in (("curv",m),("uni",u)):
        g=np.abs(d.sdf(x.nodes[boundary_faces(x.elements)].mean(1))); o[k]=dict(nodes=x.nodes,elements=x.elements,gap=g.max(),q=x.quality.min()); print(nm,k,x.n_nodes,"gap max %.4f mean %.4f"%(g.max(),g.mean()),"qmin %.3f vol %.4f"%(x.quality.min(),x.volumes.sum()))
    pickle.dump(o,open(f"/tmp/claude-0/s/655504766887/scratchpad/viz/c_{nm}.pkl","wb"))
