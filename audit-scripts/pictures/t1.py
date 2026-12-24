import sys,time; sys.path[:0]=["/home/user/ADMESH3D","/tmp/claude-0/s/655504766887/scratchpad/viz"]
import warnings
from shapes import *; from admesh3d.sizing import curvature_size, _surface_points, _max_curvature
from admesh3d.distmesh3d import distmesh3d, seed_points
from admesh3d.quality import tet_quality, tet_signed_volumes
for nm,d,h0,hM,ex in (("ball r1",Sphere((0,0,0),1.),.05,.3,4.18879),("egg",egg(),.04,.25,.7330),("pear",pear(),.04,.25,None),("cube",Box((0,0,0),(1,1,1)),.04,.25,1),("drilled",drilled,.05,.3,None)):
    t=time.time(); fn=curvature_size(d,h0,h0,hM,.3,.2); t1=time.time()-t
    s=seed_points(d,h0,h0,hM,fn,0)
    r=distmesh3d(d,h0,h0,hM,size_fn=fn)
    q=tet_quality(r.nodes,r.tets); v=tet_signed_volumes(r.nodes,r.tets).sum()
    print(nm,"field %.2fs"%t1,"seeds",len(s),"n",len(r.nodes),"tets",len(r.tets),"it",r.iterations,r.converged,"kept",r.slivers_kept,"q min %.3f mean %.3f"%(q.min(),q.mean()),"vol",round(v,4),ex,"total %.1fs"%(time.time()-t),flush=True)
