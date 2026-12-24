import sys,time,subprocess,pickle,warnings,json; sys.path[:0]=["/home/user/ADMESH3D","/tmp/claude-0/s/655504766887/scratchpad/viz"]; warnings.simplefilter("ignore")
import numpy as np, gmsh, tetgen, pytetwild
from shapes import egg, drilled; from admesh3d import tetrahedralize; from admesh3d.sizing import curvature_size
from admesh3d.quality import tet_quality; from admesh3d.distmesh3d import boundary_faces
nm=sys.argv[1]; d,h0,hM,ex={"egg":(egg(),.04,.25,4/3*np.pi*.175),"drilled":(drilled,.05,.3,4/3*np.pi*(1-.0625)**1.5)}[nm]
def dih(p,t):
    x=p[t]; F=[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]; n=[]
    for f in F:
        a=np.cross(x[:,f[1]]-x[:,f[0]],x[:,f[2]]-x[:,f[0]]); n.append(a/np.linalg.norm(a,axis=1,keepdims=True))
    s=np.sign(np.einsum("ij,ij->i",n[0],x[:,0]-x[:,1])); 
    return np.degrees(np.stack([np.pi-np.arccos(np.clip((n[i]*n[j]).sum(1),-1,1)) for i in range(4) for j in range(i)],1))
rows=[]
def rep(tool,p,t,sec):
    p,t=np.asarray(p,float),np.asarray(t,int); v=np.einsum("ij,ij->i",np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]),p[t[:,3]]-p[t[:,0]])/6
    t=t.copy(); t[v<0]=t[v<0][:,[0,1,3,2]]; q=tet_quality(p,t); a=dih(p,t); g=np.abs(d.sdf(p[boundary_faces(t)].mean(1)))
    r=dict(shape=nm,tool=tool,nodes=len(np.unique(t)),tets=len(t),sec=round(sec,2),qmean=round(q.mean(),3),qmin=round(q.min(),3),bad=round(100*np.mean(a.min(1)<10),2),dihmin=round(a.min(),1),vol=round(100*(np.abs(v).sum()/ex-1),2),gap=round(g.max(),4)); rows.append(r); print(json.dumps(r),flush=True)
t0=time.time(); m=tetrahedralize(d,h_min=h0,h_max=hM); rep("admesh3D",m.nodes,m.elements,time.time()-t0)
def gm(alg=1,dim=3):
    gmsh.initialize(["-noenv"]); gmsh.option.setNumber("General.Terminal",0); o=gmsh.option.setNumber; O=gmsh.model.occ
    if nm=="egg": s=O.addSphere(0,0,0,1); O.dilate([(3,s)],0,0,0,1,.5,.35)
    else: O.cut([(3,O.addSphere(0,0,0,1))],[(3,O.addCylinder(0,0,-1.5,0,0,3,.25))])
    O.synchronize(); o("Mesh.MeshSizeFromCurvature",21); o("Mesh.MeshSizeMin",h0); o("Mesh.MeshSizeMax",hM); o("Mesh.Algorithm3D",alg); o("General.NumThreads",1)
    t0=time.time(); gmsh.model.mesh.generate(dim); s=time.time()-t0
    tag,x,_=gmsh.model.mesh.getNodes(); idx=np.zeros(int(max(tag))+1,int); idx[tag.astype(int)]=np.arange(len(tag))
    e=gmsh.model.mesh.getElementsByType(4 if dim==3 else 2)[1]; e=idx[np.asarray(e).astype(int)].reshape(-1,4 if dim==3 else 3); gmsh.finalize(); return x.reshape(-1,3),e,s
p,t,s=gm(); rep("Gmsh Delaunay",p,t,s)
try: p,t,s=gm(10); rep("Gmsh HXT",p,t,s)
except Exception as e: print("HXT",e)
p,f,sf=gm(dim=2); u=np.unique(f); R=-np.ones(len(p),int); R[u]=np.arange(len(u)); p,f=p[u],R[f]
try:
    g=tetgen.TetGen(p.copy(),f.astype(np.int32)); t0=time.time(); r=g.tetrahedralize(plc=True,quality=True,minratio=1.3,mindihedral=15,nobisect=True); rep("TetGen (Gmsh surface)",r[0],r[1][:,:4],time.time()-t0+sf)
except Exception as e: print("tetgen",type(e),e)
try:
    fn=curvature_size(d,h0,h0,hM,.3,.2); L=np.linalg.norm(np.ptp(p,axis=0))
    t0=time.time(); a,b=pytetwild.tetrahedralize(p,f.astype(np.int32),edge_length_abs=hM,epsilon=.005/L,num_threads=1,bg_vertices=m.nodes,bg_tets=m.elements.astype(np.int32),bg_values=fn(m.nodes)); rep("fTetWild (Gmsh surface)",a,b,time.time()-t0+sf)
except Exception as e: print("ftetwild",type(e),e)
lo,hi=.03,.5; n=m.n_elements
for _ in range(7):
    c=(lo*hi)**.5; subprocess.run(["./c",nm,str(c),".008",f"c_{nm}.txt"],check=True); L=open(f"c_{nm}.txt").read().split("\n"); x=np.array([l.split()[1:] for l in L[1:] if l],float).reshape(-1,3); p,i=np.unique(x,axis=0,return_inverse=True); k=len(x)//4
    if abs(k/n-1)<.1: break
    lo,hi=(c,hi) if k>n else (lo,c)
print("cgal size",c); rep("CGAL Mesh_3",p,i.reshape(-1,4),float(L[0]))
pickle.dump(rows,open(f"r_{nm}.pkl","wb"))
