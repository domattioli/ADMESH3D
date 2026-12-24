import sys,time,pickle,warnings; sys.path[:0]=["/home/user/ADMESH3D","/tmp/claude-0/s/655504766887/scratchpad/viz"]
from shapes import *; from admesh3d.sizing import curvature_size, _surface_points
import admesh3d.sizing as sz
from admesh3d.distmesh3d import boundary_faces
r=np.array((1.,.5,.35))
def kmax(p):   # analytic larger principal curvature of the ellipsoid
    a,b,c=r; x=p; h=1/np.sqrt((x**2/r**4).sum(1)); K=h**4/(a*b*c)**2
    H=((a*a+b*b+c*c)-(x**2).sum(1))*h**3/(2*(a*b*c)**2)
    return H+np.sqrt(np.maximum(H*H-K,0))
def analytic():
    t=np.random.default_rng(0).normal(size=(4000,3)); p=t/np.linalg.norm(t/r,axis=1)[:,None]; k=kmax(p)
    for h0 in (.02,.04,.06):
        est=sz._max_curvature(egg(),p,h0); fn=curvature_size(egg(),h0,h0,.25,.3,.2); want=np.clip(.3/k,h0,.25); q=fn(p)/want
        print(f"h0 {h0}: curvature est/true pct1 {np.percentile(est/k,1):.3f} med {np.median(est/k):.3f} pct99 {np.percentile(est/k,99):.3f} | size/wanted pct1 {np.percentile(q,1):.3f} med {np.median(q):.3f} pct99 {np.percentile(q,99):.3f} max {q.max():.3f}")
def edges(m):
    f=boundary_faces(m.elements); e=np.unique(np.sort(f[:,[[0,1],[1,2],[0,2]]].reshape(-1,2),1),axis=0)
    a,b=m.nodes[e[:,0]],m.nodes[e[:,1]]; return f,np.linalg.norm(a-b,axis=1),(a+b)/2
def mesh():
    out={}
    for nm,d,h0,hM in (("egg",egg(),.04,.25),("pear",pear(),.04,.25)):
        t=time.time(); m=tetrahedralize(d,h_min=h0,h_max=hM,curvature_scale=.3); t=time.time()-t
        fn=curvature_size(d,h0,h0,hM,.3,.2); f,L,mid=edges(m); T=fn(mid)
        print(nm,m.n_nodes,"t %.1f"%t,"qmin %.3f"%m.quality.min())
        for lo,hi in ((.04,.05),(.05,.07),(.07,.1),(.1,.15),(.15,.26)):
            s=(T>=lo)&(T<hi)
            if s.sum()>9: print(f"   target {lo}-{hi}: {s.sum()} surface edges, length/target median {np.median((L/T)[s]):.2f}")
        # uniform mesh with about the same node count
        lo,hi=.03,.3
        for _ in range(9):
            h=(lo*hi)**.5; e=tetrahedralize(d,h_max=h,max_iter=1) if 0 else None
            n=len(__import__("admesh3d.distmesh3d",fromlist=["x"]).seed_points(d,h,h,h,None,0)); lo,hi=(h,hi) if n>m.n_nodes else (lo,h)
        u=tetrahedralize(d,h_max=h); out[nm]=(m,u)
        for k,x in (("curvature",m),("uniform",u)):
            f,_,_=edges(x); c=x.nodes[f].mean(1); g=np.abs(d.sdf(c)); print(f"   {k}: nodes {x.n_nodes} surface gap max {g.max():.4f} mean {g.mean():.4f} volume {x.volumes.sum():.4f}")
    pickle.dump(out,open(f"/tmp/claude-0/s/655504766887/scratchpad/viz/curv.pkl","wb"))
def big():
    t=time.time(); fn=curvature_size(Sphere((0,0,0),1.),.002,.002,.3,.3,.2); print("field at h_min .002: %.1fs"%(time.time()-t))
    t=time.time(); fn=curvature_size(Box((0,0,0),(1,1,1)),.002,.002,.3,.3,.2); print("cube field at h_min .002: %.1fs"%(time.time()-t))
warnings.simplefilter("always"); globals()[sys.argv[1]]()
