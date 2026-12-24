"""Un-cooled move (last_move / cooling) at the converged exit, default max_iter=1000."""
from chk import *
B=Box
for n,(d,h,N) in {'cube.25':(B((0,0,0),(1,1,1)),.25,8),'cube.15':(B((0,0,0),(1,1,1)),.15,3),'sphere.3':(Sphere((0,0,0),1),.3,8),'cyl.3':(Cylinder((0,0,0),1,2),.3,4),'L.2':(B((0,0,0),(1,1,1))-B((.5,.5,-1),(2,2,2)),.2,4),'cube.1':(B((0,0,0),(1,1,1)),.1,1),'sphere.15':(Sphere((0,0,0),1),.15,1)}.items():
    o=[]
    for s in range(N):
        r=D.distmesh3d(d,h,h,h,seed=s); c=.5**(max(r.iterations-400,0)/100); o.append((r.iterations, r.converged, round(r.move_history[-1]/c,4)))
    print(n,o,flush=True)
