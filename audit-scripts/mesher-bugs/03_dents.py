"""How often does a boundary face reach an interior node (a dent), and does it cost volume?"""
from chk import *
B=Box
doms = {'cube.25': (B((0,0,0),(1,1,1)), .25, 1, 20), 'cube.15': (B((0,0,0),(1,1,1)), .15, 1, 6), 'sphere.3': (Sphere((0,0,0),1), .3, 4/3*np.pi, 12),
 'cyl.3': (Cylinder((0,0,0),1,2), .3, 2*np.pi, 12), 'L.2': (B((0,0,0),(1,1,1))-B((.5,.5,-1),(2,2,2)), .2, .75, 8),
 'box|box': (B((0,0,0),(1,1,1))|B((.5,.5,.5),(1.5,1.5,1.5)), .25, 1.875, 8), 'ball-cyl': (Sphere((0,0,0),1)-Cylinder((0,0,0),.4,3), .25, None, 4)}
for n,(d,h,ex,N) in doms.items():
    R=[run(n,d,h,quiet=True,seed=s) for s in range(N)]
    S=[s for _,s in R]
    print(f"{n}: seeds={N} dented={sum(s['sdin']>.05 for s in S)} maxdepth/h={max(s['sdin'] for s in S)} nonclosed={sum(s['badedge']>0 for s in S)} outside/h={max(s['sdout'] for s in S):.3g} "
          f"fixmiss={sum(s['fixmiss']>0 for s in S)} orphan={sum(s['orphan']>0 for s in S)} qmin={min(s['qmin'] for s in S)} vol=[{min(s['vol'] for s in S):.5f},{max(s['vol'] for s in S):.5f}] exact={ex}", flush=True)
