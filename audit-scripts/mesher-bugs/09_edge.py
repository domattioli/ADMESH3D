"""Degenerate, tiny, thin, disconnected and non-distance domains."""
from chk import *
F = FunctionDomain
sph = lambda c, r: (lambda p: np.linalg.norm(p - np.array(c), axis=1) - r)
bb = ((-1,-1,-1),(1,1,1))
print('--- small feature in a big bbox')
for r in (.5, .3, .2, .1, .05, .02):
    run(f'ball r={r} in bbox 2, h=.4', F(sph((0,0,0), r), bb), .4, exact=4/3*np.pi*r**3)
run('ball r=.02 off-lattice', F(sph((.0625,.0625,.0625), .02), bb), .5)
print('--- hollow shells')
for t in (.4, .2, .1, .05):
    run(f'shell t={t} h=.2', Sphere((0,0,0),1)-Sphere((0,0,0),1-t), .2, exact=4/3*np.pi*(1-(1-t)**3))
print('--- thin plate')
run('plate .05', Box((0,0,0),(1,1,.05)), .2, exact=.05)
print('--- scaled sdf (not a true distance), sphere r=1 h=.3')
for k in (.01, .1, .3, 1, 3, 10, 100):
    run(f'sdf x{k}', F((lambda k: lambda p: k*(np.linalg.norm(p,axis=1)-1))(k), bb), .3, exact=4/3*np.pi)
run('sdf r^2-1', F(lambda p: (p**2).sum(1)-1, bb), .3, exact=4/3*np.pi)
run('ellipsoid implicit', F(lambda p: (p[:,0]/1)**2+(p[:,1]/.5)**2+(p[:,2]/.4)**2-1, ((-1,-.5,-.4),(1,.5,.4))), .2, exact=4/3*np.pi*.2)
print('--- small second component')
run('ball + small ball', Sphere((0,0,0),1)|Sphere((1.5,0,0),.2), .3, exact=4/3*np.pi*(1+.008))
run('ball + tiny ball', Sphere((0,0,0),1)|Sphere((1.5,0,0),.08), .3, exact=4/3*np.pi*(1+.000512))
run('two balls gap .02', Sphere((0,0,0),1)|Sphere((2.02,0,0),1), .3, exact=8/3*np.pi)
run('touching boxes', Box((0,0,0),(1,1,1))|Box((1,0,0),(2,1,1)), .25, exact=2)
