"""Translation and scale: same cube, same seed."""
from chk import *
print('--- unit cube, h=.25, offset')
for o in (0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8):
    run(f'off {o:g}', Box((o,)*3,(o+1,)*3), .25, exact=1)
print('--- unit sphere, h=.3, offset')
for o in (0, 1e3, 1e5, 1e6, 1e7, 1e8):
    run(f'sph off {o:g}', Sphere((o,)*3,1), .3, exact=4/3*np.pi)
print('--- cube scale')
for L in (1e-13,1e-11,1e-9,1e-3,1e3,1e6,1e9):
    run(f'scale {L:g}', Box((0,)*3,(L,)*3), .25*L, exact=L**3)
