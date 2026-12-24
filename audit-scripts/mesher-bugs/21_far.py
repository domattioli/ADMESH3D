from chk import *
for o in (1e8,1e9,1e10,1e11,1e12,1e13):
    run(f'cube {o:g}', Box((o,)*3,(o+1,)*3), .25, exact=1)
    run(f'sph {o:g}', Sphere((o,)*3,1), .3, exact=4/3*np.pi)
run('utm 1km box', Box((5e5,4e6,-20),(5e5+1000,4e6+1000,380)), 100, exact=4e8)
