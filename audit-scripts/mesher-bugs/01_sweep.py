from chk import *
import sys
which = sys.argv[1]
if which == 'cube':
    for s in range(12): run(f'cube.25 s{s}', Box((0,0,0),(1,1,1)), .25, exact=1, seed=s)
if which == 'solids':
    run('cube.15', Box((0,0,0),(1,1,1)), .15, exact=1)
    for s in range(3): run(f'sphere.3 s{s}', Sphere((0,0,0),1), .3, exact=4/3*np.pi, seed=s)
    for s in range(3): run(f'cyl.3 s{s}', Cylinder((0,0,0),1,2), .3, exact=2*np.pi, seed=s)
if which == 'csg':
    B=Box
    run('box|box ov', B((0,0,0),(1,1,1))|B((.5,.5,.5),(1.5,1.5,1.5)), .25, exact=1.875)
    run('box-box', B((0,0,0),(1,1,1))-B((.5,.5,.5),(2,2,2)), .2, exact=.875)
    run('L', B((0,0,0),(1,1,1))-B((.5,.5,-1),(2,2,2)), .2, exact=.75)
    run('two spheres', Sphere((0,0,0),1)|Sphere((3,0,0),1), .3, exact=8/3*np.pi)
    run('sphere&box', Sphere((0,0,0),1)&B((0,0,0),(2,2,2)), .2, exact=np.pi/6)
