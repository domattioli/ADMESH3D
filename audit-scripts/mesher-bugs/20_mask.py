"""_fixed_mask after a normal run: corners that _project moved by ~1e-9 are no longer 'fixed'."""
from chk import *
o = D._fixed_mask
def spy(p, d):
    m = o(p, d); f = d.fixed_points(); print('corners recognised', int(m.sum()), 'of 8; corner drift', '%.2g' % np.min(np.linalg.norm(p[:,None]-f[None],axis=2),axis=0).max()); return m
D._fixed_mask = spy
for lo, hi in (((0,0,0),(1,1,1)), ((.1,.1,.1),(.8,.8,.8)), ((1.1,1.2,1.3),(2,2.3,2.1))):
    tetrahedralize(Box(lo,hi), h_max=.17)
