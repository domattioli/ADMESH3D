"""Proof that offset meshes overlap themselves: random points inside, count tets that contain each."""
from chk import *
for o in (0, 1e6, 1e7, 1e8):
    m, s = run(f'cube off {o:g}', Box((o,)*3,(o+1,)*3), .25, quiet=True)
    x = np.random.default_rng(0).uniform(.01, .99, (4000,3))
    p = m.nodes - o; t = p[m.elements]
    A = np.stack([t[:,1]-t[:,0], t[:,2]-t[:,0], t[:,3]-t[:,0]], axis=2)
    lam = np.einsum('eij,nej->nei', np.linalg.inv(A), x[:,None]-t[None,:,0])
    inside = ((lam > 1e-9).all(2) & (lam.sum(2) < 1-1e-9)).sum(1)
    print(f'off {o:g}: n={m.n_nodes} vol={m.volumes.sum():.5f} points covered 0x={np.mean(inside==0):.4f} 1x={np.mean(inside==1):.4f} 2x+={np.mean(inside>1):.4f}', flush=True)
