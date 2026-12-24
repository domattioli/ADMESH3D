import sys, pickle, numpy as np
a,b=(pickle.load(open(x,'rb')) for x in sys.argv[1:3])
for k in a:
    (p,t),(q,u)=a[k],b[k]
    nodes = p.shape==q.shape and np.array_equal(p,q); el = t.shape==u.shape and np.array_equal(t,u)
    st = nodes and {tuple(sorted(x)) for x in t.tolist()}=={tuple(sorted(x)) for x in u.tolist()}
    print(f"{k:10s} nodes bit-identical={nodes} elements array identical={el} same tet set={st}" + ('' if nodes else f"  n {len(p)}->{len(q)} e {len(t)}->{len(u)} max diff {np.abs(p-q).max() if p.shape==q.shape else '-'}"))
