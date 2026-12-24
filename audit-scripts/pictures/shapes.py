import numpy as np
from admesh3d import *
def pear():
    """big ball r=.6 and small ball r=.18 joined by a smooth blend"""
    k=.12
    def f(p):
        a=np.linalg.norm(p,axis=1)-.6; b=np.linalg.norm(p-[0.85,0,0],axis=1)-.18
        h=np.maximum(k-np.abs(a-b),0)/k
        return np.minimum(a,b)-h*h*k/4
    return FunctionDomain(f, ((-.65,-.65,-.65),(1.08,.65,.65)))
def egg(r=(1.,.5,.35)):
    r=np.array(r)
    def f(p):
        k0=np.linalg.norm(p/r,axis=1); k1=np.linalg.norm(p/r**2,axis=1)
        return np.where(k1>1e-12, k0*(k0-1)/np.maximum(k1,1e-12), -r.min())
    return FunctionDomain(f,(tuple(-r*1.02),tuple(r*1.02)))
drilled = Sphere((0,0,0),1.)-Cylinder((0,0,0),.25,3.)
