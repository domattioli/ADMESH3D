import sys,pickle,warnings; sys.path[:0]=["/home/user/ADMESH3D"]; warnings.simplefilter("ignore")
import numpy as np
from admesh3d import *
new=pickle.load(open("/tmp/claude-0/s/655504766887/scratchpad/viz/new.pkl","rb")); T=tetrahedralize
for k,m in (("ball_origin",T(Sphere((0,0,0),1.),h_max=.3)),("cube_origin",T(Box((0,0,0),(1,1,1)),h_max=.2)),("ball_far",T(Sphere((5e5,4e6,0.),1.),h_max=.3)),("cube15",T(Box((0,0,0),(1,1,1)),h_max=.15))):
    print(k,"bit-identical to the branch before this change:",np.array_equal(m.nodes,new[k]["nodes"]) and np.array_equal(m.elements,new[k]["elements"]))
f=lambda p:.1+.2*p[:,0]
sys.path.insert(0,""); a=T(Box((0,0,0),(1,1,1)),h_min=.1,h_max=.25,size_fn=f)
import subprocess; b=np.load(__import__("io").BytesIO(subprocess.check_output([sys.executable,"-W","ignore","-c","import sys;sys.path.insert(0,'/tmp/claude-0/s/655504766887/scratchpad/viz/new')\nimport io,numpy as np\nfrom admesh3d import *\nm=tetrahedralize(Box((0,0,0),(1,1,1)),h_min=.1,h_max=.25,size_fn=lambda p:.1+.2*p[:,0]);b=io.BytesIO();np.save(b,m.nodes);sys.stdout.buffer.write(b.getvalue())"])))
print("size_fn mesh bit-identical:",np.array_equal(a.nodes,b))
