# two-block .vtu made from two separate meshes written by the package itself
import sys, re; sys.path.insert(0, "/tmp/claude-0/s/655504766887/scratchpad/viz/new")
from admesh3d import tetrahedralize as tz, Box
g = lambda t: t[t.index("<Piece"):t.index("</Piece>")+8]
tz(Box((0,0,0),(1,1,1)), h_max=.25).to_vtu("a.vtu"); tz(Box((1.3,0,0),(2.3,1,1)), h_max=.25).to_vtu("b.vtu")
a, b = open("a.vtu").read(), open("b.vtu").read()
open("two.vtu","w").write(a.replace(g(a), g(a)+"\n"+g(b)))
