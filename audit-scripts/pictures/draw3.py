import pickle, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
L = lambda f: pickle.load(open(f, "rb"))

INK, INK2, OLD, NEW = "#191919", "#666666", "#f47230", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
VIEW = (22, -58)
def skin(e):
    f = np.concatenate([e[:, [1,2,3]], e[:, [0,3,2]], e[:, [0,1,3]], e[:, [0,2,1]]])
    _, i, c = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    return f[i[c == 1]]
def shade(tri, col):
    n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-30
    k = 0.62 + 0.38*np.abs(n @ (np.array([.35,-.75,.56])/np.linalg.norm([.35,-.75,.56])))
    c = np.array(matplotlib.colors.to_rgb(col))
    return np.clip(0.30 + 0.70*(k[:,None]*c + (1-k[:,None])*0.0) + 0.0, 0, 1)
def outline(kind):
    t = np.linspace(0, 2*np.pi, 90)
    if kind == "ball" or kind == "egg":
        z = 1.5 if kind == "egg" else 1.
        el, az = np.radians(VIEW); d = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
        # silhouette of x^2+y^2+(z*Z)^2=1 seen from d
        n = d*np.array([1,1,1/z]); n /= np.linalg.norm(n)
        a = np.cross(n,[0,0,1.]); a /= np.linalg.norm(a); b = np.cross(n,a)
        c = np.outer(np.cos(t),a)+np.outer(np.sin(t),b); return [c/np.array([1,1,z])]
    lo, hi = kind; q = [(x,y,z) for x in (0,1) for y in (0,1) for z in (0,1)]; lo, hi = np.array(lo,float), np.array(hi,float)
    return [np.array([lo+(hi-lo)*np.array(a), lo+(hi-lo)*np.array(b)]) for a in q for b in q if a<b and sum(i!=j for i,j in zip(a,b))==1]
def mesh(ax, d, col, box, shift=(0,0,0), guide=()):
    ax.set_axis_off(); ax.set_proj_type("ortho"); ax.view_init(*VIEW); ax.computed_zorder = False
    if d is not None:
        t = (d["nodes"]-np.array(shift))[skin(d["elements"])]
        ax.add_collection3d(Poly3DCollection(t, facecolors=shade(t,col), edgecolors="#2a2a2a", linewidths=.45, zorder=2))
    for g in guide: ax.add_collection3d(Line3DCollection(g, colors="#191919", linewidths=1.1, linestyles=(0,(4,3)), zorder=5))
    c, r = box; ax.set_xlim(c[0]-r,c[0]+r); ax.set_ylim(c[1]-r,c[1]+r); ax.set_zlim(c[2]-r,c[2]+r); ax.set_box_aspect((1,1,1), zoom=1.45)

rows=[("Pear: big ball blended into a small one","c_pear.pkl",((.21,0,0),.70),False),
      ("Same pear, cut open: size grows smoothly inwards","c_pear.pkl",((.21,0,0),.70),True),
      ("Flattened ellipsoid: small at both tips","c_egg.pkl",((0,0,0),.88),False),
      ("Ball with a drilled hole: small in the hole and at its sharp rim","c_drilled.pkl",((0,0,0),1.02),False)]
H=3.1; T=1.35; W=9; FH=T+len(rows)*H; Y=lambda i:1-i/FH
fig=plt.figure(figsize=(W,FH),facecolor="white")
fig.text(.05,Y(.42),"Element size that follows the curvature",size=17,weight="bold",va="center")
fig.text(.05,Y(.88),"Left and right have about the same number of nodes.\nSurface gap: largest distance between a face centre and the true surface.",size=10.5,color=INK2,va="center",linespacing=1.4)
def surf(nodes,e):
    return nodes[skin(e)]
for i,(title,f,box,cut) in enumerate(rows):
    y=T+i*H; fig.add_artist(plt.Line2D([.05,.95],[Y(y)]*2,color="#dddddd",lw=.8)); fig.text(.05,Y(y+.26),title,size=12.5,weight="bold",va="center"); D=L(f)
    for j,(k,nm,col) in enumerate((("uni","One size",OLD),("curv","Curvature",NEW))):
        d=dict(D[k]); x0=.05+.45*j
        fig.text(x0,Y(y+.62),"■",size=12,color=col,va="center"); fig.text(x0+.025,Y(y+.62),nm,size=11,weight="bold",va="center")
        fig.text(x0+.15,Y(y+.62),f"{len(d['nodes'])} nodes" + ("" if cut else f", surface gap {d['gap']:.3f}"),size=10.5,va="center")
        if cut: d["elements"]=d["elements"][d["nodes"][d["elements"]].mean(1)[:,1]>0]
        ax=fig.add_axes([x0,Y(y+H-.05),.42,(H-.85)/FH],projection="3d"); mesh(ax,d,col,box)
fig.savefig("curvature.png",dpi=150,facecolor="white")
