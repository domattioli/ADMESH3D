import pickle, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
L = lambda f: pickle.load(open(f, "rb"))
old, new = {**L("old.pkl"), **L("old2.pkl")}, {**L("new.pkl"), **L("new2.pkl")}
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
o = (5e5, 4e6, 0.); G = lambda n: f"{n:,}".replace(",", " ")
fmt = lambda d: f"{G(len(d['nodes']))} nodes, volume {d['vol']:.2f}"
rows = [
 ("Ball at map coordinates (500 000, 4 000 000, 0)", "Most nodes were lost, with no warning. True volume 4.19.",
   ("ball_far", o, ((0,0,0),1.02), [outline("ball")]), None),
 ("Cube at the same map coordinates", "Requested edge length 0.2. The old mesh ignored it.",
   ("cube_far", o, ((.5,.5,.5),.68), []), None),
 ("Flattened ball, distance function edits its input array", "The old code let the function move the mesh nodes. True volume 2.79.",
   ("ellipsoid_inplace", (0,0,0), ((0,0,-1.4),4.1), [outline("egg")]), ((0,0,0),1.02)),
 ("Cube, distance function gives NaN outside the box", "True volume 8. The old mesh was wrong, with no warning.",
   ("cube_nan", (0,0,0), ((-.4,0,0),2.15), [outline(((-1,)*3,(1,)*3))]), None),
 ("Reading a .vtu file that holds two blocks", "The old reader dropped the second block, with no warning.",
   ("two", (0,0,0), ((1.15,.5,.5),1.4), [outline(((1.3,0,0),(2.3,1,1)))]), None),
]
H = 3.05; n = len(rows); W = 9; T = 1.25; B = 5.0; FH = T + n*H + B
fig = plt.figure(figsize=(W, FH), facecolor="white")
Y = lambda inch: 1 - inch/FH
fig.text(.05, Y(.42), "ADMESH3D: the same input, before and after the fixes", size=17, weight="bold", va="center")
fig.text(.05, Y(.78), "Every picture is a real mesh. Dashed line: the shape that was asked for.", size=11, color=INK2, va="center")
err = lambda s: s
import textwrap
for i, (title, sub, (key, shift, box, guide), box2) in enumerate(rows):
    y = T + i*H
    fig.add_artist(plt.Line2D([.05,.95],[Y(y)]*2, color="#dddddd", lw=.8))
    fig.text(.05, Y(y+.24), title, size=12.5, weight="bold", va="center"); fig.text(.05, Y(y+.50), sub, size=10.5, color=INK2, va="center")
    for j, (src, col, nm) in enumerate(((old, OLD, "Before"), (new, NEW, "After"))):
        x0 = .05 + .45*j; d = src[key]
        fig.text(x0+.0, Y(y+.86), "■", size=12, color=col, va="center"); fig.text(x0+.025, Y(y+.86), nm, size=11, weight="bold", va="center")
        if "error" in d:
            k, m = d["error"].split(": ", 1)
            fig.text(x0+.025, Y(y+1.25), "Refused with a clear error", size=11, va="center")
            fig.text(x0+.025, Y(y+1.45), k+":\n"+"\n".join(textwrap.wrap(m, 40)), size=9.5, family="DejaVu Sans Mono", va="top", color=INK, linespacing=1.45,
                     bbox=dict(boxstyle="square,pad=.6", fc="#f4f4f4", ec="none"))
            continue
        fig.text(x0+.12, Y(y+.86), fmt(d), size=10.5, color=INK, va="center")
        ax = fig.add_axes([x0, Y(y+H-.05), .42, (H-1.05)/FH], projection="3d")
        b = box2 if (j == 1 and box2) else box
        mesh(ax, d, col, b, shift, guide)
        if j == 1 and box2: fig.text(x0+.40, Y(y+H-.2), "drawn larger", size=9, color=INK2, ha="right")
# wedge volume
y = T + n*H
fig.add_artist(plt.Line2D([.05,.95],[Y(y)]*2, color="#dddddd", lw=.8))
fig.text(.05, Y(y+.24), "Volume of one twisted wedge, corners listed in six equivalent orders", size=12.5, weight="bold", va="center")
fig.text(.05, Y(y+.50), "One solid has one volume. The old code gave three different ones, depending on the order.", size=10.5, color=INK2, va="center")
ax = fig.add_axes([.17, Y(y+1.75), .75, .95/FH])
for k, (s, c) in enumerate(((old, OLD), (new, NEW))):
    ax.plot(s["wedge"], [1-k]*6, "o", ms=10, mfc=c, mec="white", mew=1.5, clip_on=False)
ax.set_yticks([1,0], ["Before","After"], size=11, color=INK); ax.set_ylim(-.6,1.6)
v = np.concatenate([old["wedge"], new["wedge"]]); ax.set_xlim(v.min()-.02, v.max()+.03)
ax.tick_params(axis="x", labelsize=9.5, colors=INK2, length=0); ax.tick_params(axis="y", length=0); ax.grid(axis="x", color="#e6e6e6", lw=.8); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.text(new["wedge"][0]+.004, 0, f"{new['wedge'][0]:.3f} in all six", va="center", size=10)
ax.text(old["wedge"].max()+.004, 1, f"{old['wedge'].min():.3f} to {old['wedge'].max():.3f}", va="center", size=10)
# not fixed
y += 2.15
fig.add_artist(plt.Line2D([.05,.95],[Y(y)]*2, color="#dddddd", lw=.8))
fig.text(.05, Y(y+.24), "Not fixed yet: mesher stops too early and does not say so", size=12.5, weight="bold", va="center")
fig.text(.05, Y(y+.50), "Unit cube, true volume 1. Old and new code give the same result here, with no warning.", size=10.5, color=INK2, va="center")
for j, (k, nm) in enumerate((("early_stop","Limit of 20 steps"),("cube15","Default limit"))):
    x0 = .05+.45*j; d = new[k]
    fig.text(x0, Y(y+.86), "■", size=12, color="#8a8a8a", va="center"); fig.text(x0+.025, Y(y+.86), f"{nm}: volume {d['vol']:.2f}", size=11, va="center")
    mesh(fig.add_axes([x0, Y(y+2.8), .42, 1.85/FH], projection="3d"), d, "#9a9a9a", ((.5,.5,.5),.68), (0,0,0), [])
fig.savefig("before-after.png", dpi=150, facecolor="white")
