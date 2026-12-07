"""
cad_render.py
-------------
1. Surface-meshes the STEP assembly (gmsh) and renders an isometric view and
   a side view for the report.
2. Builds a 2D side silhouette (projection on the pitch plane) of every part,
   used by animate.py to draw the real robot geometry.

Usage: python cad_render.py path/to/robot.STEP
Outputs: ../figures/cad_views.(pdf|png), silhouette.json (next to this file)
"""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def part_color(name):
    n = name.lower()
    if "hooverboard" in n:
        return "#3a3a3a"
    if "aku" in n:
        return "#f47230"
    if "zotac" in n:
        return "#00b894"
    if "rmdx8" in n or "maxon" in n:
        return "#6a4ce2"
    if "leg" in n:
        return "#f2a600"
    return "#a9b8c6"


def mesh_step(path):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    gmsh.model.occ.importShapes(path)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.004)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.03)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 6)
    gmsh.option.setNumber("Mesh.Algorithm", 1)
    vols = {}
    for d, t in gmsh.model.getEntities(3):
        _, surfs = gmsh.model.getAdjacencies(3, t)
        vols[t] = (gmsh.model.getEntityName(d, t).split("/")[-1], list(surfs))
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    idx = {int(n): i for i, n in enumerate(tags)}
    X = coords.reshape(-1, 3)
    parts = []
    for t, (name, surfs) in vols.items():
        T = []
        for s in surfs:
            et, _, en = gmsh.model.mesh.getElements(2, s)
            for e, nodes in zip(et, en):
                if e == 2:
                    T.append(np.array([idx[int(k)] for k in nodes]).reshape(-1, 3))
        if T:
            parts.append((name, np.vstack(T)))
    gmsh.finalize()
    return X, parts


def render_views(X, parts, axle, out):
    fig = plt.figure(figsize=(11, 5))
    for k, (el, az, tt) in enumerate(((10, -60, "isometric view"), (0, 0.01, "side view (pitch plane)"))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        for name, T in parts:
            tri = X[T][:, :, [2, 0, 1]]          # plot (Z, X, Y): Y up
            ax.add_collection3d(Poly3DCollection(tri, facecolor=part_color(name),
                                                 edgecolor="none", alpha=1.0))
        ax.set_xlim(-0.3, 0.55)
        ax.set_ylim(-0.25, 0.6)
        ax.set_zlim(-0.12, 0.73)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=el, azim=az)
        ax.set_title(tt)
        ax.set_axis_off()
    fig.text(0.5, 0.02, "dark: 10\" hub-motor wheels   yellow: legs   violet: RMD-X8 / Maxon "
             "actuators   aqua: Zotac PC   orange: 36 V battery", ha="center", fontsize=9)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + ".png", dpi=170, bbox_inches="tight")
    fig.savefig(out + ".pdf", bbox_inches="tight")
    plt.close(fig)


def silhouettes(X, parts, axle):
    """Union of projected triangles per part, in axle-centred (z, y) coordinates."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    out = []
    for name, T in parts:
        P = X[:, [2, 1]] - np.array([axle[2], axle[1]])
        tri = P[T]                                   # (n, 3, 2)
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        polys = [Polygon(t) for t in tri[area > 1e-9]]
        if not polys:
            continue
        import shapely
        u = shapely.union_all(polys, grid_size=1e-5).buffer(0.0005).simplify(0.0008)
        geoms = getattr(u, "geoms", [u])
        for g in geoms:
            if g.area < 2e-6:
                continue
            out.append(dict(name=name, wheel="hooverboard" in name.lower(),
                            color=part_color(name),
                            xy=np.round(np.array(g.exterior.coords), 5).tolist()))
    return out


def main():
    step = sys.argv[1]
    with open(os.path.join(HERE, "params.json")) as f:
        P = json.load(f)
    axle = np.array(P["axle_cad_m"])
    cache = os.path.join("/tmp", "robot_mesh_cache.npz")
    if os.path.exists(cache) and "--recache" not in sys.argv:
        Z = np.load(cache, allow_pickle=True)
        X, parts = Z["X"], list(Z["parts"])
    else:
        X, parts = mesh_step(step)
        np.savez(cache, X=X, parts=np.array(parts, dtype=object))
    render_views(X, parts, axle, os.path.join(ROOT, "figures", "cad_views"))
    sil = silhouettes(X, parts, axle)
    with open(os.path.join(HERE, "silhouette.json"), "w") as f:
        json.dump(dict(axle=axle.tolist(), com_offset_cad_deg=P["com_offset_cad_deg"],
                       parts=sil), f)
    print("silhouette polygons:", len(sil))


if __name__ == "__main__":
    main()
