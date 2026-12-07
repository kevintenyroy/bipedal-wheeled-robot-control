"""
animate.py
----------
Animates the implementation test (scenario S6) with the real CAD silhouette of
the robot. Needs silhouette.json (cad_render.py) and ../results/mission.npz
(simulate.py).

Outputs: ../figures/robot_mission.mp4, ../figures/robot_mission.gif,
         ../figures/filmstrip.(pdf|png)
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly
from matplotlib import animation

import plotstyle as ps
from model import Params

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")


def load():
    with open(os.path.join(HERE, "silhouette.json")) as f:
        S = json.load(f)
    D = dict(np.load(os.path.join(ROOT, "results", "mission.npz")))
    return S, D


def rot(xy, delta):
    """Rotate (z, y) points about the axle; +delta tilts the top forward (+z)."""
    c, s = np.cos(delta), np.sin(delta)
    z, y = xy[:, 0], xy[:, 1]
    return np.c_[z * c + y * s, -z * s + y * c]


class RobotDrawer:
    def __init__(self, ax, S, p):
        self.ax, self.p = ax, p
        self.cad_off = np.radians(S["com_offset_cad_deg"])
        order = sorted(S["parts"], key=lambda q: (q["wheel"], q["color"] != "#a9b8c6"))
        self.parts = [(np.array(q["xy"]), q["wheel"], q["color"]) for q in order]
        self.patches = []
        for xy, wheel, col in self.parts:
            pa = MPoly(xy, closed=True, fc=col, ec="none", alpha=0.95 if not wheel else 1.0,
                       zorder=3 if wheel else 2)
            ax.add_patch(pa)
            self.patches.append(pa)
        self.spokes = [ax.plot([], [], color="#d0d0d0", lw=1.2, zorder=4)[0] for _ in range(3)]
        self.com, = ax.plot([], [], "o", color="white", mec=ps.TEXT, ms=6, zorder=5)

    def update(self, x, th):
        p = self.p
        delta = th - self.cad_off              # rotation of the CAD body
        for (xy, wheel, _), pa in zip(self.parts, self.patches):
            q = xy if wheel else rot(xy, delta)
            pa.set_xy(np.c_[q[:, 0] + x, q[:, 1] + p.r])
        phi = x / p.r
        for k, sp in enumerate(self.spokes):
            a = -phi + k * 2 * np.pi / 3
            sp.set_data([x, x + 0.9 * p.r * np.sin(a)], [p.r, p.r + 0.9 * p.r * np.cos(a)])
        self.com.set_data([x + p.l * np.sin(th)], [p.r + p.l * np.cos(th)])
        return self.patches + self.spokes + [self.com]


def main(fps=25):
    S, D = load()
    p = Params()
    t, x, th, r, F, u = D["t"], D["x"], D["th"], D["r"], D["F"], D["u"]
    step = int(round(1.0 / (fps * (t[1] - t[0]))))
    idx = np.arange(0, len(t), step)

    fig = plt.figure(figsize=(9.6, 7.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.3, 1, 1], hspace=0.35)
    ax = fig.add_subplot(gs[0])
    ax.set_aspect("equal")
    ax.set_xlim(-0.75, 2.3)
    ax.set_ylim(-0.05, 0.98)
    ax.grid(False)
    ax.set_yticks([])
    ax.set_xlabel("x [m]")
    ax.axhline(0, color=ps.TEXT2, lw=1.5)
    drawer = RobotDrawer(ax, S, p)
    flag, = ax.plot([], [], "v", color=ps.C2, ms=10, zorder=6)
    flagtxt = ax.text(0, 0.92, "target", color=ps.C2, fontsize=8, ha="center")
    push = ax.annotate("", xy=(0, 0), xytext=(0, 0),
                       arrowprops=dict(arrowstyle="->", color=ps.C2, lw=2.5))
    title = ax.set_title("")
    a1 = fig.add_subplot(gs[1])
    a1.plot(t, r, "--", color=ps.TEXT2, lw=1, label="reference")
    a1.plot(t, x, color=ps.C1, label="x")
    a1.set_ylabel("x [m]")
    a1.legend(fontsize=8, loc="upper right")
    a2 = fig.add_subplot(gs[2], sharex=a1)
    a2.plot(t, np.degrees(th), color=ps.C1, label=r"$\theta$")
    a2.set_ylabel(r"$\theta$ [deg]")
    a2.set_xlabel("t [s]")
    cur1 = a1.axvline(0, color=ps.C2, lw=1)
    cur2 = a2.axvline(0, color=ps.C2, lw=1)

    def frame(k):
        i = idx[k]
        arts = drawer.update(x[i], th[i])
        flag.set_data([r[i]], [0.88])
        flagtxt.set_x(r[i])
        if F[i] > 0:
            cx = x[i] + p.l * np.sin(th[i])
            cy = p.r + p.l * np.cos(th[i])
            push.xy = (cx - 0.05, cy)
            push.set_position((cx - 0.4, cy))
            push.set_visible(True)
        else:
            push.set_visible(False)
        title.set_text(f"t = {t[i]:4.1f} s    wheel command = {u[i]:+5.0f} rpm    "
                       f"pitch = {np.degrees(th[i]):+5.1f} deg"
                       + ("    PUSH 30 N" if F[i] > 0 else ""))
        cur1.set_xdata([t[i], t[i]])
        cur2.set_xdata([t[i], t[i]])
        return arts + [flag, flagtxt, push, title, cur1, cur2]

    anim = animation.FuncAnimation(fig, frame, frames=len(idx), blit=False)
    os.makedirs(FIG, exist_ok=True)
    try:
        w = animation.FFMpegWriter(fps=fps, codec="libx264",
                                   extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"])
        anim.save(os.path.join(FIG, "robot_mission.mp4"), writer=w, dpi=110)
    except Exception as e:      # ffmpeg missing
        print("mp4 skipped:", e)
    # smaller GIF at 12.5 fps
    idx_g = idx[::2]
    anim_g = animation.FuncAnimation(fig, lambda k: frame(int(np.where(idx == idx_g[k])[0][0])),
                                     frames=len(idx_g), blit=False)
    anim_g.save(os.path.join(FIG, "robot_mission.gif"), writer=animation.PillowWriter(fps=fps / 2),
                dpi=70)
    plt.close(fig)

    # filmstrip: robot drawn at a few instants, offset vertically
    times = [0.0, 2.0, 4.2, 6.25, 6.6, 10.5]
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.4), gridspec_kw=dict(hspace=0.45))
    for axk, tk in zip(axs.ravel(), times):
        i = int(np.argmin(np.abs(t - tk)))
        axk.set_aspect("equal")
        axk.axhline(0, color=ps.TEXT2, lw=1.2)
        dr = RobotDrawer(axk, S, p)
        dr.update(x[i], th[i])
        axk.plot([r[i]], [0.9], "v", color=ps.C2, ms=8)
        axk.set_xlim(x[i] - 0.55, x[i] + 0.55)
        axk.set_ylim(-0.03, 0.95)
        axk.set_yticks([])
        axk.tick_params(axis="x", labelsize=7)
        axk.grid(False)
        axk.set_title(f"t = {t[i]:.2f} s, $\\theta$ = {np.degrees(th[i]):+.1f}$^\\circ$, "
                      f"x = {x[i]:.2f} m", fontsize=9)
    fig.suptitle("Snapshots of the implementation test (orange marker = position reference)")
    ps.save(fig, FIG, "filmstrip")


if __name__ == "__main__":
    main()
