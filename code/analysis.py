"""
analysis.py
-----------
Analysis of the open-loop SISO plant (u = common wheel RPM -> y = position x)
and of the designed controllers. Writes figures to ../figures and numbers to
../results/analysis.json.

  - equilibrium, linearisation check, eigenvalues, internal / BIBO stability
  - Lyapunov equation (open and closed loop)
  - phase portraits (open loop saddle, closed loop)
  - transfer functions, poles/zeros, Bode, root locus of P-control
  - controllability: matrix, rank, condition, CCF, Gramian
  - observability for different outputs, Gramian, unobservable subspace,
    minimal realisations
  - fundamental limitation from the RHP pole/zero pair
  - controller gains, closed-loop poles, Lyapunov P, robustness margins
"""
import os
import json
import numpy as np
import control as ct
from scipy.linalg import solve_continuous_lyapunov, null_space
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

import plotstyle as ps
from model import (Params, linear_model, numeric_jacobian, transfer_function_coeffs,
                   design_rhs, KAPPA)
import controllers as cl
from design import get_designs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")


def tolist(a):
    a = np.asarray(a)
    if np.iscomplexobj(a):
        return [[float(np.real(z)), float(np.imag(z))] for z in a.ravel()]
    return a.tolist()


def schematic(p):
    """Free-body style schematic of the planar model with all variables."""
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.set_aspect("equal")
    ax.axis("off")
    r, l = p.r, p.l
    th = np.radians(14)
    ax.plot([-0.45, 0.55], [0, 0], color=ps.TEXT2, lw=1.5)
    for xx in np.linspace(-0.43, 0.53, 25):
        ax.plot([xx, xx - 0.03], [0, -0.03], color=ps.TEXT2, lw=0.8)
    wheel = plt.Circle((0, r), r, fill=False, ec=ps.TEXT, lw=2)
    ax.add_patch(wheel)
    ax.plot(0, r, "o", color=ps.TEXT, ms=4)
    # body link
    cx, cy = l * np.sin(th), r + l * np.cos(th)
    ax.plot([0, cx * 1.25], [r, r + (cy - r) * 1.25], color=ps.C1, lw=7, alpha=0.35,
            solid_capstyle="round")
    ax.plot([0, cx], [r, cy], color=ps.C1, lw=2)
    ax.plot(cx, cy, "o", color=ps.C1, ms=11)
    ax.plot(cx, cy, "o", color="white", ms=4)
    ax.text(cx + 0.04, cy + 0.01, "body COM\n$M,\\ I_b$", fontsize=10)
    # vertical reference and theta
    ax.plot([0, 0], [r, r + l * 1.1], ls="--", color=ps.TEXT2, lw=1)
    a = np.linspace(np.pi / 2 - th, np.pi / 2, 30)
    ax.plot(0.22 * np.cos(a), r + 0.22 * np.sin(a), color=ps.C2, lw=1.5)
    ax.text(0.03, r + 0.25, r"$\theta$", color=ps.C2, fontsize=13)
    ax.text(cx / 2 + 0.03, r + (cy - r) / 2, r"$l$", fontsize=12)
    # wheel spoke and phi
    ax.plot([0, r * np.sin(0.9)], [r, r + r * np.cos(0.9)], color=ps.TEXT, lw=1)
    a2 = np.linspace(np.pi / 2 - 0.9, np.pi / 2, 20)
    ax.plot(0.06 * np.cos(a2), r + 0.06 * np.sin(a2), color=ps.C3, lw=1.5)
    ax.text(0.075, r + 0.045, r"$\varphi$", color=ps.C3, fontsize=12)
    ax.text(-0.17, r - 0.02, r"$r$", fontsize=12)
    ax.plot([0, -r * 0.98], [r, r], color=ps.TEXT, lw=1)
    ax.text(-0.36, 0.2, "wheels\n$m_w,\\ I_w$", fontsize=10, ha="center")
    # x arrow
    ax.annotate("", xy=(0.4, -0.08), xytext=(0.0, -0.08),
                arrowprops=dict(arrowstyle="->", color=ps.TEXT))
    ax.plot([0, 0], [-0.1, -0.06], color=ps.TEXT, lw=1)
    ax.text(0.18, -0.13, r"$x = r\varphi$", fontsize=11)
    # motor torque
    a3 = np.linspace(-0.6, 1.6, 30)
    ax.plot(0.035 * np.cos(a3) - 0.0, r + 0.035 * np.sin(a3), color=ps.C2, lw=1.2)
    ax.text(-0.46, -0.24, "motor torque $\\tau$ between body and wheel\n"
            r"relative speed $\dot\alpha=\dot\varphi-\dot\theta$", fontsize=9,
            color=ps.C2)
    ax.annotate("", xy=(0, r + l * 1.15), xytext=(0, r + l * 1.15 - 0.001))
    ax.annotate("", xy=(cx + 0.12, cy - 0.12), xytext=(cx + 0.12, cy - 0.02),
                arrowprops=dict(arrowstyle="->", color=ps.TEXT2))
    ax.text(cx + 0.14, cy - 0.10, "$Mg$", color=ps.TEXT2)
    ax.text(-0.44, 0.72, "input: common wheel speed $n_c$ [rpm]\n"
            "(FOC speed loop, Hall sensors measure $\\dot\\alpha$)",
            fontsize=9, color=ps.TEXT2)
    ax.set_xlim(-0.47, 0.6)
    ax.set_ylim(-0.3, 0.8)
    return fig


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    d = get_designs()
    p, A, B, C = d["p"], d["A"], d["B"], d["C"]
    R = {}

    # ---------------- parameters ----------------
    R["params"] = dict(M=p.M, m_w=p.m_w, m_total=p.M + p.m_w, r=p.r, l=p.l, I_b=p.I_b,
                       I_w=p.I_w, a=p.a, J=p.J, Jc=p.Jc, b=p.bcoup, mgl=p.mgl, mrl=p.mrl,
                       tau_m=p.tau_m, n_max=p.n_max, tau_max=p.tau_max,
                       com_offset_cad_deg=p.com_offset_cad_deg)
    fig = schematic(p)
    ps.save(fig, FIG, "schematic")

    # ---------------- linearisation check ----------------
    An, Bn = numeric_jacobian(p)
    R["lin_check"] = dict(maxdA=float(np.abs(A - An).max()), maxdB=float(np.abs(B - Bn).max()))
    R["A"], R["B"], R["C"] = A.tolist(), B.tolist(), C.tolist()

    # ---------------- stability ----------------
    eigA = np.linalg.eigvals(A)
    R["eigA"] = sorted(np.real(eigA).tolist())
    R["p_unstable"] = float(np.sqrt(p.mgl / p.Jc))
    R["z_nmp"] = float(np.sqrt(p.mgl / (p.Jc - p.bcoup)))
    R["T_double"] = float(np.log(2) / R["p_unstable"])          # time to double tilt
    # Lyapunov equation, open loop: singular because lambda_i + lambda_j = 0
    sums = np.add.outer(eigA, eigA)
    R["lyap_open_min_sum"] = float(np.min(np.abs(sums)))

    # ---------------- transfer functions ----------------
    nx, dx, nt, dt_ = transfer_function_coeffs(p)
    Gx = ct.tf(nx, dx)
    Gth = ct.tf(nt, dt_)
    Gss = ct.ss2tf(ct.ss(A, B, C, 0))
    R["tf_x"] = dict(num=nx.tolist(), den=dx.tolist(),
                     num_ss=np.real(Gss.num[0][0]).tolist(), den_ss=np.real(Gss.den[0][0]).tolist())
    R["tf_th"] = dict(num=nt.tolist(), den=dt_.tolist())
    R["zeros_x"] = sorted(np.real(np.roots(nx)).tolist())
    R["poles_x"] = sorted(np.real(np.roots(dx)).tolist())
    R["Ms_lower_bound"] = float((R["z_nmp"] + R["p_unstable"]) / (R["z_nmp"] - R["p_unstable"]))
    # high-frequency / DC behaviour
    R["Gx_lowfreq_gain"] = float(KAPPA * p.r)   # X ~ kappa r / s at low frequency

    # pole-zero map
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, num, den, tt in ((axs[0], nx, dx, r"$G_x(s)=X(s)/N_c(s)$"),
                             (axs[1], nt, dt_, r"$G_\theta(s)=\Theta(s)/N_c(s)$")):
        pl, zr = np.roots(den), np.roots(num)
        ax.plot(np.real(pl), np.imag(pl), "x", color=ps.C2, ms=10, mew=2, label="poles")
        ax.plot(np.real(zr), np.imag(zr), "o", mfc="none", color=ps.C1, ms=10, mew=2, label="zeros")
        ax.axvline(0, color=ps.TEXT2, lw=0.8)
        ax.set_xlabel("Re(s) [1/s]")
        ax.set_ylabel("Im(s) [rad/s]")
        ax.set_title(tt)
        ax.set_ylim(-1, 1)
        ax.legend(loc="upper left")
    ps.save(fig, FIG, "pzmap")

    # zoom near origin
    fig, ax = plt.subplots(figsize=(5, 2.6))
    pl, zr = np.roots(dx), np.roots(nx)
    ax.plot(np.real(pl), 0 * np.real(pl), "x", color=ps.C2, ms=10, mew=2, label="poles of $G_x$")
    ax.plot(np.real(zr), 0 * np.real(zr), "o", mfc="none", color=ps.C1, ms=10, mew=2,
            label="zeros of $G_x$")
    for v in pl:
        if abs(v) < 10:
            ax.annotate(f"{np.real(v):.2f}", (np.real(v), 0.15), ha="center", color=ps.C2)
    for v in zr:
        ax.annotate(f"{np.real(v):.2f}", (np.real(v), -0.3), ha="center", color=ps.C1)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_yticks([])
    ax.set_xlabel("Re(s) [1/s]")
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("RHP pole $p$ and RHP zero $z$ are close together")
    ps.save(fig, FIG, "pz_zoom")

    # Bode
    w = np.logspace(-2, 3, 800)
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 5), sharex=True)
    for G, lab, col in ((Gx, r"$G_x$ [m/rpm]", ps.C1), (Gth, r"$G_\theta$ [rad/rpm]", ps.C2)):
        resp = G(1j * w)
        axs[0].semilogx(w, 20 * np.log10(np.abs(resp)), color=col, label=lab)
        axs[1].semilogx(w, np.degrees(np.unwrap(np.angle(resp))), color=col, label=lab)
    axs[0].set_ylabel("magnitude [dB]")
    axs[1].set_ylabel("phase [deg]")
    axs[1].set_xlabel(r"$\omega$ [rad/s]")
    axs[0].legend()
    axs[0].set_title("Open-loop frequency response")
    ps.save(fig, FIG, "bode")

    # Root locus of u = -k x for both signs of k
    ks = np.r_[0, np.logspace(-3, 3, 600)]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    maxre = {}
    for ax, sgn, tt in ((axs[0], 1, r"$n_c=-k\,x,\ k>0$"), (axs[1], -1, r"$n_c=+k\,x,\ k>0$")):
        traj = np.array([np.roots(np.polyadd(dx, sgn * k * nx)) for k in ks])
        for j in range(traj.shape[1]):
            ax.plot(np.real(traj[:, j]), np.imag(traj[:, j]), ".", ms=2, color=ps.SERIES[j % 3])
        ax.plot(np.real(np.roots(dx)), np.imag(np.roots(dx)), "x", color=ps.C2, ms=9, mew=2)
        ax.plot(np.real(np.roots(nx)), np.imag(np.roots(nx)), "o", mfc="none", color=ps.C1, ms=9, mew=2)
        ax.axvline(0, color=ps.TEXT2, lw=0.8)
        ax.set_xlim(-25, 8)
        ax.set_ylim(-15, 15)
        ax.set_title(tt)
        ax.set_xlabel("Re(s)")
        ax.set_ylabel("Im(s)")
        maxre[sgn] = float(np.min(np.max(np.real(traj), axis=1)))
    R["rootlocus_min_maxRe"] = maxre       # >0 for both signs: P control cannot stabilise
    ps.save(fig, FIG, "rootlocus")

    # ---------------- controllability ----------------
    Pc = cl.ctrb(A, B)
    Ac, Bc, T = cl.ccf(A, B)
    R["ctrb"] = dict(P=Pc.tolist(), rank=int(np.linalg.matrix_rank(Pc)),
                     cond=float(np.linalg.cond(Pc)), det=float(np.linalg.det(Pc)),
                     charpoly=cl.charpoly(A).tolist(), Accf=Ac.tolist(), T=T.tolist(),
                     check=float(np.abs(np.linalg.inv(T) @ A @ T - Ac).max()))
    Wc = cl.gramian(A, B, 1.0)
    R["ctrb"]["gramian_eig_T1"] = sorted(np.linalg.eigvalsh(Wc).tolist())

    # ---------------- observability ----------------
    outs = {"x": np.array([[1.0, 0, 0, 0]]), "v": np.array([[0, 1.0, 0, 0]]),
            "theta": np.array([[0, 0, 1.0, 0]]), "omega": np.array([[0, 0, 0, 1.0]]),
            "alpha_dot": np.array([[0, 1 / p.r, 0, -1.0]]),
            "x,theta": np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])}
    obs = {}
    gram_sv = {}
    for k, Cm in outs.items():
        O = cl.obsv(A, Cm)
        rk = int(np.linalg.matrix_rank(O))
        ns = null_space(O) if rk < 4 else np.zeros((4, 0))
        M = cl.gramian(A.T, Cm.T, 1.0)
        ev = np.sort(np.linalg.eigvalsh(M))
        gram_sv[k] = ev
        obs[k] = dict(rank=rk, unobs_subspace=np.round(ns, 6).tolist(),
                      gram_eig_T1=ev.tolist(),
                      gram_cond=float(ev[-1] / ev[0]) if ev[0] > 1e-14 else float("inf"))
    R["obsv"] = obs
    R["O_x"] = cl.obsv(A, outs["x"]).tolist()

    # how visible is the unstable mode in y = x ?  (modal observability)
    ev, V = np.linalg.eig(A)
    iu = int(np.argmax(np.real(ev)))
    vu = np.real(V[:, iu])
    vu = vu / np.linalg.norm(vu)
    R["unstable_mode_vector"] = vu.tolist()
    R["unstable_mode_in_x"] = float(abs(vu[0]))
    R["unstable_mode_in_theta"] = float(abs(vu[2]))

    fig, ax = plt.subplots(figsize=(6, 3.2))
    labs = ["x", "theta", "x,theta"]
    for j, k in enumerate(labs):
        e = np.maximum(gram_sv[k], 1e-12)
        ax.semilogy(np.arange(1, 5) + (j - 1) * 0.12, e, "o", ms=8, color=ps.SERIES[j],
                    label={"x": "$y=x$", "theta": r"$y=\theta$", "x,theta": r"$y=[x,\ \theta]$"}[k])
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("eigenvalue index (ascending)")
    ax.set_ylabel("eigenvalue of $M(0,1)$")
    ax.set_title("Observability Gramian over 1 s (values at 1e-12 are zero)")
    ax.legend()
    ps.save(fig, FIG, "obs_gramian")

    # minimal realisations
    Gth_min = ct.minreal(ct.tf(nt, dt_), verbose=False)
    R["theta_tf_min_order"] = int(len(np.atleast_1d(Gth_min.den[0][0])) - 1)
    # minimal order = rank of O*P (controllable and observable part)
    R["theta_ss_minreal_order"] = int(np.linalg.matrix_rank(cl.obsv(A, outs["theta"]) @ Pc))
    R["x_ss_minreal_order"] = int(np.linalg.matrix_rank(cl.obsv(A, C) @ Pc))

    # ---------------- open-loop simulation ----------------
    t = np.linspace(0, 1.6, 400)
    th0 = np.radians(2.0)
    s0 = np.array([0, 0, th0, 0])
    sol = solve_ivp(lambda tt, s: design_rhs(s, 0.0, p), (0, t[-1]), s0, t_eval=t, rtol=1e-9,
                    atol=1e-12, events=lambda tt, s: abs(s[2]) - np.radians(60))
    lin = solve_ivp(lambda tt, s: A @ s, (0, t[-1]), s0, t_eval=t, rtol=1e-9)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(lin.t, np.degrees(lin.y[2]), color=ps.C1, label="linear model")
    ax.plot(sol.t, np.degrees(sol.y[2]), "--", color=ps.C2, label="nonlinear model")
    ax.set_xlabel("t [s]")
    ax.set_ylabel(r"$\theta$ [deg]")
    ax.set_ylim(-1, 60)
    ax.set_title(r"Open loop, $n_c = 0$, released at $\theta_0=2^\circ$")
    ax.legend()
    ps.save(fig, FIG, "openloop_fall")
    R["openloop_time_to_30deg"] = float(sol.t[np.argmax(np.degrees(sol.y[2]) > 30)]) \
        if np.any(np.degrees(sol.y[2]) > 30) else None

    # ---------------- phase portraits ----------------
    def portrait(ax, f, title):
        TH, OM = np.meshgrid(np.linspace(-40, 40, 23), np.linspace(-200, 200, 23))
        U = np.zeros_like(TH)
        Vv = np.zeros_like(TH)
        for i in range(TH.shape[0]):
            for j in range(TH.shape[1]):
                dd = f(np.radians(TH[i, j]), np.radians(OM[i, j]))
                U[i, j], Vv[i, j] = np.degrees(dd[0]), np.degrees(dd[1])
        ax.streamplot(TH, OM, U, Vv, color=ps.TEXT2, density=1.0, linewidth=0.8, arrowsize=0.8)
        ax.set_xlabel(r"$\theta$ [deg]")
        ax.set_ylabel(r"$\dot\theta$ [deg/s]")
        ax.set_title(title)
        ax.plot(0, 0, "o", color=ps.C2, ms=7)
        ax.set_xlim(-40, 40)
        ax.set_ylim(-200, 200)

    def f_open(th, om):   # wheels held at constant relative speed (alpha_ddot = 0)
        Jc = p.a + 2 * p.mrl * np.cos(th) + p.J
        return om, (p.mgl * np.sin(th) + p.mrl * np.sin(th) * om ** 2) / Jc

    K = d["K_lqr"]

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    portrait(axs[0], f_open, "Open loop (motor holds wheel): saddle")
    lam = R["p_unstable"]
    xs = np.linspace(-40, 40, 10)
    axs[0].plot(xs, lam * xs, color=ps.C1, lw=1.5, label="unstable eigenvector")
    axs[0].plot(xs, -lam * xs, color=ps.C3, lw=1.5, label="stable eigenvector")
    axs[0].legend(loc="lower right", fontsize=8)
    # closed loop: actual trajectories of the 4-state nonlinear design model
    ax = axs[1]
    for th0 in (-30, -20, -10, 10, 20, 30):
        for om0 in (-100, 0, 100):
            s0 = np.array([0, 0, np.radians(th0), np.radians(om0)])
            f = lambda tt, s: design_rhs(s, float(np.clip((-K @ s)[0], -p.n_max, p.n_max)), p)
            so = solve_ivp(f, (0, 6), s0, max_step=0.005, rtol=1e-7)
            ax.plot(np.degrees(so.y[2]), np.degrees(so.y[3]), color=ps.TEXT2, lw=0.9)
            ax.plot(th0, om0, "o", color=ps.C1, ms=4)
    ax.plot(0, 0, "o", color=ps.C2, ms=7)
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel(r"$\dot\theta$ [deg/s]")
    ax.set_xlim(-40, 40)
    ax.set_ylim(-200, 200)
    ax.set_title("Closed loop (LQR, 350 rpm limit): trajectories")
    ps.save(fig, FIG, "phase_portrait")

    # ---------------- designs ----------------
    des = {}
    for name, K_, G_ in (("pp", d["K_pp"], d["G_pp"]), ("lqr", d["K_lqr"], d["G_lqr"])):
        Acl = A - B @ K_
        P = solve_continuous_lyapunov(Acl.T, -np.eye(4))
        m = cl.margins(A, B, C, K_)
        sysc = ct.ss(Acl, B * G_, np.vstack([C, -K_, [[0, 0, 1, 0]]]), np.array([[0], [G_], [0]]))
        T_ = np.linspace(0, 12, 6001)
        rs = ct.step_response(sysc, T_)
        y = rs.outputs[0][0]
        ts = T_[np.where(np.abs(y - 1) > 0.02)[0][-1]]
        tr = T_[np.argmax(y >= 0.9)] - T_[np.argmax(y >= 0.1)]
        des[name] = dict(K=K_.tolist(), G=G_, poles=tolist(np.linalg.eigvals(Acl)),
                         lyapP_eig=np.linalg.eigvalsh(P).tolist(),
                         Ms=m["Ms"], PM=m["PM_deg"], k_low=m["k_low"], k_high=m["k_high"],
                         GM_low_dB=m["GM_low_dB"], GM_high_dB=m["GM_high_dB"],
                         undershoot=float(-y.min()), OS=float(100 * (y.max() - 1)),
                         ts=float(ts), tr=float(tr), umax=float(np.abs(rs.outputs[1][0]).max()),
                         thmax_deg=float(np.degrees(np.abs(rs.outputs[2][0]).max())),
                         S=np.abs(m["S"]), w=m["w"])
    # integral design
    Aa, Ba, Ka, Kr = d["Aa"], d["Ba"], d["Ka"], d["Kr"]
    Acl = Aa - Ba @ Ka
    Bcl = np.zeros((5, 1))
    Bcl[4, 0] = 1.0
    Bcl[:4] += B * Kr
    sysc = ct.ss(Acl, Bcl, np.vstack([np.r_[C[0], 0], -Ka, [0, 0, 1, 0, 0]]),
                 np.array([[0], [Kr], [0]]))
    T_ = np.linspace(0, 12, 6001)
    rs = ct.step_response(sysc, T_)
    y = rs.outputs[0][0]
    # reference-gain variants for the discussion (Kr = 0 and Kr = Kx1)
    variants = {}
    for lab, krv in (("zero", 0.0), ("full", float(Ka[0, 0]))):
        Bv = np.zeros((5, 1))
        Bv[4, 0] = 1.0
        Bv[:4] += B * krv
        sv = ct.ss(Acl, Bv, np.r_[C[0], 0].reshape(1, -1), 0)
        yv = np.squeeze(ct.step_response(sv, np.linspace(0, 20, 10001)).outputs)
        Tv = np.linspace(0, 20, 10001)
        variants[lab] = dict(OS=float(100 * (yv.max() - 1)),
                             ts=float(Tv[np.where(np.abs(yv - 1) > 0.02)[0][-1]]))
    # margins of the augmented loop (state feedback on [x, xi])
    m = cl.margins(Aa, Ba, np.r_[C[0], 0].reshape(1, -1), Ka)
    des["lqri"] = dict(K=Ka.tolist(), Kr=Kr, poles=tolist(np.linalg.eigvals(Acl)),
                       Ms=m["Ms"], PM=m["PM_deg"], k_low=m["k_low"], k_high=m["k_high"],
                       GM_low_dB=m["GM_low_dB"], GM_high_dB=m["GM_high_dB"],
                       undershoot=float(-y.min()), OS=float(100 * (y.max() - 1)),
                       ts=float(T_[np.where(np.abs(y - 1) > 0.02)[0][-1]]),
                       tr=float(T_[np.argmax(y >= 0.9)] - T_[np.argmax(y >= 0.1)]),
                       umax=float(np.abs(rs.outputs[1][0]).max()),
                       thmax_deg=float(np.degrees(np.abs(rs.outputs[2][0]).max())),
                       variants=variants, S=np.abs(m["S"]), w=m["w"])
    # observers
    for name, L_, Cm in (("obsA", d["L_A"], C), ("obsB", d["L_B"], d["C2"])):
        m = cl.margins(A, B, Cm, d["K_lqr"], L_)
        Acomb = np.block([[A - B @ d["K_lqr"], B @ d["K_lqr"]], [np.zeros((4, 4)), A - L_ @ Cm]])
        des[name] = dict(L=L_.tolist(), obs_poles=tolist(np.linalg.eigvals(A - L_ @ Cm)),
                         sep_poles=tolist(np.linalg.eigvals(Acomb)),
                         Ms=m["Ms"], PM=m["PM_deg"], k_low=m["k_low"], k_high=m["k_high"],
                         GM_low_dB=m["GM_low_dB"], GM_high_dB=m["GM_high_dB"],
                         S=np.abs(m["S"]), w=m["w"])

    # sensitivity plot
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for name, lab, col, ls in (("lqr", "LQR, full state", ps.C1, "-"),
                               ("pp", "pole placement, full state", ps.C3, "-"),
                               ("obsB", "LQR + observer, $y_m=[x,\\theta]$", ps.C4, "-"),
                               ("obsA", "LQR + observer, $y_m=x$ only", ps.C2, "-")):
        ax.loglog(des[name]["w"], des[name]["S"], ls, color=col, label=lab)
    ax.axhline(R["Ms_lower_bound"], color=ps.TEXT2, ls="--", lw=1)
    ax.text(0.012, R["Ms_lower_bound"] * 1.15, "lower bound for any controller using only x",
            fontsize=8, color=ps.TEXT2)
    ax.set_xlabel(r"$\omega$ [rad/s]")
    ax.set_ylabel(r"$|S(j\omega)|$ at plant input")
    ax.set_title("Input sensitivity (peak = 1 / distance to -1)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_ylim(0.05, 200)
    ps.save(fig, FIG, "sensitivity")

    # closed-loop pole map
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for name, lab, mk, col in (("pp", "pole placement", "s", ps.C3), ("lqr", "LQR", "o", ps.C1),
                               ("lqri", "LQR + integral", "^", ps.C2)):
        pz = np.array(des[name]["poles"])
        ax.plot(pz[:, 0], pz[:, 1], mk, color=col, ms=8, mfc="none", mew=2, label=lab)
    pz = np.array(des["obsB"]["obs_poles"])
    ax.plot(pz[:, 0], pz[:, 1], "x", color=ps.C4, ms=8, mew=2, label=r"observer $[x,\theta]$")
    ol = np.linalg.eigvals(A)
    ax.plot(np.real(ol), np.imag(ol), "+", color=ps.TEXT, ms=10, mew=2, label="open loop")
    ax.axvline(0, color=ps.TEXT2, lw=0.8)
    ax.set_xlabel("Re(s)")
    ax.set_ylabel("Im(s)")
    ax.set_xlim(-45, 5)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Closed-loop eigenvalues")
    ps.save(fig, FIG, "cl_poles")

    for v in des.values():
        v.pop("S", None)
        v.pop("w", None)
    R["designs"] = des
    R["design_specs"] = dict(zeta=d["zeta"], wn=d["wn"], poles_pp=tolist(d["poles_pp"]),
                             bryson_max=d["bryson_max"], bryson_u=d["bryson_u"], q_i=d["q_i"],
                             poles_obsA=d["poles_obsA"].tolist())
    with open(os.path.join(RES, "analysis.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    print("analysis done")
    return R


if __name__ == "__main__":
    main()
