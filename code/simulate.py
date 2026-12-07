"""
simulate.py
-----------
Closed-loop simulations on the TRUTH model (2-DOF Lagrangian + FOC speed PI
loop with torque limit) with the controller running as a discrete-time
200 Hz loop. Writes figures to ../figures, data to ../results.

Scenarios
  S1  1 m position step: linear vs nonlinear design model vs truth model (LQR)
  S2  1 m step, three controllers (pole placement, LQR, LQR + integral)
  S3  recovery from an initial tilt of 15 deg
  S4  push recovery (40 N for 0.2 s on the body)
  S5  unmodelled payload (COM 2 deg forward): G-feedforward vs integral action
  S6  full implementation: noise, Hall quantisation, integer rpm, observer
      with y_m = [x, theta]  vs  observer with y_m = x only
  S7  robustness sweeps (tau_m, body mass, COM height)
  S8  region of attraction (initial tilt / tilt rate grid)
"""
import os
import json
import numpy as np
from scipy.linalg import expm
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

import plotstyle as ps
from model import Params, linear_model, design_rhs, truth_rhs, SpeedLoop, KAPPA
from design import get_designs, SIGMA_X, SIGMA_TH, HALL_COUNTS, F_CTRL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
DT = 0.001                    # truth integration step [s]


# ---------------------------------------------------------------------------
# Controllers (discrete, called every 1/F_CTRL s)
# ---------------------------------------------------------------------------
class StateFeedback:
    """u = -K s + G r using the TRUE state (ideal sensing)."""

    def __init__(self, K, G, name):
        self.K, self.G, self.name = np.asarray(K).ravel(), G, name

    def reset(self, s0):
        pass

    def __call__(self, meas, s_true, r, rd, h):
        return float(-self.K @ s_true + self.G * r)


class StateFeedbackIntegral:
    """u = -Kx s - Ki xi + Kr r,   xi_dot = r - x."""

    def __init__(self, Ka, Kr, name):
        Ka = np.asarray(Ka).ravel()
        self.K, self.Ki, self.Kr, self.name = Ka[:4], Ka[4], Kr, name

    def reset(self, s0):
        self.xi = 0.0

    def __call__(self, meas, s_true, r, rd, h):
        u = float(-self.K @ s_true - self.Ki * self.xi + self.Kr * r)
        self.xi += h * (r - s_true[0])
        return u


class ObserverController:
    """Observer based compensator, exact ZOH discretisation of
         xh_dot = (A - L Cm) xh + B u + L y_m
       with LQR + integral law on the estimate."""

    def __init__(self, A, B, Cm, L, Ka, Kr, name, h=1.0 / F_CTRL, r_wheel=None,
                 trajectory=None):
        n = A.shape[0]
        Ao = A - L @ Cm
        Bo = np.hstack([B, L])
        M = np.zeros((n + Bo.shape[1], n + Bo.shape[1]))
        M[:n, :n] = Ao
        M[:n, n:] = Bo
        E = expm(M * h)
        self.Ad, self.Bd = E[:n, :n], E[:n, n:]
        Ka = np.asarray(Ka).ravel()
        self.K, self.Ki, self.Kr, self.name = Ka[:4], Ka[4], Kr, name
        self.Cm = Cm
        self.traj = trajectory      # None or callable t -> (s_ref, u_ff)
        self.t = 0.0

    def reset(self, s0):
        self.xh = np.zeros(4)
        self.xi = 0.0
        self.u = 0.0
        self.t = 0.0

    def __call__(self, meas, s_true, r, rd, h):
        y = meas[: self.Cm.shape[0]] if self.Cm.shape[0] == 2 else meas[:1]
        # propagate the ZOH-discretised observer with the previous input and the
        # new measurement, then compute the new command
        self.xh = self.Ad @ self.xh + self.Bd @ np.r_[self.u, y]
        if self.traj is not None:
            s_ref, u_ff = self.traj(self.t)
            u = float(-self.K @ (self.xh - s_ref) - self.Ki * self.xi + u_ff)
        else:
            u = float(-self.K @ self.xh - self.Ki * self.xi + self.Kr * r)
        self.xi += h * (r - self.xh[0])
        self.u = u
        self.t += h
        return u


# ---------------------------------------------------------------------------
# Simulation loop
# ---------------------------------------------------------------------------
def simulate(ctrl, p, T, s0=None, ref=lambda t: 0.0, push=lambda t: 0.0,
             noisy=False, quantise=False, seed=0, stop_deg=70.0, ref_dot=lambda t: 0.0,
             plant="truth"):
    """plant = 'truth' (2-DOF + speed PI) or 'design' (first-order speed loop)."""
    rng = np.random.default_rng(seed)
    loop = SpeedLoop(p)
    n = int(round(T / DT))
    every = int(round(1.0 / (F_CTRL * DT)))
    q = np.zeros(5)
    if s0 is not None:
        q[:4] = s0
    ctrl.reset(q[:4])
    alpha = q[0] / p.r - q[2]                 # relative wheel angle (encoder)
    out = {k: np.zeros(n + 1) for k in ("t", "x", "v", "th", "om", "u", "tau", "r", "F",
                                        "xh", "thh")}
    u = 0.0
    tau = 0.0
    fell = False
    for k in range(n + 1):
        t = k * DT
        if k % every == 0:
            th_m = q[2] + (rng.normal(0, SIGMA_TH) if noisy else 0.0)
            if quantise:
                res = 2 * np.pi / HALL_COUNTS
                a_m = np.floor(alpha / res) * res
            else:
                a_m = alpha
            x_m = p.r * (a_m + th_m)
            x_m += rng.normal(0, 0.3 * SIGMA_X) if noisy else 0.0
            meas = np.array([x_m, th_m])
            u = ctrl(meas, q[:4].copy(), ref(t), ref_dot(t), 1.0 / F_CTRL)
            u = float(np.clip(u, -p.n_max, p.n_max))
            if quantise:
                u = float(np.round(u))        # driver accepts integer rpm
        F = push(t)
        est = getattr(ctrl, "xh", q[:4])
        for key, val in (("t", t), ("x", q[0]), ("v", q[1]), ("th", q[2]), ("om", q[3]),
                         ("u", u), ("tau", tau), ("r", ref(t)), ("F", F),
                         ("xh", est[0]), ("thh", est[2])):
            out[key][k] = val
        if abs(np.degrees(q[2])) > stop_deg:
            fell = True
            for key in out:
                out[key] = out[key][: k + 1]
            break
        if k == n:
            break
        # RK4 step
        if plant == "truth":
            f = lambda qq: truth_rhs(qq, u, p, loop, F)
        else:
            f = lambda qq: (np.r_[design_rhs(qq[:4], u, p), 0.0], 0.0)
        k1, tau = f(q)
        k2, _ = f(q + 0.5 * DT * k1)
        k3, _ = f(q + 0.5 * DT * k2)
        k4, _ = f(q + DT * k3)
        dq = (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        alpha += DT * (dq[0] / p.r - dq[2])
        q = q + DT * dq
    out["fell"] = fell
    return out


def metrics(o, r_final=1.0, t0=0.0):
    t, x = o["t"], o["x"]
    m = t >= t0
    err = np.abs(x[m] - r_final)
    idx = np.where(err > 0.02 * abs(r_final))[0]
    ts = (t[m][idx[-1]] - t0) if len(idx) else 0.0
    idx5 = np.where(err > 0.05 * abs(r_final))[0]
    ts5 = (t[m][idx5[-1]] - t0) if len(idx5) else 0.0
    return dict(ts=float(ts), ts5=float(ts5),
                tsat=float(np.sum(np.abs(o["tau"]) >= 0.999 * np.abs(o["tau"]).max()) * DT)
                if np.abs(o["tau"]).max() > 0 else 0.0,
                OS=float(100 * (x[m].max() - r_final) / r_final),
                undershoot=float(-min(0.0, x[m].min())), umax=float(np.abs(o["u"]).max()),
                thmax=float(np.degrees(np.abs(o["th"]).max())),
                taumax=float(np.abs(o["tau"]).max()), x_end=float(x[-1]),
                fell=bool(o["fell"]))


def step_ref(t0=0.5, amp=1.0):
    return lambda t: amp if t >= t0 else 0.0


def smooth_ref(points):
    """points: list of (t_start, t_end, x_from, x_to) segments, 7th-order
    polynomial (zero velocity, acceleration and jerk at both ends)."""
    def f(t):
        x = points[0][2]
        for (a, b, x0, x1) in points:
            if t >= b:
                x = x1
            elif t > a:
                s = (t - a) / (b - a)
                x = x0 + (x1 - x0) * (35 * s ** 4 - 84 * s ** 5 + 70 * s ** 6 - 20 * s ** 7)
        return x
    return f


def smooth_ref_dot(points, order=1):
    """Derivatives of the 7th-order reference: 1 = velocity, 2 = accel, 3 = jerk."""
    polys = {1: lambda s: 140 * s ** 3 - 420 * s ** 4 + 420 * s ** 5 - 140 * s ** 6,
             2: lambda s: 420 * s ** 2 - 1680 * s ** 3 + 2100 * s ** 4 - 840 * s ** 5,
             3: lambda s: 840 * s - 5040 * s ** 2 + 8400 * s ** 3 - 4200 * s ** 4}

    def f(t):
        for (a, b, x0, x1) in points:
            if a < t < b:
                s = (t - a) / (b - a)
                return (x1 - x0) * polys[order](s) / (b - a) ** order
        return 0.0
    return f


def make_trajectory(points, p):
    """Reference state and feedforward input for a smooth position profile,
    using the quasi-static pitch needed for the acceleration:
        (Jc - b) th_dd = mgl th - (b/r) x_dd   ->   th_ref ~ b x_dd / (r mgl)."""
    x_r = smooth_ref(points)
    v_r, a_r, j_r = (smooth_ref_dot(points, k) for k in (1, 2, 3))
    c = p.bcoup / (p.r * p.mgl)

    def f(t):
        th, om = c * a_r(t), c * j_r(t)
        ad = v_r(t) / p.r - om                  # relative wheel speed
        # alpha_ddot ~ a/r - th_dd (th_dd neglected); u = (ad + tau*add)/kappa
        add = a_r(t) / p.r
        u_ff = (ad + p.tau_m * add) / KAPPA
        return np.array([x_r(t), v_r(t), th, om]), u_ff
    return f


def three_panel(results, title, fname, labels, cols, show_ref=True, extra=None):
    fig, axs = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    for o, lab, col in zip(results, labels, cols):
        axs[0].plot(o["t"], o["x"], color=col, label=lab)
        axs[1].plot(o["t"], np.degrees(o["th"]), color=col)
        axs[2].plot(o["t"], o["u"], color=col)
    if show_ref:
        axs[0].plot(results[0]["t"], results[0]["r"], ls="--", color=ps.TEXT2, lw=1, label="reference")
    axs[0].set_ylabel("x [m]")
    axs[1].set_ylabel(r"$\theta$ [deg]")
    axs[2].set_ylabel("$n_c$ [rpm]")
    axs[2].set_xlabel("t [s]")
    axs[0].legend(fontsize=8, ncol=2)
    axs[0].set_title(title)
    if extra:
        extra(axs)
    ps.save(fig, FIG, fname)


# ---------------------------------------------------------------------------
def main(fast=False):
    os.makedirs(RES, exist_ok=True)
    d = get_designs()
    p, A, B, C = d["p"], d["A"], d["B"], d["C"]
    S = {}
    lqr = StateFeedback(d["K_lqr"], d["G_lqr"], "LQR")
    pp = StateFeedback(d["K_pp"], d["G_pp"], "pole placement")
    lqri = StateFeedbackIntegral(d["Ka"], d["Kr"], "LQR + integral")

    # ---- S1: model comparison ------------------------------------------------
    T = 8.0
    ref = step_ref(0.5, 1.0)
    K, G = d["K_lqr"].ravel(), d["G_lqr"]
    tt = np.arange(0, T + 1e-9, 1e-3)
    f_lin = lambda t, s: A @ s + B.ravel() * np.clip(-K @ s + G * ref(t), -p.n_max, p.n_max)
    f_nl = lambda t, s: design_rhs(s, float(np.clip(-K @ s + G * ref(t), -p.n_max, p.n_max)), p)
    sl = solve_ivp(f_lin, (0, T), np.zeros(4), t_eval=tt, max_step=1e-3)
    sn = solve_ivp(f_nl, (0, T), np.zeros(4), t_eval=tt, max_step=1e-3)
    tr = simulate(lqr, p, T, ref=ref)
    fig, axs = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    axs[0].plot(sl.t, sl.y[0], color=ps.C1, label="linear design model")
    axs[0].plot(sn.t, sn.y[0], "--", color=ps.C3, label="nonlinear design model")
    axs[0].plot(tr["t"], tr["x"], ":", color=ps.C2, lw=2.5, label="truth model (2-DOF + speed PI)")
    axs[0].plot(tr["t"], tr["r"], color=ps.TEXT2, lw=1, ls="--")
    axs[1].plot(sl.t, np.degrees(sl.y[2]), color=ps.C1)
    axs[1].plot(sn.t, np.degrees(sn.y[2]), "--", color=ps.C3)
    axs[1].plot(tr["t"], np.degrees(tr["th"]), ":", color=ps.C2, lw=2.5)
    axs[0].set_ylabel("x [m]")
    axs[1].set_ylabel(r"$\theta$ [deg]")
    axs[1].set_xlabel("t [s]")
    axs[0].legend(fontsize=8)
    axs[0].set_title("LQR, 1 m step: model validation")
    ps.save(fig, FIG, "s1_model_validation")
    S["s1"] = dict(max_dx_lin_truth=float(np.max(np.abs(np.interp(tr["t"], sl.t, sl.y[0]) - tr["x"]))),
                   max_dth_lin_truth_deg=float(np.degrees(np.max(np.abs(np.interp(tr["t"], sl.t, sl.y[2]) - tr["th"])))),
                   truth=metrics(tr, 1.0, 0.5))

    # ---- S2: three controllers ---------------------------------------------------
    res = [simulate(c, p, 8.0, ref=ref) for c in (pp, lqr, lqri)]
    three_panel(res, "1 m position step on the truth model (ideal sensing)", "s2_step_compare",
                ["pole placement", "LQR", "LQR + integral"], [ps.C3, ps.C1, ps.C2])
    S["s2"] = {c.name: metrics(o, 1.0, 0.5) for c, o in zip((pp, lqr, lqri), res)}

    # ---- S3: initial tilt ----------------------------------------------------------
    s0 = np.array([0, 0, np.radians(15), 0])
    res = [simulate(c, p, 5.0, s0=s0) for c in (pp, lqr, lqri)]
    three_panel(res, r"Recovery from $\theta_0 = 15^\circ$", "s3_tilt_recovery",
                ["pole placement", "LQR", "LQR + integral"], [ps.C3, ps.C1, ps.C2], show_ref=False)
    S["s3"] = {c.name: dict(umax=float(np.abs(o["u"]).max()), x_drift=float(np.abs(o["x"]).max()),
                            fell=bool(o["fell"]),
                            t_settle=float(o["t"][np.where(np.abs(np.degrees(o["th"])) > 1)[0][-1]]))
               for c, o in zip((pp, lqr, lqri), res)}

    # ---- S4: push ------------------------------------------------------------------
    push = lambda t: 40.0 if 1.0 <= t < 1.2 else 0.0
    res = [simulate(c, p, 6.0, push=push) for c in (pp, lqr, lqri)]

    def mark_push(axs):
        for ax in axs:
            ax.axvspan(1.0, 1.2, color=ps.C4, alpha=0.25, lw=0)
    three_panel(res, "Push recovery: 40 N on the body for 0.2 s (shaded)", "s4_push",
                ["pole placement", "LQR", "LQR + integral"], [ps.C3, ps.C1, ps.C2], show_ref=False,
                extra=mark_push)
    S["s4"] = {c.name: dict(xmax=float(np.abs(o["x"]).max()), thmax=float(np.degrees(np.abs(o["th"]).max())),
                            umax=float(np.abs(o["u"]).max()), fell=bool(o["fell"]),
                            x_end=float(o["x"][-1]))
               for c, o in zip((pp, lqr, lqri), res)}
    # largest push the LQR+integral survives (0.2 s pulse)
    Fmax = 0
    for F in range(40, 400, 10):
        o = simulate(lqri, p, 5.0, push=lambda t, F=F: F if 1.0 <= t < 1.2 else 0.0)
        if o["fell"] or abs(np.degrees(o["th"][-1])) > 2:
            break
        Fmax = F
    S["s4"]["max_push_N_lqri"] = Fmax

    # ---- S5: payload offset --------------------------------------------------------
    beta = np.radians(2.0)
    pb = p.copy(beta=beta)
    ref5 = step_ref(0.5, 1.0)
    res = [simulate(c, pb, 15.0, ref=ref5, s0=np.array([0, 0, -beta, 0])) for c in (lqr, lqri)]
    three_panel(res, r"Unmodelled payload: body COM $2^\circ$ ahead of the model", "s5_payload",
                ["LQR (feedforward G)", "LQR + integral"], [ps.C1, ps.C2])
    S["s5"] = {c.name: dict(x_end=float(o["x"][-1]), err_end=float(o["x"][-1] - 1.0),
                            th_end_deg=float(np.degrees(o["th"][-1])))
               for c, o in zip((lqr, lqri), res)}
    S["s5"]["predicted_offset_LQR"] = float(d["K_lqr"][0, 2] / d["K_lqr"][0, 0] * beta)

    # ---- S6: full implementation with observers ----------------------------------
    segs = [(1.0, 4.0, 0.0, 1.5), (9.0, 12.0, 1.5, 0.0)]
    mission = smooth_ref(segs)
    mission_d = smooth_ref_dot(segs)
    push6 = lambda t: 30.0 if 6.0 <= t < 6.2 else 0.0
    kw = dict(trajectory=make_trajectory(segs, p))
    obsB = ObserverController(A, B, d["C2"], d["L_B"], d["Ka"], d["Kr"], "observer [x, theta]", **kw)
    obsA = ObserverController(A, B, C, d["L_A"], d["Ka"], d["Kr"], "observer x only", **kw)
    m6 = dict(ref=mission, ref_dot=mission_d)
    oB = simulate(obsB, p, 15.0, push=push6, noisy=True, quantise=True, seed=1, **m6)
    oA = simulate(obsA, p, 15.0, push=push6, noisy=True, quantise=True, seed=1, **m6)
    oA_design = simulate(obsA, p, 15.0, plant="design", **m6)
    oA_ideal = simulate(obsA, p, 15.0, **m6)
    oA_mis = simulate(obsA, p.copy(tau_m=0.06), 15.0, plant="design", **m6)
    np.savez_compressed(os.path.join(RES, "mission.npz"), **{k: v for k, v in oB.items() if k != "fell"})

    def mark6(axs):
        for ax in axs:
            ax.axvspan(6.0, 6.2, color=ps.C4, alpha=0.25, lw=0)
        axs[1].plot(oB["t"], np.degrees(oB["thh"]), ":", color=ps.C2, lw=1.5,
                    label=r"observer estimate $\hat\theta$")
        axs[1].legend(fontsize=8)
    three_panel([oB], "Implementation test: 200 Hz, IMU noise, 90-count Hall odometry, integer rpm,\n"
                "observer on $[x,\\theta]$, LQR + integral + trajectory feedforward, 30 N push at 6 s",
                "s6_mission", ["LQR + integral + observer $[x,\\theta]$"], [ps.C1], extra=mark6)
    fig, axs = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
    for o, lab, col in ((oA_design, "design model, ideal sensors", ps.C1),
                        (oA_mis, r"design model, true $\tau_m$ 20 % slower", ps.C3),
                        (oA_ideal, "truth model, ideal sensors", ps.C2)):
        axs[0].plot(o["t"], o["x"], color=col, label=lab)
        axs[1].plot(o["t"], np.degrees(o["th"]), color=col)
    axs[0].plot(oA_ideal["t"], oA_ideal["r"], ls="--", color=ps.TEXT2, lw=1)
    axs[0].set_ylabel("x [m]")
    axs[1].set_ylabel(r"$\theta$ [deg]")
    axs[1].set_xlabel("t [s]")
    axs[0].legend(fontsize=8)
    axs[0].set_title("Course observer with position as the only measurement")
    ps.save(fig, FIG, "s6_xonly_observer")
    e6 = oB["x"] - oB["r"]
    m6x = (oB["t"] < 6.0) | (oB["t"] > 8.5)
    S["s6"] = dict(obsB=dict(fell=bool(oB["fell"]), umax=float(np.abs(oB["u"]).max()),
                             rms_excl_push=float(np.sqrt(np.mean(e6[m6x] ** 2))),
                             maxerr_excl_push=float(np.abs(e6[m6x]).max()),
                             push_dev=float(np.abs(e6[~m6x]).max()),
                             th_est_rms_deg=float(np.degrees(np.sqrt(np.mean((oB["thh"] - oB["th"]) ** 2)))),
                             thmax=float(np.degrees(np.abs(oB["th"]).max())),
                             track_rms=float(np.sqrt(np.mean((oB["x"] - oB["r"]) ** 2))),
                             err_end=float(oB["x"][-1] - oB["r"][-1]),
                             taumax=float(np.abs(oB["tau"]).max())),
                   obsA_real=dict(fell=bool(oA["fell"]), t_end=float(oA["t"][-1])),
                   obsA_ideal=dict(fell=bool(oA_ideal["fell"]), t_end=float(oA_ideal["t"][-1])),
                   obsA_design=dict(fell=bool(oA_design["fell"]),
                                    track_rms=float(np.sqrt(np.mean((oA_design["x"] - oA_design["r"]) ** 2)))),
                   obsA_mis=dict(fell=bool(oA_mis["fell"]), t_end=float(oA_mis["t"][-1])))

    # ---- S7: robustness sweeps ----------------------------------------------------
    sweeps = {}
    taus = [0.02, 0.05, 0.08, 0.12, 0.16, 0.20]
    res_tau = []
    for tm in taus:
        o = simulate(lqri, p.copy(tau_m=tm), 8.0, ref=ref)
        res_tau.append(o)
    sweeps["tau_m"] = [dict(tau_m=tm, **metrics(o, 1.0, 0.5)) for tm, o in zip(taus, res_tau)]
    fig, axs = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
    cmap = plt.get_cmap("Blues")
    for i, (tm, o) in enumerate(zip(taus, res_tau)):
        col = cmap(0.35 + 0.65 * i / (len(taus) - 1))
        axs[0].plot(o["t"], o["x"], color=col, lw=1.6, label=rf"$\tau_m$={tm:.2f} s")
        axs[1].plot(o["t"], np.degrees(o["th"]), color=col, lw=1.6)
    axs[0].set_ylabel("x [m]")
    axs[1].set_ylabel(r"$\theta$ [deg]")
    axs[1].set_xlabel("t [s]")
    axs[0].legend(fontsize=7, ncol=3)
    axs[0].set_title(r"Robustness to the speed-loop time constant (design value 0.05 s)")
    ps.save(fig, FIG, "s7_tau_sweep")

    # linear stability map over mass and COM height (controller fixed)
    Ks = d["Ka"]
    scales = np.linspace(0.5, 1.6, 23)
    grid = np.zeros((len(scales), len(scales)))
    for i, sm in enumerate(scales):
        for j, sl_ in enumerate(scales):
            pq = p.copy(M=p.M * sm, l=p.l * sl_, I_b=p.I_b * sm * sl_ ** 2)
            Aq, Bq, Cq, _ = linear_model(pq)
            Aa = np.zeros((5, 5))
            Aa[:4, :4] = Aq
            Aa[4, :4] = -Cq
            Ba = np.vstack([Bq, [[0]]])
            grid[i, j] = np.max(np.real(np.linalg.eigvals(Aa - Ba @ Ks)))
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    im = ax.imshow(grid, origin="lower", extent=[scales[0], scales[-1], scales[0], scales[-1]],
                   cmap="Blues_r", aspect="auto", vmin=grid.min(), vmax=0)
    ax.contour(scales, scales, grid, levels=[0.0], colors=[ps.C2], linewidths=2)
    ax.plot(1, 1, "o", color=ps.C2, ms=7)
    ax.set_xlabel("COM height scale $l/l_0$")
    ax.set_ylabel("body mass scale $M/M_0$")
    ax.set_title("Largest closed-loop Re(eig), LQR + integral\n(orange contour = stability boundary)")
    fig.colorbar(im, ax=ax, label="max Re(eig) [1/s]")
    ps.save(fig, FIG, "s7_param_map")
    sweeps["param_map_all_stable"] = bool(np.all(grid < 0))
    sweeps["param_map_max_re"] = float(grid.max())
    S["s7"] = sweeps

    # ---- S8: region of attraction -------------------------------------------------
    th0s = np.arange(0, 57.6, 2.5) if not fast else np.arange(0, 45, 7.5)
    om0s = np.arange(-150, 151, 25) if not fast else np.arange(-150, 151, 75)
    roa = {}
    for c in (lqr, pp):
        ok = np.zeros((len(om0s), len(th0s)), bool)
        for i, om0 in enumerate(om0s):
            for j, th0 in enumerate(th0s):
                o = simulate(c, p, 4.0, s0=np.array([0, 0, np.radians(th0), np.radians(om0)]),
                             stop_deg=60)
                ok[i, j] = (not o["fell"]) and abs(np.degrees(o["th"][-1])) < 2.0
        roa[c.name] = ok
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, (name, ok) in zip(axs, roa.items()):
        ax.imshow(ok, origin="lower", aspect="auto", cmap="Blues", vmin=-0.3, vmax=1.0,
                  extent=[th0s[0] - 1.25, th0s[-1] + 1.25, om0s[0] - 12.5, om0s[-1] + 12.5])
        ax.set_title(f"{name}: recovered (dark) / fell (light)")
        ax.set_xlabel(r"initial tilt $\theta_0$ [deg]")
    axs[0].set_ylabel(r"initial tilt rate $\dot\theta_0$ [deg/s]")
    ps.save(fig, FIG, "s8_roa")
    S["s8"] = {name: dict(max_tilt_at_rest=float(th0s[np.where(ok[len(om0s) // 2])[0]].max())
                          if ok[len(om0s) // 2].any() else 0.0,
                          fraction=float(ok.mean()))
               for name, ok in roa.items()}

    # which limit sets the boundary? one initial tilt just outside, limits removed one at a time
    th_out = S["s8"]["LQR"]["max_tilt_at_rest"] + 2.5
    lim = {}
    for lab, pq in (("nominal", p), ("no_rpm_limit", p.copy(n_max=1e5)),
                    ("no_torque_limit", p.copy(tau_max=1e5))):
        o = simulate(lqr, pq, 4.0, s0=np.array([0, 0, np.radians(th_out), 0]), stop_deg=60)
        lim[lab] = (not o["fell"]) and abs(np.degrees(o["th"][-1])) < 2.0
    S["s8"]["limit_test"] = dict(theta0=float(th_out), **lim)

    with open(os.path.join(RES, "simulation.json"), "w") as f:
        json.dump(S, f, indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))
    return S


if __name__ == "__main__":
    import sys
    main(fast="--fast" in sys.argv)
