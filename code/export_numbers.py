"""
export_numbers.py
-----------------
Turns ../results/*.json into ../report/numbers.tex (LaTeX macros) and
../report/masstable.tex, so every number in the report comes from the code.
"""
import os
import csv
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REP = os.path.join(ROOT, "report")


def f(v, nd=2):
    return f"{v:.{nd}f}"


def sci(v, nd=1):
    """Scientific notation for LaTeX math, e.g. 2.1\\times 10^{-6}."""
    m_, e_ = f"{v:.{nd}e}".split("e")
    return f"{m_}\\times 10^{{{int(e_)}}}"


def mat(M, nd=3):
    M = np.atleast_2d(np.asarray(M, float))
    rows = [" & ".join(f"{x:.{nd}f}" if abs(x) > 1e-9 else "0" for x in r) for r in M]
    return "\\begin{bmatrix}" + " \\\\ ".join(rows) + "\\end{bmatrix}"


def cplx(z, nd=2):
    re, im = z
    if abs(im) < 1e-9:
        return f"{re:.{nd}f}"
    return f"{re:.{nd}f} \\pm {abs(im):.{nd}f}j"


def poles_str(pl, nd=2):
    out, seen = [], set()
    for z in pl:
        key = (round(z[0], 6), round(abs(z[1]), 6))
        if key in seen:
            continue
        seen.add(key)
        out.append(cplx(z, nd))
    return ",\\ ".join(out)


GROUPS = [  # (label, test on (name, category))
    ("Hub-motor wheels, 10 in (2)", lambda n, c: c == "hooverboard"),
    ("MyActuator RMD-X8 leg actuators (2)", lambda n, c: c == "RMDX8"),
    ("Li-ion battery 36 V 4.4 Ah", lambda n, c: c == "Aku 36V"),
    ("Zotac ZBOX computer", lambda n, c: c == "Zotac"),
    ("Maxon motors, BLDC driver, DC-DC, lidar, servo, castor", lambda n, c: c in (
        "Maxon", "BLDC Driver", "DCS 303", "PaceCatLidar", "MG995 servo", "LEVINA TENTE")),
    ("Steel: MGN12 rails, lead screw, gas springs, bearings", lambda n, c: c in (
        "steel", "unnamed small part (steel)")),
    ("Aluminium pulleys and axles", lambda n, c: c == "alu"),
    ("Rubber timing belts", lambda n, c: c == "rubber"),
    ("3D printed structure (legs, plates, ribs, housings)", lambda n, c: c in (
        "pla", "unnamed housing (PLA)")),
]


def mass_table():
    rows = list(csv.DictReader(open(os.path.join(HERE, "mass_table.csv"), encoding="utf-8",
                                    errors="replace")))
    tot = {}
    for g, test in GROUPS:
        tot[g] = [0.0, 0.0, 0]
    for r in rows:
        for g, test in GROUPS:
            if test(r["part"], r["category"]):
                tot[g][0] += float(r["mass_kg"])
                tot[g][1] += float(r["volume_cm3"])
                tot[g][2] += int(r["count"])
                break
        else:
            raise ValueError("ungrouped part " + str(r))
    lines = ["\\begin{tabular}{lrrr}", "\\toprule",
             "Group & solids & volume [cm$^3$] & mass [kg] \\\\", "\\midrule"]
    for g, _ in GROUPS:
        m, v, n = tot[g]
        lines.append(f"{g} & {n} & {v:.0f} & {m:.2f} \\\\")
    M = sum(t[0] for t in tot.values())
    lines += ["\\midrule", f"Total & {sum(t[2] for t in tot.values())} & "
              f"{sum(t[1] for t in tot.values()):.0f} & {M:.2f} \\\\", "\\bottomrule",
              "\\end{tabular}"]
    with open(os.path.join(REP, "masstable.tex"), "w") as fo:
        fo.write("\n".join(lines) + "\n")
    return M


def main():
    os.makedirs(REP, exist_ok=True)
    R = json.load(open(os.path.join(ROOT, "results", "analysis.json")))
    S = json.load(open(os.path.join(ROOT, "results", "simulation.json")))
    P = json.load(open(os.path.join(HERE, "params.json")))
    Mtot = mass_table()
    pr = R["params"]
    D = R["designs"]
    m = {}
    # parameters
    m.update(Mbody=f(pr["M"]), mw=f(pr["m_w"]), mtot=f(pr["m_total"]), mtab=f(Mtot),
             rw=f(pr["r"] * 1000, 1), lcom=f(pr["l"] * 1000, 0), Ib=f(pr["I_b"], 3),
             Iw=f(pr["I_w"], 4), pa=f(pr["a"], 3), pJ=f(pr["J"], 3), pJc=f(pr["Jc"], 3),
             pb=f(pr["b"], 3), mgl=f(pr["mgl"], 2), mrl=f(pr["mrl"], 3),
             taum=f(pr["tau_m"] * 1000, 0), nmax=f(pr["n_max"], 0), taumax=f(pr["tau_max"], 0),
             cadoff=f(-pr["com_offset_cad_deg"], 1), nsolids=str(P["n_solids"]),
             vmax=f(pr["n_max"] * 2 * np.pi / 60 * pr["r"], 1),
             comz=f(-(P["com_body_cad_m"][2] - P["axle_cad_m"][2]) * 1000, 0),
             comh=f((P["com_body_cad_m"][1] - P["axle_cad_m"][1]) * 1000, 0))
    m["comground"] = f(((pr["M"] * (pr["l"] + pr["r"]) + pr["m_w"] * pr["r"]) / pr["m_total"]) * 1000, 0)
    # model
    m.update(Amat=mat(R["A"], 3), Bmat=mat(R["B"], 4), lindA=sci(R['lin_check']['maxdA']),
             pun=f(R["p_unstable"], 3), znmp=f(R["z_nmp"], 3), Tdouble=f(R["T_double"], 3),
             Msbound=f(R["Ms_lower_bound"], 1), tfall=f(R["openloop_time_to_30deg"], 2),
             kappaval=f(2 * np.pi / 60, 5), krw=f(2 * np.pi / 60 * pr["r"], 5),
             numx=f(R["tf_x"]["num"][0], 5), numxb=f(-R["tf_x"]["num"][2], 4),
             JcMinusb=f(pr["Jc"] - pr["b"], 3), modex=f(R["unstable_mode_in_x"], 3),
             modeth=f(R["unstable_mode_in_theta"], 3))
    cp = R["ctrb"]["charpoly"]
    m.update(cpa=f(cp[1], 3), cpb=f(-cp[2], 3), cpc=f(-cp[3], 3),
             Pctrb=mat(R["ctrb"]["P"], 2), ctrbcond=sci(R["ctrb"]["cond"], 2),
             ctrbdet=f(R["ctrb"]["det"], 3), Accf=mat(R["ctrb"]["Accf"], 3),
             ccfcheck=sci(R['ctrb']['check']),
             Ox=mat(R["O_x"], 3))
    gx = R["obsv"]["x"]["gram_eig_T1"]
    gxt = R["obsv"]["x,theta"]["gram_eig_T1"]
    gc = R["ctrb"]["gramian_eig_T1"]
    m.update(gramxmin=sci(gx[0]), gramxmax=f(gx[-1], 3), gramxtmin=sci(gxt[0]),
             gramxtmax=f(gxt[-1], 2), gramcmin=sci(gc[0]), gramcmax=f(gc[-1], 3),
             obsxcond=sci(R['obsv']['x']['gram_cond']),
             obsxtcond=sci(R['obsv']['x,theta']['gram_cond']))
    # designs
    for key, tag in (("pp", "PP"), ("lqr", "LQR"), ("lqri", "LQRI")):
        dd = D[key]
        m[f"K{tag}"] = mat(dd["K"], 1)
        m[f"poles{tag}"] = poles_str(dd["poles"])
        for q in ("Ms", "PM", "OS", "ts", "tr", "umax", "thmax_deg", "undershoot"):
            nd = 1 if q in ("PM", "OS", "thmax_deg") else (0 if q == "umax" else 2)
            v = dd[q] * (100 if q == "undershoot" else 1)
            m[f"{tag}{q.replace('_deg', '').replace('undershoot', 'us')}"] = f(v, 1 if q == "undershoot" else nd)
        m[f"{tag}klow"] = f(dd["k_low"], 2)
        m[f"{tag}khigh"] = "\\infty" if dd["k_high"] >= 999 else f(dd["k_high"], 2)
        m[f"{tag}GMlow"] = f(dd["GM_low_dB"], 1)
        m[f"{tag}GMhigh"] = "\\infty" if dd["k_high"] >= 999 else f(dd["GM_high_dB"], 1)
        if "lyapP_eig" in dd:
            m[f"{tag}lyapmin"] = f(min(dd["lyapP_eig"]), 3)
            m[f"{tag}lyapmax"] = f(max(dd["lyapP_eig"]), 2)
    m["GPP"] = f(D["pp"]["G"], 2)
    m["GLQR"] = f(D["lqr"]["G"], 2)
    m["Kr"] = f(D["lqri"]["Kr"], 1)
    m["KrzeroTs"] = f(D["lqri"]["variants"]["zero"]["ts"], 1)
    m["KrzeroOS"] = f(D["lqri"]["variants"]["zero"]["OS"], 1)
    m["KrfullOS"] = f(D["lqri"]["variants"]["full"]["OS"], 0)
    m["KrfullTs"] = f(D["lqri"]["variants"]["full"]["ts"], 1)
    for key, tag in (("obsA", "OA"), ("obsB", "OB")):
        dd = D[key]
        m[f"L{tag}"] = mat(dd["L"], 1)
        m[f"poles{tag}"] = poles_str(dd["obs_poles"])
        m[f"{tag}Ms"] = f(dd["Ms"], 2 if dd["Ms"] < 10 else 1)
        m[f"{tag}PM"] = f(dd["PM"], 1)
        m[f"{tag}klow"] = f(dd["k_low"], 3 if key == "obsA" else 2)
        m[f"{tag}khigh"] = f(dd["k_high"], 3 if key == "obsA" else 2)
        m[f"{tag}GMlow"] = f(dd["GM_low_dB"], 2 if key == "obsA" else 1)
        m[f"{tag}GMhigh"] = f(dd["GM_high_dB"], 2 if key == "obsA" else 1)
    sp = R["design_specs"]
    m.update(zetad=f(sp["zeta"], 1), wn=f(sp["wn"], 1),
             brx=f(sp["bryson_max"][0], 0), brv=f(sp["bryson_max"][1], 0),
             brth=f(np.degrees(sp["bryson_max"][2]), 0), brom=f(sp["bryson_max"][3], 0),
             bru=f(sp["bryson_u"], 0), qi=f(sp["q_i"], 1))
    # simulations
    s1 = S["s1"]
    m.update(sAdx=f(s1["max_dx_lin_truth"] * 100, 1), sAdth=f(s1["max_dth_lin_truth_deg"], 2))
    for name, tag in (("pole placement", "PP"), ("LQR", "LQR"), ("LQR + integral", "LQRI")):
        q = S["s2"][name]
        m[f"sB{tag}ts"] = f(q["ts"], 2)
        m[f"sB{tag}OS"] = f(q["OS"], 1)
        m[f"sB{tag}us"] = f(q["undershoot"] * 100, 1)
        m[f"sB{tag}umax"] = f(q["umax"], 0)
        m[f"sB{tag}th"] = f(q["thmax"], 1)
        m[f"sB{tag}tau"] = f(q["taumax"], 1)
        m[f"sB{tag}tsf"] = f(q["ts5"], 2)
        m[f"sB{tag}tsat"] = f(q["tsat"] * 1000, 0)
        q = S["s3"][name]
        m[f"sC{tag}umax"] = f(q["umax"], 0)
        m[f"sC{tag}drift"] = f(q["x_drift"] * 100, 0)
        m[f"sC{tag}tset"] = f(q["t_settle"], 2)
        q = S["s4"][name]
        m[f"sD{tag}xmax"] = f(q["xmax"] * 100, 0)
        m[f"sD{tag}th"] = f(q["thmax"], 1)
        m[f"sD{tag}umax"] = f(q["umax"], 0)
    m["sDFmax"] = str(S["s4"]["max_push_N_lqri"])
    m["sDimp"] = f(S["s4"]["max_push_N_lqri"] * 0.2, 0)
    m.update(sEerrLQR=f(S["s5"]["LQR"]["err_end"] * 100, 1),
             sEpred=f(S["s5"]["predicted_offset_LQR"] * 100, 1),
             sEerrLQRI=f"{abs(S['s5']['LQR + integral']['err_end']) * 1000:.2f}",
             sEth=f(S["s5"]["LQR + integral"]["th_end_deg"], 2))
    b6 = S["s6"]["obsB"]
    m.update(sFrms=f(b6["rms_excl_push"] * 100, 1), sFmaxerr=f(b6["maxerr_excl_push"] * 100, 0),
             sFpush=f(b6["push_dev"] * 100, 0), sFthest=f(b6["th_est_rms_deg"], 2),
             sFumax=f(b6["umax"], 0), sFth=f(b6["thmax"], 1), sFtau=f(b6["taumax"], 1),
             sFend=f(abs(b6["err_end"]) * 100, 1),
             sFArealt=f(S["s6"]["obsA_real"]["t_end"], 2),
             sFAidealt=f(S["s6"]["obsA_ideal"]["t_end"], 2),
             sFAdesrms=f(S["s6"]["obsA_design"]["track_rms"] * 100, 1),
             sFAmisfell="falls" if S["s6"]["obsA_mis"]["fell"] else "survives",
             sFAmist=f(S["s6"]["obsA_mis"]["t_end"], 1))
    tau = S["s7"]["tau_m"]
    m.update(sGtsmin=f(min(q["ts"] for q in tau), 1), sGtsmax=f(max(q["ts"] for q in tau), 1),
             sGthmin=f(min(q["thmax"] for q in tau), 1), sGthmax=f(max(q["thmax"] for q in tau), 1),
             sGtaumax=f(max(q["tau_m"] for q in tau) * 1000, 0))
    m.update(sHLQR=f(S["s8"]["LQR"]["max_tilt_at_rest"], 1), sHPP=f(S["s8"]["pole placement"]["max_tilt_at_rest"], 1),
             sHLQRfrac=f(100 * S["s8"]["LQR"]["fraction"], 0),
             sHPPfrac=f(100 * S["s8"]["pole placement"]["fraction"], 0),
             sHlimth=f(S["s8"]["limit_test"]["theta0"], 1),
             sHnorpm="recovers" if S["s8"]["limit_test"]["no_rpm_limit"] else "still falls",
             sHnotau="recovers" if S["s8"]["limit_test"]["no_torque_limit"] else "still falls")

    from model import Params, alpha_effective_inertia, SpeedLoop
    pp_ = Params()
    sl = SpeedLoop(pp_)
    m.update(Ieff=f(alpha_effective_inertia(pp_), 3), Kpspeed=f(sl.Kp, 2), Kispeed=f(sl.Ki, 2),
             croll=f(pp_.c_roll, 2), hallres=f(2 * np.pi / 90 * pp_.r * 1000, 1))
    with open(os.path.join(REP, "numbers.tex"), "w") as fo:
        fo.write("% generated by code/export_numbers.py - do not edit\n")
        for k, v in m.items():
            assert k.isalpha(), k
            fo.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(len(m), "macros written")


if __name__ == "__main__":
    main()
