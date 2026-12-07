"""
controllers.py
--------------
Controller and observer design for the SISO model  (u = common wheel RPM,
y = forward position x), using the methods from MAE 506:

  * controllability matrix, controller canonical form (CCF)
  * Bass-Gura pole placement   u = -K x + G r
  * steady-state tracking gain G = -1 / ( C (A - B K)^-1 B )
  * LQR (infinite horizon)     J = int x'Qx + u'Ru dt
  * integral action (augmented state, beyond class)
  * Luenberger observer by Bass-Gura on the dual system (y = x only)
  * observer using x and the IMU pitch (two measurements, beyond class)
"""
import numpy as np
from scipy.linalg import solve_continuous_are, expm


# ---------------------------------------------------------------------------
# Structural tools
# ---------------------------------------------------------------------------
def ctrb(A, B):
    n = A.shape[0]
    return np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])


def obsv(A, C):
    n = A.shape[0]
    return np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(n)])


def charpoly(A):
    """Coefficients [1, a1, ..., an] of det(sI - A)."""
    return np.real(np.poly(A))


def ccf(A, B):
    """Controller canonical form x = T z.
    A_c = companion matrix with last row [-an ... -a1], B_c = [0..0 1]^T."""
    n = A.shape[0]
    a = charpoly(A)[1:]                      # a1..an
    Ac = np.zeros((n, n))
    Ac[:-1, 1:] = np.eye(n - 1)
    Ac[-1, :] = -a[::-1]
    Bc = np.zeros((n, 1))
    Bc[-1, 0] = 1.0
    T = ctrb(A, B) @ np.linalg.inv(ctrb(Ac, Bc))
    return Ac, Bc, T


def gramian(A, B, T, n_steps=4000):
    """Finite-horizon controllability Gramian W(0,T)=int_0^T e^{At}BB'e^{A't}dt
    (trapezoidal rule). For observability pass (A', C')."""
    ts = np.linspace(0.0, T, n_steps + 1)
    dt = ts[1] - ts[0]
    E = expm(A * dt)
    Phi = np.eye(A.shape[0])
    W = np.zeros_like(A)
    prev = Phi @ B @ B.T @ Phi.T
    for _ in range(n_steps):
        Phi = E @ Phi
        cur = Phi @ B @ B.T @ Phi.T
        W += 0.5 * (prev + cur) * dt
        prev = cur
    return W


# ---------------------------------------------------------------------------
# State feedback
# ---------------------------------------------------------------------------
def bass_gura(A, B, poles):
    """Pole placement through the CCF (Bass-Gura formula)."""
    a = charpoly(A)[1:]                       # open-loop  a1..an
    alpha = np.real(np.poly(poles))[1:]       # desired    alpha1..alphan
    Ac, Bc, T = ccf(A, B)
    Kc = (alpha - a)[::-1].reshape(1, -1)     # [alpha_n-a_n, ..., alpha_1-a_1]
    return Kc @ np.linalg.inv(T)


def tracking_gain(A, B, C, K):
    """G so that the closed-loop DC gain from r to y equals 1."""
    return float(-1.0 / (C @ np.linalg.inv(A - B @ K) @ B)[0, 0])


def dominant_poles(zeta, wn):
    wd = wn * np.sqrt(1 - zeta ** 2)
    return np.array([-zeta * wn + 1j * wd, -zeta * wn - 1j * wd])


def lqr(A, B, Q, R):
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K, P


def bryson(maxes):
    return np.diag(1.0 / np.asarray(maxes, float) ** 2)


def lqr_integral(A, B, C, Q, qi, R):
    """Augment with xi_dot = r - y  ->  u = -K x - Ki xi  (Ki < 0 sign kept in K)."""
    n = A.shape[0]
    Aa = np.zeros((n + 1, n + 1))
    Aa[:n, :n] = A
    Aa[n, :n] = -C
    Ba = np.vstack([B, [[0.0]]])
    Qa = np.zeros((n + 1, n + 1))
    Qa[:n, :n] = Q
    Qa[n, n] = qi
    Ka, P = lqr(Aa, Ba, Qa, R)
    return Ka[:, :n], Ka[:, n:], Aa, Ba, Ka


# ---------------------------------------------------------------------------
# Observers
# ---------------------------------------------------------------------------
def observer_bass_gura(A, C, poles):
    """Luenberger gain L (n x 1) for a single output, by duality."""
    return bass_gura(A.T, C.T, poles).T


def observer_lqe(A, C, W, V):
    """Steady-state Kalman-type observer gain for several outputs."""
    P = solve_continuous_are(A.T, C.T, W, V)
    return P @ C.T @ np.linalg.inv(V)


# ---------------------------------------------------------------------------
# Robustness of a loop broken at the plant input
# ---------------------------------------------------------------------------
def controller_ss(A, B, Cm, K, L):
    """Observer-based compensator from measurements y_m to u (u = -Kc y_m):
       xh_dot = (A - B K - L Cm) xh + L y_m,  u = -K xh."""
    Ak = A - B @ K - L @ Cm
    return Ak, L, K


def loop_freq(A, B, Cm, K, L, w):
    """Return the input loop gain L_in(jw) (scalar), for state feedback if L is None."""
    n = A.shape[0]
    I = np.eye(n)
    out = np.zeros(len(w), complex)
    for i, wi in enumerate(w):
        s = 1j * wi
        Px = np.linalg.solve(s * I - A, B)          # x / u
        if L is None:
            out[i] = (K @ Px)[0, 0]
        else:
            Ak = A - B @ K - L @ Cm
            Ck = K @ np.linalg.solve(s * I - Ak, L)  # u / y_m (with minus sign)
            out[i] = (Ck @ (Cm @ Px))[0, 0]
    return out


def gain_range(A, B, Cm, K, L, kmin=1e-3, kmax=1e3, n=2000):
    """Interval of multiplicative input gain k for which the loop stays stable."""
    ks = np.logspace(np.log10(kmin), np.log10(kmax), n)
    n_x = A.shape[0]
    stab = []
    for k in ks:
        if L is None:
            Acl = A - k * B @ K
        else:
            Acl = np.block([[A, -k * B @ K],
                            [L @ Cm, A - B @ K - L @ Cm]])
        stab.append(np.max(np.real(np.linalg.eigvals(Acl))) < 0)
    stab = np.array(stab)
    i1 = np.argmin(np.abs(ks - 1.0))
    if not stab[i1]:
        return np.nan, np.nan
    lo = i1
    while lo > 0 and stab[lo - 1]:
        lo -= 1
    hi = i1
    while hi < len(ks) - 1 and stab[hi + 1]:
        hi += 1
    return ks[lo], ks[hi]


def margins(A, B, Cm, K, L=None):
    w = np.logspace(-2, 3, 6000)
    Lj = loop_freq(A, B, Cm, K, L, w)
    S = 1.0 / (1.0 + Lj)
    Ms = np.max(np.abs(S))
    # phase margin at every unity crossing, keep the smallest
    mag = np.abs(Lj)
    idx = np.where(np.diff(np.sign(mag - 1.0)) != 0)[0]
    pms = []
    for i in idx:
        ph = np.degrees(np.angle(-Lj[i]))      # distance of L from -1 in phase
        pms.append(abs(ph))
    pm = min(pms) if pms else np.inf
    lo, hi = gain_range(A, B, Cm, K, L)
    return dict(Ms=float(Ms), PM_deg=float(pm), k_low=float(lo), k_high=float(hi),
                GM_low_dB=float(20 * np.log10(lo)) if lo == lo else np.nan,
                GM_high_dB=float(20 * np.log10(hi)) if hi == hi else np.nan,
                w=w, L=Lj, S=S)
