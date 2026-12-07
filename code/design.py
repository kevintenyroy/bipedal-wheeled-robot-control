"""
design.py
---------
All design choices in one place. Every other script imports get_designs().

Specs for a 1 m position step (design model, linear):
  settling time (2 %) <= 4 s, overshoot <= 5 %,
  peak wheel command <= 250 rpm (limit 350 rpm), peak pitch <= 15 deg.
"""
import numpy as np
from model import Params, linear_model
import controllers as cl

# Sensor assumptions for the observers / noisy simulation
SIGMA_X = 0.0025                # position from Hall odometry + IMU [m]
SIGMA_TH = np.radians(0.2)      # IMU pitch estimate [rad]
HALL_COUNTS = 90                # hoverboard hub motor: 15 pole pairs x 6 Hall states
F_CTRL = 200.0                  # controller rate [Hz]


def get_designs(p=None):
    p = p or Params()
    A, B, C, D = linear_model(p)
    d = dict(p=p, A=A, B=B, C=C, D=D)

    # 1) Pole placement (Bass-Gura), dominant 2nd order + two faster poles
    zeta, wn = 0.8, 2.0
    poles_pp = np.r_[cl.dominant_poles(zeta, wn), [-6.0, -8.0]]
    K_pp = cl.bass_gura(A, B, poles_pp)
    d.update(zeta=zeta, wn=wn, poles_pp=poles_pp, K_pp=K_pp,
             G_pp=cl.tracking_gain(A, B, C, K_pp))

    # 2) LQR with Bryson's rule
    maxes = [1.0, 2.0, np.radians(20.0), 3.0]     # x [m], v [m/s], theta [rad], omega [rad/s]
    u_max = 150.0                                  # rpm
    Q = cl.bryson(maxes)
    R = cl.bryson([u_max])
    K_lqr, P_lqr = cl.lqr(A, B, Q, R)
    d.update(Q=Q, R=R, bryson_max=maxes, bryson_u=u_max, K_lqr=K_lqr, P_lqr=P_lqr,
             G_lqr=cl.tracking_gain(A, B, C, K_lqr))

    # 3) LQR + integral action (2-DOF: u = -Kx x - Ki xi + Kr r, xi_dot = r - x)
    q_i = 1.0
    Kx, Ki, Aa, Ba, Ka = cl.lqr_integral(A, B, C, Q, q_i, R)
    Kr = 0.4 * Kx[0, 0]
    d.update(q_i=q_i, K_i_x=Kx, K_i_xi=Ki, Aa=Aa, Ba=Ba, Ka=Ka, Kr=Kr)

    # 4) Observer A (course method): Bass-Gura on the dual, y = x only
    poles_obsA = np.array([-8.0, -9.0, -10.0, -11.0])
    L_A = cl.observer_bass_gura(A, C, poles_obsA)
    d.update(poles_obsA=poles_obsA, L_A=L_A)

    # 5) Observer B: y_m = [x, theta] (odometry + IMU), steady-state Kalman gain
    #    with fictitious input noise (loop-transfer-recovery style) + push noise
    C2 = np.array([[1.0, 0, 0, 0], [0, 0, 1.0, 0]])
    W = 300.0 * B @ B.T + np.diag([0.0, 0.3 ** 2, 0.0, 1.0 ** 2]) + 1e-8 * np.eye(4)
    V = np.diag([SIGMA_X ** 2, SIGMA_TH ** 2])
    L_B = cl.observer_lqe(A, C2, W, V)
    d.update(C2=C2, W=W, V=V, L_B=L_B)
    return d


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    d = get_designs()
    for k in ("K_pp", "G_pp", "K_lqr", "G_lqr", "Ka", "Kr", "L_A", "L_B"):
        print(k, d[k])
