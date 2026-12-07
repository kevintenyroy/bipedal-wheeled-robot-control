"""
model.py
--------
Planar model of the bipedal wheeled robot (legs locked, both wheels driven
with the SAME commanded RPM, so the robot moves in a straight line and only
the pitch plane matters).

Coordinates
  x      forward position of the wheel axle               [m]
  theta  body pitch from vertical, + = leaning forward     [rad]
  phi    absolute wheel rotation, + = rolling forward      [rad]   (x = r*phi)
  alpha  wheel angle relative to the body (motor angle)    [rad]   (alpha = phi - theta)

Input
  u = n_c  commanded common wheel speed in RPM, measured by the hub-motor Hall
           sensors RELATIVE to the body/leg (this is what an FOC driver in speed
           mode regulates).

Two models are provided
  1. Design model (used for analysis and controller design):
       inner speed loop = first order lag   d(alpha_dot)/dt = (kappa*u - alpha_dot)/tau_m
       body pitch from Lagrange's equations with alpha(t) prescribed.
  2. Truth model (used to validate the controller):
       full 2-DOF Lagrangian (phi, theta) driven by the motor torque that an
       FOC speed PI loop with torque saturation would generate, plus rolling
       resistance and an optional external push force on the body.
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G0 = 9.81
KAPPA = 2.0 * np.pi / 60.0      # rpm -> rad/s


class Params:
    """Physical parameters. CAD derived values come from params.json."""

    def __init__(self, path=None, **over):
        path = path or os.path.join(HERE, "params.json")
        with open(path) as f:
            P = json.load(f)
        self.M = P["M_body"]                 # body mass (everything but wheels) [kg]
        self.m_w = P["m_wheels"]             # both wheels [kg]
        self.r = P["r_wheel"]                # wheel radius [m]
        self.l = P["l_com"]                  # axle -> body COM [m]
        self.I_b = P["I_body_pitch_com"]     # body pitch inertia about COM [kg m^2]
        self.I_w = P["I_wheels_axle"]        # both wheels about axle [kg m^2]
        self.com_offset_cad_deg = P["com_offset_cad_deg"]
        self.g = G0
        # Actuator / implementation assumptions (not in the CAD)
        self.tau_m = 0.05      # FOC speed-loop time constant [s]
        self.n_max = 350.0     # wheel speed limit [rpm]  (~4.5 m/s)
        self.tau_max = 24.0    # torque limit, both hub motors together [N m]
        self.c_roll = 0.10     # rolling/bearing viscous loss [N m s/rad] (truth only)
        self.beta = 0.0        # unmodelled forward COM offset angle [rad] (truth only)
        for k, v in over.items():
            setattr(self, k, v)

    # Derived inertia groups ------------------------------------------------
    @property
    def a(self):      # wheel-side inertia  (M+m_w) r^2 + I_w
        return (self.M + self.m_w) * self.r ** 2 + self.I_w

    @property
    def J(self):      # body inertia about the axle  I_b + M l^2
        return self.I_b + self.M * self.l ** 2

    @property
    def mrl(self):
        return self.M * self.r * self.l

    @property
    def Jc(self):     # whole robot about the ground contact point (theta = 0)
        return self.a + 2 * self.mrl + self.J

    @property
    def bcoup(self):  # coupling of relative wheel acceleration into pitch
        return self.a + self.mrl

    @property
    def mgl(self):
        return self.M * self.g * self.l

    def copy(self, **over):
        q = Params.__new__(Params)
        q.__dict__ = dict(self.__dict__)
        for k, v in over.items():
            setattr(q, k, v)
        return q


# ---------------------------------------------------------------------------
# 1. Design model
# ---------------------------------------------------------------------------
# State  s = [x, v, theta, omega]   (v = x_dot, omega = theta_dot)
# alpha_dot = v/r - omega

def design_rhs(s, u, p):
    """Nonlinear design model. u = commanded RPM."""
    x, v, th, om = s
    ad = v / p.r - om
    add = (KAPPA * u - ad) / p.tau_m                       # motor speed loop
    c, sn = np.cos(th), np.sin(th)
    Jc = p.a + 2 * p.mrl * c + p.J
    thdd = (p.mgl * sn + p.mrl * sn * om ** 2 - (p.a + p.mrl * c) * add) / Jc
    vd = p.r * (add + thdd)
    return np.array([v, vd, om, thdd])


def linear_model(p):
    """Analytic linearisation of the design model about upright rest.
    Returns A, B, C (C picks the position x), D."""
    r, tau = p.r, p.tau_m
    Jc, b, mgl = p.Jc, p.bcoup, p.mgl
    # alpha_ddot = (kappa u - v/r + omega)/tau
    # theta_ddot = (mgl theta - b alpha_ddot)/Jc
    # v_dot      = r (alpha_ddot + theta_ddot)
    A = np.zeros((4, 4))
    B = np.zeros((4, 1))
    A[0, 1] = 1.0
    A[2, 3] = 1.0
    # theta_ddot row
    A[3, 1] = b / (Jc * r * tau)
    A[3, 2] = mgl / Jc
    A[3, 3] = -b / (Jc * tau)
    B[3, 0] = -b * KAPPA / (Jc * tau)
    # v_dot row = r*(alpha_ddot + theta_ddot)
    A[1, 1] = r * (-1.0 / (r * tau) + A[3, 1])
    A[1, 2] = r * A[3, 2]
    A[1, 3] = r * (1.0 / tau + A[3, 3])
    B[1, 0] = r * (KAPPA / tau + B[3, 0])
    C = np.array([[1.0, 0.0, 0.0, 0.0]])
    D = np.zeros((1, 1))
    return A, B, C, D


def numeric_jacobian(p, eps=1e-6):
    """Finite difference linearisation (cross-check of linear_model)."""
    s0 = np.zeros(4)
    f0 = design_rhs(s0, 0.0, p)
    A = np.zeros((4, 4))
    for i in range(4):
        d = np.zeros(4)
        d[i] = eps
        A[:, i] = (design_rhs(s0 + d, 0.0, p) - design_rhs(s0 - d, 0.0, p)) / (2 * eps)
    B = ((design_rhs(s0, eps, p) - design_rhs(s0, -eps, p)) / (2 * eps)).reshape(4, 1)
    return A, B


def transfer_function_coeffs(p):
    """X(s)/U(s) = kappa r [ (Jc-b) s^2 - mgl ] / ( s (tau s + 1) (Jc s^2 - mgl) )
    Theta(s)/U(s) = - kappa b s / ( (tau s + 1) (Jc s^2 - mgl) )
    Returns (num_x, den_x, num_th, den_th) as numpy poly coefficient arrays."""
    Jc, b, mgl, tau, r = p.Jc, p.bcoup, p.mgl, p.tau_m, p.r
    num_x = KAPPA * r * np.array([Jc - b, 0.0, -mgl])
    den_x = np.polymul(np.polymul([1.0, 0.0], [tau, 1.0]), [Jc, 0.0, -mgl])
    num_th = -KAPPA * b * np.array([1.0, 0.0])
    den_th = np.polymul([tau, 1.0], [Jc, 0.0, -mgl])
    return num_x, den_x, num_th, den_th


# ---------------------------------------------------------------------------
# 2. Truth model (2-DOF Lagrangian + FOC speed loop with torque limit)
# ---------------------------------------------------------------------------
# State  q = [x, v, theta, omega, z_int]   z_int = speed-loop integrator state

def mass_matrix(th, p):
    c = np.cos(th + p.beta)
    return np.array([[p.a, p.mrl * c],
                     [p.mrl * c, p.J]])


def alpha_effective_inertia(p):
    """Inertia 'seen' by the motor (alpha coordinate, theta free) at upright."""
    T = np.array([[1.0, 1.0], [0.0, 1.0]])         # [phi, theta] = T [alpha, theta]
    Ma = T.T @ mass_matrix(-p.beta, p) @ T
    return 1.0 / np.linalg.inv(Ma)[0, 0]


class SpeedLoop:
    """FOC speed PI loop gains chosen so that the closed speed loop has
    time constant tau_m when the body is free (same as the design model)."""

    def __init__(self, p, ki_ratio=0.2):
        self.Kp = alpha_effective_inertia(p) / p.tau_m      # [N m s/rad]
        self.Ki = self.Kp * ki_ratio / p.tau_m             # [N m /rad]


def truth_rhs(q, u, p, loop, F_push=0.0):
    """u: commanded RPM (already saturated / quantised by the caller).
    F_push: horizontal force on the body COM [N]."""
    x, v, th, om, z = q
    phid = v / p.r
    ad = phid - om
    e = KAPPA * u - ad
    tau = loop.Kp * e + loop.Ki * z
    tau_sat = np.clip(tau, -p.tau_max, p.tau_max)
    # anti-windup: stop integrating when saturated in the same direction
    zd = e if (abs(tau) < p.tau_max or np.sign(tau) != np.sign(e)) else 0.0
    c, sn = np.cos(th + p.beta), np.sin(th + p.beta)   # body COM direction
    Mm = mass_matrix(th, p)
    # generalised forces
    Q_phi = tau_sat - p.c_roll * phid
    Q_th = -tau_sat + p.M * p.g * p.l * sn + F_push * p.l * c
    Q_phi += F_push * p.r
    h = np.array([-p.mrl * sn * om ** 2, 0.0])     # Coriolis/centripetal
    acc = np.linalg.solve(Mm, np.array([Q_phi, Q_th]) - h)
    phidd, thdd = acc
    return np.array([v, p.r * phidd, om, thdd, zd]), tau_sat


if __name__ == "__main__":
    p = Params()
    A, B, C, D = linear_model(p)
    An, Bn = numeric_jacobian(p)
    np.set_printoptions(precision=5, suppress=True)
    print("A=\n", A, "\nB=\n", B.T)
    print("max |A-An| =", np.abs(A - An).max(), " max |B-Bn| =", np.abs(B - Bn).max())
    print("Jc, b, mgl =", p.Jc, p.bcoup, p.mgl)
