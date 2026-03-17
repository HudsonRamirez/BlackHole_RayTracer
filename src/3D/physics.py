# physics.py
import math
import numpy as np
from numba import njit

PI  = math.pi
PIH = math.pi * 0.5

# --- Integrator tuning constants ---
RK4_THRESHOLD  = 8.0    # switch to RK4 inside this radius (gravitational radii)
RK4_H_FACTOR   = 0.7    # step-size reduction multiplier for RK4 region
STEP_SCALE_REF = 6.0    # reference radius for adaptive step scaling
THETA_EPSILON  = 1e-6   # clamp theta away from poles
SIN_EPSILON    = 1e-12  # prevent div-by-zero in sin(theta)

# -------- Metric pieces (Schwarzschild, general M) --------
@njit(cache=True, fastmath=True)
def A(r, M):
    # Schwarzschild A(r) = 1 - 2M/r
    return 1.0 - 2.0 * M / r

# Fast RHS using explicit nonzero Christoffels (much cheaper than triple loops)
@njit(cache=True, fastmath=True)
def rhs_fast(x, p, M):
    # x = (t, r, theta, phi), p = (pt, pr, pth, pph)
    r  = x[1]; th = x[2]
    pt = p[0]; pr = p[1]; pth = p[2]; pph = p[3]

    Ar = A(r, M)
    invAr = 1.0 / Ar
    dAdr  = 2.0 * M / (r * r)
    s = math.sin(th)
    c = math.cos(th)
    s2 = max(s*s, SIN_EPSILON)

    # dx/dλ = p
    dx0 = pt
    dx1 = pr
    dx2 = pth
    dx3 = pph

    # dp/dλ
    # t: Γ^t_{tr}=Γ^t_{rt} = (dA/dr)/(2A) -> dp_t = -(Γ^t_{tr} + Γ^t_{rt}) pt pr = -(dA/dr)/A pt pr
    dp0 = - (dAdr * invAr) * pt * pr

    # r: Γ^r_tt = 0.5 A dA/dr; Γ^r_rr = -0.5 dA/dr / A; Γ^r_θθ = -r A; Γ^r_φφ = -r A sin^2θ
    # geodesic eq: dp/dλ = -Γ^μ_{αβ} p^α p^β
    # Terms with negative Christoffels flip sign, giving positive contributions here
    dp1 = - (0.5 * Ar * dAdr)   * (pt*pt) \
          + (0.5 * dAdr * invAr) * (pr*pr) \
          + (r * Ar)             * (pth*pth) \
          + (r * Ar * s2)        * (pph*pph)

    # θ: Γ^θ_rθ=Γ^θ_θr=1/r ; Γ^θ_φφ = -sinθ cosθ
    dp2 = - (2.0 / r) * pr * pth \
          + (s * c)         * (pph*pph)

    # φ: Γ^φ_rφ=Γ^φ_φr=1/r ; Γ^φ_θφ=Γ^φ_φθ = cotθ = cos/sin
    cot = c / max(s, SIN_EPSILON)
    dp3 = - (2.0 / r) * pr * pph \
          - (2.0 * cot) * pth * pph

    dx = np.array([dx0, dx1, dx2, dx3], dtype=np.float32)
    dp = np.array([dp0, dp1, dp2, dp3], dtype=np.float32)
    return dx, dp

@njit(cache=True, fastmath=True)
def rk4_step(x, p, h, M):
    k1x, k1p = rhs_fast(x, p, M)
    k2x, k2p = rhs_fast(x + 0.5*h*k1x, p + 0.5*h*k1p, M)
    k3x, k3p = rhs_fast(x + 0.5*h*k2x, p + 0.5*h*k2p, M)
    k4x, k4p = rhs_fast(x + h*k3x,    p + h*k3p,    M)
    x_new = x + (h/6.0)*(k1x + 2.0*k2x + 2.0*k3x + k4x)
    p_new = p + (h/6.0)*(k1p + 2.0*k2p + 2.0*k3p + k4p)
    return x_new.astype(np.float32), p_new.astype(np.float32)

@njit(cache=True, fastmath=True)
def rk2_step(x, p, h, M):
    # Heun / explicit trapezoid
    k1x, k1p = rhs_fast(x, p, M)
    k2x, k2p = rhs_fast(x + h*k1x, p + h*k1p, M)
    x_new = x + 0.5*h*(k1x + k2x)
    p_new = p + 0.5*h*(k1p + k2p)
    return x_new.astype(np.float32), p_new.astype(np.float32)

@njit(cache=True, fastmath=True)
def step_size(r, h_base, h_cap):
    # bigger steps far away
    scale = (r / STEP_SCALE_REF) ** 1.5
    h = h_base * scale
    if h > h_cap:
        h = h_cap
    return np.float32(h)

@njit(cache=True, fastmath=True)
def advance(x, p, M, r, h_base, h_cap):
    """
    Hybrid integrator:
      - RK2 with larger step when r > RK4_THRESHOLD (weak curvature)
      - RK4 with smaller step (scaled by RK4_H_FACTOR) when r <= RK4_THRESHOLD (strong curvature)
    """
    h = step_size(r, h_base, h_cap)
    if r > RK4_THRESHOLD:
        return rk2_step(x, p, h, M)
    else:
        return rk4_step(x, p, np.float32(h * RK4_H_FACTOR), M)

# camera ray (static observer tetrad, forward = -e_r)
@njit(cache=True, fastmath=True)
def initial_state(ix, iy, W, H, fx, fy, r_cam, th_cam, ph_cam, M,
                  sub_dx=np.float32(0.0), sub_dy=np.float32(0.0)):
    # cast scalars to float32 for consistency
    fx32  = np.float32(fx)
    fy32  = np.float32(fy)
    r_cam = np.float32(r_cam)
    th_cam = np.float32(th_cam)
    ph_cam = np.float32(ph_cam)
    M = np.float32(M)

    # NDC — sub_dx/sub_dy shift within the pixel for super-sampling
    u = np.float32(((ix + 0.5 + sub_dx)/W) * 2.0 - 1.0)
    v = np.float32(((iy + 0.5 + sub_dy)/H) * 2.0 - 1.0)

    # local tetrad components (e_r, e_theta, e_phi)
    dr  = np.float32(-1.0)
    dth = v * fy32
    dph = u * fx32
    nrm = np.float32(math.sqrt(dr*dr + dth*dth + dph*dph))
    dr  /= nrm; dth /= nrm; dph /= nrm

    r  = r_cam
    th = th_cam
    ph = ph_cam

    Ar = A(r, M)
    sqrtA = np.float32(math.sqrt(Ar))
    sinth = np.float32(max(math.sin(th), SIN_EPSILON))

    # photon 4-momentum (coordinate basis)
    pt  = np.float32(1.0) / sqrtA
    pr  = dr  * sqrtA
    pth = dth / r
    pph = dph / (r * sinth)

    x = np.array([0.0, r, th, ph], dtype=np.float32)
    p = np.array([pt,  pr, pth, pph], dtype=np.float32)
    return x, p

# crossing theta=pi/2 → return (hit, r_hit)
@njit(cache=True, fastmath=True)
def disk_cross_info(r0, th0, r1, th1, enable_disk, r_in, r_out):
    if not enable_disk:
        return False, np.float32(0.0)
    s0 = th0 - PIH
    s1 = th1 - PIH
    crossed = (s0 == 0.0) or (s1 == 0.0) or (s0 * s1 < 0.0)
    if not crossed:
        return False, np.float32(0.0)
    denom = (s1 - s0)
    t = 0.5
    if denom != 0.0:
        t = -s0 / denom
        if t < 0.0: t = 0.0
        if t > 1.0: t = 1.0
    r_hit = r0 + t * (r1 - r0)
    if (r_hit >= r_in) and (r_hit <= r_out):
        return True, np.float32(r_hit)
    return False, np.float32(0.0)
