import math
import numpy as np
import matplotlib.pyplot as plt

# ----------------- Physics setup -----------------
M = 1.0
r_h = 2.0 * M          # horizon
r_ph = 3.0 * M         # photon sphere (for reference)

def A(r):
    return 1.0 - 2.0 / r

def gamma_symbol(mu, a, b, x):
    # Coordinates: x = (t, r, phi)  -> indices (0, 1, 2)
    # Only equatorial-plane nonzeros used.
    r = x[1]
    Ar = A(r)
    invAr = 1.0 / Ar
    dAdr = 2.0 / (r * r)  # d(1-2/r)/dr = 2/r^2

    # Initialize
    s = 0.0
    if mu == 0:
        # Γ^t_{tr} = Γ^t_{rt} = (dAdr)/(2A)
        if (a == 0 and b == 1) or (a == 1 and b == 0):
            s = 0.5 * dAdr * invAr
    elif mu == 1:
        # Γ^r_{tt} = A * dA/dr / 2
        if a == 0 and b == 0:
            s = 0.5 * Ar * dAdr
        # Γ^r_{rr} = - dA/dr / (2A)
        elif a == 1 and b == 1:
            s = -0.5 * dAdr * invAr
        # Γ^r_{φφ} = - r * A
        elif a == 2 and b == 2:
            s = -r * Ar
    elif mu == 2:
        # Γ^φ_{rφ} = Γ^φ_{φr} = 1/r
        if (a == 1 and b == 2) or (a == 2 and b == 1):
            s = 1.0 / r
    return s

def rhs(x, p):
    # dx/dλ = p, dp/dλ = -Γ p p
    dx = p.copy()
    dp = np.zeros_like(p)
    for mu in (0, 1, 2):
        s = 0.0
        for a in (0, 1, 2):
            pa = p[a]
            if pa == 0.0:
                continue
            for b in (0, 1, 2):
                pb = p[b]
                if pb == 0.0:
                    continue
                s += gamma_symbol(mu, a, b, x) * pa * pb
        dp[mu] = -s
    return dx, dp

def rk4_step(x, p, h):
    k1x, k1p = rhs(x, p)
    k2x, k2p = rhs(x + 0.5*h*k1x, p + 0.5*h*k1p)
    k3x, k3p = rhs(x + 0.5*h*k2x, p + 0.5*h*k2p)
    k4x, k4p = rhs(x + h*k3x, p + h*k3p)
    x_new = x + (h/6.0)*(k1x + 2*k2x + 2*k3x + k4x)
    p_new = p + (h/6.0)*(k1p + 2*k2p + 2*k3p + k4p)
    return x_new, p_new

def initial_tp(r0, phi0, alpha):
    """Set initial 4-momentum from static observer tetrad at (r0, phi0).
       alpha: beam angle in local (e_r, e_phi) plane. alpha=0 -> pure inward.
    """
    Ar = A(r0)
    sqrtA = math.sqrt(Ar)
    n_r  = -math.cos(alpha)   # inward
    n_ph =  math.sin(alpha)   # tangential
    pt = 1.0 / sqrtA
    pr = n_r * sqrtA
    pph = n_ph / r0
    x0 = np.array([0.0, r0, phi0], dtype=float)
    p0 = np.array([pt,  pr,  pph ], dtype=float)
    return x0, p0

# ----------------- Visualization setup -----------------
def polar_to_cart(r, phi):
    return r * np.cos(phi), r * np.sin(phi)

def run_sim():
    # Rays: fan of angles around inward direction
    r0, phi0 = 30.0, math.pi
    n_rays = 21
    alpha_max = 0.8  # radians (~46 deg)
    alphas = np.linspace(-alpha_max, alpha_max, n_rays)

    # Integration
    h = 0.02
    max_steps = 25000
    r_escape = 60.0
    steps_per_frame = 10  # how many integration steps before each redraw

    # Prepare figure
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_aspect('equal', adjustable='box')
    lim = 35
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Schwarzschild Light Bending (2D)")

    # Event horizon (filled black) and photon sphere (dashed)
    horizon = plt.Circle((0, 0), r_h, color='k', zorder=10)
    ax.add_patch(horizon)
    ax.add_patch(plt.Circle((0, 0), r_ph, fill=False, ls='--', lw=1.0, color='0.5'))

    # Initialize rays
    rays = []
    for a in alphas:
        x, p = initial_tp(r0, phi0, a)
        xs, ys = [], []
        # seed first point
        X, Y = polar_to_cart(x[1], x[2])
        xs.append(X); ys.append(Y)
        line, = ax.plot(xs, ys, lw=1.5)
        rays.append(dict(x=x, p=p, xs=xs, ys=ys, line=line, done=False))

    plt.ion()
    plt.show(block=False)

    # Main loop: integrate and draw incrementally
    for step in range(max_steps // steps_per_frame):
        any_active = False
        for ray in rays:
            if ray["done"]:
                continue
            any_active = True
            x = ray["x"]; p = ray["p"]

            for _ in range(steps_per_frame):
                r = x[1]
                if r <= r_h + 1e-5:
                    # captured
                    ray["done"] = True
                    ray["line"].set_color('k')
                    ray["line"].set_alpha(0.7)
                    break
                if r >= r_escape:
                    # escaped
                    ray["done"] = True
                    ray["line"].set_alpha(0.8)
                    break

                # keep phi in a sane range (optional)
                if x[2] > math.pi:
                    x[2] -= 2*math.pi
                elif x[2] < -math.pi:
                    x[2] += 2*math.pi

                # advance
                # advance (horizon-crossing aware)
                r_prev = x[1]
                x_new, p_new = rk4_step(x, p, h)
                r_new = x_new[1]

                if r_new <= r_h + 1e-6 or (r_prev > r_h and r_new <= r_h):
                    # captured
                    ray["done"] = True
                    ray["line"].set_color('k')
                    ray["line"].set_alpha(0.7)
                    # optionally plot the last point at the horizon radius:
                    # Xh, Yh = polar_to_cart(r_h, x_new[2])
                    # ray["xs"].append(Xh); ray["ys"].append(Yh)
                    continue

                # commit step + draw
                x, p = x_new, p_new
                X, Y = polar_to_cart(x[1], x[2])
                ray["xs"].append(X); ray["ys"].append(Y)


                # store Cartesian for drawing
                X, Y = polar_to_cart(x[1], x[2])
                ray["xs"].append(X); ray["ys"].append(Y)

            ray["x"] = x; ray["p"] = p
            ray["line"].set_data(ray["xs"], ray["ys"])

        plt.pause(0.001)
        if not any_active:
            break

    # final show (so the window stays)
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    run_sim()
