# render.py
import math
import numpy as np
from numba import njit, prange
from physics import (
    PI, advance, initial_state, disk_cross_info
)

INV_GAMMA = 1.0 / 2.2

# --- Early-exit and horizon tuning constants ---
EARLY_EXIT_R        = 40.0  # start counting outward-streak steps beyond this radius
EARLY_EXIT_P_THRESH = 3e-3  # momentum component threshold for near-radial check
EARLY_EXIT_COUNT    = 6     # consecutive outward steps before declaring escape
HORIZON_EPSILON     = 1e-6  # tolerance for horizon crossing detection

# --- Anti-aliasing ---
AA_SAMPLES = 2   # NxN sub-pixel grid per pixel (1 = off, 2 = 2x2 = 4 rays/pixel)


@njit(cache=True, fastmath=True)
def shade_colors_from_rhit(r_hit, r_in, r_out):
    # inner (r_in) -> red (1,0,0); outer (r_out) -> yellow (1,1,0)
    denom = r_out - r_in
    t = 0.0
    if denom > 0.0:
        t = (r_hit - r_in) / denom
        if t < 0.0: t = 0.0
        if t > 1.0: t = 1.0
    r = 1.0
    g = t
    b = 0.0
    return r, g, b


@njit(cache=True, fastmath=True)
def background_color(th, ph):
    """Deterministic pseudo-random starfield based on ray direction at escape."""
    h = math.sin(ph * 127.1 + th * 311.7) * 43758.5453
    h = h - math.floor(h)
    brightness = 1.0 if h > 0.997 else 0.0   # ~0.3% of sky directions are stars
    return brightness, brightness, brightness


@njit(cache=True, fastmath=True)
def trace_pixel(ix, iy, W, H, fx, fy,
                r_cam, th_cam, ph_cam,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap,
                sub_dx=np.float32(0.0), sub_dy=np.float32(0.0)):
    x, p = initial_state(ix, iy, W, H, fx, fy, r_cam, th_cam, ph_cam, M,
                         sub_dx, sub_dy)
    hit_code = 0
    r_hit_out = np.float32(-1.0)
    outward_streak = 0

    for _ in range(max_steps):
        r0 = x[1]; th0 = x[2]

        # stronger early-escape: far, outward, near-radial
        if (r0 > EARLY_EXIT_R) and (p[1] > 0.0) and (abs(p[2]) < EARLY_EXIT_P_THRESH) and (abs(p[3]) < EARLY_EXIT_P_THRESH):
            outward_streak += 1
            if outward_streak > EARLY_EXIT_COUNT:
                break
        else:
            outward_streak = 0

        # one adaptive step (RK2 far, RK4 near)
        x1, p1 = advance(x, p, M, r0, h_base, h_cap)
        r1 = x1[1]; th1 = x1[2]

        # horizon
        if r1 <= r_h + HORIZON_EPSILON:
            hit_code = 2
            x, p = x1, p1
            break

        # disk
        crossed, rhit = disk_cross_info(r0, th0, r1, th1, enable_disk, r_in, r_out)
        if crossed:
            hit_code = 1
            r_hit_out = rhit
            x, p = x1, p1
            break

        # escape
        if r1 >= r_escape:
            x, p = x1, p1
            break

        # commit
        x, p = x1, p1

        # clamp theta
        if x[2] < 1e-6: x[2] = 1e-6
        if x[2] > PI - 1e-6: x[2] = PI - 1e-6

    return hit_code, r_hit_out, x[2], x[3]


@njit(cache=True, fastmath=True)
def pixel_color(ix, iy, W, H, fx, fy,
                r_cam, th_cam, ph_cam,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap, aa):
    """Trace aa*aa sub-pixel rays and return averaged (r, g, b) before gamma."""
    inv_aa = np.float32(1.0 / aa)
    r_acc = np.float32(0.0)
    g_acc = np.float32(0.0)
    b_acc = np.float32(0.0)

    for si in range(aa):
        for sj in range(aa):
            # sub-pixel offset: evenly spaced within [-0.5, 0.5] pixel
            sub_dx = np.float32((si + 0.5) * inv_aa - 0.5)
            sub_dy = np.float32((sj + 0.5) * inv_aa - 0.5)

            hit_code, r_hit, th_exit, ph_exit = trace_pixel(
                ix, iy, W, H, fx, fy,
                r_cam, th_cam, ph_cam,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap,
                sub_dx, sub_dy
            )

            rc = np.float32(0.0); gc = np.float32(0.0); bc = np.float32(0.0)
            if hit_code == 1:
                rc, gc, bc = shade_colors_from_rhit(r_hit, r_in, r_out)
            elif hit_code == 0:
                rc, gc, bc = background_color(th_exit, ph_exit)

            r_acc += rc; g_acc += gc; b_acc += bc

    inv_n = np.float32(1.0 / (aa * aa))
    return r_acc * inv_n, g_acc * inv_n, b_acc * inv_n


@njit(cache=True, parallel=True, fastmath=True)
def render_image(W, H,
                 r_cam, th_cam, ph_cam, fov_y_deg,
                 M, r_h, enable_disk, r_in, r_out, r_escape,
                 max_steps, h_base, h_cap,
                 aa=AA_SAMPLES):
    aspect = np.float32(W / H)
    fy = np.float32(math.tan(0.5 * fov_y_deg * math.pi / 180.0))
    fx = np.float32(aspect * fy)

    r_cam = np.float32(r_cam); th_cam = np.float32(th_cam)
    ph_cam = np.float32(ph_cam); M = np.float32(M); r_h = np.float32(r_h)
    r_in = np.float32(r_in); r_out = np.float32(r_out)
    r_escape = np.float32(r_escape)
    h_base = np.float32(h_base); h_cap = np.float32(h_cap)

    img = np.zeros((H, W, 3), dtype=np.float32)
    for j in prange(H):
        for i in range(W):
            r, g, b = pixel_color(
                i, j, W, H, fx, fy,
                r_cam, th_cam, ph_cam,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap, aa
            )
            img[j, i, 0] = r ** INV_GAMMA
            img[j, i, 1] = g ** INV_GAMMA
            img[j, i, 2] = b ** INV_GAMMA

    return img


# Progressive interlaced pass (updates an existing image buffer)
@njit(cache=True, parallel=True, fastmath=True)
def render_pass(img,                # (H,W,3) float32, updated in-place
                pass_idx, stride,   # interlacing parameters
                W, H,
                r_cam, th_cam, ph_cam, fov_y_deg,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap,
                aa=np.int64(1)):    # preview uses aa=1 for speed

    aspect = np.float32(W / H)
    fy = np.float32(math.tan(0.5 * fov_y_deg * math.pi / 180.0))
    fx = np.float32(aspect * fy)

    r_cam = np.float32(r_cam); th_cam = np.float32(th_cam)
    ph_cam = np.float32(ph_cam); M = np.float32(M); r_h = np.float32(r_h)
    r_in = np.float32(r_in); r_out = np.float32(r_out)
    r_escape = np.float32(r_escape)
    h_base = np.float32(h_base); h_cap = np.float32(h_cap)

    # 2D interlaced offsets derived from pass index
    ioff = pass_idx % stride
    joff = (pass_idx // stride) % stride

    n_j = (H - joff + stride - 1) // stride

    for j_idx in prange(n_j):
        j = joff + j_idx * stride
        for i in range(ioff, W, stride):
            r, g, b = pixel_color(
                i, j, W, H, fx, fy,
                r_cam, th_cam, ph_cam,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap, aa
            )
            img[j, i, 0] = r ** INV_GAMMA
            img[j, i, 1] = g ** INV_GAMMA
            img[j, i, 2] = b ** INV_GAMMA
