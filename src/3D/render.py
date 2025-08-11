# render.py
import math
import numpy as np
from numba import njit, prange
from physics import (
    PI, advance, initial_state, disk_cross_info
)

INV_GAMMA = 1.0 / 2.2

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
def trace_pixel(ix, iy, W, H, fx, fy,
                r_cam, th_cam, ph_cam,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap):
    x, p = initial_state(ix, iy, W, H, fx, fy, r_cam, th_cam, ph_cam, M)
    hit_code = 0
    r_hit_out = np.float32(-1.0)
    outward_streak = 0

    for _ in range(max_steps):
        r0 = x[1]; th0 = x[2]

        # stronger early-escape: far, outward, near-radial
        if (r0 > 40.0) and (p[1] > 0.0) and (abs(p[2]) < 3e-3) and (abs(p[3]) < 3e-3):
            outward_streak += 1
            if outward_streak > 6:
                break
        else:
            outward_streak = 0

        # one adaptive step (RK2 far, RK4 near)
        x1, p1 = advance(x, p, M, r0, h_base, h_cap)
        r1 = x1[1]; th1 = x1[2]

        # horizon
        if (r1 <= r_h + 1e-6) or (r0 > r_h and r1 <= r_h):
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

    return hit_code, r_hit_out

@njit(cache=True, parallel=True, fastmath=True)
def render_image(W, H,
                 r_cam, th_cam, ph_cam, fov_y_deg,
                 M, r_h, enable_disk, r_in, r_out, r_escape,
                 max_steps, h_base, h_cap):
    # compute and cast to float32
    aspect = np.float32(W / H)
    fy = np.float32(math.tan(0.5 * fov_y_deg * math.pi / 180.0))
    fx = np.float32(aspect * fy)

    r_cam = np.float32(r_cam)
    th_cam = np.float32(th_cam)
    ph_cam = np.float32(ph_cam)
    M = np.float32(M)
    r_h = np.float32(r_h)
    r_in = np.float32(r_in)
    r_out = np.float32(r_out)
    r_escape = np.float32(r_escape)
    h_base = np.float32(h_base)
    h_cap  = np.float32(h_cap)

    img = np.zeros((H, W, 3), dtype=np.float32)
    for j in prange(H):
        for i in range(W):
            hit_code, r_hit = trace_pixel(
                i, j, W, H, fx, fy,
                r_cam, th_cam, ph_cam,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap
            )

            # default black (escape and horizon)
            r = 0.0; g = 0.0; b = 0.0

            if hit_code == 1:
                r, g, b = shade_colors_from_rhit(r_hit, r_in, r_out)

            # gamma
            r = r ** INV_GAMMA; g = g ** INV_GAMMA; b = b ** INV_GAMMA
            img[j, i, 0] = r; img[j, i, 1] = g; img[j, i, 2] = b

    return img

# Progressive interlaced pass (updates an existing image buffer)
@njit(cache=True, parallel=True, fastmath=True)
def render_pass(img,                # (H,W,3) float32, updated in-place
                pass_idx, stride,   # interlacing parameters
                W, H,
                r_cam, th_cam, ph_cam, fov_y_deg,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap):

    aspect = np.float32(W / H)
    fy = np.float32(math.tan(0.5 * fov_y_deg * math.pi / 180.0))
    fx = np.float32(aspect * fy)

    r_cam = np.float32(r_cam)
    th_cam = np.float32(th_cam)
    ph_cam = np.float32(ph_cam)
    M = np.float32(M)
    r_h = np.float32(r_h)
    r_in = np.float32(r_in)
    r_out = np.float32(r_out)
    r_escape = np.float32(r_escape)
    h_base = np.float32(h_base)
    h_cap  = np.float32(h_cap)

    # 2D interlaced offsets derived from pass index
    ioff = pass_idx % stride
    joff = (pass_idx // stride) % stride

    # number of rows this pass will touch
    n_j = (H - joff + stride - 1) // stride  # ceil((H-joff)/stride)

    # parallelize over the compact row index 0..n_j-1 (unit step)
    for j_idx in prange(n_j):
        j = joff + j_idx * stride
        # inner loop can use variable step with normal range
        for i in range(ioff, W, stride):
            hit_code, r_hit = trace_pixel(
                i, j, W, H, fx, fy,
                r_cam, th_cam, ph_cam,
                M, r_h, enable_disk, r_in, r_out, r_escape,
                max_steps, h_base, h_cap
            )
            r = 0.0; g = 0.0; b = 0.0
            if hit_code == 1:
                r, g, b = shade_colors_from_rhit(r_hit, r_in, r_out)
            r = r ** INV_GAMMA; g = g ** INV_GAMMA; b = b ** INV_GAMMA
            img[j, i, 0] = r; img[j, i, 1] = g; img[j, i, 2] = b
