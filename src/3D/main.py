# main.py
import time, datetime
import numpy as np
import matplotlib.pyplot as plt

from camera import Camera
from black_hole import BlackHole
from ui_previs import Previs
from render import render_image  # keep full-frame renderer available

# Quality & integrator knobs
RT_W, RT_H   = 400, 200
MAX_STEPS    = 3000
H_BASE       = 0.014
H_CAP        = 0.20

def main():
    cam = Camera(r=18.0, th=3.14159*0.60, ph=0.40, fov=45.0)
    bh  = BlackHole(M=1.0, enable_disk=True, r_disk_in=2.1, r_disk_out=10.0, r_escape=70.0)

    ui = Previs(cam, bh)
    # let the UI query these settings (avoids circular imports)
    ui.parent_rt_size   = lambda: (RT_W, RT_H)
    ui.parent_max_steps = lambda: MAX_STEPS
    ui.parent_h_base    = lambda: H_BASE
    ui.parent_h_cap     = lambda: H_CAP

    # Optional: keep a menu action or key to run the one-shot full render
    # (You could wire a second button; here’s a simple example call)
    def full_render_once():
        (r_cam, th_cam, ph_cam, fov_deg) = cam.to_tuple()
        (M, r_h, enable_disk, r_in, r_out, r_escape) = bh.to_tuple()
        img = render_image(
            RT_W, RT_H,
            r_cam, th_cam, ph_cam, fov_deg,
            M, r_h, enable_disk, r_in, r_out, r_escape,
            MAX_STEPS, H_BASE, H_CAP
        )
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"bh_rt_{RT_W}x{RT_H}_{stamp}.png"
        plt.imsave(fname, np.clip(img, 0, 1))
        print(f"Wrote {fname}")

    plt.show()

if __name__ == "__main__":
    main()
