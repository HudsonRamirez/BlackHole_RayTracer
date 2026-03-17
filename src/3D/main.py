# main.py
import matplotlib.pyplot as plt

from camera import Camera
from black_hole import BlackHole
from ui_previs import Previs

# Render quality knobs
RT_W, RT_H     = 400, 200
MAX_STEPS      = 3000
H_BASE         = 0.014
H_CAP          = 0.20

# Movie knobs
MOVIE_FPS      = 24
MOVIE_SECONDS  = 6

def main():
    cam = Camera(r=18.0, th=3.14159*0.60, ph=0.40, fov=45.0)
    bh  = BlackHole(M=1.0, enable_disk=True, r_disk_in=2.1, r_disk_out=10.0, r_escape=70.0)

    ui = Previs(cam, bh)
    # let the UI query these settings (avoids circular imports)
    ui.parent_rt_size     = lambda: (RT_W, RT_H)
    ui.parent_max_steps   = lambda: MAX_STEPS
    ui.parent_h_base      = lambda: H_BASE
    ui.parent_h_cap       = lambda: H_CAP
    ui.parent_movie_fps     = lambda: MOVIE_FPS
    ui.parent_movie_seconds = lambda: MOVIE_SECONDS

    plt.show()

if __name__ == "__main__":
    main()
