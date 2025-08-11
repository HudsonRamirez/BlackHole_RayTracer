# ui_previs.py
import math, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from camera import Camera
from black_hole import BlackHole
from render import render_pass

class Previs:
    """
    Interactive preview + progressive renderer.
    Expects the caller (main.py) to set:
        self.parent_rt_size   -> lambda: (W,H)
        self.parent_max_steps -> lambda: int
        self.parent_h_base    -> lambda: float
        self.parent_h_cap     -> lambda: float
    """
    def __init__(self, cam: Camera, bh: BlackHole):
        self.cam = cam
        self.bh = bh

        self.fig, self.ax = plt.subplots(figsize=(7.5, 6))
        plt.subplots_adjust(bottom=0.13)

        ax_btn = plt.axes([0.78, 0.03, 0.18, 0.06])
        self.btn = Button(ax_btn, 'Render (RT)')
        self.btn.on_clicked(self._render_clicked)

        self.dragging = False
        self.last_xy = (0.0, 0.0)

        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)

        self._rendering = False
        self._last_cam_sig = None
        self._rt_fig = None
        self._rt_ax = None

        # stubs; main.py should set these
        self.parent_rt_size   = lambda: (200, 200)
        self.parent_max_steps = lambda: 3000
        self.parent_h_base    = lambda: 0.014
        self.parent_h_cap     = lambda: 0.20

        self.redraw()

    # ---------- Preview drawing ----------
    def _ellipse_aspect(self):
        # minor/major axis scale = |cos(theta_cam)| for disk normal +z, view −e_r
        return abs(math.cos(self.cam.th))

    def redraw(self):
        self.ax.clear()
        self.ax.set_aspect('equal', adjustable='box')
        lim = 1.3 * max(self.cam.r, 30.0)
        self.ax.set_xlim(-lim, lim); self.ax.set_ylim(-lim, lim)
        self.ax.set_title(f"Preview — r={self.cam.r:.2f}, θ={self.cam.th:.2f}, φ={self.cam.ph:.2f}, FOV={self.cam.fov:.1f}°")
        self.ax.set_xlabel("x"); self.ax.set_ylabel("y")

        # horizon
        circ = plt.Circle((0, 0), self.bh.r_h, color='k', zorder=3)
        self.ax.add_patch(circ)

        # disk rings
        if self.bh.enable_disk:
            from matplotlib.patches import Ellipse
            a_out = self.bh.r_disk_out
            a_in  = self.bh.r_disk_in
            aspect = self._ellipse_aspect()
            e_out = Ellipse((0,0), 2*a_out, 2*a_out*aspect, angle=0, fill=False, lw=1.5, ec='0.6')
            e_in  = Ellipse((0,0), 2*a_in,  2*a_in*aspect,  angle=0, fill=False, lw=1.0, ec='0.6')
            self.ax.add_patch(e_out); self.ax.add_patch(e_in)

        self.ax.axhline(0, color='0.85', lw=0.8); self.ax.axvline(0, color='0.85', lw=0.8)
        self.fig.canvas.draw_idle()

    # ---------- Mouse interactions ----------
    def on_press(self, e):
        if e.inaxes == self.ax and e.button == 1:
            self.dragging = True
            self.last_xy = (e.x, e.y)

    def on_release(self, _e):
        self.dragging = False

    def on_motion(self, e):
        if not self.dragging or e.inaxes != self.ax:
            return
        dx = e.x - self.last_xy[0]; dy = e.y - self.last_xy[1]
        self.last_xy = (e.x, e.y)

        self.cam.ph += dx * 0.005
        self.cam.th -= dy * 0.005
        if self.cam.th < 1e-3: self.cam.th = 1e-3
        if self.cam.th > math.pi - 1e-3: self.cam.th = math.pi - 1e-3

        self._last_cam_sig = None   # cancel ongoing progressive render
        self.redraw()

    def on_scroll(self, e):
        if e.button == 'up': self.cam.r *= 0.9
        else:                self.cam.r /= 0.9
        if self.cam.r < 4.0:   self.cam.r = 4.0
        if self.cam.r > 200.0: self.cam.r = 200.0

        self._last_cam_sig = None
        self.redraw()

    # ---------- Progressive renderer ----------
    def _render_clicked(self, _evt):
        if self._rendering:
            return
        self._progressive_render()

    def _cam_signature(self):
        return (round(self.cam.r, 6), round(self.cam.th, 6), round(self.cam.ph, 6), round(self.cam.fov, 6))

    def _show_intermediate(self, img, title=""):
        if self._rt_fig is None:
            self._rt_fig, self._rt_ax = plt.subplots(figsize=(6, 6))
            self._rt_ax.axis('off')
        self._rt_ax.imshow(np.clip(img, 0, 1))
        self._rt_ax.set_title(title)
        self._rt_fig.canvas.draw_idle()
        plt.pause(0.01)

    def _progressive_render(self):
        self._rendering = True
        try:
            W, H = self.parent_rt_size()
            img = np.zeros((H, W, 3), dtype=np.float32)

            sig = self._cam_signature()
            self._last_cam_sig = sig
            bh = self.bh

            for stride in (8, 4, 2, 1):
                total = stride * stride
                for pass_idx in range(total):
                    if self._last_cam_sig != sig:
                        return  # cancelled by camera move

                    render_pass(
                        img, pass_idx, stride,
                        W, H,
                        self.cam.r, self.cam.th, self.cam.ph, self.cam.fov,
                        bh.M, bh.r_h, bh.enable_disk, bh.r_disk_in, bh.r_disk_out, bh.r_escape,
                        self.parent_max_steps(), self.parent_h_base(), self.parent_h_cap()
                    )

                    # update intermittently within a stride
                    if pass_idx % max(1, total // 4) == 0:
                        self._show_intermediate(img, title=f"stride {stride} ({pass_idx+1}/{total})")

                # after a stride finishes, show once
                self._show_intermediate(img, title=f"Stride {stride} done")

        finally:
            self._rendering = False
