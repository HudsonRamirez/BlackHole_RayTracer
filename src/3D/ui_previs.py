# ui_previs.py
import math, time, os, datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from camera import Camera
from black_hole import BlackHole
from render import render_pass, render_image

# --- Movie defaults (tweak if you like) ---
MOVIE_FPS = 24
MOVIE_SECONDS = 6            # total seconds -> total frames = FPS * SECONDS
# ------------------------------------------

class Previs:
    """
    Interactive preview + progressive renderer + camera-path movie rendering.

    Caller (main.py) should set:
        self.parent_rt_size   -> lambda: (W,H)
        self.parent_max_steps -> lambda: int
        self.parent_h_base    -> lambda: float
        self.parent_h_cap     -> lambda: float
    """
    def __init__(self, cam: Camera, bh: BlackHole):
        self.cam = cam
        self.bh = bh

        self.fig, self.ax = plt.subplots(figsize=(7.5, 6))
        plt.subplots_adjust(bottom=0.15)

        # Buttons row
        ax_btn_rt   = plt.axes([0.74, 0.03, 0.24, 0.06])
        self.btn_rt = Button(ax_btn_rt, 'Render (RT)')
        self.btn_rt.on_clicked(self._render_clicked)

        ax_btn_store = plt.axes([0.02, 0.03, 0.22, 0.06])
        self.btn_store = Button(ax_btn_store, 'Store Cam (0)')
        self.btn_store.on_clicked(self._store_cam)

        ax_btn_clear = plt.axes([0.26, 0.03, 0.18, 0.06])
        self.btn_clear = Button(ax_btn_clear, 'Clear Path')
        self.btn_clear.on_clicked(self._clear_path)

        ax_btn_movie = plt.axes([0.46, 0.03, 0.26, 0.06])
        self.btn_movie = Button(ax_btn_movie, 'Render Path (movie)')
        self.btn_movie.on_clicked(self._render_path_movie)

        # Mouse
        self.dragging = False
        self.last_xy = (0.0, 0.0)

        self.fig.canvas.mpl_connect('button_press_event', self.on_press)
        self.fig.canvas.mpl_connect('button_release_event', self.on_release)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.fig.canvas.mpl_connect('scroll_event', self.on_scroll)

        # Progressive renderer state
        self._rendering = False
        self._last_cam_sig = None
        self._rt_fig = None
        self._rt_ax = None

        # Parent-provided knobs (set in main.py)
        self.parent_rt_size   = lambda: (200, 200)
        self.parent_max_steps = lambda: 3000
        self.parent_h_base    = lambda: 0.014
        self.parent_h_cap     = lambda: 0.20

        # Camera keyframes
        self.keyframes = []  # list of (r, th, ph, fov)

        self.redraw()

    # ---------- Preview drawing ----------
    def _ellipse_aspect(self):
        return abs(math.cos(self.cam.th))

    def redraw(self):
        self.ax.clear()
        self.ax.set_aspect('equal', adjustable='box')
        lim = 1.3 * max(self.cam.r, 30.0)
        self.ax.set_xlim(-lim, lim); self.ax.set_ylim(-lim, lim)
        self.ax.set_title(
            f"Preview — r={self.cam.r:.2f}, θ={self.cam.th:.2f}, φ={self.cam.ph:.2f}, FOV={self.cam.fov:.1f}°"
            f"  |  Keyframes: {len(self.keyframes)}"
        )
        self.ax.set_xlabel("x"); self.ax.set_ylabel("y")

        circ = plt.Circle((0, 0), self.bh.r_h, color='k', zorder=3)
        self.ax.add_patch(circ)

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

    # ---------- Progressive single-frame renderer ----------
    def _render_clicked(self, _evt):
        if self._rendering:
            return
        self._progressive_render()

    def _cam_signature(self):
        return (round(self.cam.r, 6), round(self.cam.th, 6), round(self.cam.ph, 6), round(self.cam.fov, 6))

    def _ensure_rt_window(self):
        if self._rt_fig is None:
            self._rt_fig, self._rt_ax = plt.subplots(figsize=(6, 6))
            self._rt_ax.axis('off')

    def _show_intermediate(self, img, title=""):
        self._ensure_rt_window()
        self._rt_ax.imshow(np.clip(img, 0, 1))
        self._rt_ax.set_title(title)
        self._rt_fig.canvas.draw_idle()
        plt.pause(0.01)

    def _progressive_render(self):
        self._rendering = True
        t0 = time.time()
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

                    if pass_idx % max(1, total // 4) == 0:
                        elapsed = time.time() - t0
                        self._show_intermediate(img, title=f"stride {stride} ({pass_idx+1}/{total})  |  t={elapsed:.2f}s")

                elapsed = time.time() - t0
                self._show_intermediate(img, title=f"stride {stride} done  |  t={elapsed:.2f}s")

            elapsed = time.time() - t0
            self._show_intermediate(img, title=f"Done  |  total t={elapsed:.2f}s")

        finally:
            self._rendering = False

    # ---------- Keyframes + Path Rendering ----------
    def _store_cam(self, _evt):
        self.keyframes.append((float(self.cam.r), float(self.cam.th), float(self.cam.ph), float(self.cam.fov)))
        self.btn_store.label.set_text(f"Store Cam ({len(self.keyframes)})")
        self.redraw()

    def _clear_path(self, _evt):
        self.keyframes.clear()
        self.btn_store.label.set_text("Store Cam (0)")
        print("Cleared camera keyframes.")
        self.redraw()

    def _render_path_movie(self, _evt):
        if self._rendering:
            return
        if len(self.keyframes) < 2:
            print("Need at least 2 stored camera positions to render a path.")
            return

        # Build smooth path (Catmull–Rom) and render frames
        fps = MOVIE_FPS
        total_frames = MOVIE_FPS * MOVIE_SECONDS
        path = self._interpolate_cam_path(self.keyframes, total_frames)

        # Make output folder
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = f"frames_{stamp}"
        os.makedirs(out_dir, exist_ok=True)
        print(f"Rendering {total_frames} frames → {out_dir}/frame_####.png")

        self._rendering = True
        t0 = time.time()
        try:
            W, H = self.parent_rt_size()
            bh = self.bh
            self._ensure_rt_window()

            for fi, (r, th, ph, fov) in enumerate(path):
                # Update camera to current path pose
                self.cam.r, self.cam.th, self.cam.ph, self.cam.fov = r, th, ph, fov

                # Render a full frame (non-progressive) for movie quality
                img = render_image(
                    W, H,
                    r, th, ph, fov,
                    bh.M, bh.r_h, bh.enable_disk, bh.r_disk_in, bh.r_disk_out, bh.r_escape,
                    self.parent_max_steps(), self.parent_h_base(), self.parent_h_cap()
                )

                # Save and show progress
                fname = os.path.join(out_dir, f"frame_{fi:04d}.png")
                plt.imsave(fname, np.clip(img, 0, 1))

                if fi % max(1, total_frames // 20) == 0 or fi == total_frames - 1:
                    elapsed = time.time() - t0
                    eta = (elapsed / (fi+1)) * (total_frames - (fi+1)) if fi > 0 else 0.0
                    self._rt_ax.imshow(np.clip(img, 0, 1))
                    self._rt_ax.set_title(f"Movie frame {fi+1}/{total_frames}  |  elapsed {elapsed:.1f}s  |  ETA {eta:.1f}s")
                    self._rt_fig.canvas.draw_idle()
                    plt.pause(0.01)

            total = time.time() - t0
            print(f"Movie frames complete in {total:.2f}s → {out_dir}/frame_0000.png ...")
            self._rt_ax.set_title(f"Movie done — {total_frames} frames in {total:.2f}s\nSaved to {out_dir}/")
            self._rt_fig.canvas.draw_idle()
        finally:
            self._rendering = False
            # restore UI title with current cam & keyframe count
            self.redraw()

    # ---------- Spline utilities ----------
    def _catmull_rom_spline(self, P0, P1, P2, P3, t):
        """Standard Catmull–Rom for scalars at parameter t in [0,1]."""
        t2 = t * t
        t3 = t2 * t
        return 0.5 * (
            (2.0 * P1) +
            (-P0 + P2) * t +
            (2.0*P0 - 5.0*P1 + 4.0*P2 - P3) * t2 +
            (-P0 + 3.0*P1 - 3.0*P2 + P3) * t3
        )

    def _unwrap_angles(self, arr):
        """Unwrap angles (radians) to be continuous across 2π boundaries."""
        out = [arr[0]]
        two_pi = 2.0 * math.pi
        base = arr[0]
        for a in arr[1:]:
            da = a - base
            # wrap da to (-pi, pi]
            while da <= -math.pi: da += two_pi
            while da >   math.pi: da -= two_pi
            base = base + da
            out.append(base)
        return np.array(out, dtype=np.float64)

    def _interpolate_cam_path(self, keys, total_frames):
        """
        keys: list of (r, th, ph, fov)
        Returns list of (r, th, ph, fov) of length total_frames along a Catmull–Rom spline.
        Open-ended spline with endpoint duplication.
        """
        keys = np.asarray(keys, dtype=np.float64)
        rks  = keys[:, 0]
        thks = keys[:, 1]
        phks = keys[:, 2]
        fks  = keys[:, 3]

        # unwrap phi for continuity; theta doesn't wrap but keep as-is
        ph_unw = self._unwrap_angles(phks)

        n = len(keys)
        if n == 2:
            # simple linear interpolation if only 2 keys
            frames = []
            for i in range(total_frames):
                t = i / max(1, total_frames - 1)
                r  = (1-t)*rks[0]   + t*rks[1]
                th = (1-t)*thks[0]  + t*thks[1]
                ph = (1-t)*ph_unw[0]+ t*ph_unw[1]
                f  = (1-t)*fks[0]   + t*fks[1]
                frames.append((float(r), float(th), float(ph), float(f)))
            return frames

        # Catmull–Rom across segments
        # duplicate endpoints for boundary conditions
        P_r  = np.concatenate(([rks[0]],  rks,  [rks[-1]]))
        P_th = np.concatenate(([thks[0]], thks, [thks[-1]]))
        P_ph = np.concatenate(([ph_unw[0]], ph_unw, [ph_unw[-1]]))
        P_f  = np.concatenate(([fks[0]],  fks,  [fks[-1]]))

        seg_count = n - 1
        frames_per_seg = max(1, total_frames // seg_count)
        frames = []

        produced = 0
        for si in range(seg_count):
            # control points for segment si (between key i and i+1)
            i0 = si
            P0r, P1r, P2r, P3r   = P_r[i0+0],  P_r[i0+1],  P_r[i0+2],  P_r[i0+3]
            P0t, P1t, P2t, P3t   = P_th[i0+0], P_th[i0+1], P_th[i0+2], P_th[i0+3]
            P0p, P1p, P2p, P3p   = P_ph[i0+0], P_ph[i0+1], P_ph[i0+2], P_ph[i0+3]
            P0f, P1f, P2f, P3f   = P_f[i0+0],  P_f[i0+1],  P_f[i0+2],  P_f[i0+3]

            for k in range(frames_per_seg):
                t = k / frames_per_seg
                r  = self._catmull_rom_spline(P0r, P1r, P2r, P3r, t)
                th = self._catmull_rom_spline(P0t, P1t, P2t, P3t, t)
                ph = self._catmull_rom_spline(P0p, P1p, P2p, P3p, t)
                f  = self._catmull_rom_spline(P0f, P1f, P2f, P3f, t)
                frames.append((float(r), float(th), float(ph), float(f)))
                produced += 1

        # ensure exact total_frames by padding/truncation
        # append final key if short
        while produced < total_frames:
            frames.append((float(rks[-1]), float(thks[-1]), float(ph_unw[-1]), float(fks[-1])))
            produced += 1
        if produced > total_frames:
            frames = frames[:total_frames]

        return frames
