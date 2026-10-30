"""Two synchronized views of a waypoint policy, with map-based goal input."""
from collections import deque
import math
import time

import mujoco
import numpy as np
import torch

from .env import A1FlatEnv
from .policy import ActorCritic


class MapTransform:
    """Equal-scale XY map; +Y points up, independent of robot heading."""
    def __init__(self, width, height, bounds):
        self.width, self.height = max(width, 100), max(height, 100)
        self.xmin, self.xmax, self.ymin, self.ymax = bounds
        self.scale = min((self.width - 64) / (self.xmax - self.xmin),
                         (self.height - 64) / (self.ymax - self.ymin))
        self.cx = (self.xmin + self.xmax) / 2
        self.cy = (self.ymin + self.ymax) / 2

    def pixel(self, x, y):
        return (self.width / 2 + (x - self.cx) * self.scale,
                self.height / 2 - (y - self.cy) * self.scale)

    def world(self, x, y):
        return (self.cx + (x - self.width / 2) / self.scale,
                self.cy - (y - self.height / 2) / self.scale)


class WaypointSession:
    """Goal editing changes the real environment input, never robot pose."""
    def __init__(self, cfg, checkpoint):
        if not cfg.waypoint.enabled:
            raise ValueError("Waypoint view requires a waypoint-trained checkpoint (47 inputs).")
        self.env = A1FlatEnv(cfg)
        try:
            self.policy = ActorCritic(
                self.env.observation_space_dim, self.env.action_space_dim,
                **checkpoint.get('policy_config', {}))
            self.policy.load_state_dict(checkpoint['actor_critic'])
            self.policy.eval()
        except Exception:
            self.env.close()
            raise
        self.original_points = tuple(tuple(p) for p in cfg.waypoint.points)
        self.route_start = self.env._get_base_pos()[:2]
        self.trail = deque(maxlen=10000)
        self.running = False
        self.outcome = None
        self.status = 'Ready — click a goal, or Run to follow the saved course.'
        self.obs = self.env.reset()
        self.trail.append(tuple(self.env._get_base_pos()[:2]))

    def reset(self):
        self.obs = self.env.reset()
        self.route_start = self.env._get_base_pos()[:2]
        self.trail.clear()
        self.trail.append(tuple(self.route_start))
        self.running = False
        self.outcome = None
        self.status = 'Reset — press Run to follow this route.'

    def saved_course(self):
        self.env.cfg.waypoint.points = self.original_points
        self.reset()

    def set_goal(self, xy, append=False):
        xy = tuple(float(v) for v in xy)
        if len(xy) != 2 or not np.isfinite(xy).all():
            raise ValueError('Goal must be a finite XY position.')
        if self.outcome in ('fell', 'heading', 'timeout'):
            reason = {'fell': 'Physical fall', 'heading': 'Heading limit reached',
                      'timeout': 'Time limit reached'}[self.outcome]
            self.status = f'{reason} — Reset before choosing a new destination.'
            return False
        e = self.env
        if append and self.outcome != 'success':
            # Preserve reached and active points; extend the remaining course.
            e.cfg.waypoint.points = tuple(e.cfg.waypoint.points) + (xy,)
        else:
            e.cfg.waypoint.points = (xy,)
            e._waypoint_index = 0
            self.route_start = e._get_base_pos()[:2]
        if self.outcome == 'success':
            # Begin a new task at the current pose, without stepping a done episode.
            e._episode_steps = 0
            e._episode_sums = {name: 0. for name in e._reward_names()}
        self.outcome = None
        self.obs = e._compute_obs()  # policy sees the new goal on its next action
        self.status = 'Goal selected — press Run.' if not self.running else 'Following selected goal.'
        return True

    def toggle(self):
        if self.outcome is not None:
            if self.outcome == 'success':
                self.status = 'Destination reached — choose another goal to continue.'
            else:
                reason = {'fell': 'Physical fall', 'heading': 'Heading limit reached',
                          'timeout': 'Time limit reached'}[self.outcome]
                self.status = f'{reason} — Reset to retry.'
            return
        self.running = not self.running
        self.status = 'Following route.' if self.running else 'Paused.'

    def step(self):
        if not self.running or self.outcome is not None:
            return
        with torch.no_grad():
            action = self.policy.act_inference(torch.as_tensor(self.obs).unsqueeze(0))[0].numpy()
        self.obs, _, done, info = self.env.step(action)
        self.trail.append(tuple(self.env._get_base_pos()[:2]))
        if done:
            self.running = False
            if info['fell']:
                self.outcome, self.status = 'fell', 'Physical fall — Reset to retry.'
            elif info['yaw_fail']:
                self.outcome, self.status = 'heading', 'Heading limit reached — Reset to retry.'
            elif info['success']:
                self.outcome, self.status = 'success', 'Destination reached! Click another goal to continue.'
            else:
                self.outcome, self.status = 'timeout', 'Time limit reached before finishing — Reset to retry.'

    def close(self):
        self.env.close()


class WaypointWindow:
    def __init__(self, session):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image, ImageTk
        self.tk, self.Image, self.ImageTk = tk, Image, ImageTk
        self.session = session
        self.root = tk.Tk()
        self.root.title('A1 · Waypoint tracking — map and robot')
        self.root.geometry('1250x760')
        self.root.minsize(1000, 650)
        self.root.configure(bg='#eef2f6')
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(3, weight=1)
        ttk.Label(self.root, text='Waypoint tracking', font=('Segoe UI', 20, 'bold')).grid(
            row=0, column=0, columnspan=2, sticky='w', padx=20, pady=(14, 4))
        ttk.Label(self.root, text='Click the map to replace the goal · Shift-click to add a waypoint · Space to run / pause').grid(
            row=1, column=0, columnspan=2, sticky='w', padx=20, pady=(0, 12))
        ttk.Label(self.root, text='TOP VIEW · route and actual movement', font=('Segoe UI', 11, 'bold')).grid(
            row=2, column=0, sticky='w', padx=20)
        ttk.Label(self.root, text='ROBOT VIEW · live 3D', font=('Segoe UI', 11, 'bold')).grid(
            row=2, column=1, sticky='w', padx=12)
        self.map = tk.Canvas(self.root, bg='#f8fafc', highlightthickness=1, highlightbackground='#cbd5e1')
        self.map.grid(row=3, column=0, sticky='nsew', padx=(20, 8), pady=8)
        self.picture = tk.Label(self.root, bg='#111827')
        self.picture.grid(row=3, column=1, sticky='nsew', padx=(8, 20), pady=8)
        self.map.bind('<Button-1>', self.click)
        self.root.bind('<space>', lambda event: self.session.toggle())
        controls = ttk.Frame(self.root)
        controls.grid(row=4, column=0, columnspan=2, sticky='w', padx=20, pady=6)
        ttk.Button(controls, text='Run / Pause', command=session.toggle).pack(side='left', padx=(0, 8))
        ttk.Button(controls, text='Reset robot', command=session.reset).pack(side='left', padx=8)
        ttk.Button(controls, text='Restore saved course', command=session.saved_course).pack(side='left', padx=8)
        ttk.Button(controls, text='Fit map', command=self.fit_map).pack(side='left', padx=8)
        self.status = ttk.Label(self.root, text='', font=('Segoe UI', 11, 'bold'))
        self.status.grid(row=5, column=0, columnspan=2, sticky='w', padx=20, pady=4)
        self.details = ttk.Label(self.root, text='')
        self.details.grid(row=6, column=0, columnspan=2, sticky='w', padx=20, pady=(0, 6))
        ttk.Label(self.root, text='Blue dot: robot · blue trail: actual path · orange: active goal · dashed line: planned route.\n'
                  'New goals use the trained policy; sharp turns and goals behind the robot may fail.').grid(
            row=7, column=0, columnspan=2, sticky='w', padx=20, pady=(0, 14))
        self.bounds = [-1., 8., -3., 3.]
        self.transform = None
        self.renderer = None
        self.closed = False
        self.after_id = None
        try:
            e = session.env
            e.model.vis.global_.offwidth = max(640, e.model.vis.global_.offwidth)
            e.model.vis.global_.offheight = max(480, e.model.vis.global_.offheight)
            self.renderer = mujoco.Renderer(e.model, height=480, width=640, max_geom=2000)
            self.camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(self.camera)
            self.camera.distance, self.camera.azimuth, self.camera.elevation = 2.8, 135, -28
            self.root.protocol('WM_DELETE_WINDOW', self.close)
            self.last_tick = time.perf_counter()
            self.pending = 0.
            self.last_draw = 0.
        except Exception:
            self.close()
            raise

    def fit_map(self):
        pts = np.array(list(self.session.trail) + list(self.session.env.cfg.waypoint.points))
        lo, hi = pts.min(axis=0) - 1., pts.max(axis=0) + 1.
        self.bounds = [lo[0], hi[0], lo[1], hi[1]]

    def click(self, event):
        if self.transform is not None:
            self.session.set_goal(self.transform.world(event.x, event.y), append=bool(event.state & 1))

    def draw_map(self):
        e, canvas = self.session.env, self.map
        p = e._get_base_pos()
        # Only expand bounds; do not move the coordinate system beneath the mouse.
        self.bounds[0], self.bounds[1] = min(self.bounds[0], p[0] - .5), max(self.bounds[1], p[0] + .5)
        self.bounds[2], self.bounds[3] = min(self.bounds[2], p[1] - .5), max(self.bounds[3], p[1] + .5)
        tr = self.transform = MapTransform(canvas.winfo_width(), canvas.winfo_height(), self.bounds)
        canvas.delete('all')
        grid_step = max(1, int(math.ceil(max(self.bounds[1] - self.bounds[0], self.bounds[3] - self.bounds[2]) / 15)))
        for x in range(math.floor(self.bounds[0]), math.ceil(self.bounds[1]) + 1, grid_step):
            px, _ = tr.pixel(x, 0)
            canvas.create_line(px, 0, px, tr.height, fill='#e2e8f0')
            canvas.create_text(px + 4, tr.height - 15, text=f'{x} m', fill='#64748b', anchor='w')
        for y in range(math.floor(self.bounds[2]), math.ceil(self.bounds[3]) + 1, grid_step):
            _, py = tr.pixel(0, y)
            canvas.create_line(0, py, tr.width, py, fill='#e2e8f0')
            canvas.create_text(6, py - 8, text=f'{y} m', fill='#64748b', anchor='w')
        route = [self.session.route_start] + list(e.cfg.waypoint.points)
        coords = [v for point in route for v in tr.pixel(*point)]
        canvas.create_line(*coords, fill='#94a3b8', dash=(6, 5), width=2)
        if len(self.session.trail) > 1:
            trail = [v for point in self.session.trail for v in tr.pixel(*point)]
            canvas.create_line(*trail, fill='#2563eb', width=2)
        for i, point in enumerate(e.cfg.waypoint.points):
            x, y = tr.pixel(*point)
            color = '#16a34a' if i < e._waypoint_index else ('#ea580c' if i == e._waypoint_index else '#94a3b8')
            r = e.cfg.waypoint.acceptance_radius * tr.scale
            canvas.create_oval(x-r, y-r, x+r, y+r, outline=color, dash=(3, 3), width=2)
            canvas.create_oval(x-5, y-5, x+5, y+5, fill=color, outline='')
            canvas.create_text(x+10, y-15, text=f'{i+1}: ({point[0]:.1f}, {point[1]:.1f})', fill=color, anchor='w')
        x, y = tr.pixel(*p[:2])
        yaw = e._get_roll_pitch_yaw()[2]
        canvas.create_oval(x-7, y-7, x+7, y+7, fill='#2563eb', outline='white', width=2)
        canvas.create_line(x, y, x+25*math.cos(yaw), y-25*math.sin(yaw), arrow='last', fill='#1d4ed8', width=3)
        canvas.create_text(tr.width-12, 16, text='+X right · +Y up', anchor='e', fill='#475569')

    def draw_robot(self):
        e = self.session.env
        self.camera.lookat[:] = e._get_base_pos()
        self.renderer.update_scene(e.data, camera=self.camera)
        scene = self.renderer.scene
        for i, point in enumerate(e.cfg.waypoint.points):
            if scene.ngeom >= scene.maxgeom:
                break
            color = [0.1, .8, .3, .9] if i < e._waypoint_index else [1., .4, .05, .9]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                               np.array([.07, .07, .07]), np.array([*point, .07]),
                               np.eye(3).ravel(), np.array(color, dtype=np.float32))
            scene.ngeom += 1
        frame = self.Image.fromarray(self.renderer.render())
        w, h = max(self.picture.winfo_width(), 1), max(self.picture.winfo_height(), 1)
        factor = min(w / 640, h / 480)
        frame = frame.resize((max(1, int(640*factor)), max(1, int(480*factor))))
        self.photo = self.ImageTk.PhotoImage(frame)
        self.picture.configure(image=self.photo)

    def tick(self):
        if self.closed:
            return
        now = time.perf_counter()
        elapsed, self.last_tick = min(now - self.last_tick, .1), now
        if self.session.running:
            self.pending += elapsed
            for _ in range(5):
                if self.pending < self.session.env.policy_dt or not self.session.running:
                    break
                self.session.step()
                self.pending -= self.session.env.policy_dt
        else:
            self.pending = 0.
        if now - self.last_draw >= .04:
            self.draw_map()
            self.draw_robot()
            self.last_draw = now
            e = self.session.env
            p = e._get_base_pos()
            self.status.configure(text=self.session.status)
            self.details.configure(text=f'Robot ({p[0]:.2f}, {p[1]:.2f}) m     '
                f'Goal distance {e._goal_distance():.2f} m     '
                f'Turn needed {math.degrees(-e._heading_error()):+.0f}°     '
                f'Reached {e._waypoint_index}/{len(e.cfg.waypoint.points)}     '
                f'Time {e._episode_steps * e.policy_dt:.1f}/{e.cfg.env.episode_length_s:.0f} s')
        self.after_id = self.root.after(10, self.tick)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        if self.renderer is not None:
            self.renderer.close()
        self.session.close()
        self.root.destroy()

    def run(self):
        def on_error(kind, value, traceback):
            from tkinter import messagebox
            self.session.running = False
            messagebox.showerror('Waypoint simulation error', str(value), parent=self.root)
            self.close()
        self.root.report_callback_exception = on_error
        try:
            self.tick()
            self.root.mainloop()
        finally:
            self.close()
