"""Offscreen GIF/MP4 demos with an optional synchronized waypoint map."""
from pathlib import Path
import json
import math

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .env import A1FlatEnv
from .policy import ActorCritic


def waypoint_frame(env, trail, robot_image, status):
    from .waypoint_viewer import MapTransform
    image = Image.new('RGB', (1280, 544), '#f8fafc')
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 17)
        title = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 21)
    except OSError:
        font = title = ImageFont.load_default()
    points = list(env.cfg.waypoint.points)
    all_points = np.asarray(trail + points)
    low, high = all_points.min(axis=0) - .8, all_points.max(axis=0) + .8
    low[1], high[1] = min(low[1], -1.5), max(high[1], 2.)
    tr = MapTransform(640, 480, [low[0], high[0], low[1], high[1]])
    def pixel(point):
        x, y = tr.pixel(*point)
        return x, y + 64
    for x in range(math.floor(low[0]), math.ceil(high[0]) + 1):
        px, _ = pixel((x, 0))
        draw.line((px, 64, px, 544), fill='#e2e8f0')
    for y in range(math.floor(low[1]), math.ceil(high[1]) + 1):
        _, py = pixel((0, y))
        draw.line((0, py, 640, py), fill='#e2e8f0')
    route = [pixel(p) for p in [trail[0]] + points]
    draw.line(route, fill='#94a3b8', width=2)
    if len(trail) > 1:
        draw.line([pixel(p) for p in trail], fill='#2563eb', width=3)
    for i, point in enumerate(points):
        x, y = pixel(point)
        color = '#16a34a' if i < env._waypoint_index else '#ea580c'
        radius = env.cfg.waypoint.acceptance_radius * tr.scale
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=2)
        draw.ellipse((x-5, y-5, x+5, y+5), fill=color)
        draw.text((x+10, y-24), str(i+1), fill=color, font=font)
    x, y = pixel(env._get_base_pos()[:2])
    yaw = env._get_roll_pitch_yaw()[2]
    draw.ellipse((x-7, y-7, x+7, y+7), fill='#2563eb')
    draw.line((x, y, x+24*math.cos(yaw), y-24*math.sin(yaw)), fill='#1d4ed8', width=4)
    image.paste(Image.fromarray(robot_image), (640, 64))
    draw.rectangle((0, 0, 1280, 64), fill='#eaf0f6')
    draw.text((18, 5), 'TOP VIEW | route and actual movement', fill='#0f172a', font=title)
    draw.text((658, 5), 'ROBOT VIEW | waypoint policy', fill='#0f172a', font=title)
    text = f'{status}   |   Goals {env._waypoint_index}/{len(points)}   |   Time {env._episode_steps*env.policy_dt:.2f} s'
    draw.text((18, 34), text, fill='#334155', font=font)
    draw.text((658, 34), 'Blue: actual path   Orange: target   Green: reached', fill='#334155', font=font)
    return image


def record_demo(cfg, checkpoint, output_path, duration_s, fps, dual_view=False, seed=42):
    if duration_s <= 0 or fps <= 0 or int(duration_s*fps) < 1:
        raise ValueError('Duration and FPS must produce at least one frame.')
    output = Path(output_path)
    extension = output.suffix.lower()
    if extension not in ('.gif', '.mp4'):
        raise ValueError('Recording output must end in .gif or .mp4')
    if dual_view and not cfg.waypoint.enabled:
        raise ValueError('Two-view recording requires a waypoint checkpoint.')
    if output.exists():
        raise FileExistsError(f'Recording already exists: {output}; choose another --output.')
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = A1FlatEnv(cfg)
    renderer, writer = None, None
    frames = []
    written = 0
    status = 'RUNNING'
    try:
        policy = None
        if checkpoint is not None:
            policy = ActorCritic(env.observation_space_dim, env.action_space_dim,
                                 **checkpoint.get('policy_config', {}))
            policy.load_state_dict(checkpoint['actor_critic'])
            policy.eval()
        renderer = mujoco.Renderer(env.model, height=480, width=640, max_geom=2000)
        if extension == '.mp4':
            import imageio.v2 as imageio
            output.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(output), fps=fps, codec='libx264', pixelformat='yuv420p')
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.distance, cam.elevation, cam.azimuth = 2.5, -25, 135
        obs = env.reset()
        trail = [tuple(env._get_base_pos()[:2])]
        steps = 0
        done = False
        print(f'[simulate] Recording to {output} (seed {seed}, up to {duration_s:g} s)', flush=True)
        for frame_index in range(int(duration_s * fps)):
            # Sampling at 30 FPS must still execute physics/policy at 50 Hz.
            target_steps = math.ceil((frame_index+1) / (fps*env.policy_dt) - 1e-9)
            while steps < target_steps:
                if policy is None:
                    action = np.zeros(env.action_space_dim)
                    if not cfg.control.use_residual:
                        action = env._compute_cpg_action()
                else:
                    with torch.inference_mode():
                        action = policy.act_inference(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                obs, _, done, info = env.step(action)
                steps += 1
                trail.append(tuple(env._get_base_pos()[:2]))
                if done:
                    if cfg.waypoint.enabled:
                        status = ('FALL' if info['fell'] else 'HEADING LIMIT' if info['yaw_fail']
                                  else 'SUCCESS' if info['success'] else 'TIMEOUT')
                        break  # retain first episode's terminal pose and outcome
                    obs = env.reset()
            cam.lookat[:] = [*env._get_base_pos()[:2], .25]
            renderer.update_scene(env.data, camera=cam)
            if cfg.waypoint.enabled:
                scene = renderer.scene
                for i, point in enumerate(cfg.waypoint.points):
                    if scene.ngeom >= scene.maxgeom:
                        break
                    color = [.1, .8, .3, 1.] if i < env._waypoint_index else [1., .4, .05, 1.]
                    mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([.07]*3), np.array([*point, .07]), np.eye(3).ravel(),
                        np.array(color, dtype=np.float32))
                    scene.ngeom += 1
            robot_frame = renderer.render()
            frame = (waypoint_frame(env, trail, robot_frame, status) if dual_view
                     else Image.fromarray(robot_frame))
            if writer is not None:
                writer.append_data(np.asarray(frame))
            else:
                frames.append(frame)
            written += 1
            if cfg.waypoint.enabled and done:
                break
        if frames:
            output.parent.mkdir(parents=True, exist_ok=True)
            frames[0].save(output, save_all=True, append_images=frames[1:],
                           duration=1000/fps, loop=0)
        metadata = dict(seed=seed, fps=fps, frames=written, video_seconds=written/fps,
                        simulation_seconds=steps*env.policy_dt, status=status,
                        waypoints_reached=env._waypoint_index if cfg.waypoint.enabled else None,
                        source_environment_version=(checkpoint or {}).get('environment_version', 'scripted'))
        output.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(f'[simulate] {status}: {output} ({written} frames)', flush=True)
        return metadata
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        env.close()
