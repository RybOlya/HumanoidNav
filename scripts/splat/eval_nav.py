"""Evaluate a navigator in the splat scene on a fixed set of spawn/goal pairs.

Mirrors the Flexion comparison protocol: the same spawn and goal poses are
reused for every controller, and each episode ends in exactly one of
success / collision / fall / timeout.

Controllers:
    policy   an RSL-RL checkpoint (``--checkpoint``)
    oracle   scripted: follows the privileged geodesic direction, re-planned around the new boxes
             (upper bound for the frozen walker)
    nav2     the real ROS 2 Nav2 stack (SLAM map, AMCL, MPPI) over /scan, /odom, /cmd_vel; see scripts/nav2
    mapnav   classical baseline: global plan on the static occupancy map (the ideal result of mapping, as in
             Nav2), simple path follower, no knowledge of boxes or people added after mapping; combine with
             --lidar_shield for a reactive safety layer (like the Nav2 collision monitor)
    zero     stands still (sanity floor)

Usage:
    pixi run isaacsim-python scripts/splat/eval_nav.py --controller oracle --headless
    pixi run isaacsim-python scripts/splat/eval_nav.py --checkpoint logs/rsl_rl/g1_warehouse_nav/<run>/model_299.pt \
        --headless --record 400
"""

import argparse
import contextlib
import json
import math
import time
import os
import subprocess
import sys

_IL_RL = os.path.join(os.path.dirname(__file__), "..", "..", "external/IsaacLab/scripts/reinforcement_learning")
sys.path.insert(0, os.path.join(_IL_RL, "rsl_rl"))

import cli_args  # noqa: E402  isort: skip
from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="Isaac-Navigation-Warehouse-G1-v0")
parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
parser.add_argument("--controller", choices=["policy", "oracle", "mapnav", "nav2", "zero"], default="policy")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--episodes", type=int, default=1024)
parser.add_argument("--timeout_s", type=float, default=60.0)
parser.add_argument("--seed", type=int, default=0, help="seed of the evaluation pairs")
parser.add_argument("--record", type=int, default=0, help="record this many steps of env 0..3 to mp4")
parser.add_argument("--out", default=None, help="output directory (default: next to the checkpoint)")
parser.add_argument("--obstacle_prob", type=float, default=None,
                    help="place unscanned boxes on the route with this per-slot probability (default: knob)")
parser.add_argument("--shield", action="store_true", help="filter commands through the depth safety shield")
parser.add_argument("--lidar_shield", action="store_true",
                    help="filter commands through a 360 deg head lidar (MID-360 pattern) safety shield")
parser.add_argument("--lidar_noise", type=float, default=0.02, help="lidar range noise std [m]")
parser.add_argument("--lidar_dropout", type=float, default=0.02, help="fraction of lidar returns lost")
parser.add_argument("--nav2_mode", choices=["eval", "map"], default="eval",
                    help="nav2: 'map' drives the scripted exploration while slam_toolbox maps, 'eval' runs the routes")
parser.add_argument("--nav2_map_dir", default="", help="nav2: directory with map.yaml and map_origin.json")
parser.add_argument("--map_goals", type=int, default=14, help="nav2 map mode: exploration goals to visit")
parser.add_argument("--tag", default="", help="suffix for the output files, e.g. _obstacles_shield")
parser.add_argument("--trace", action="store_true",
                    help="save per-step commands, base motion and obstacle distances to <tag>_trace.npz")
parser.add_argument("--new_obstacles", action="store_true",
                    help="waypoint mode: new boxes and moving agents along every chained leg")
parser.add_argument("--goals_ahead", action="store_true",
                    help="waypoint mode: prefer next goals whose route starts in front of the robot")
parser.add_argument("--speed_far_m", type=float, default=0.0,
                    help="waypoint mode: --speed_scale only while the goal is farther than this [m]")
parser.add_argument("--speed_scale", type=float, default=1.0,
                    help="waypoint mode: multiply the policy's forward command (capped by WH_CMD_CLIP_MAX)")
parser.add_argument("--waypoints", type=int, default=0,
                    help="one robot visits this many goals in a row, each new goal set from where it stands "
                         "(no reset, memory kept); add --viz kit to watch it in the Isaac viewer")
parser.add_argument("--live", action="store_true",
                    help="with --waypoints: show the robot camera (splat), memory, hazard head and map in a window")
parser.add_argument("--click", action="store_true",
                    help="with --waypoints: set robot 0's goals by clicking the floor in its camera image; it holds "
                         "at each reached goal until the next click (q in the camera window quits)")
parser.add_argument("--click_map", action="store_true",
                    help="with --waypoints: set robot 0's goals on a top-down warehouse map (click = goal, drag = goal "
                         "and heading); it holds at each reached goal until the next click (q in the map window quits)")
parser.add_argument("--chase", default="", choices=["", "chase", "side", "front"],
                    help="with --waypoints: third-person video of robot 0 in the splat (scripts/splat/chase_view.py)")
parser.add_argument("--chase_res", default="1920x1080", help="chase video resolution WxH")
parser.add_argument("--chase_fps", type=float, default=25.0)
parser.add_argument("--chase_hfov", type=float, default=70.0)
parser.add_argument("--chase_gaussians", type=int, default=6_000_000, help="chase view: most splats kept (fewer = faster)")
parser.add_argument("--stills_every", type=float, default=5.0, help="chase stills (PNG) every this many seconds")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + remaining
if args_cli.chase:
    args_cli.enable_cameras = True
if args_cli.record > 0 or args_cli.live:
    # keep the memory's colours for the BEV panels (not part of the policy input)
    os.environ.setdefault("WH_MEMORY_VIS", "1")

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402

with contextlib.suppress(ImportError):
    import humanoidnav_tasks  # noqa: F401

OUTCOMES = ["success", "collision", "fall", "timeout"]


def log_collisions(env_cfg) -> dict:
    """Wrap the collision termination to note, per env, the contacting body and what it most likely hit
    (``warehouse.collision_partner``, read before the reset moves the robot)."""
    from isaaclab.envs import mdp as il_mdp

    from humanoidnav_tasks.manager_based.navigation.mdp import warehouse as wh

    log: dict = {}

    def collision(env, threshold: float, sensor_cfg, soft_steps: int = 0, hard_threshold: float = 300.0):
        # always the strict rule (first contact ends the episode), whatever SOFT_CONTACT_STEPS was trained with
        hit = il_mdp.illegal_contact(env, threshold=threshold, sensor_cfg=sensor_cfg)
        if not log:
            log["names"] = env.scene.sensors[sensor_cfg.name].body_names
            log["body"] = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
            log["with"] = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
            log["fault"] = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            log["robot_closing"] = torch.zeros(env.num_envs, device=env.device)
            log["agent_closing"] = torch.zeros(env.num_envs, device=env.device)
        if bool(hit.any()):
            e = hit.nonzero().flatten()
            log["body"][e], log["with"][e], _ = wh.collision_partner(env, e, sensor_cfg)
            f = wh.contact_fault(env, e, log["with"][e])
            log["fault"][e], log["robot_closing"][e], log["agent_closing"][e] = \
                f["robot_fault"], f["robot_closing"], f["agent_closing"]
        return hit

    env_cfg.terminations.collision.func = collision
    return log


def oracle_action(cmd_term, goal_obs_dist: torch.Tensor, static_map: bool = False) -> torch.Tensor:
    robot = cmd_term.robot
    xy = robot.data.root_pos_w.torch[:, :2]
    if static_map:  # the plan of the mapped, empty warehouse: new boxes are not in it
        i, j = cmd_term.nav.xy_to_cell(xy)
        d = cmd_term.nav.descent_direction(lambda ii, jj: cmd_term.nav.fields[cmd_term.goal_ids, ii, jj], i, j)
    else:
        d = cmd_term.route_direction()
    near = goal_obs_dist < 1.0
    to_goal = cmd_term.pos_command_w[:, :2] - xy
    d = torch.where(near.unsqueeze(1), to_goal / to_goal.norm(dim=1, keepdim=True).clamp_min(1e-3), d)
    d3 = torch.cat([d, torch.zeros_like(d[:, :1])], dim=1)
    local = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_quat_w.torch), d3)
    err = torch.atan2(local[:, 1], local[:, 0])
    vx = 0.7 * torch.cos(err).clamp(0.0, 1.0) ** 2
    wz = (2.0 * err).clamp(-1.0, 1.0)
    act = torch.stack([vx, torch.zeros_like(vx), wz], dim=1)
    if cmd_term.cfg.dock:
        # last 0.4 m: proportional on the goal offset in the body frame and on the heading error
        off = cmd_term.command[:, :2]
        dock = torch.stack([(1.5 * off[:, 0]).clamp(0.0, 0.3), (1.5 * off[:, 1]).clamp(-0.3, 0.3),
                            (1.5 * cmd_term.yaw_error()).clamp(-0.6, 0.6)], dim=1)
        act = torch.where((goal_obs_dist < 0.4).unsqueeze(1), dock, act)
    return act


class Nav2Runner:
    """One robot driven by Nav2: publishes the head lidar as a 2D scan and noisy odometry, reads /cmd_vel."""
    HOLD = 8                                    # steps after a reset: Nav2 localises at the start pose, costmaps cleared

    def __init__(self, uenv, cmd, seed: int):
        import json

        sys.path.insert(0, os.path.dirname(__file__))
        from nav2_bridge import Nav2Bridge

        self.uenv, self.cmd, self.dt = uenv, cmd, float(uenv.step_dt)
        self.bridge = Nav2Bridge(self.dt)
        self.gt = os.environ.get("NAV2_GT", "0") == "1"      # true pose as odometry in the map frame, no AMCL
        self.bridge.map_tf = self.gt
        self.gen = torch.Generator(device=uenv.device).manual_seed(seed + 1000)
        self.scale = 1.0 + float(os.environ.get("WH_ODOM_SCALE_BIAS", "0.03"))
        self.yaw_bias = float(os.environ.get("WH_ODOM_YAW_BIAS", "0.001"))
        self.p0, self.yaw0 = np.zeros(2), 0.0
        if args_cli.nav2_map_dir and args_cli.nav2_mode == "eval":
            o = json.load(open(os.path.join(args_cli.nav2_map_dir, "map_origin.json")))
            self.p0, self.yaw0 = np.array(o["p0"]), float(o["yaw0"])
        from humanoidnav_tasks.manager_based.navigation.config.g1 import warehouse_env_cfg as whc

        self.lo = torch.tensor(whc.K.CMD_CLIP_MIN, device=uenv.device)
        self.hi = torch.tensor(whc.K.CMD_CLIP_MAX, device=uenv.device)
        self.steps = 0
        self.new_episode()

    def new_episode(self):
        self.odom_xy, self.odom_yaw, self.hold = np.zeros(2), 0.0, self.HOLD
        self.bridge.episode_reset()

    def to_map(self, xy, yaw):
        c, s = math.cos(-self.yaw0), math.sin(-self.yaw0)
        d = np.asarray(xy) - self.p0
        return np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]]), yaw - self.yaw0

    def _publish(self):
        cmd, robot = self.cmd, self.cmd.robot
        pts, ok = lidar_points(self.uenv, cmd, args_cli.lidar_noise, args_cli.lidar_dropout, self.gen)
        from nav2_bridge import scan_from_points

        xy = robot.data.root_pos_w.torch[0, :2].cpu().numpy()
        yaw = float(cmd.robot_yaw()[0])
        rng = scan_from_points(pts[0].cpu().numpy(), ok[0].cpu().numpy(), xy, yaw)
        vb = robot.data.root_lin_vel_b.torch[0, :2].cpu().numpy() * self.scale
        wz = float(robot.data.root_ang_vel_b.torch[0, 2]) + self.yaw_bias
        if self.gt:
            self.odom_xy, self.odom_yaw = self.to_map(xy, yaw)
            vb = robot.data.root_lin_vel_b.torch[0, :2].cpu().numpy()
            wz = float(robot.data.root_ang_vel_b.torch[0, 2])
        else:
            c, s = math.cos(self.odom_yaw), math.sin(self.odom_yaw)
            self.odom_xy = self.odom_xy + self.dt * np.array([c * vb[0] - s * vb[1], s * vb[0] + c * vb[1]])
            self.odom_yaw += self.dt * wz
        self.steps += 1
        self.bridge.publish(self.steps * self.dt, rng, self.odom_xy, self.odom_yaw, (vb[0], vb[1], wz))
        return xy, yaw

    def action(self) -> torch.Tensor:
        xy, yaw = self._publish()
        t = self.steps * self.dt
        if self.hold > 0:
            first, self.hold = self.hold == self.HOLD, self.hold - 1
            if first:
                m_xy, m_yaw = self.to_map(xy, yaw)
                self.bridge.set_initial_pose(m_xy, m_yaw, t)
            self.bridge.spin(0.05)
            if self.hold == 0:
                g = self.cmd.pos_command_w[0, :2].cpu().numpy()
                g_xy, g_yaw = self.to_map(g, float(self.cmd.goal_yaw[0]))
                self.bridge.send_goal(g_xy, g_yaw, t)
            return torch.zeros(1, 3, device=self.uenv.device)
        v = torch.as_tensor(self.bridge.read_cmd(), device=self.uenv.device)
        return torch.maximum(torch.minimum(v, self.hi), self.lo).unsqueeze(0)


def run_nav2_map(env, uenv, cmd, obs, out_dir: str, tag: str) -> None:
    """Scripted exploration for slam_toolbox: visits goals spread over the free floor (privileged route follower,
    empty warehouse), publishing the lidar scan and odometry; writes map_origin.json (the world pose of the map
    frame) and how long the mapping took."""
    import json

    runner = Nav2Runner(uenv, cmd, args_cli.seed)
    dev = uenv.device
    p0 = cmd.robot.data.root_pos_w.torch[0, :2].cpu().numpy()
    yaw0 = float(cmd.robot_yaw()[0])
    if runner.gt:                       # odometry is the world pose, so slam_toolbox's map frame is the world frame
        runner.bridge.map_tf = False
        p0, yaw0 = np.zeros(2), 0.0
    cand = cmd.nav.goal_xy
    i, j = cmd.nav.xy_to_cell(cmd.robot.data.root_pos_w.torch[:1, :2])
    reach = torch.stack([cmd.nav.fields[g, i[0], j[0]] < 999 for g in range(len(cand))])
    cand = cand[reach]
    picked = [cmd.robot.data.root_pos_w.torch[0, :2]]
    legs, t0 = [], runner.steps
    for _ in range(args_cli.map_goals):                         # farthest point first: spreads the goals
        d = torch.cdist(cand, torch.stack(picked)).min(dim=1).values
        k = int(d.argmax())
        g = cand[k]
        picked.append(g)
        with torch.inference_mode():
            cmd.set_goal(torch.zeros(1, dtype=torch.long, device=dev), g.view(1, 2))
        n0 = runner.steps
        while runner.steps - n0 < int(90.0 / uenv.step_dt):
            xy, yaw = runner._publish()
            runner.bridge.spin(0.04)
            with torch.inference_mode():
                act = oracle_action(cmd, cmd.goal_distance()) * float(os.environ.get("MAP_SPEED", "0.5"))
                obs, _, dones, _ = env.step(act)
            if bool(dones[0]):
                tm = uenv.termination_manager
                why = [n for n in tm.active_terms if bool(tm.get_term(n)[0])]
                print(f"[nav2-map] the robot was reset during mapping ({why}); aborting", flush=True)
                os._exit(3)
            if float(cmd.goal_distance()[0]) < 0.3:
                break
        legs.append({"goal": [float(g[0]), float(g[1])], "steps": runner.steps - n0})
        print(f"[nav2-map] leg {len(legs)}/{args_cli.map_goals} done, {(runner.steps - t0) * uenv.step_dt:.0f} s", flush=True)
    for _ in range(25):                                         # let the SLAM back end settle
        runner._publish()
        runner.bridge.spin(0.1)
        with torch.inference_mode():
            obs, _, _, _ = env.step(torch.zeros(1, 3, device=dev))
    info = {"p0": p0.tolist(), "yaw0": yaw0, "sim_time_s": (runner.steps - t0) * uenv.step_dt, "legs": legs}
    with open(os.path.join(out_dir, f"{tag}_map_origin.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("MAP_DONE", json.dumps({k: v for k, v in info.items() if k != "legs"}), flush=True)


_EXTRA_CAM = {}


def lidar_points(env, cmd, noise: float, dropout: float, gen: torch.Generator):
    """World lidar returns (B, R, 3) and validity (B, R): scan mesh hits, then boxes, people and the AMR."""
    from humanoidnav_tasks.manager_based.navigation.splat.obstacles import ray_boxes

    import warp as wp

    sensor = env.scene.sensors["lidar"]
    hits = sensor.data.ray_hits_w.torch
    # the sensor's own world ray buffers include the mount offset, unlike data.pos_w
    origin = wp.to_torch(sensor._ray_starts_w)[:, 0]
    dirs = wp.to_torch(sensor._ray_directions_w)
    t = torch.linalg.norm(hits - origin.unsqueeze(1), dim=-1)
    t = torch.where(torch.isfinite(t), t, torch.full_like(t, float("inf")))
    if cmd.boxes and bool(cmd.box_active.any()):
        t = torch.minimum(t, ray_boxes(origin, dirs, cmd.box_xy, cmd.box_yaw, cmd.box_half, cmd.box_active)[0])
    t = t + noise * torch.randn(t.shape, device=t.device, generator=gen)
    ok = torch.isfinite(t) & (t > 0.1) & (t < sensor.cfg.max_distance)
    ok &= torch.rand(t.shape, device=t.device, generator=gen) >= dropout
    t = torch.where(ok, t, torch.zeros_like(t))
    return origin.unsqueeze(1) + t.unsqueeze(-1) * dirs, ok


def camera_term(env):
    """The policy's splat camera term; for blind policies an extra depth-only camera (video / shield only)."""
    for term_cfg in env.observation_manager._group_obs_term_cfgs["policy"]:
        if hasattr(term_cfg.func, "renderer"):
            return term_cfg.func, False
    if "cam" not in _EXTRA_CAM:
        from humanoidnav_tasks.manager_based.navigation.config.g1 import warehouse_env_cfg as whc
        from humanoidnav_tasks.manager_based.navigation.mdp import warehouse as wh
        from isaaclab.managers import ObservationTermCfg

        params = dict(whc._CAMERA_PARAMS, mode="depth", dr={})
        _EXTRA_CAM["cam"] = wh.splat_camera(ObservationTermCfg(func=wh.splat_camera, params=params), env)
    return _EXTRA_CAM["cam"], True


class Recorder:
    """Robot camera next to a top-down map of the scene, for up to 4 robots."""

    def __init__(self, env, cmd_term, path: str, n_robots: int = 4):
        self.env, self.cmd, self.path = env, cmd_term, path
        self.n = min(n_robots, env.num_envs)
        nav = cmd_term.nav
        free = nav.free.cpu().numpy()
        base = np.full(free.shape + (3,), 45, np.uint8)
        base[free] = (190, 190, 190)
        self.base = base
        self.scale = 3
        self.trails = [[] for _ in range(self.n)]
        self.cam, self.cam_is_extra = camera_term(env)
        self.writer = None

    def _to_px(self, xy):
        ij = ((xy - self.cmd.nav.origin.cpu().numpy()) / self.cmd.nav.res).astype(int)
        return int(ij[0] * self.scale), int((self.base.shape[1] - 1 - ij[1]) * self.scale)

    def step(self, dones: torch.Tensor, cam_fresh: bool = False, hazard: torch.Tensor | None = None):
        if self.cam_is_extra and not cam_fresh:
            self.cam(self.env, **self.cam.cfg.params)
        rgb = (self.cam.last_rgb[: self.n].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        xy = self.cmd.robot.data.root_pos_w.torch[: self.n, :2].cpu().numpy()
        goal = self.cmd.pos_command_w[: self.n, :2].cpu().numpy()
        # top-down: x to the right, y up
        top = np.ascontiguousarray(np.flipud(np.transpose(self.base, (1, 0, 2))))
        top = cv2.resize(top, (top.shape[1] * self.scale, top.shape[0] * self.scale), interpolation=cv2.INTER_NEAREST)
        colors = [(230, 60, 60), (60, 160, 230), (60, 200, 90), (230, 180, 40)]
        cmd = self.cmd
        if cmd.boxes:
            half = cmd.box_half.cpu().numpy()
            bxy, byaw, bact = (x[: self.n].cpu().numpy() for x in (cmd.box_xy, cmd.box_yaw, cmd.box_active))
            for k in range(self.n):
                for s in np.flatnonzero(bact[k]):
                    c, sn = math.cos(byaw[k, s]), math.sin(byaw[k, s])
                    hx, hy = half[s, 0], half[s, 1]
                    corners = [bxy[k, s] + np.array([c * a - sn * b, sn * a + c * b]) for a, b in
                               ((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy))]
                    poly = np.array([self._to_px(p) for p in corners], np.int32)
                    cv2.fillPoly(top, [poly], tuple(int(0.5 * v) for v in colors[k]))
                    cv2.polylines(top, [poly], True, colors[k], 1)
        for k in range(self.n):
            if dones[k]:
                self.trails[k] = []
            self.trails[k].append(self._to_px(xy[k]))
            c = colors[k]
            for a, b in zip(self.trails[k][:-1], self.trails[k][1:]):
                cv2.line(top, a, b, c, 2)
            cv2.circle(top, self._to_px(xy[k]), 5, c, -1)
            cv2.drawMarker(top, self._to_px(goal[k]), c, cv2.MARKER_STAR, 16, 2)
            if cmd.cfg.dock:
                yaw = float(cmd.goal_yaw[k])
                tip = goal[k] + 0.8 * np.array([math.cos(yaw), math.sin(yaw)])
                cv2.arrowedLine(top, self._to_px(goal[k]), self._to_px(tip), c, 2, tipLength=0.4)
            r_px = max(2, int(round((cmd.dock_tolerance()[0] if cmd.cfg.dock else cmd.cfg.dock_radius[0])
                                    / float(cmd.nav.res) * self.scale)))
            cv2.circle(top, self._to_px(goal[k]), r_px, c, 1)
        mem = getattr(self.cam, "memory", None)
        panels = self._memory_panels(mem, rgb.shape[1] * 2) if mem is not None and mem.rgb is not None else None
        if panels is not None and hazard is not None:
            panels = [np.concatenate([a, b], axis=1)
                      for a, b in zip(panels, self._hazard_panels(mem, hazard, rgb.shape[1] * 2))]
        tiles = []
        marks = self._goal_marks()
        for k in range(self.n):
            t = cv2.resize(rgb[k], (rgb.shape[2] * 2, rgb.shape[1] * 2))
            self._draw_goal(t, k, marks, 2)
            cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), colors[k], 4)
            if panels is not None:
                t = np.concatenate([t, panels[k]], axis=1)
            tiles.append(t)
        while len(tiles) > 1 and len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.concatenate([np.concatenate(tiles[i : i + 2], axis=1) for i in range(0, len(tiles), 2)], axis=0)
        w = grid.shape[1]
        top = cv2.resize(top, (w, int(top.shape[0] * w / top.shape[1])))
        frame = np.concatenate([grid, top], axis=0)
        if self.writer is None:
            self.writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), 5, (frame.shape[1], frame.shape[0]))
            cv2.imwrite(self.path.replace(".mp4", "_first.png"), frame[..., ::-1])
        self.writer.write(np.ascontiguousarray(frame[..., ::-1]))
        self.last = frame

    def _goal_marks(self):
        """Goal of each recorded robot projected into its camera image: tolerance ring, centre, dock heading."""
        from humanoidnav_tasks.manager_based.navigation.splat import goal_pick

        cmd, n = self.cmd, self.n
        pose = getattr(self.cam, "last_pose", None)
        if pose is None:
            return None
        V = self.cam.renderer.viewmats(pose[0][:n], pose[1][:n])
        K = self.cam.renderer.K.view(-1, 3, 3)[0]
        g = cmd.pos_command_w[:n, :2]
        radius = cmd.dock_tolerance()[0] if cmd.cfg.dock else cmd.cfg.dock_radius[0]
        a = torch.linspace(0, 2 * math.pi, 25, device=g.device)
        ring = g.unsqueeze(1) + radius * torch.stack([torch.cos(a), torch.sin(a)], -1).unsqueeze(0)    # (n, 25, 2)
        pts = [g.unsqueeze(1), ring]
        if cmd.cfg.dock:
            yaw = cmd.goal_yaw[:n]
            pts.append((g + 0.5 * torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)).unsqueeze(1))
        pts = torch.cat(pts, 1)
        pts = torch.cat([pts, torch.zeros_like(pts[..., :1])], -1)
        out = []
        for k in range(n):
            uv, ok = goal_pick.world_to_pixel(pts[k], V[k], K)
            out.append((uv.cpu().numpy(), ok.cpu().numpy()))
        dist = cmd.goal_distance()[:n].cpu().numpy()
        term = self.env.action_manager.get_term("pre_trained_policy_action")
        docking = getattr(term, "docking", None)
        docking = docking[:n].cpu().numpy() if docking is not None else np.zeros(n, bool)
        return out, dist, docking

    @staticmethod
    def _draw_goal(img: np.ndarray, k: int, marks, scale: float) -> None:
        if marks is None:
            return
        (proj, dist, docking), red = marks, (255, 40, 40)
        uv, ok = proj[k]
        uv = (uv * scale).round().astype(np.int32)
        h, w = img.shape[:2]
        visible = bool(ok[0]) and 0 <= uv[0, 0] < w and 0 <= uv[0, 1] < h
        ring = uv[1:26][ok[1:26]]
        if len(ring) > 1:
            cv2.polylines(img, [ring.reshape(-1, 1, 2)], True, red, 2, cv2.LINE_AA)
        if bool(ok[0]):
            cv2.drawMarker(img, tuple(int(v) for v in uv[0]), red, cv2.MARKER_CROSS, 14, 2)
            if len(uv) > 26 and bool(ok[26]):
                cv2.arrowedLine(img, tuple(int(v) for v in uv[0]), tuple(int(v) for v in uv[26]), red, 2, tipLength=0.3)
        label = f"goal {dist[k]:.1f} m" + ("" if visible else " (out of view)") + (" | SONIC dock" if docking[k] else "")
        cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, red, 1, cv2.LINE_AA)

    def _memory_panels(self, mem, size: int) -> list[np.ndarray]:
        """The BEV memory as the camera colours it stores (forward = up, robot's left = left), with ground truth:
        blue = scanned racks/walls, red = boxes, yellow = cells written this step, green = robot."""
        n, S, cmd = self.n, mem.S, self.cmd
        xy = cmd.robot.data.root_pos_w.torch[:n, :2]
        yaw = math_utils.euler_xyz_from_quat(cmd.robot.data.root_quat_w.torch[:n])[2]
        c, s = torch.cos(yaw).view(-1, 1), torch.sin(yaw).view(-1, 1)
        p = mem.cells.unsqueeze(0)
        w = torch.stack([c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]], dim=-1) + xy.unsqueeze(1)
        from humanoidnav_tasks.manager_based.navigation.mdp import warehouse as wh

        nav = cmd.nav
        ij = torch.floor((w.reshape(-1, 2) - nav.origin) / nav.res).long()
        i, j = ij[:, 0].clamp(0, nav.shape[0] - 1), ij[:, 1].clamp(0, nav.shape[1] - 1)
        rack = (~nav.free[i, j]).view(n, S, S)
        box = torch.zeros_like(rack)
        if cmd.boxes:
            q = wh._box_local(w.unsqueeze(2), cmd.box_xy[:n], cmd.box_yaw[:n])
            box = ((q.abs() <= cmd.box_half[:, :2]).all(-1) & cmd.box_active[:n].unsqueeze(1)).any(-1).view(n, S, S)
        known = mem.conf[:n, 0] > 0
        img = torch.where(known.unsqueeze(-1), mem.rgb[:n].permute(0, 2, 3, 1).clamp(0, 1), torch.full_like(mem.rgb[:n].permute(0, 2, 3, 1), 0.12))
        to_np = lambda t: np.ascontiguousarray(t.flip(1).flip(2).cpu().numpy())
        img, rack, box, seen = to_np((img * 255).byte()), to_np(rack), to_np(box), to_np(mem.seen[:n, 0] > 0)
        out = []
        cell = size / S
        for k in range(n):
            t = cv2.resize(img[k], (size, size), interpolation=cv2.INTER_NEAREST)
            for mask, col, th in ((rack[k], (70, 130, 255), 1), (box[k], (255, 50, 50), 2), (seen[k], (255, 220, 0), 1)):
                m = cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(t, cs, -1, col, th)
            r = int(size - (mem.back / mem.res) * cell)
            cv2.arrowedLine(t, (size // 2, r + 8), (size // 2, r - 10), (40, 230, 40), 3, tipLength=0.5)
            cv2.putText(t, f"memory {S * mem.res:.0f}x{S * mem.res:.0f} m, {mem.res * 100:.1f} cm cells", (4, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            out.append(t)
        return out

    def _hazard_panels(self, mem, prob: torch.Tensor, size: int) -> list[np.ndarray]:
        """The policy's hazard head on the memory grid (0.25 m cells, same orientation as the memory panel):
        colour = predicted obstacle probability, dimmed = not seen yet (not supervised), white = true occupancy."""
        from humanoidnav_tasks.manager_based.navigation.mdp import warehouse as wh

        n = self.n
        truth = wh.hazard_target(self.env)[:n, 0]
        s = truth.shape[-1]
        prob = prob.reshape(n, s, s)
        seen = torch.nn.functional.adaptive_max_pool2d((mem.conf[:n] > 0).float(), (s, s))[:, 0] > 0
        to_np = lambda t: np.ascontiguousarray(t.flip(1).flip(2).cpu().numpy())
        prob, truth, seen = to_np(prob), to_np(truth > 0.5), to_np(seen)
        out = []
        for k in range(n):
            heat = cv2.applyColorMap((prob[k] * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
            heat = np.where(seen[k][..., None], heat, (heat * 0.3).astype(np.uint8))
            t = np.ascontiguousarray(cv2.resize(heat, (size, size), interpolation=cv2.INTER_NEAREST))
            m = cv2.resize(truth[k].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(t, cs, -1, (255, 255, 255), 1)
            r = int(size - (mem.back / mem.res) * size / mem.S)
            cv2.arrowedLine(t, (size // 2, r + 8), (size // 2, r - 10), (40, 230, 40), 3, tipLength=0.5)
            cv2.putText(t, "hazard head: p(obstacle), white = true", (4, 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
            out.append(t)
        return out

    def close(self):
        if self.writer is not None:
            self.writer.release()
            cv2.imwrite(self.path.replace(".mp4", "_last.png"), self.last[..., ::-1])
            # OpenCV only writes MPEG-4 Part 2, which VS Code / browsers cannot play
            tmp = self.path.replace(".mp4", "_h264.mp4")
            ok = subprocess.run(
                ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", self.path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "23", "-movflags", "+faststart", tmp],
                stdin=subprocess.DEVNULL,  # a tty read from a background job (tmux | tee) stops the process
            ).returncode == 0
            if ok:
                os.replace(tmp, self.path)


class GoalPicker:
    """Window with robot 0's camera image; a click on the floor becomes its goal (ground-plane ray).

    Uses the calibrated (nominal) camera pose, as on the real robot. The goal and its dock heading are
    drawn into the image when in view.
    """

    WINDOW, SCALE = "robot camera: click the floor to set the goal (q quits)", 3

    def __init__(self, uenv, cmd) -> None:
        from humanoidnav_tasks.manager_based.navigation.splat import goal_pick

        self.gp, self.uenv, self.cmd, self.cam = goal_pick, uenv, cmd, uenv._wh_camera
        self.click: tuple[int, int] | None = None
        cv2.namedWindow(self.WINDOW)
        cv2.setMouseCallback(self.WINDOW, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x / self.SCALE, y / self.SCALE)

    def _view(self) -> tuple[torch.Tensor, torch.Tensor]:
        pos, rot = self.cam.camera_pose(nominal=True)
        return self.cam.renderer.viewmats(pos[:1], rot[:1])[0], self.cam.renderer.K.view(-1, 3, 3)[0]

    def new_goal(self) -> bool:
        if self.click is None:
            return False
        (u, v), self.click = self.click, None
        V, K = self._view()
        xy = self.gp.pixel_to_floor(u, v, V, K)
        if xy is None:
            print("[click] that pixel is above the horizon or too far; click the floor", flush=True)
            return False
        with torch.inference_mode():
            snap = float(self.cmd.set_goal(torch.zeros(1, dtype=torch.long, device=self.uenv.device), xy.view(1, 2))[0])
        dist = float(torch.linalg.norm(xy - self.cmd.robot.data.root_pos_w.torch[0, :2]))
        note = "" if snap < 0.5 else f" (nearest free goal cell {snap:.1f} m away: inside a rack or box?)"
        print(f"[click] new goal {dist:.1f} m away at ({float(xy[0]):.2f}, {float(xy[1]):.2f}){note}", flush=True)
        return True

    def show(self) -> bool:
        rgb = self.cam.last_rgb
        if rgb is None:
            return True
        img = np.ascontiguousarray((rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[..., ::-1])
        img = cv2.resize(img, None, fx=self.SCALE, fy=self.SCALE, interpolation=cv2.INTER_LINEAR)
        V, K = self._view()
        g = self.cmd.pos_command_w[0, :2]
        pts = [torch.cat([g, g.new_zeros(1)])]
        if self.cmd.cfg.dock:
            yaw = self.cmd.goal_yaw[0]
            pts.append(torch.cat([g + 0.4 * torch.stack([torch.cos(yaw), torch.sin(yaw)]), g.new_zeros(1)]))
        uv, ok = self.gp.world_to_pixel(torch.stack(pts), V, K)
        uv = (uv * self.SCALE).round().int().cpu().numpy()
        dist = float(self.cmd.goal_distance()[0])
        if bool(ok[0]):
            cv2.circle(img, tuple(uv[0]), 9, (0, 0, 255), 2)
            if len(pts) > 1 and bool(ok[1]):
                cv2.arrowedLine(img, tuple(uv[0]), tuple(uv[1]), (0, 0, 255), 2, tipLength=0.3)
            cv2.putText(img, f"goal {dist:.1f} m", (int(uv[0][0]) + 12, int(uv[0][1])), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, f"goal {dist:.1f} m (out of view)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 1, cv2.LINE_AA)
        cv2.imshow(self.WINDOW, img)
        return (cv2.waitKey(1) & 0xFF) != ord("q")


class MapPicker:
    """Operator window for robot 0: a top-down warehouse map with a tool bar and, with --chase side, a live
    third-person view. Left click on the floor sets the goal (press-drag-release also sets the heading to face
    there); with an obstacle tool it places that object instead. Right click removes the static object under it.
    Goals off the scanned floor or not reachable from the robot are refused. Keys: g/1-4 tools, q or Esc quits."""

    WINDOW = "HumanoidNav operator"
    BAR, PANEL = 44, 230
    # tool -> (label, static slots it may use, key)
    TOOLS = (("goal", "Goal", (), "g"), ("low", "Low box", (4, 5), "1"), ("tote", "Tote", (6,), "2"),
             ("bollard", "Bollard", (7,), "3"), ("pallet", "Pallet", (0, 1), "4"))
    COL = {"bg": (40, 36, 32), "btn": (74, 68, 62), "on": (196, 132, 52), "txt": (240, 240, 240), "floor": (236, 233, 228),
           "rack": (92, 88, 84), "edge": (150, 146, 140), "box": (40, 140, 235), "agent": (60, 60, 220),
           "robot": (190, 90, 20), "goal": (30, 160, 30), "path": (215, 150, 70)}

    def __init__(self, uenv, cmd, px_per_m: float = 30.0) -> None:
        self.uenv, self.cmd, self.ppm = uenv, cmd, px_per_m
        nav = cmd.nav
        self.origin = nav.origin.cpu().numpy()
        self.free = nav.free.cpu().numpy()
        free = self.free.T[::-1]
        clr = nav.clearance.cpu().numpy().T[::-1]
        base = np.empty(free.shape + (3,), np.uint8)
        base[:] = self.COL["rack"]
        base[(~free) & (clr > 0)] = self.COL["edge"]
        base[free] = self.COL["floor"]
        f = nav.res * px_per_m
        self.base = cv2.resize(base, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
        self.h_px, self.w_px = self.base.shape[:2]
        for x in range(int(self.origin[0]) // 5 * 5, int(self.origin[0] + free.shape[1] * nav.res) + 1, 5):
            u, _ = self.to_px((x, 0))
            cv2.line(self.base, (u, 0), (u, self.base.shape[0]), (215, 212, 206), 1)
        self.tool, self.next_slot = "goal", {}
        self.press = self.drag = None
        self.goal = None
        self.status = "Click the floor to send the robot; drag to set the heading at the goal."
        self.path: list[tuple[int, int]] = []
        self.quit = False
        self._t, self._rt = None, 1.0
        self.static_slots = [k for k in range(len(cmd.boxes)) if not self._dyn(k)]
        cv2.namedWindow(self.WINDOW, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(self.WINDOW, self._on_mouse)

    # -- geometry
    def _dyn(self, k: int) -> bool:
        d = self.cmd.dynamic
        return bool(d[k]) if d.dim() == 1 else bool(d[0, k])

    def to_px(self, xy) -> tuple[int, int]:
        x, y = (np.asarray(xy, dtype=np.float64) - self.origin) * self.ppm
        return int(round(x)), int(round(self.h_px - y))

    def to_xy(self, u, v) -> np.ndarray:
        return self.origin + np.array([u, self.h_px - v], dtype=np.float64) / self.ppm

    def _cell(self, p):
        ij = np.floor((p - self.origin) / self.cmd.nav.res).astype(int)
        return int(ij[0]), int(ij[1])

    def _walkable(self, p) -> bool:
        i, j = self._cell(p)
        return 0 <= i < self.free.shape[0] and 0 <= j < self.free.shape[1] and bool(self.free[i, j])

    # -- input
    def _on_mouse(self, event, x, y, flags, param) -> None:
        if y < self.BAR:
            if event == cv2.EVENT_LBUTTONDOWN:
                for name, (x0, x1) in self._buttons.items():
                    if x0 <= x <= x1:
                        self._select(name)
            return
        y -= self.BAR
        if x >= self.w_px:
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            self._remove(self.to_xy(x, y))
        elif event == cv2.EVENT_LBUTTONDOWN:
            self.press = self.drag = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.press is not None:
            self.drag = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.press is not None:
            p, q = self.to_xy(*self.press), self.to_xy(x, y)
            yaw = math.atan2(q[1] - p[1], q[0] - p[0]) if np.linalg.norm(q - p) > 0.3 else None
            self.press = self.drag = None
            if self.tool == "goal":
                self.goal = (p, yaw)
            else:
                self._place(p, yaw or 0.0)

    def _select(self, name: str) -> None:
        if name == "quit":
            self.quit = True
            return
        self.tool = name
        label = dict((t[0], t[1]) for t in self.TOOLS)[name]
        self.status = ("Goal tool: click the floor, drag to set the heading." if name == "goal" else
                       f"{label}: click to place (drag to rotate); right click removes an object.")

    def _place(self, p, yaw: float) -> None:
        if not self._walkable(p):
            self.status = "Obstacles go on the scanned floor, not into racks or outside the scan."
            return
        slots = [k for k in self.static_slots if int(self.cmd.box_slots[k]) in dict((t[0], t[2]) for t in self.TOOLS)[self.tool]]
        if not slots:
            self.status = "This scene has no such object slot."
            return
        free = [k for k in slots if not bool(self.cmd.box_active[0, k])]
        k = free[0] if free else slots[self.next_slot.get(self.tool, 0) % len(slots)]
        self.next_slot[self.tool] = self.next_slot.get(self.tool, 0) + 1
        with torch.inference_mode():
            self.cmd.place_static_box(0, k, torch.tensor(p, dtype=torch.float32), yaw)
        self.status = f"Placed at ({p[0]:.1f}, {p[1]:.1f})" + ("" if free else " (moved the existing one)")
        print(f"[map] {self.status}", flush=True)

    def _remove(self, p) -> None:
        best, bd = None, 0.8
        for k in self.static_slots:
            if bool(self.cmd.box_active[0, k]):
                d = float(np.linalg.norm(self.cmd.box_xy[0, k].cpu().numpy() - p))
                if d < bd:
                    best, bd = k, d
        if best is None:
            self.status = "No static object there."
            return
        with torch.inference_mode():
            self.cmd.place_static_box(0, best, None)
        self.status = "Object removed."

    def new_goal(self) -> bool:
        if self.goal is None:
            return False
        (p, yaw), self.goal = self.goal, None
        if not self._walkable(p):
            self.status = "Not on the scanned floor (rack, wall or outside the scan): goal refused."
            print(f"[map] {self.status}", flush=True)
            return False
        cmd, dev = self.cmd, self.uenv.device
        xy = torch.tensor(p, dtype=torch.float32, device=dev)
        if cmd.boxes and bool(cmd._in_static_box(torch.zeros(1, dtype=torch.long, device=dev), xy.view(1, 2), 0.2)[0]):
            self.status = "That spot is taken by an obstacle: goal refused."
            return False
        snap, goal = torch.cdist(xy.view(1, 2), cmd.nav.goal_xy).min(dim=1)
        i, j = cmd.nav.xy_to_cell(cmd.robot.data.root_pos_w.torch[:1, :2])
        if float(snap) > 0.6 or not float(cmd.nav.fields[goal[0], i[0], j[0]]) < 999:
            self.status = "No walkable route from the robot to that spot: goal refused."
            print(f"[map] {self.status}", flush=True)
            return False
        yaw_t = None if yaw is None else torch.tensor([yaw], dtype=torch.float32, device=dev)
        with torch.inference_mode():
            cmd.set_goal(torch.zeros(1, dtype=torch.long, device=dev), xy.view(1, 2), yaw_t)
        dist = float(cmd.route_geodesic()[0])
        head = "" if yaw is None else f", facing {math.degrees(yaw):.0f} deg"
        self.status = f"Going to ({p[0]:.1f}, {p[1]:.1f}): {dist:.1f} m route{head}."
        print(f"[map] {self.status}", flush=True)
        return True

    # -- drawing
    def _bar(self, width: int) -> np.ndarray:
        bar = np.empty((self.BAR, width, 3), np.uint8)
        bar[:] = self.COL["bg"]
        x, self._buttons = 10, {}
        for name, label, _, key in self.TOOLS + (("quit", "Quit", (), "q"),):
            text = f"{label} [{key}]"
            w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 20
            col = self.COL["on"] if name == self.tool else (60, 60, 150) if name == "quit" else self.COL["btn"]
            cv2.rectangle(bar, (x, 7), (x + w, self.BAR - 7), col, -1)
            cv2.putText(bar, text, (x + 10, self.BAR - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COL["txt"], 1, cv2.LINE_AA)
            self._buttons[name] = (x, x + w)
            x += w + 8
        return bar

    def _map(self) -> np.ndarray:
        cmd, img = self.cmd, self.base.copy()
        for k in range(len(cmd.boxes)):
            if not bool(cmd.box_active[0, k]):
                continue
            c, yaw = cmd.box_xy[0, k].cpu().numpy(), float(cmd.box_yaw[0, k])
            hx, hy = cmd.box_half[k, :2].cpu().numpy()
            R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
            corners = np.array([self.to_px(c + R @ np.array([sx * hx, sy * hy]))
                                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], np.int32)
            if self._dyn(k):
                cv2.circle(img, self.to_px(c), max(4, int(0.28 * self.ppm)), self.COL["agent"], -1, cv2.LINE_AA)
                cv2.line(img, self.to_px(c), self.to_px(c + 0.5 * np.array([math.cos(yaw), math.sin(yaw)])),
                         self.COL["agent"], 2, cv2.LINE_AA)
            else:
                cv2.fillPoly(img, [corners], self.COL["box"])
                cv2.polylines(img, [corners], True, (20, 80, 150), 1, cv2.LINE_AA)
        xy = cmd.robot.data.root_pos_w.torch[0, :2].cpu().numpy()
        yaw = float(cmd.robot_yaw()[0])
        rp = self.to_px(xy)
        if self.path and abs(self.path[-1][0] - rp[0]) + abs(self.path[-1][1] - rp[1]) > 25:
            self.path = []                                               # reset to a new spawn
        if not self.path or abs(self.path[-1][0] - rp[0]) + abs(self.path[-1][1] - rp[1]) > 2:
            self.path.append(rp)
        if len(self.path) > 1:
            cv2.polylines(img, [np.array(self.path[-3000:], np.int32)], False, self.COL["path"], 2, cv2.LINE_AA)
        g = cmd.pos_command_w[0, :2].cpu().numpy()
        gp = self.to_px(g)
        cv2.circle(img, gp, int(0.5 * self.ppm), self.COL["goal"], 1, cv2.LINE_AA)
        cv2.drawMarker(img, gp, self.COL["goal"], cv2.MARKER_STAR, 16, 2, cv2.LINE_AA)
        if cmd.cfg.dock:
            gy = float(cmd.goal_yaw[0])
            cv2.arrowedLine(img, gp, self.to_px(g + 0.7 * np.array([math.cos(gy), math.sin(gy)])), self.COL["goal"], 2,
                            cv2.LINE_AA, tipLength=0.3)
        cv2.circle(img, rp, max(5, int(0.3 * self.ppm)), self.COL["robot"], -1, cv2.LINE_AA)
        cv2.arrowedLine(img, rp, self.to_px(xy + 0.7 * np.array([math.cos(yaw), math.sin(yaw)])), self.COL["robot"], 2,
                        cv2.LINE_AA, tipLength=0.4)
        if self.press is not None and self.drag is not None:
            cv2.drawMarker(img, self.press, self.COL["on"], cv2.MARKER_CROSS, 16, 2)
            if self.drag != self.press:
                cv2.arrowedLine(img, self.press, self.drag, self.COL["on"], 2, cv2.LINE_AA, tipLength=0.2)
        return img

    def _panel(self, h: int) -> np.ndarray:
        cmd = self.cmd
        pan = np.empty((h, self.PANEL, 3), np.uint8)
        pan[:] = (52, 48, 44)
        v = cmd.robot.data.root_lin_vel_b.torch[0, :2].norm().item()
        now = time.perf_counter()
        if self._t is not None:
            self._rt = 0.9 * self._rt + 0.1 * (self.uenv.step_dt / max(now - self._t, 1e-3))
        self._t = now
        self._n = getattr(self, "_n", 0) + 1
        if self._n % 100 == 0:
            print(f"[map] sim speed {self._rt:.2f}x real time", flush=True)
        rows = [("Route left", f"{float(cmd.route_geodesic()[0]):.1f} m"), ("Straight line", f"{float(cmd.goal_distance()[0]):.1f} m"),
                ("Speed", f"{v:.2f} m/s"), ("Sim speed", f"{self._rt:.2f}x real time")]
        y = 30
        cv2.putText(pan, "Robot", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COL["txt"], 1, cv2.LINE_AA)
        for a, b in rows:
            y += 26
            cv2.putText(pan, a, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
            cv2.putText(pan, b, (130, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COL["txt"], 1, cv2.LINE_AA)
        y += 40
        cv2.putText(pan, "Legend", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.COL["txt"], 1, cv2.LINE_AA)
        for name, col in (("robot + path", "robot"), ("goal + heading", "goal"), ("box / obstacle", "box"),
                          ("person / AMR", "agent"), ("rack / wall", "rack"), ("free floor", "floor")):
            y += 24
            cv2.rectangle(pan, (12, y - 11), (26, y + 2), self.COL[col], -1)
            cv2.putText(pan, name, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        y += 40
        for line in ("Left click: goal / place", "Drag: heading / rotate", "Right click: remove object",
                     "g, 1-4: tools   q, Esc: quit"):
            cv2.putText(pan, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
            y += 20
        return pan

    def show(self) -> bool:
        m = self._map()
        side = getattr(self.uenv, "_chase_rec", None)
        cols = [m, self._panel(m.shape[0])]
        if side is not None and side.last_img is not None:
            s = side.last_img[..., ::-1]
            s = cv2.resize(s, (int(s.shape[1] * m.shape[0] / s.shape[0]), m.shape[0]), interpolation=cv2.INTER_AREA)
            cols.append(np.ascontiguousarray(s))
        body = np.concatenate(cols, axis=1)
        status = np.empty((28, body.shape[1], 3), np.uint8)
        status[:] = self.COL["bg"]
        cv2.putText(status, self.status, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COL["txt"], 1, cv2.LINE_AA)
        cv2.imshow(self.WINDOW, np.concatenate([self._bar(body.shape[1]), body, status], axis=0))
        key = cv2.waitKey(1) & 0xFF
        for name, _, _, k in self.TOOLS:
            if key == ord(k):
                self._select(name)
        if key in (ord("q"), 27) or self.quit:
            return False
        try:
            if cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False
        return True


def run_waypoints(env, uenv, cmd, policy, hazard_model, obs, rec, out_dir: str, tag: str, gen: torch.Generator) -> None:
    """Env 0 visits ``--waypoints`` goals in a row; a collision, fall or timeout resets it to a new start."""
    if policy is None:
        raise SystemExit("--waypoints needs --controller policy")
    tm = uenv.termination_manager
    log, reached, resets, step, t0, chained = [], 0, 0, 0, 0, False
    start_geo = float(cmd.route_geodesic()[0])
    max_steps = int(args_cli.waypoints * args_cli.timeout_s / uenv.step_dt) * 3
    from humanoidnav_tasks.manager_based.navigation.mdp import warehouse as wh

    def nearest_obstacles() -> dict:
        """Distances [m] from the robot root to the nearest rack, static box and moving agent (env 0)."""
        xy = cmd.robot.data.root_pos_w.torch[:1, :2]
        i, j = cmd.nav.xy_to_cell(xy)
        out = {"rack_m": round(float(cmd.nav.clearance[i, j][0]), 2), "box_m": 99.0, "agent_m": 99.0}
        if cmd.boxes:
            q = wh._box_local(xy[:, None, None, :], cmd.box_xy[:1], cmd.box_yaw[:1])[0, 0]
            d = torch.linalg.norm((q.abs() - cmd.box_half[:, :2]).clamp_min(0.0), dim=-1)
            act = cmd.box_active[0]
            for key, m in (("box_m", act & ~cmd.dynamic), ("agent_m", act & cmd.dynamic)):
                if bool(m.any()):
                    out[key] = round(float(d[m].min()), 2)
        return out

    picker = MapPicker(uenv, cmd) if args_cli.click_map else GoalPicker(uenv, cmd) if args_cli.click else None
    wp_trace = {k: [] for k in ("xy", "yaw", "goal_xy", "box_xy", "box_on", "dynamic", "action", "vel", "hazard")} \
        if args_cli.trace else None
    holding = False
    while (reached < args_cli.waypoints and step < max_steps) or picker is not None:
        if not uenv.sim.is_playing() and not args_cli.headless:
            break
        if picker is not None:
            if not picker.show():
                break
            if picker.new_goal():
                holding, chained, t0, start_geo = False, True, step, float(cmd.route_geodesic()[0])
        near = nearest_obstacles()
        with torch.inference_mode():
            actions = policy(obs)
            if wp_trace is not None:
                xy0 = cmd.robot.data.root_pos_w.torch[0, :2]
                wp_trace["xy"].append(xy0.cpu())
                wp_trace["yaw"].append(cmd.robot_yaw()[0].cpu())
                wp_trace["goal_xy"].append(cmd.pos_command_w[0, :2].cpu())
                wp_trace["box_xy"].append(cmd.box_xy[0].cpu())
                wp_trace["box_on"].append(cmd.box_active[0].cpu())
                wp_trace["dynamic"].append(cmd.dynamic[0].cpu() if cmd.dynamic.dim() > 1 else cmd.dynamic.cpu())
                wp_trace["action"].append(actions[0].cpu())
                wp_trace["vel"].append(cmd.robot.data.root_lin_vel_b.torch[0, :2].cpu())
                if hazard_model is not None:
                    wp_trace["hazard"].append(torch.sigmoid(hazard_model.hazard_logits(obs[:1]))[0].cpu())
            if args_cli.speed_scale != 1.0 and float(cmd.goal_distance()[0]) > args_cli.speed_far_m:
                actions[:, 0] *= args_cli.speed_scale
            obs, _, dones, _ = env.step(actions)
            if hasattr(policy, "reset"):
                policy.reset(dones)
        step += 1
        if rec is not None and (args_cli.live or step <= args_cli.record):
            hazard = None
            if hazard_model is not None:
                with torch.inference_mode():
                    hazard = torch.sigmoid(hazard_model.hazard_logits(obs[: rec.n]))
            rec.step(dones[: rec.n], hazard=hazard)
            if args_cli.live:
                frame = rec.last[..., ::-1]
                cv2.imshow("robot camera (splat) | memory | hazard head | map", cv2.resize(frame, None, fx=1.5, fy=1.5))
                cv2.waitKey(1)
        if bool(dones[0]):
            why = next(n for n in ("collision", "fall_tilt", "fall_height", "time_out") if bool(tm.get_term(n)[0]))
            resets += 1
            log.append({"step": step, "waypoint": reached + 1, "outcome": why, "time_s": round((step - t0) * uenv.step_dt, 1),
                        "chained": chained, **near})
            print(f"[waypoints] {why} on the way to waypoint {reached + 1} after {(step - t0) * uenv.step_dt:.1f} s "
                  f"({'chained' if chained else 'fresh spawn'} leg; nearest rack {near['rack_m']} m, "
                  f"box {near['box_m']} m, moving agent {near['agent_m']} m); restarting from a new spawn", flush=True)
            chained = False
            t0, start_geo = step, float(cmd.route_geodesic()[0])
            continue
        if holding:
            continue
        if (step - t0) * uenv.step_dt > args_cli.timeout_s:
            resets += 1
            if picker is not None:
                print(f"[click] goal not reached in {args_cli.timeout_s:.0f} s; click a new one", flush=True)
                holding = True
                continue
            log.append({"step": step, "waypoint": reached + 1, "outcome": "timeout", "time_s": args_cli.timeout_s, "chained": chained})
            print(f"[waypoints] timeout on the way to waypoint {reached + 1} after {args_cli.timeout_s:.0f} s; "
                  "skipping to a new goal from here", flush=True)
            with torch.inference_mode():
                cmd.chain_goal(torch.zeros(1, dtype=torch.long, device=uenv.device), generator=gen,
                               resample=args_cli.new_obstacles, ahead=args_cli.goals_ahead)
            chained, t0, start_geo = True, step, float(cmd.route_geodesic()[0])
            continue
        done = cmd.docked()[0] if cmd.cfg.dock else cmd.goal_distance()[0] < 0.5
        if bool(done):
            reached += 1
            pos, yaw = float(cmd.goal_distance()[0]), math.degrees(abs(float(cmd.yaw_error()[0])))
            t = (step - t0) * uenv.step_dt
            log.append({"step": step, "waypoint": reached, "outcome": "reached", "time_s": round(t, 1), "route_m": round(start_geo, 2),
                        "pos_err_m": round(pos, 4), "yaw_err_deg": round(yaw, 2), "chained": chained})
            print(f"[waypoints] reached waypoint {reached}/{args_cli.waypoints}: {start_geo:.1f} m route in {t:.1f} s, "
                  f"position error {pos * 100:.1f} cm, heading error {yaw:.1f} deg", flush=True)
            if picker is not None:
                holding = True
                print("[click] holding at the goal; click the floor for the next one", flush=True)
                continue
            with torch.inference_mode():
                cmd.chain_goal(torch.zeros(1, dtype=torch.long, device=uenv.device), generator=gen,
                               resample=args_cli.new_obstacles, ahead=args_cli.goals_ahead)
            chained = True
            t0, start_geo = step, float(cmd.route_geodesic()[0])
    if rec is not None:
        rec.close()
    if wp_trace is not None:
        np.savez_compressed(os.path.join(out_dir, f"{tag}_wp_trace.npz"), step_dt=uenv.step_dt,
                            **{k: torch.stack(v).numpy() for k, v in wp_trace.items() if v})
    summary = {"waypoints": args_cli.waypoints, "reached": reached, "resets": resets, "steps": step, "log": log}
    with open(os.path.join(out_dir, f"{tag}_waypoints.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}), flush=True)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg):
    with launch_simulation(env_cfg, args_cli):
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, __import__("importlib.metadata").metadata.version("rsl-rl-lib"))
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.episode_length_s = args_cli.timeout_s
        env_cfg.commands.goal.debug_vis = False
        env_cfg.sim.device = args_cli.device or env_cfg.sim.device
        if args_cli.obstacle_prob is not None:
            env_cfg.commands.goal.obstacle_prob = args_cli.obstacle_prob
        hits = log_collisions(env_cfg)
        if args_cli.waypoints:
            # reaching a goal must not reset the robot; the loop below sets the next goal instead
            env_cfg.episode_length_s = args_cli.timeout_s * args_cli.waypoints
            env_cfg.terminations.goal_reached = None
            env_cfg.rewards.success = None
            env_cfg.curriculum = None
            env_cfg.commands.goal.debug_vis = True
            env_cfg.viewer.origin_type = "asset_root"
            env_cfg.viewer.asset_name = "robot"
            env_cfg.viewer.env_index = 0
            env_cfg.viewer.eye = (-3.0, -3.0, 3.0)
            env_cfg.viewer.lookat = (0.0, 0.0, 0.5)
        chase_every = 0
        if args_cli.chase:
            if not args_cli.waypoints:
                raise SystemExit("--chase needs --waypoints")
            import chase_view

            cw, ch = (int(v) for v in args_cli.chase_res.split("x"))
            chase_every = chase_view.add_camera(env_cfg, cw, ch, args_cli.chase_hfov, args_cli.chase_fps)

        if args_cli.controller == "policy":
            if not args_cli.checkpoint:
                raise SystemExit("--checkpoint is required for --controller policy")
            out_dir = args_cli.out or os.path.join(os.path.dirname(os.path.abspath(args_cli.checkpoint)), "eval")
        else:
            out_dir = args_cli.out or os.path.join("logs", "rsl_rl", "g1_warehouse_nav", f"eval_{args_cli.controller}")
        os.makedirs(out_dir, exist_ok=True)

        if args_cli.controller == "nav2" and args_cli.num_envs != 1:
            raise SystemExit("--controller nav2 drives one robot: use --num_envs 1")
        if args_cli.controller == "nav2" and args_cli.nav2_mode == "map":
            env_cfg.episode_length_s = 1800.0
            env_cfg.terminations.goal_reached = None
            # mapping: brushing a rack must not teleport the robot
            def no_collision(env, threshold: float, sensor_cfg, soft_steps: int = 0, hard_threshold: float = 300.0):
                return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

            env_cfg.terminations.collision.func = no_collision
            env_cfg.rewards.success = None
            env_cfg.curriculum = None
        if args_cli.lidar_shield or args_cli.controller == "nav2":
            from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg, patterns

            # Livox MID-360 on the G1 head, mounted upside down: 360 deg, -60..+10 deg, 0.1..40 m.
            env_cfg.scene.lidar = MultiMeshRayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Robot/torso_link",
                offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.40)),
                ray_alignment="yaw",
                pattern_cfg=patterns.LidarPatternCfg(
                    channels=24, vertical_fov_range=(-60.0, 10.0), horizontal_fov_range=(-180.0, 180.0),
                    horizontal_res=2.0,
                ),
                max_distance=10.0,
                mesh_prim_paths=[
                    MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="/World/Obstacles/mesh", track_mesh_transforms=False)
                ],
                update_period=env_cfg.sim.dt * env_cfg.decimation,
                debug_vis=False,
            )

        act_cfg = env_cfg.actions.pre_trained_policy_action
        print(f"[eval] walker command range {getattr(act_cfg, 'low_level_cmd_min', None)} .. "
              f"{getattr(act_cfg, 'low_level_cmd_clip', None)}", flush=True)
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        uenv = env.unwrapped
        cmd = uenv.command_manager.get_term("goal")

        policy = None
        hazard_model = None
        if args_cli.controller == "policy":
            from rsl_rl.runners import OnPolicyRunner

            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=uenv.device)
            if hasattr(runner.alg.actor, "hazard_logits"):
                hazard_model = runner.alg.actor
        from humanoidnav_tasks.rl.hazard import HazardShield

        hazard_shield = HazardShield.from_env(uenv.device) if hazard_model is not None else None
        if hazard_shield is not None:
            hazard_shield.set_limits(uenv)

        gen = torch.Generator(device=uenv.device).manual_seed(args_cli.seed)
        n_rows = args_cli.episodes + 4 * args_cli.num_envs
        xy, yaw, goal = cmd.sample_pairs(n_rows, generator=gen)
        cmd.eval_pairs = torch.cat([xy, yaw.unsqueeze(1), goal.float().unsqueeze(1)], dim=1)
        start_geo = cmd.nav.geodesic(goal, xy)
        n_boxes = torch.zeros(n_rows, dtype=torch.long)
        blocked = torch.zeros(n_rows, dtype=torch.bool)
        if cmd.boxes and env_cfg.commands.goal.obstacle_prob > 0:
            cmd.eval_obstacles = cmd.sample_obstacles(xy, goal, generator=gen)
            n_boxes = cmd.eval_obstacles[2].sum(1).cpu()
            blocked = cmd.eval_obstacles[2][:, :2].any(1).cpu()   # pallet / carton stack on the route

        shield = None
        if args_cli.shield:
            from humanoidnav_tasks.manager_based.navigation.config.g1 import warehouse_env_cfg as whc
            from humanoidnav_tasks.manager_based.navigation.mdp.safety_shield import DepthSafetyShield

            cam, cam_extra = camera_term(uenv)
            k = whc.K
            shield = DepthSafetyShield(cam.renderer.K, cam.camera.width, cam.camera.height,
                                       cmd_min=k.CMD_CLIP_MIN, cmd_max=k.CMD_CLIP_MAX)

        lidar = None
        if args_cli.lidar_shield:
            from humanoidnav_tasks.manager_based.navigation.config.g1 import warehouse_env_cfg as whc
            from humanoidnav_tasks.manager_based.navigation.mdp.safety_shield import LidarSafetyShield

            k = whc.K
            lidar = LidarSafetyShield(k.CMD_CLIP_MIN, k.CMD_CLIP_MAX, uenv.device,
                                      stop_below=0.12 if k.WALKER == "sonic" else 0.0)
            lidar_gen = torch.Generator(device=uenv.device).manual_seed(args_cli.seed + 1000)

        env.reset()
        obs = env.get_observations()
        tag = f"{args_cli.controller}{args_cli.tag}"
        rec = None
        if args_cli.record > 0 or (args_cli.waypoints and args_cli.live):
            rec = Recorder(uenv, cmd, os.path.join(out_dir, f"{tag}.mp4"), n_robots=1 if args_cli.waypoints else 4)
        shield_active = shield_steps = 0

        if args_cli.controller == "nav2" and args_cli.nav2_mode == "map":
            run_nav2_map(env, uenv, cmd, obs, out_dir, tag)
            os._exit(0)                                         # Isaac Sim shutdown can hang; the map is saved separately
        nav2 = Nav2Runner(uenv, cmd, args_cli.seed) if args_cli.controller == "nav2" else None

        if args_cli.waypoints:
            chase = None
            if args_cli.chase:
                chase = chase_view.ChaseRecorder(uenv, cmd, os.path.join(out_dir, f"{tag}_{args_cli.chase}.mp4"),
                                                 chase_every, cw, ch, args_cli.chase_hfov, args_cli.chase,
                                                 args_cli.stills_every, max_gaussians=args_cli.chase_gaussians)
                chase_view.install(uenv, chase)
                uenv._chase_rec = chase
            try:
                run_waypoints(env, uenv, cmd, policy, hazard_model, obs, rec, out_dir, tag, gen)
            finally:
                if chase is not None:
                    chase.close()
            if args_cli.click_map or args_cli.click:
                print(f"[map] closed; video in {out_dir}", flush=True)
                os._exit(0)                                     # Isaac Sim shutdown can hang; nothing left to save
            return

        outcome = torch.full((n_rows,), -1, dtype=torch.long)
        final_geo = torch.zeros(n_rows)
        final_pos_err = torch.zeros(n_rows)
        final_yaw_err = torch.zeros(n_rows)
        path_len = torch.zeros(n_rows)
        route_start = start_geo.cpu().clone()
        ep_time = torch.zeros(n_rows)
        hit_body = torch.full((n_rows,), -1, dtype=torch.long)
        hit_with = torch.full((n_rows,), -1, dtype=torch.long)
        hit_fault = torch.zeros(n_rows, dtype=torch.bool)
        hit_rclose = torch.zeros(n_rows)
        hit_aclose = torch.zeros(n_rows)
        env_path = torch.zeros(uenv.num_envs, device=uenv.device)
        env_steps = torch.zeros(uenv.num_envs, device=uenv.device)
        last_xy = cmd.robot.data.root_pos_w.torch[:, :2].clone()
        tm = uenv.termination_manager
        from humanoidnav_tasks.manager_based.navigation.mdp import warehouse as wh

        trace = {k: [] for k in ("row", "action", "vel", "yaw_rate", "tilt", "box_dist", "dyn_dist", "goal_dist", "yaw_err",
                                 "xy", "yaw", "goal_xy", "goal_yaw", "dyn_on", "box_xy", "box_on", "hazard")} \
            if args_cli.trace else None

        def trace_row(tr, rows, actions):
            """Per-env state before this step: commanded and actual base motion, tilt, obstacle distances."""
            data = cmd.robot.data
            xy = data.root_pos_w.torch[:, :2]
            q = wh._box_local(xy[:, None, None, :], cmd.box_xy, cmd.box_yaw)[:, 0]              # (N, K, 2)
            d = torch.linalg.norm((q.abs() - cmd.box_half[:, :2]).clamp_min(0.0), dim=-1)
            static = cmd.box_active & ~cmd.dynamic
            moving = cmd.box_active & cmd.dynamic
            far = torch.full_like(d, 99.0)

            def nearest(mask):
                if d.shape[1] == 0:
                    return torch.full((d.shape[0],), 99.0)
                return torch.where(mask, d, far).min(dim=1).values.cpu()

            tr["row"].append(rows.cpu())
            tr["action"].append(actions.cpu())
            tr["vel"].append(data.root_lin_vel_b.torch[:, :2].cpu())
            tr["yaw_rate"].append(data.root_ang_vel_b.torch[:, 2].cpu())
            tr["tilt"].append(torch.acos((-data.projected_gravity_b.torch[:, 2]).clamp(-1, 1)).cpu())
            tr["box_dist"].append(nearest(static))
            tr["dyn_dist"].append(nearest(moving))
            tr["goal_dist"].append(cmd.goal_distance().cpu())
            tr["yaw_err"].append(cmd.yaw_error().cpu())
            tr["xy"].append(xy.cpu())
            tr["yaw"].append(cmd.robot_yaw().cpu())
            tr["goal_xy"].append(cmd.pos_command_w[:, :2].cpu())
            tr["goal_yaw"].append(cmd.goal_yaw.cpu())
            tr["dyn_on"].append(moving.cpu())
            tr["box_xy"].append(cmd.box_xy.cpu())
            tr["box_on"].append(static.cpu())
            if hazard_model is not None:
                with torch.inference_mode():
                    tr["hazard"].append(torch.sigmoid(hazard_model.hazard_logits(obs)).cpu())
            else:
                tr["hazard"].append(torch.zeros(xy.shape[0], 1))

        step = 0
        max_steps = int(math.ceil(args_cli.episodes / args_cli.num_envs + 4) * env_cfg.episode_length_s / uenv.step_dt) + 10
        while (outcome[: args_cli.episodes] < 0).any() and step < max_steps:
            rows = cmd.eval_rows.clone()
            cur_xy = cmd.robot.data.root_pos_w.torch[:, :2]
            geo_before = cmd.route_geodesic(cur_xy)
            pos_err_before = cmd.goal_distance()
            yaw_err_before = cmd.yaw_error().abs()
            start_before = cmd.start_geodesic.clone()
            env_path += (cur_xy - last_xy).norm(dim=1)
            last_xy = cur_xy.clone()
            with torch.inference_mode():
                if args_cli.controller == "policy":
                    actions = policy(obs)
                    if hazard_shield is not None:
                        actions = hazard_shield.apply(hazard_model, obs, actions)
                        shield_active += int((hazard_shield.last_scale < 0.99).sum())
                        shield_steps += actions.shape[0]
                elif args_cli.controller in ("oracle", "mapnav"):
                    actions = oracle_action(cmd, cmd.goal_distance(), static_map=args_cli.controller == "mapnav")
                elif nav2 is not None:
                    actions = nav2.action()
                else:
                    actions = torch.zeros(uenv.num_envs, 3, device=uenv.device)
                if shield is not None:
                    if cam_extra:
                        cam(uenv, **cam.cfg.params)
                    pos, rot = cam.last_pose
                    robot = cmd.robot
                    actions = shield(actions, cam.last_depth, pos, rot, robot.data.root_pos_w.torch,
                                     robot.data.root_quat_w.torch)
                    shield_active += int((shield.last_scale < 0.99).sum())
                    shield_steps += actions.shape[0]
                if lidar is not None:
                    pts, ok = lidar_points(uenv, cmd, args_cli.lidar_noise, args_cli.lidar_dropout, lidar_gen)
                    robot = cmd.robot
                    actions = lidar(actions, pts, ok, robot.data.root_pos_w.torch, robot.data.root_quat_w.torch)
                    shield_active += int((lidar.last_scale < 0.99).sum())
                    shield_steps += actions.shape[0]
                if trace is not None:
                    trace_row(trace, rows, actions)
                obs, _, dones, _ = env.step(actions)
                if policy is not None and hasattr(policy, "reset"):
                    policy.reset(dones)
                if nav2 is not None and bool(dones[0]):
                    nav2.new_episode()
            step += 1
            env_steps += 1
            if rec is not None and step <= args_cli.record:
                hazard = None
                if hazard_model is not None:
                    with torch.inference_mode():
                        hazard = torch.sigmoid(hazard_model.hazard_logits(obs[: rec.n]))
                rec.step(dones[: rec.n], cam_fresh=shield is not None, hazard=hazard)
            done_ids = dones.nonzero().flatten()
            if len(done_ids):
                code = torch.full((len(done_ids),), 3, dtype=torch.long, device=uenv.device)
                code[tm.get_term("fall_tilt")[done_ids] | tm.get_term("fall_height")[done_ids]] = 2
                code[tm.get_term("collision")[done_ids]] = 1
                code[tm.get_term("goal_reached")[done_ids]] = 0
                r = rows[done_ids].cpu()
                valid = r >= 0
                outcome[r[valid]] = code.cpu()[valid]
                final_geo[r[valid]] = geo_before[done_ids].cpu()[valid]
                final_pos_err[r[valid]] = pos_err_before[done_ids].cpu()[valid]
                final_yaw_err[r[valid]] = yaw_err_before[done_ids].cpu()[valid]
                path_len[r[valid]] = env_path[done_ids].cpu()[valid]
                route_start[r[valid]] = start_before[done_ids].cpu()[valid]
                ep_time[r[valid]] = (env_steps[done_ids] * uenv.step_dt).cpu()[valid]
                if hits:
                    coll = (code == 1).cpu() & valid
                    hit_body[r[coll]] = hits["body"][done_ids].cpu()[coll]
                    hit_with[r[coll]] = hits["with"][done_ids].cpu()[coll]
                    hit_fault[r[coll]] = hits["fault"][done_ids].cpu()[coll]
                    hit_rclose[r[coll]] = hits["robot_closing"][done_ids].cpu()[coll]
                    hit_aclose[r[coll]] = hits["agent_closing"][done_ids].cpu()[coll]
                # the reset already moved these robots to their next start
                env_path[done_ids] = 0.0
                env_steps[done_ids] = 0.0
                last_xy[done_ids] = cmd.robot.data.root_pos_w.torch[done_ids, :2]
        if rec is not None:
            rec.close()
        if trace is not None:
            np.savez_compressed(
                os.path.join(out_dir, f"{tag}_trace.npz"), step_dt=uenv.step_dt,
                outcome=outcome.numpy(), outcome_names=np.array(OUTCOMES),
                **{k: torch.stack(v).numpy() for k, v in trace.items()},
            )

        res = outcome[: args_cli.episodes]
        done = res >= 0
        summary = {
            "controller": args_cli.controller,
            "checkpoint": args_cli.checkpoint,
            "obs_mode": os.environ.get("WH_OBS_MODE", "rgb"),
            "encoder": os.environ.get("WH_ENCODER", "dinov2_vits14"),
            "episodes": int(done.sum()),
            "timeout_s": args_cli.timeout_s,
            **{f"{name}_rate": float((res[done] == i).float().mean()) for i, name in enumerate(OUTCOMES)},
            "mean_start_geodesic_m": float(start_geo[: args_cli.episodes].mean()),
            "mean_final_geodesic_m": float(final_geo[: args_cli.episodes][done].mean()),
            "obstacle_prob": float(env_cfg.commands.goal.obstacle_prob),
            "mean_boxes": float(n_boxes[: args_cli.episodes].float().mean()),
            "shield": bool(args_cli.shield),
            "lidar_shield": bool(args_cli.lidar_shield),
            "hazard_shield": hazard_shield is not None,
            "shield_intervention_rate": shield_active / max(1, shield_steps),
        }
        E = args_cli.episodes
        success = (res == 0).float()
        # shortest route around the episode's boxes
        L = route_start[:E]
        spl = success * L / torch.maximum(path_len[:E], L).clamp_min(1e-6)
        summary["spl"] = float(spl[done].mean())
        if bool((res == 0).any()):
            ok = res == 0
            summary["success_path_ratio_median"] = float((path_len[:E][ok] / L[ok]).median())
            summary["success_time_s_median"] = float(ep_time[:E][ok].median())
            pe, ye = final_pos_err[:E][ok], torch.rad2deg(final_yaw_err[:E][ok])
            summary["success_pos_err_m_median"] = float(pe.median())
            summary["success_pos_err_m_p90"] = float(pe.quantile(0.9))
            summary["success_yaw_err_deg_median"] = float(ye.median())
            summary["success_yaw_err_deg_p90"] = float(ye.quantile(0.9))
        coll = (res == 1) & (hit_with[:E] >= 0)
        if hits and bool(coll.any()):
            n = max(1, int(done.sum()))
            summary["collision_with_rate"] = {w: float((hit_with[:E][coll] == k).sum()) / n for k, w in enumerate(wh.HIT_WITH)}
            bodies = [hits["names"][int(b)] for b in hit_body[:E][coll]]
            summary["collision_body_count"] = {b: bodies.count(b) for b in sorted(set(bodies), key=bodies.count, reverse=True)}
            summary["robot_fault_collision_rate"] = float(hit_fault[:E][coll].sum()) / n
            moving = coll & ((hit_with[:E] == 2) | (hit_with[:E] == 3))
            summary["moving_collision_robot_fault_share"] = float(hit_fault[:E][moving].float().mean()) \
                if bool(moving.any()) else 0.0
        body_name = lambda i: hits["names"][int(hit_body[i])] if hits and hit_body[i] >= 0 else ""   # noqa: E731
        with_name = lambda i: wh.HIT_WITH[int(hit_with[i])] if hit_with[i] >= 0 else ""                  # noqa: E731
        with open(os.path.join(out_dir, f"{tag}_episodes.csv"), "w") as f:
            f.write("row,outcome,start_geodesic_m,final_geodesic_m,path_m,time_s,boxes,route_blocked,spl,pos_err_m,"
                    "yaw_err_deg,hit_with,hit_body,robot_fault,robot_closing,agent_closing\n")
            for i in done.nonzero().flatten().tolist():
                c = int(res[i]) == 1
                f.write(f"{i},{OUTCOMES[int(res[i])]},{float(L[i]):.3f},{float(final_geo[i]):.3f},"
                        f"{float(path_len[i]):.3f},{float(ep_time[i]):.2f},{int(n_boxes[i])},{int(blocked[i])},"
                        f"{float(spl[i]):.4f},{float(final_pos_err[i]):.4f},"
                        f"{math.degrees(float(final_yaw_err[i])):.2f},{with_name(i)},{body_name(i)},"
                        f"{int(hit_fault[i]) if c else ''},{f'{float(hit_rclose[i]):.2f}' if c else ''},"
                        f"{f'{float(hit_aclose[i]):.2f}' if c else ''}\n")
        on_route = blocked[: args_cli.episodes] & done
        if bool(on_route.any()):
            summary["route_blocked_episodes"] = int(on_route.sum())
            for i, name in enumerate(OUTCOMES):
                summary[f"route_blocked_{name}_rate"] = float((res[on_route] == i).float().mean())
        with open(os.path.join(out_dir, f"{tag}_eval.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("[EVAL]", json.dumps(summary))
        env.close()


if __name__ == "__main__":
    main()
