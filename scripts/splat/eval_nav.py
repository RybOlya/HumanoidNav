"""Evaluate a navigator in the splat scene on a fixed set of spawn/goal pairs.

Mirrors the Flexion comparison protocol: the same spawn and goal poses are
reused for every controller, and each episode ends in exactly one of
success / collision / fall / timeout.

Controllers:
    policy   an RSL-RL checkpoint (``--checkpoint``)
    oracle   scripted: follows the privileged geodesic direction (upper bound
             for the frozen walker)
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
parser.add_argument("--controller", choices=["policy", "oracle", "zero"], default="policy")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--episodes", type=int, default=1024)
parser.add_argument("--timeout_s", type=float, default=60.0)
parser.add_argument("--seed", type=int, default=0, help="seed of the evaluation pairs")
parser.add_argument("--record", type=int, default=0, help="record this many steps of env 0..3 to mp4")
parser.add_argument("--out", default=None, help="output directory (default: next to the checkpoint)")
parser.add_argument("--obstacle_prob", type=float, default=None,
                    help="place unscanned boxes on the route with this per-slot probability (default: knob)")
parser.add_argument("--shield", action="store_true", help="filter commands through the depth safety shield")
parser.add_argument("--tag", default="", help="suffix for the output files, e.g. _obstacles_shield")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + remaining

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


def oracle_action(cmd_term, goal_obs_dist: torch.Tensor) -> torch.Tensor:
    robot = cmd_term.robot
    xy = robot.data.root_pos_w.torch[:, :2]
    d = cmd_term.route_direction()
    near = goal_obs_dist < 1.0
    to_goal = cmd_term.pos_command_w[:, :2] - xy
    d = torch.where(near.unsqueeze(1), to_goal / to_goal.norm(dim=1, keepdim=True).clamp_min(1e-3), d)
    d3 = torch.cat([d, torch.zeros_like(d[:, :1])], dim=1)
    local = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_quat_w.torch), d3)
    err = torch.atan2(local[:, 1], local[:, 0])
    vx = 0.7 * torch.cos(err).clamp(0.0, 1.0) ** 2
    wz = (2.0 * err).clamp(-1.0, 1.0)
    return torch.stack([vx, torch.zeros_like(vx), wz], dim=1)


_EXTRA_CAM = {}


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

    def step(self, dones: torch.Tensor, cam_fresh: bool = False):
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
        tiles = []
        for k in range(self.n):
            t = cv2.resize(rgb[k], (rgb.shape[2] * 2, rgb.shape[1] * 2))
            cv2.rectangle(t, (0, 0), (t.shape[1] - 1, t.shape[0] - 1), colors[k], 4)
            tiles.append(t)
        while len(tiles) % 2:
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

    def close(self):
        if self.writer is not None:
            self.writer.release()
            cv2.imwrite(self.path.replace(".mp4", "_last.png"), self.last[..., ::-1])
            # OpenCV only writes MPEG-4 Part 2, which VS Code / browsers cannot play
            tmp = self.path.replace(".mp4", "_h264.mp4")
            ok = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", self.path, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-crf", "23", "-movflags", "+faststart", tmp]
            ).returncode == 0
            if ok:
                os.replace(tmp, self.path)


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

        if args_cli.controller == "policy":
            if not args_cli.checkpoint:
                raise SystemExit("--checkpoint is required for --controller policy")
            out_dir = args_cli.out or os.path.join(os.path.dirname(os.path.abspath(args_cli.checkpoint)), "eval")
        else:
            out_dir = args_cli.out or os.path.join("logs", "rsl_rl", "g1_warehouse_nav", f"eval_{args_cli.controller}")
        os.makedirs(out_dir, exist_ok=True)

        env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        uenv = env.unwrapped
        cmd = uenv.command_manager.get_term("goal")

        policy = None
        if args_cli.controller == "policy":
            from rsl_rl.runners import OnPolicyRunner

            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
            runner.load(args_cli.checkpoint)
            policy = runner.get_inference_policy(device=uenv.device)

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

        env.reset()
        obs = env.get_observations()
        tag = f"{args_cli.controller}{args_cli.tag}"
        rec = Recorder(uenv, cmd, os.path.join(out_dir, f"{tag}.mp4")) if args_cli.record > 0 else None
        shield_active = shield_steps = 0

        outcome = torch.full((n_rows,), -1, dtype=torch.long)
        final_geo = torch.zeros(n_rows)
        path_len = torch.zeros(n_rows)
        route_start = start_geo.cpu().clone()
        ep_time = torch.zeros(n_rows)
        env_path = torch.zeros(uenv.num_envs, device=uenv.device)
        env_steps = torch.zeros(uenv.num_envs, device=uenv.device)
        last_xy = cmd.robot.data.root_pos_w.torch[:, :2].clone()
        tm = uenv.termination_manager
        step = 0
        max_steps = int(math.ceil(args_cli.episodes / args_cli.num_envs + 4) * env_cfg.episode_length_s / uenv.step_dt) + 10
        while (outcome[: args_cli.episodes] < 0).any() and step < max_steps:
            rows = cmd.eval_rows.clone()
            cur_xy = cmd.robot.data.root_pos_w.torch[:, :2]
            geo_before = cmd.route_geodesic(cur_xy)
            start_before = cmd.start_geodesic.clone()
            env_path += (cur_xy - last_xy).norm(dim=1)
            last_xy = cur_xy.clone()
            with torch.inference_mode():
                if args_cli.controller == "policy":
                    actions = policy(obs)
                elif args_cli.controller == "oracle":
                    actions = oracle_action(cmd, cmd.goal_distance())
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
                obs, _, dones, _ = env.step(actions)
                if policy is not None and hasattr(policy, "reset"):
                    policy.reset(dones)
            step += 1
            env_steps += 1
            if rec is not None and step <= args_cli.record:
                rec.step(dones[: rec.n], cam_fresh=shield is not None)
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
                path_len[r[valid]] = env_path[done_ids].cpu()[valid]
                route_start[r[valid]] = start_before[done_ids].cpu()[valid]
                ep_time[r[valid]] = (env_steps[done_ids] * uenv.step_dt).cpu()[valid]
                # the reset already moved these robots to their next start
                env_path[done_ids] = 0.0
                env_steps[done_ids] = 0.0
                last_xy[done_ids] = cmd.robot.data.root_pos_w.torch[done_ids, :2]
        if rec is not None:
            rec.close()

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
        with open(os.path.join(out_dir, f"{tag}_episodes.csv"), "w") as f:
            f.write("row,outcome,start_geodesic_m,final_geodesic_m,path_m,time_s,boxes,route_blocked,spl\n")
            for i in done.nonzero().flatten().tolist():
                f.write(f"{i},{OUTCOMES[int(res[i])]},{float(L[i]):.3f},{float(final_geo[i]):.3f},"
                        f"{float(path_len[i]):.3f},{float(ep_time[i]):.2f},{int(n_boxes[i])},{int(blocked[i])},"
                        f"{float(spl[i]):.4f}\n")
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
