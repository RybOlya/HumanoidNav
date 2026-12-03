"""SONIC walker on flat ground: scripted velocity commands, tracking and falls.

Each robot plays the same script (stand, walk, turn, strafe, curve, stop); prints commanded vs
measured base velocity per segment and saves the trace.

    pixi run isaacsim-python scripts/sonic/test_walker.py --headless --num_envs 4
    pixi run isaacsim-python scripts/sonic/test_walker.py --num_envs 1 --viz kit      # watch it
"""

import argparse
import json
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--speed", type=float, default=0.5, help="forward speed of the walking segments [m/s]")
parser.add_argument("--segments", default=None,
                    help='JSON list of [seconds, vx, vy, wz, name] replacing the default script')
parser.add_argument("--kp", type=float, default=0.0, help="velocity PI proportional gain (0 = open loop)")
parser.add_argument("--ki", type=float, default=0.0, help="velocity PI integral gain [1/s]")
parser.add_argument("--out", default="research/warehouse/sonic_walker_test.json")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

import isaaclab.envs.mdp as mdp  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.utils.configclass import configclass  # noqa: E402

from humanoidnav_tasks.sonic.action import SonicVelocityActionCfg  # noqa: E402
from humanoidnav_tasks.sonic.robot import G1_SONIC_CFG  # noqa: E402

V = args_cli.speed
#: (seconds, vx, vy, wz)
SCRIPT = [
    (2.0, 0.0, 0.0, 0.0, "stand"),
    (5.0, V, 0.0, 0.0, "forward"),
    (4.0, 0.0, 0.0, 0.6, "turn left in place"),
    (4.0, V, 0.0, -0.4, "curve right"),
    (3.0, 0.0, 0.25, 0.0, "strafe left"),
    (3.0, 0.2, 0.0, 0.0, "slow forward"),
    (3.0, 0.0, 0.0, 0.0, "stop"),
]
if args_cli.segments:
    SCRIPT = [tuple(s) for s in json.loads(args_cli.segments)]


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane",
                                 physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0))
    robot = G1_SONIC_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


@configclass
class ActionsCfg:
    walk = SonicVelocityActionCfg(asset_name="robot", cmd_min=(-0.3, -0.4, -1.0), cmd_max=(1.0, 0.4, 1.0),
                                  vel_kp=args_cli.kp, vel_ki=args_cli.ki)


@configclass
class ObsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        vel = ObsTerm(func=mdp.base_lin_vel)

    policy = PolicyCfg()


@configclass
class EventsCfg:
    reset = EventTerm(func=mdp.reset_scene_to_default, mode="reset")


@configclass
class EnvCfg(ManagerBasedEnvCfg):
    scene = SceneCfg(num_envs=args_cli.num_envs, env_spacing=3.0)
    actions = ActionsCfg()
    observations = ObsCfg()
    events = EventsCfg()

    def __post_init__(self):
        self.sim.dt = 0.005
        self.decimation = 40            # 5 Hz commands, as the navigator
        self.sim.render_interval = 4
        self.viewer.eye, self.viewer.lookat = (4.0, 4.0, 2.5), (0.0, 0.0, 0.6)


def main() -> None:
    cfg = EnvCfg()
    if True:
        env = ManagerBasedEnv(cfg)
        env.reset()
        robot, term = env.scene["robot"], env.action_manager.get_term("walk")
        n, dt = env.num_envs, env.step_dt
        rows, t0 = [], time.time()
        fallen = torch.zeros(n, dtype=torch.bool, device=env.device)
        for dur, vx, vy, wz, name in SCRIPT:
            cmd = torch.tensor([[vx, vy, wz]], device=env.device).repeat(n, 1)
            meas, steps = [], int(round(dur / dt))
            for k in range(steps):
                env.step(cmd)
                d = robot.data
                fallen |= d.root_pos_w.torch[:, 2] < 0.45
                if k >= steps // 2:
                    meas.append(torch.cat([d.root_lin_vel_b.torch[:, :2], d.root_ang_vel_b.torch[:, 2:]], 1))
            m = torch.stack(meas).mean(0)
            row = {"segment": name, "cmd": [vx, vy, wz], "measured_mean": m.mean(0).cpu().numpy().round(3).tolist(),
                   "measured_std_over_robots": m.std(0).cpu().numpy().round(3).tolist() if n > 1 else None,
                   "height_m": round(float(robot.data.root_pos_w.torch[:, 2].mean()), 3), "fallen": int(fallen.sum())}
            rows.append(row)
            print(f"[sonic] {name:20s} cmd {vx:+.2f} {vy:+.2f} {wz:+.2f} | second half vx {row['measured_mean'][0]:+.2f} "
                  f"vy {row['measured_mean'][1]:+.2f} wz {row['measured_mean'][2]:+.2f} | height {row['height_m']:.2f} m "
                  f"| fallen {row['fallen']}/{n}", flush=True)
        wall = time.time() - t0
        sim_s = sum(r[0] for r in SCRIPT)
        summary = {"num_envs": n, "sim_s": sim_s, "wall_s": round(wall, 1), "replans": term.replans, "segments": rows}
        print(f"[sonic] {sim_s:.0f} s simulated in {wall:.0f} s wall, {term.replans} planner calls", flush=True)
        os.makedirs(os.path.dirname(args_cli.out) or ".", exist_ok=True)
        with open(args_cli.out, "w") as f:
            json.dump(summary, f, indent=2)
        env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
