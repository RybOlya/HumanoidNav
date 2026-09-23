"""Export a trained G1 flat RSL-RL checkpoint to TorchScript.

PreTrainedPolicyAction (used in nav training) expects torch.jit.load(),
not a raw RSL-RL state-dict. This script converts one to the other.

Usage (from project root):
    pixi run ./scripts/isaacsim_python.sh scripts/export_g1_policy.py \\
        --checkpoint logs/rsl_rl/g1_flat/<run>/model_2999.pt \\
        --out assets/policies/g1_flat_policy.pt

Then:
    export HUMANOIDNAV_G1_POLICY=$(pwd)/assets/policies/g1_flat_policy.pt
    pixi run train-nav-g1-room --num_envs 64
"""

from __future__ import annotations

import argparse
import os
import sys

# ── AppLauncher (headless – we just need the simulation context for imports) ─
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True,
                    help="Path to RSL-RL .pt checkpoint from train-g1-flat")
parser.add_argument("--out", default="assets/policies/g1_flat_policy.pt",
                    help="Output TorchScript file path")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True          # no viewport needed

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim is initialised ────────────────────────────────────────
import importlib.metadata as metadata

import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401 — registers all task gym IDs

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg_PLAY
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg


def main() -> None:
    checkpoint = os.path.abspath(args_cli.checkpoint)
    out_path   = os.path.abspath(args_cli.out)

    if not os.path.isfile(checkpoint):
        print(f"[ERROR] Checkpoint not found: {checkpoint}")
        sys.exit(1)

    print(f"[export] Loading checkpoint : {checkpoint}")

    # Minimal env (1 robot, headless) to satisfy runner constructor.
    env_cfg = G1FlatEnvCfg_PLAY()
    env_cfg.scene.num_envs = 1
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg))

    runner_cfg = G1FlatPPORunnerCfg()
    runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, metadata.version("rsl-rl-lib"))

    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=None, device=env.unwrapped.device)
    runner.load(checkpoint)

    # Export actor to TorchScript (the format PreTrainedPolicyAction expects).
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    runner.export_policy_to_jit(os.path.dirname(out_path), filename=os.path.basename(out_path))

    print(f"[export] TorchScript policy saved to : {out_path}")
    print(f"[export] Next step:")
    print(f"           export HUMANOIDNAV_G1_POLICY={out_path}")
    print(f"           pixi run train-nav-g1-room --num_envs 64")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
