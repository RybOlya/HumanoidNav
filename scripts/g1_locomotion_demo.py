"""Interactive keyboard-controlled G1 locomotion demo.

Controls (click a robot first to select it):
  Arrow UP    – walk forward (0.5 m/s)
  Arrow LEFT  – forward + turn left
  Arrow RIGHT – forward + turn right
  Arrow DOWN  – stop
  C           – toggle third-person / perspective camera
  ESC         – deselect robot

Usage:
    pixi run demo-g1

Or manually:
    pixi run ./scripts/isaacsim_python.sh scripts/g1_locomotion_demo.py \\
        --checkpoint logs/rsl_rl/g1_flat/<run>/model_3000.pt --viz kit
"""

import argparse
import os
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../external/IsaacLab/scripts"))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Keyboard-controlled G1 locomotion demo.")
parser.add_argument("--checkpoint", type=str, required=True,
                    help="Path to a trained G1 flat RSL-RL checkpoint (.pt)")
parser.add_argument("--num_envs", type=int, default=9, help="Number of parallel G1 robots")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim is up ──────────────────────────────────────────────────
import importlib.metadata as metadata

import torch
from rsl_rl.runners import OnPolicyRunner

import carb
import omni
from omni.kit.viewport.utility import get_viewport_from_window_name
from omni.kit.viewport.utility.camera_state import ViewportCameraState
from pxr import Gf, Sdf

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils.math import quat_apply

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg_PLAY
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1FlatPPORunnerCfg


class G1Demo:
    """Interactive G1 locomotion demo with keyboard velocity commands.

    Click any robot in the viewport to select it, then use arrow keys to drive it.
    The unselected robots continue following random velocity commands so you can
    compare the policy's behaviour across different starting conditions.
    """

    # Arrow-key → [v_x, v_y, ω_z, heading_cmd] tensor
    _FWD_SPEED = 0.5   # m/s forward
    _TURN_RATE = 0.6   # rad/s yaw

    def __init__(self):
        checkpoint = os.path.abspath(args_cli.checkpoint)
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        # ── Environment ──────────────────────────────────────────────────────
        env_cfg = G1FlatEnvCfg_PLAY()
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.scene.env_spacing = 3.0
        env_cfg.episode_length_s = 1_000_000   # never reset from timeout
        # Disable heading mode so wz is direct (not recomputed from heading error).
        # With heading_command=True, compute() overwrites wz every step,
        # making keyboard wz writes invisible.
        env_cfg.commands.base_velocity.heading_command = False
        env_cfg.commands.base_velocity.rel_heading_envs = 0.0
        # Allow full forward speed so keyboard feels responsive
        env_cfg.commands.base_velocity.ranges.lin_vel_x = (0.0, self._FWD_SPEED)
        env_cfg.commands.base_velocity.ranges.lin_vel_y = (-0.2, 0.2)
        env_cfg.commands.base_velocity.ranges.ang_vel_z = (-self._TURN_RATE, self._TURN_RATE)

        self.env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=env_cfg))
        self.device = self.env.unwrapped.device

        # ── Policy ───────────────────────────────────────────────────────────
        runner_cfg = G1FlatPPORunnerCfg()
        # handle_deprecated_rsl_rl_cfg removes deprecated keys (e.g. 'stochastic')
        # that older IsaacLab configs emit but the installed RSL-RL no longer accepts.
        runner_cfg = handle_deprecated_rsl_rl_cfg(runner_cfg, metadata.version("rsl-rl-lib"))
        runner = OnPolicyRunner(self.env, runner_cfg.to_dict(), log_dir=None, device=self.device)
        runner.load(checkpoint)
        self.policy = runner.get_inference_policy(device=self.device)

        # ── Keyboard commands tensor (N, 4): [vx, vy, wz, heading] ──────────
        self.commands = torch.zeros(args_cli.num_envs, 4, device=self.device)
        self.commands[:, :3] = self.env.unwrapped.command_manager.get_command("base_velocity")

        # ── Camera + selection state ─────────────────────────────────────────
        self._selected_id: int | None = None
        self._previous_selected_id: int | None = None
        self._camera_local_transform = torch.tensor([-2.5, 0.0, 0.8], device=self.device)
        self._prim_selection = omni.usd.get_context().get_selection()

        self._create_camera()
        self._setup_keyboard()

        print("\n" + "="*60)
        print("  G1 KEYBOARD LOCOMOTION DEMO")
        print("  Click a robot to select it, then:")
        print("    UP    = forward   LEFT  = forward+left")
        print("    RIGHT = forward+right  DOWN = stop")
        print("    C     = toggle camera  ESC  = deselect")
        print("="*60 + "\n")

    # ── Camera ───────────────────────────────────────────────────────────────

    def _create_camera(self):
        stage = get_current_stage()
        self.viewport = get_viewport_from_window_name("Viewport")
        self.camera_path = "/World/G1Camera"
        self.perspective_path = "/OmniverseKit_Persp"
        cam = stage.DefinePrim(self.camera_path, "Camera")
        cam.GetAttribute("focalLength").Set(8.5)
        coi = cam.GetProperty("omni:kit:centerOfInterest")
        if not coi or not coi.IsValid():
            cam.CreateAttribute(
                "omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d, True, Sdf.VariabilityUniform
            ).Set(Gf.Vec3d(0, 0, -10))
        self.viewport.set_active_camera(self.perspective_path)

    def _update_camera(self):
        """Follow the selected robot with a third-person chase camera."""
        if self._selected_id is None:
            return
        base_pos  = self.env.unwrapped.scene["robot"].data.root_pos_w.torch[self._selected_id]
        base_quat = self.env.unwrapped.scene["robot"].data.root_quat_w.torch[self._selected_id]
        cam_pos   = quat_apply(base_quat, self._camera_local_transform) + base_pos

        state = ViewportCameraState(self.camera_path, self.viewport)
        state.set_position_world(Gf.Vec3d(*cam_pos.tolist()), True)
        state.set_target_world(Gf.Vec3d(base_pos[0].item(), base_pos[1].item(), base_pos[2].item() + 0.6), True)

    # ── Keyboard ─────────────────────────────────────────────────────────────

    def _setup_keyboard(self):
        self._input = carb.input.acquire_input_interface()
        self._keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._on_key)
        v, r = self._FWD_SPEED, self._TURN_RATE
        self._key_map = {
            "UP":    torch.tensor([ v,  0.0,  0.0, 0.0], device=self.device),
            "DOWN":  torch.tensor([ 0.0, 0.0, 0.0, 0.0], device=self.device),
            "LEFT":  torch.tensor([ v,  0.0,  r,   0.0], device=self.device),
            "RIGHT": torch.tensor([ v,  0.0, -r,   0.0], device=self.device),
            "ZEROS": torch.tensor([ 0.0, 0.0, 0.0, 0.0], device=self.device),
        }

    def _set_vel_cmd(self, env_id: int, cmd: torch.Tensor) -> None:
        """Write vx/vy/wz directly into the command manager's internal buffer.

        heading_command is disabled in this demo, so wz is NOT recalculated
        by compute() and our value persists until the next key event.
        Both the visualisation arrow and the policy observation are sourced
        from vel_command_b, so this one write is sufficient.
        """
        cmd_term = self.env.unwrapped.command_manager.get_term("base_velocity")
        # Write all three components explicitly (clone to avoid aliasing).
        cmd_term.vel_command_b[env_id, 0] = cmd[0]   # vx
        cmd_term.vel_command_b[env_id, 1] = cmd[1]   # vy
        cmd_term.vel_command_b[env_id, 2] = cmd[2]   # wz (direct, no heading ctrl)

    def _on_key(self, event):
        if self._selected_id is None:
            return
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name in self._key_map:
                self.commands[self._selected_id] = self._key_map[event.input.name]
                self._set_vel_cmd(self._selected_id, self.commands[self._selected_id])
            elif event.input.name == "ESCAPE":
                self._prim_selection.clear_selected_prim_paths()
            elif event.input.name == "C":
                cur = self.viewport.get_active_camera()
                self.viewport.set_active_camera(
                    self.perspective_path if cur == self.camera_path else self.camera_path
                )
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            if event.input.name in self._key_map:
                self.commands[self._selected_id] = self._key_map["ZEROS"]
                self._set_vel_cmd(self._selected_id, self.commands[self._selected_id])

    # ── Selection ─────────────────────────────────────────────────────────────

    def update_selection(self):
        self._previous_selected_id = self._selected_id
        paths = self._prim_selection.get_selected_prim_paths()

        if not paths:
            self._selected_id = None
            self.viewport.set_active_camera(self.perspective_path)
        elif len(paths) == 1:
            parts = paths[0].split("/")
            if len(parts) >= 4 and parts[3].startswith("env_"):
                new_id = int(parts[3][4:])
                self._selected_id = new_id
                if new_id != self._previous_selected_id:
                    self.viewport.set_active_camera(self.camera_path)
                    print(f"  Selected robot env_{new_id:04d} — use arrow keys to drive")
            else:
                print("  (click on a robot prim, not the environment root)")

        # Release previously selected robot back to random commands
        if self._previous_selected_id is not None and self._previous_selected_id != self._selected_id:
            self.env.unwrapped.command_manager.reset([self._previous_selected_id])
            self.commands[:, :3] = self.env.unwrapped.command_manager.get_command("base_velocity")

        if self._selected_id is not None:
            self._update_camera()


def main():
    demo = G1Demo()
    obs, _ = demo.env.reset()

    while simulation_app.is_running():
        demo.update_selection()
        with torch.inference_mode():
            action = demo.policy(obs)
            obs, _, _, _ = demo.env.step(action)

            # Re-apply the keyboard command every frame so the command manager's
            # own resampling (which fires every ~8 s) doesn't overwrite our input.
            if demo._selected_id is not None:
                demo._set_vel_cmd(demo._selected_id, demo.commands[demo._selected_id])


if __name__ == "__main__":
    main()
    simulation_app.close()
