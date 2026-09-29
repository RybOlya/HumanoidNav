"""warehouse_knobs.py - THE ONLY FILE THE WAREHOUSE RESEARCH LOOP EDITS.

Tunables for the Flexion-style RGB navigation task in the Linden warehouse
splat (Isaac-Navigation-Warehouse-G1-v0). Read by:
  - source/.../config/g1/warehouse_env_cfg.py   (scene, obs, rewards, DR)
  - source/.../config/g1/agents/rsl_rl_warehouse_ppo_cfg.py (PPO)

Each value can be overridden for a single run with an environment variable
``WH_<NAME>`` (e.g. ``WH_OBS_MODE=blind``), so baselines can be trained
without editing this file.
"""

import json as _json
import os as _os


def _env(name, default):
    raw = _os.environ.get(f"WH_{name}")
    if raw is None:
        return default
    return type(default)(raw) if isinstance(default, (int, float, str)) and not isinstance(default, bool) \
        else _json.loads(raw)


# ---------------------------------------------------------------------------
# Perception
# ---------------------------------------------------------------------------
# "rgb":   splat render -> frozen DINOv2 -> PCA features (Flexion setup)
# "depth": splat expected depth, pooled to a coarse grid (depth baseline)
# "blind": no exteroception, goal + proprioception only
OBS_MODE: str = _env("OBS_MODE", "rgb")
# frozen image encoder for OBS_MODE=rgb: dinov2_vits14 | dinov3_vits16 | dinov3_vitb16
ENCODER: str = _env("ENCODER", "dinov2_vits14")
IMAGE_WIDTH: int = 224
IMAGE_HEIGHT: int = 126
CAMERA_HFOV_DEG: float = 90.0
CAMERA_PITCH_DEG: float = _env("CAMERA_PITCH_DEG", 15.0)     # looking down
CAMERA_OFFSET: list[float] = [0.06, 0.0, 0.42]             # in torso_link frame [m]
MAX_GAUSSIANS: int = 2_000_000
DEPTH_GRID: list[int] = [8, 14]                            # depth baseline pooling

# Domain randomisation (sim2real for RGB)
DR_BRIGHTNESS: float = _env("DR_BRIGHTNESS", 0.25)         # +- multiplicative
DR_CONTRAST: float = _env("DR_CONTRAST", 0.25)
DR_SATURATION: float = _env("DR_SATURATION", 0.3)
DR_CHANNEL_GAIN: float = _env("DR_CHANNEL_GAIN", 0.06)
DR_NOISE_STD: float = _env("DR_NOISE_STD", 0.02)
DR_CAM_PITCH_DEG: float = _env("DR_CAM_PITCH_DEG", 4.0)     # per-episode extrinsic jitter
DR_CAM_HEIGHT: float = _env("DR_CAM_HEIGHT", 0.03)

# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------
EPISODE_S: float = _env("EPISODE_S", 20.0)
GOAL_DIST_RANGE: list[float] = _env("GOAL_DIST_RANGE", [1.5, 8.0])   # geodesic [m]
SUCCESS_RADIUS: float = 0.5
SPAWN_CLEARANCE: float = 0.45
# Unscanned obstacles (pallet, carton stack, crate, pole) placed on / near the route:
# probability that each of the 4 slots is used in an episode. 0 = scan-only warehouse.
OBSTACLE_PROB: float = _env("OBSTACLE_PROB", 0.0)
# progress reward and critic route hint go around the boxes (false = scan-only route, through them)
ROUTE_AROUND_BOXES: bool = _env("ROUTE_AROUND_BOXES", True)
NUM_ENVS: int = _env("NUM_ENVS", 192)

# Low-level velocity clip (published Isaac-Velocity-Flat-G1 ranges)
CMD_CLIP_MAX: list[float] = [1.0, 0.5, 1.0]
CMD_CLIP_MIN: list[float] = [0.0, -0.5, -1.0]

# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------
PROGRESS_WEIGHT: float = _env("PROGRESS_WEIGHT", 2.0)       # per metre of geodesic progress
SUCCESS_WEIGHT: float = _env("SUCCESS_WEIGHT", 10.0)
COLLISION_WEIGHT: float = _env("COLLISION_WEIGHT", -10.0)   # non-foot contact (terminates)
FALL_WEIGHT: float = _env("FALL_WEIGHT", -10.0)
TIME_WEIGHT: float = _env("TIME_WEIGHT", -0.01)             # per nav step
ACTION_RATE_WEIGHT: float = _env("ACTION_RATE_WEIGHT", -0.01)
PROXIMITY_WEIGHT: float = _env("PROXIMITY_WEIGHT", -0.5)    # clearance < margin, privileged scan
PROXIMITY_MARGIN: float = 0.4

# ---------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------
NUM_STEPS_PER_ENV: int = _env("NUM_STEPS_PER_ENV", 24)
MAX_ITERATIONS: int = _env("MAX_ITERATIONS", 400)
SAVE_INTERVAL: int = 50
ACTOR_HIDDEN_DIMS: list[int] = [256, 128]
CRITIC_HIDDEN_DIMS: list[int] = [256, 128]
INIT_STD: float = _env("INIT_STD", 0.35)
LEARNING_RATE: float = _env("LEARNING_RATE", 5.0e-4)
CLIP_PARAM: float = 0.2
ENTROPY_COEF: float = _env("ENTROPY_COEF", 0.003)
NUM_LEARNING_EPOCHS: int = 5
NUM_MINI_BATCHES: int = 4
GAMMA: float = _env("GAMMA", 0.99)
LAM: float = 0.95
DESIRED_KL: float = 0.01
MAX_GRAD_NORM: float = 1.0
VALUE_LOSS_COEF: float = 1.0
