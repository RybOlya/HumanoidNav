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
# lighting different from the scan day (splat.augment.LightingDR; 0 = off):
DR_LIGHT_POOLS: float = _env("DR_LIGHT_POOLS", 0.0)         # world-locked bright/dark pools, gain exp(+-a)
DR_EXPOSURE_EV: float = _env("DR_EXPOSURE_EV", 0.0)         # per-episode exposure +- EV, clipped at white
DR_GAMMA: float = _env("DR_GAMMA", 0.0)                     # tone curve exponent in [1/(1+g), 1+g]
DR_WHITE_BALANCE: float = _env("DR_WHITE_BALANCE", 0.0)     # warm / cool colour temperature shift
DR_DARK_PROB: float = _env("DR_DARK_PROB", 0.0)             # episodes with the hall lights mostly off
DR_LAMP: bool = _env("DR_LAMP", False)                      # robot-mounted lamp lights dark episodes
DR_LAMP_FOV_DEG: float = _env("DR_LAMP_FOV_DEG", 35.0)
DR_LAMP_RANGE: float = _env("DR_LAMP_RANGE", 2.0)           # m at which the lamp matches normal lighting
DR_AUTO_EXPOSURE: float = _env("DR_AUTO_EXPOSURE", 0.0)     # camera auto-exposure strength (0-1)
DR_LOWLIGHT_NOISE: float = _env("DR_LOWLIGHT_NOISE", 0.0)   # shot noise, grows with the exposure gain
DR_CAM_PITCH_DEG: float = _env("DR_CAM_PITCH_DEG", 4.0)     # per-episode extrinsic jitter
DR_CAM_HEIGHT: float = _env("DR_CAM_HEIGHT", 0.03)
# share of cardboard / wrap / crate / carton boxes textured with photo tiles cut from splat views of the
# scanned racks, instead of the procedural texture (0 = procedural only)
BOX_PHOTO_PROB: float = _env("BOX_PHOTO_PROB", 0.0)
# per-episode probability that the camera features arrive one nav step (0.2 s) late
DR_CAM_DELAY_PROB: float = _env("DR_CAM_DELAY_PROB", 0.0)
# camera feature vectors of the last CAMERA_HISTORY nav steps in the actor input (0 = current only), so
# the MLP can see motion (an approaching person); the BEV memory only keeps the latest position
CAMERA_HISTORY: int = _env("CAMERA_HISTORY", 0)

# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------
EPISODE_S: float = _env("EPISODE_S", 20.0)
GOAL_DIST_RANGE: list[float] = _env("GOAL_DIST_RANGE", [1.5, 8.0])   # geodesic [m]
SUCCESS_RADIUS: float = 0.5
# Walker under the navigator: "isaac" (Isaac-Velocity-Flat-G1 policy) or "sonic" (GEAR-SONIC
# planner + motion tracker, humanoidnav_tasks.sonic)
WALKER: str = _env("WALKER", "isaac")
# Docking: the goal is a pose (xy + heading). Success = within DOCK_RADIUS and DOCK_YAW_DEG, held
# DOCK_HOLD_S; a curriculum tightens from 0.5 m / any heading as the success rate allows.
DOCK: bool = _env("DOCK", False)
# final position tolerance [m]; a P controller on the true pose settles 6-7 cm off, so 5 cm is out of
# reach. SONIC can't step slower than ~0.2 m/s, so its tolerance is looser.
DOCK_RADIUS: float = _env("DOCK_RADIUS", 0.25 if WALKER == "sonic" else 0.10)
DOCK_YAW_DEG: float = _env("DOCK_YAW_DEG", 20.0 if WALKER == "sonic" else 15.0)   # final heading tolerance [deg]
# SONIC only: within SONIC_DOCK_ENTER m of the goal the navigator hands over to the planner's
# pose (specific-target) input, re-anchored every step
SONIC_DOCK: bool = _env("SONIC_DOCK", False)
SONIC_DOCK_ENTER: float = _env("SONIC_DOCK_ENTER", 0.5)
DOCK_HOLD_S: float = _env("DOCK_HOLD_S", 1.0)
DOCK_FACE_PROB: float = _env("DOCK_FACE_PROB", 0.7)        # goal heading faces the nearest rack, else uniform
DOCK_LEVEL: float | None = _env("DOCK_LEVEL", None)        # fixed level (1 = final tolerance) for evaluation
DOCK_PROGRESS_WEIGHT: float = _env("DOCK_PROGRESS_WEIGHT", 10.0)  # per metre of docking potential
DOCK_YAW_WEIGHT: float = _env("DOCK_YAW_WEIGHT", 1.0)      # heading error in the potential [m per rad]
# heading tolerance at curriculum level 0; 180 lets position alone succeed and the heading is never learned
DOCK_YAW_START_DEG: float = _env("DOCK_YAW_START_DEG", 45.0)
# Waypoint chaining: on success, with this probability the episode goes on with a new goal from the
# reached pose (docked at a rack, memory and moving agents kept) instead of a reset, up to CHAIN_MAX
# times per episode; each leg gets the full EPISODE_S. 0 = every success resets (as before).
CHAIN_PROB: float = _env("CHAIN_PROB", 0.0)
CHAIN_MAX: int = _env("CHAIN_MAX", 3)
# share of training routes that start NEAR_GOAL_RANGE m from the goal with a random heading (docking
# practice; SGS "Near-Goal" resets). Evaluation routes are unaffected.
NEAR_GOAL_PROB: float = _env("NEAR_GOAL_PROB", 0.0)
NEAR_GOAL_RANGE: list[float] = _env("NEAR_GOAL_RANGE", [0.5, 1.5])
# Success-guided sampling (Zhang et al., CoRL 2026): training routes come from a fixed bank of SGS_ROWS
# (spawn, goal, heading, boxes, moving agents); each keeps its last SGS_HISTORY outcomes, and rows near
# SGS_TARGET success are drawn most. SGS_REFRESH_FRAC of the rows is redrawn every SGS_REFRESH_EVERY
# finished episodes. Off = uniform routes (as before).
SGS: bool = _env("SGS", False)
SGS_ROWS: int = _env("SGS_ROWS", 1024)     # ~25 episodes per iteration at 64 robots: ~12 visits per row per 500 it
SGS_HISTORY: int = _env("SGS_HISTORY", 12)
SGS_TARGET: float = _env("SGS_TARGET", 0.5)
SGS_KAPPA: float = _env("SGS_KAPPA", 5.0)
SGS_EPS: float = _env("SGS_EPS", 1e-3)
SGS_TEMPERATURE: float = _env("SGS_TEMPERATURE", 2.0)
SGS_REFRESH_EVERY: int = _env("SGS_REFRESH_EVERY", 2048)
SGS_REFRESH_FRAC: float = _env("SGS_REFRESH_FRAC", 0.05)
SPAWN_CLEARANCE: float = 0.45
# Unscanned obstacles (pallet, carton stack, crate, pole) placed on / near the route:
# probability that each of the 4 slots is used in an episode. 0 = scan-only warehouse.
OBSTACLE_PROB: float = _env("OBSTACLE_PROB", 0.0)
# start density (x OBSTACLE_PROB and DYNAMIC_PROB) of the obstacle curriculum; 1 = off
OBSTACLE_LEVEL_INIT: float = _env("OBSTACLE_LEVEL_INIT", 1.0)
# extra small slots (carton, larger carton, flat tote, bollard; 0-4) on the route, same probability
SMALL_BOXES: int = _env("SMALL_BOXES", 0)
# moving obstacles walking the aisles (0-3: person, second person, AMR), each used with DYNAMIC_PROB
DYNAMIC: int = _env("DYNAMIC", 0)
DYNAMIC_PROB: float = _env("DYNAMIC_PROB", 0.7)
DYNAMIC_ATTENTIVE: float = _env("DYNAMIC_ATTENTIVE", 0.5)   # share that stop for the robot
# share that sidestep the robot (social-force style, veer off its side and slow to 70%) instead of
# stopping or walking through; overrides ATTENTIVE for those agents
DYNAMIC_REACT: float = _env("DYNAMIC_REACT", 0.0)
# "script": the rule-based walkers above; "sfm": social-force pedestrians (goal along the aisle route,
# repulsion from the robot, each other, racks and boxes; all of them react to the robot)
DYNAMIC_MODEL: str = _env("DYNAMIC_MODEL", "script")
SCENE_LAYOUT: str = _env("SCENE_LAYOUT", "stress")
# draw people in the robot camera as animated walk sprites (assets/people/sprites.npz) instead of textured boxes
PEOPLE_SPRITES: bool = _env("PEOPLE_SPRITES", False)
# share walking head-on towards the robot's start; the rest cross to random goals
DYNAMIC_HEAD_ON: float = _env("DYNAMIC_HEAD_ON", 0.6)
# walking speed ranges of the people and the AMR [m/s]
PERSON_SPEED: list[float] = _env("PERSON_SPEED", [0.5, 1.4])
AMR_SPEED: list[float] = _env("AMR_SPEED", [0.4, 1.0])
# moving agents and boxes start at least this far along the route from the robot [m]
DYNAMIC_MIN_AHEAD: float = _env("DYNAMIC_MIN_AHEAD", 3.0)
BOX_MIN_AHEAD: float = _env("BOX_MIN_AHEAD", 1.3)
# whole-body margins: route keeps off boxes and racks; boxes leave a passage for a disc of BOX_PASS_RADIUS
ROUTE_BOX_BLOCKED: float = _env("ROUTE_BOX_BLOCKED", 0.2)
ROUTE_BOX_SOFT: float = _env("ROUTE_BOX_SOFT", 0.5)
ROUTE_RACK_SOFT: float = _env("ROUTE_RACK_SOFT", 0.0)
ROUTE_RACK_SOFT_COST: float = _env("ROUTE_RACK_SOFT_COST", 0.0)
BOX_PASS_RADIUS: float = _env("BOX_PASS_RADIUS", 0.4)
# SONIC arm reference blended towards a tucked pose (0 = planner's arm swing, 1 = fully tucked)
SONIC_ARM_TUCK: float = _env("SONIC_ARM_TUCK", 0.0)
# PI correction of the SONIC planner request from the measured body velocity (0 = open loop)
SONIC_VEL_KP: float = _env("SONIC_VEL_KP", 0.0)
SONIC_VEL_KI: float = _env("SONIC_VEL_KI", 0.0)
# crowd curriculum (1 = off): start level; low levels slow every agent to 50% and make more react.
# Rises by 0.05 per 512 episodes while < 6% end on a person / AMR, falls while > 12% do
CROWD_LEVEL_INIT: float = _env("CROWD_LEVEL_INIT", 1.0)
# progress reward and critic route hint go around the boxes (false = scan-only route, through them)
ROUTE_AROUND_BOXES: bool = _env("ROUTE_AROUND_BOXES", True)
NUM_ENVS: int = _env("NUM_ENVS", 192)

# Low-level velocity clip: published Isaac-Velocity-Flat-G1 ranges; for SONIC a safety envelope
# (ASENA caps at 0.35 m/s; a bit faster here)
if WALKER == "sonic":
    CMD_CLIP_MAX: list[float] = _env("CMD_CLIP_MAX", [0.6, 0.3, 0.8])
    CMD_CLIP_MIN: list[float] = _env("CMD_CLIP_MIN", [0.0, -0.3, -0.8])
else:
    CMD_CLIP_MAX: list[float] = _env("CMD_CLIP_MAX", [1.0, 0.5, 1.0])
    CMD_CLIP_MIN: list[float] = _env("CMD_CLIP_MIN", [0.0, -0.5, -1.0])
# Largest command change per 0.2 s nav step [vx, vy, wz]; None = off. The traced falls follow
# 0 <-> 1 m/s forward and full-range yaw flips within one step (fall_analysis/README.md).
CMD_MAX_STEP: list[float] | None = _env("CMD_MAX_STEP", None)
# penalty per unit of raw policy output outside CMD_CLIP_MIN..MAX (e.g. asking to walk backwards)
CMD_OOB_WEIGHT: float = _env("CMD_OOB_WEIGHT", 0.0)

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
# root closer than the margin to a rack or wall on the scene map (all heights, unlike the 3-ray scan);
# rack collisions happen at 0.21-0.25 m, every goal is >= 0.45 m from a rack
RACK_CLEAR_WEIGHT: float = _env("RACK_CLEAR_WEIGHT", 0.0)
RACK_CLEAR_MARGIN: float = _env("RACK_CLEAR_MARGIN", 0.4)
# feet (ankle_roll_link) closer than the margin to an unscanned box footprint; warns before a trip
FOOT_PROXIMITY_WEIGHT: float = _env("FOOT_PROXIMITY_WEIGHT", 0.0)
FOOT_PROXIMITY_MARGIN: float = _env("FOOT_PROXIMITY_MARGIN", 0.3)
# root closer than the margin to a person's or the AMR's footprint. Moving agents caused 70% of the
# collisions of model_5048 (seed 11), mostly in the first 6 s; FOOT_PROXIMITY only warns within 0.3 m.
# Attentive agents stop 1.2 m in front of the robot, outside the margin.
AGENT_PROXIMITY_WEIGHT: float = _env("AGENT_PROXIMITY_WEIGHT", 0.0)
AGENT_PROXIMITY_MARGIN: float = _env("AGENT_PROXIMITY_MARGIN", 0.8)
# the same proximity times planar speed / 0.4 m/s: slow down next to people and AMRs
AGENT_SPEED_WEIGHT: float = _env("AGENT_SPEED_WEIGHT", 0.0)
AGENT_SPEED_MARGIN: float = _env("AGENT_SPEED_MARGIN", 1.5)
# SNAP-style social cost (arXiv:2611.03498): sum of exp(-alpha * gap) over moving agents in a view cone
SOCIAL_WEIGHT: float = _env("SOCIAL_WEIGHT", 0.0)
SOCIAL_ALPHA: float = _env("SOCIAL_ALPHA", 1.5)            # 1/m
SOCIAL_MAX_DIST: float = _env("SOCIAL_MAX_DIST", 4.0)      # m
SOCIAL_HALF_FOV_DEG: float = _env("SOCIAL_HALF_FOV_DEG", 70.0)
# knees and wrists closer than the margin to a rack, box or agent (Run 21: they make 82 of 90 first
# contacts; the route treats the robot as a 0.4 m disc); LIMB_CRITIC adds their gaps to the critic
LIMB_CLEAR_WEIGHT: float = _env("LIMB_CLEAR_WEIGHT", 0.0)
LIMB_CLEAR_MARGIN: float = _env("LIMB_CLEAR_MARGIN", 0.25)
LIMB_CRITIC: bool = _env("LIMB_CRITIC", False)
# soft contacts: a non-foot contact ends the episode only after SOFT_CONTACT_STEPS nav steps in a row
# (or above 300 N), so the policy learns to recover from a brush; each contact step costs
# CONTACT_STEP_WEIGHT. 0 = first contact ends it (keep 0 for evaluation)
SOFT_CONTACT_STEPS: int = _env("SOFT_CONTACT_STEPS", 0)
CONTACT_STEP_WEIGHT: float = _env("CONTACT_STEP_WEIGHT", 0.0)

# ---------------------------------------------------------------------------
# PPO
# ---------------------------------------------------------------------------
NUM_STEPS_PER_ENV: int = _env("NUM_STEPS_PER_ENV", 24)
MAX_ITERATIONS: int = _env("MAX_ITERATIONS", 400)
SAVE_INTERVAL: int = 50
ACTOR_HIDDEN_DIMS: list[int] = [256, 128]
# Actor memory (all train from scratch; checkpoints of the MLP actor do not load):
#   ""    memoryless MLP (current frame only)
#   "gru" | "lstm"  implicit recurrent memory (GaussGym / LP-NavOA style baseline)
#   "bev" explicit ego-centric BEV feature memory, odometry-warped, CNN encoder
MEMORY: str = _env("MEMORY", "")
ACTOR_RNN_HIDDEN: int = _env("ACTOR_RNN_HIDDEN", 256)
MEMORY_FEAT_DIM: int = _env("MEMORY_FEAT_DIM", 16)          # patch PCA components stored per cell
MEMORY_SIZE: int = _env("MEMORY_SIZE", 32)                  # cells per side
MEMORY_RES: float = _env("MEMORY_RES", 0.125)               # m per cell -> 4 m x 4 m
MEMORY_BACK: float = _env("MEMORY_BACK", 1.0)               # m of the grid behind the base
MEMORY_DECAY: float = _env("MEMORY_DECAY", 0.99)            # confidence per nav step when unseen
ODOM_SCALE_STD: float = _env("ODOM_SCALE_STD", 0.02)        # odometry noise for the warp
ODOM_YAW_STD: float = _env("ODOM_YAW_STD", 0.005)           # rad per nav step
# per-episode odometry drift for the warp (std of a scale error, std of a yaw bias in rad per nav step);
# 0.03 / 0.001 is roughly leg odometry (3% of distance, 0.3 deg/s), lidar odometry is better
ODOM_SCALE_BIAS: float = _env("ODOM_SCALE_BIAS", 0.0)
ODOM_YAW_BIAS: float = _env("ODOM_YAW_BIAS", 0.0)
# the actor's base_lin_vel as an onboard estimate (true + per-episode bias + noise, m/s) instead of the
# simulator's exact value, which the real robot cannot measure
LIN_VEL_EST: bool = _env("LIN_VEL_EST", False)
LIN_VEL_STD: float = _env("LIN_VEL_STD", 0.05)
LIN_VEL_BIAS: float = _env("LIN_VEL_BIAS", 0.05)
# build the BEV memory (plus a camera-colour copy) for videos even if the policy does not observe it
MEMORY_VIS: bool = _env("MEMORY_VIS", False)
# project into the memory with the calibrated camera pose, not the randomized one (as on the real robot)
MEMORY_NOMINAL_CAM: bool = _env("MEMORY_NOMINAL_CAM", False)
# auxiliary hazard head on the memory CNN, supervised with true occupancy (MEMORY=bev only);
# loss weight: WH_HAZARD_COEF (read by humanoidnav_tasks.rl.hazard.HazardPPO)
HAZARD_AUX: bool = _env("HAZARD_AUX", False)
# second hazard channel: occupancy HAZARD_FORECAST_S later (moving agents advanced at their velocity);
# HAZARD_TO_ACTOR feeds the head's predictions (pooled to 8 x 8 per channel, no gradient) to the actor
# MLP, so the policy reads the map it predicts (SNAP) instead of it only shaping the encoder
HAZARD_FORECAST_S: float = _env("HAZARD_FORECAST_S", 0.0)
HAZARD_TO_ACTOR: bool = _env("HAZARD_TO_ACTOR", False)
# RGB safety shield from the hazard head's own prediction (needs HAZARD_AUX): the speed is capped by the
# free distance along the commanded direction in the predicted grid. Read by rl.hazard.HazardShield,
# in training (the shield is part of the environment) and in eval_nav.py:
#   WH_HAZARD_SHIELD=1, WH_HAZARD_SHIELD_THRESHOLD (p, 0.5), _STOP (m kept free, 0.2), _HORIZON (s, 0.7)
#   WH_HAZARD_SHIELD_PENALTY (training only, 0): reward cost per step x the share of speed the shield removed
HAZARD_SHIELD: bool = _env("HAZARD_SHIELD", False)
# Training snapshots for plots/videos (rl.hazard.HazardPPO): every WH_SNAPSHOT_EVERY iterations (50,
# 0 = off) the rollout of the first WH_SNAPSHOT_ENVS robots (4) goes to <run>/snapshots/it_<n>.npz.
# Logged every iteration: Curriculum/collisions/with_* and body_* (what the robots hit).
# Teacher-student (humanoidnav_tasks.rl.distill):
#   ""        plain PPO (as before)
#   "teacher" privileged policy: route direction, true occupancy grid, moving agents; no camera needed
#             (train with OBS_MODE=blind MEMORY="" HAZARD_AUX=0, many envs)
#   "student" the RGB policy trained with PPO plus imitation of the frozen teacher (TEACHER_CKPT);
#             imitation weight decays linearly from DISTILL_COEF to DISTILL_COEF_END over DISTILL_DECAY_ITERS
ROLE: str = _env("ROLE", "")
TEACHER_CKPT: str = _env("TEACHER_CKPT", "")
TEACHER_HIDDEN_DIMS: list[int] = _env("TEACHER_HIDDEN_DIMS", [512, 256, 128])
DISTILL_COEF: float = _env("DISTILL_COEF", 2.0)
DISTILL_COEF_END: float = _env("DISTILL_COEF_END", 0.1)
DISTILL_DECAY_ITERS: int = _env("DISTILL_DECAY_ITERS", 600)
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

# ---------------------------------------------------------------------------
# Stair walker (Isaac-Stairs-Walker-G1-v0): a perceptive velocity-command walker on procedural
# stairs, the separate skill under the navigator where SONIC can't go (no stair data, no terrain
# input). Phase 1 is the teacher with the simulator's height scan; the student later reads the
# navigator's estimated elevation map (RGB-predicted, or depth) instead.
# ---------------------------------------------------------------------------
STAIRS_NUM_ENVS: int = _env("STAIRS_NUM_ENVS", 4096)
STAIRS_RISER: list[float] = _env("STAIRS_RISER", [0.04, 0.18])     # step height over the curriculum [m]
STAIRS_TREAD: float = _env("STAIRS_TREAD", 0.30)                    # step depth [m]; industrial 0.25-0.30
STAIRS_CMD_MAX: list[float] = _env("STAIRS_CMD_MAX", [0.8, 0.3, 0.8])   # vx, vy, wz; the navigator envelope
STAIRS_CMD_MIN: list[float] = _env("STAIRS_CMD_MIN", [0.0, -0.3, -0.8])
STAIRS_HEADING_ENVS: float = _env("STAIRS_HEADING_ENVS", 0.5)      # share steered by heading (straight runs)
STAIRS_SCAN_NOISE: float = _env("STAIRS_SCAN_NOISE", 0.05)         # uniform height-scan noise [m]
STAIRS_SCAN_BIAS: float = _env("STAIRS_SCAN_BIAS", 0.03)           # per-episode height offset (std) [m]
STAIRS_SCAN_DROPOUT: float = _env("STAIRS_SCAN_DROPOUT", 0.05)     # share of scan points missing per step
STAIRS_STUMBLE_WEIGHT: float = _env("STAIRS_STUMBLE_WEIGHT", -1.0) # per step with a toe pushed against a riser
STAIRS_MAX_ITERATIONS: int = _env("STAIRS_MAX_ITERATIONS", 3000)
