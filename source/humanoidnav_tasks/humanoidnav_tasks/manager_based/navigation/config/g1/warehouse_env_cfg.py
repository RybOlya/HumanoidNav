"""G1 RGB local navigation inside a gaussian-splat reconstruction.

Replicates the Flexion / Niantic Spatial pipeline on the Linden warehouse
capture:

  real2sim  NuRec USDZ -> scripts/splat/prepare_scene.py
            (gravity alignment, obstacle collider, navmap, gaussians)
  training  every robot shares one copy of the scene; its head camera is
            rendered from the splat with gsplat, encoded by a frozen DINOv2,
            and the policy outputs (v_x, v_y, w_z) for the frozen G1 walker.

Physics sees a flat ground plane at z = 0 plus the reconstructed obstacle
mesh, both in the same aligned frame as the splat. The privileged critic
additionally gets a ray scan of that mesh and the geodesic path direction.

Knobs: research/warehouse_knobs.py (override per run with WH_<NAME>=...).
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg, patterns
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.manager_based.navigation.mdp as mdp
from humanoidnav_tasks.manager_based.navigation.mdp import warehouse as wh
from humanoidnav_tasks.manager_based.navigation.splat.obstacles import SLOT_HALF_EXTENTS
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 7))
_RESEARCH_DIR = os.path.join(_REPO_ROOT, "research")
if _RESEARCH_DIR not in sys.path:
    sys.path.insert(0, _RESEARCH_DIR)
import warehouse_knobs as K  # noqa: E402

SCENE_DIR = os.environ.get("HUMANOIDNAV_SCENE_DIR", os.path.join(_REPO_ROOT, "assets/scenes/linden_warehouse"))
LOW_LEVEL_POLICY_PATH = os.environ.get(
    "HUMANOIDNAV_G1_POLICY", os.path.join(_REPO_ROOT, "assets/policies/isaac_velocity_flat_g1_policy.pt")
)
LOW_LEVEL_ENV_CFG = G1FlatEnvCfg()
RANGE_MAX = 4.0


def _free_point() -> tuple[float, float]:
    """A roomy free cell, used as the pre-reset robot position so nothing starts inside a rack."""
    nav = np.load(os.path.join(SCENE_DIR, "navmap.npz"))
    clear = np.where(nav["free"], nav["clearance"], 0.0)
    i, j = np.unravel_index(np.argmax(clear), clear.shape)
    xy = nav["origin"] + (np.array([i, j]) + 0.5) * nav["resolution"]
    return float(xy[0]), float(xy[1])


def _splat_pose() -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """World pose of the raw USDZ so its NuRec volume lines up with the aligned scene."""
    with open(os.path.join(SCENE_DIR, "alignment.json")) as f:
        T = np.array(json.load(f)["world_from_splat"])
    R = T[:3, :3]
    # rotation matrix -> quaternion (x, y, z, w); the viewer's bundled scipy can't be imported here
    w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return tuple(T[:3, 3].tolist()), (x, y, z, w)


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

_ROBOT = LOW_LEVEL_ENV_CFG.scene.robot.copy()
_ROBOT.init_state.pos = (*_free_point(), _ROBOT.init_state.pos[2])


def _box_cfg(slot: int) -> RigidObjectCfg:
    hx, hy, hz = SLOT_HALF_EXTENTS[slot]
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Box_{slot}",
        spawn=sim_utils.CuboidCfg(
            size=(2 * hx, 2 * hy, 2 * hz),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.45, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -10.0)),
    )


@configclass
class WarehouseSceneCfg(InteractiveSceneCfg):
    robot = _ROBOT
    terrain = LOW_LEVEL_ENV_CFG.scene.terrain          # flat plane at z = 0 (the aligned floor)
    contact_forces = LOW_LEVEL_ENV_CFG.scene.contact_forces

    obstacles = AssetBaseCfg(
        prim_path="/World/Obstacles",
        spawn=sim_utils.UsdFileCfg(usd_path=os.path.join(SCENE_DIR, "obstacles.usd")),
    )

    # Privileged obstacle scan for the critic: 3 rows x 36 rays around the torso.
    range_scanner = MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=3, vertical_fov_range=(-25.0, 15.0), horizontal_fov_range=(-180.0, 180.0), horizontal_res=10.0,
        ),
        max_distance=RANGE_MAX,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(prim_expr="/World/Obstacles/mesh", track_mesh_transforms=False)
        ],
        debug_vis=False,
    )

    # Unscanned obstacles, one set per robot (per-env prims only collide with their own robot).
    # Kinematic, parked below the floor until the goal command places them.
    box_0 = _box_cfg(0)
    box_1 = _box_cfg(1)
    box_2 = _box_cfg(2)
    box_3 = _box_cfg(3)

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=1500.0, color=(0.9, 0.9, 0.9)),
    )


# ---------------------------------------------------------------------------
# MDP
# ---------------------------------------------------------------------------

@configclass
class ActionsCfg:
    pre_trained_policy_action: mdp.PreTrainedPolicyActionCfg = mdp.PreTrainedPolicyActionCfg(
        asset_name="robot",
        policy_path=LOW_LEVEL_POLICY_PATH,
        low_level_decimation=4,
        low_level_actions=LOW_LEVEL_ENV_CFG.actions.joint_pos,
        low_level_observations=LOW_LEVEL_ENV_CFG.observations.policy,
        low_level_cmd_clip=K.CMD_CLIP_MAX,
        low_level_cmd_min=K.CMD_CLIP_MIN,
    )


@configclass
class CommandsCfg:
    goal = wh.SceneGoalCommandCfg(
        asset_name="robot",
        scene_dir=SCENE_DIR,
        goal_dist_range=tuple(K.GOAL_DIST_RANGE),
        obstacle_prob=K.OBSTACLE_PROB,
        route_around_boxes=K.ROUTE_AROUND_BOXES,
        debug_vis=True,
    )


_CAMERA_PARAMS = {
    "scene_dir": SCENE_DIR,
    "mode": K.OBS_MODE,
    "body_name": "torso_link",
    "offset": K.CAMERA_OFFSET,
    "pitch_deg": K.CAMERA_PITCH_DEG,
    "width": K.IMAGE_WIDTH,
    "height": K.IMAGE_HEIGHT,
    "hfov_deg": K.CAMERA_HFOV_DEG,
    "max_gaussians": K.MAX_GAUSSIANS,
    "depth_grid": K.DEPTH_GRID,
    "encoder": K.ENCODER,
    "dr": {
        "brightness": K.DR_BRIGHTNESS,
        "contrast": K.DR_CONTRAST,
        "saturation": K.DR_SATURATION,
        "channel_gain": K.DR_CHANNEL_GAIN,
        "noise_std": K.DR_NOISE_STD,
        "cam_pitch_deg": K.DR_CAM_PITCH_DEG,
        "cam_height": K.DR_CAM_HEIGHT,
    },
}


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """What the deployed robot has: proprioception, goal in its frame, camera."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        goal = ObsTerm(func=wh.goal_in_body, params={"command_name": "goal"})
        last_action = ObsTerm(func=mdp.last_action)
        camera = ObsTerm(func=wh.splat_camera, params=_CAMERA_PARAMS) if K.OBS_MODE != "blind" else None

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged extras for the value function only."""

        geodesic = ObsTerm(func=wh.geodesic_hint, params={"command_name": "goal"})
        scan = ObsTerm(
            func=wh.range_scan,
            params={"sensor_cfg": SceneEntityCfg("range_scanner"), "max_distance": RANGE_MAX},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    # The root pose is written by the goal command (spawn and goal are sampled together).
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )


@configclass
class RewardsCfg:
    progress = RewTerm(func=wh.geodesic_progress, weight=K.PROGRESS_WEIGHT, params={"command_name": "goal"})
    success = RewTerm(func=mdp.is_terminated_term, weight=K.SUCCESS_WEIGHT, params={"term_keys": "goal_reached"})
    collision = RewTerm(func=mdp.is_terminated_term, weight=K.COLLISION_WEIGHT, params={"term_keys": "collision"})
    fall = RewTerm(func=mdp.is_terminated_term, weight=K.FALL_WEIGHT, params={"term_keys": "fall_.*"})
    alive_cost = RewTerm(func=mdp.is_alive, weight=K.TIME_WEIGHT)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=K.ACTION_RATE_WEIGHT)
    proximity = RewTerm(
        func=wh.obstacle_proximity,
        weight=K.PROXIMITY_WEIGHT,
        params={"sensor_cfg": SceneEntityCfg("range_scanner"), "margin": K.PROXIMITY_MARGIN, "max_distance": RANGE_MAX},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    goal_reached = DoneTerm(func=wh.goal_reached, params={"command_name": "goal", "radius": K.SUCCESS_RADIUS})
    # Anything but the feet touching something: rack, pallet, or the floor.
    collision = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="^(?!.*ankle).*$"), "threshold": 1.0},
    )
    fall_tilt = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
    fall_height = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.45})


# ---------------------------------------------------------------------------
# Env
# ---------------------------------------------------------------------------

@configclass
class G1WarehouseNavEnvCfg(ManagerBasedRLEnvCfg):
    sim = LOW_LEVEL_ENV_CFG.sim
    scene: WarehouseSceneCfg = WarehouseSceneCfg(num_envs=K.NUM_ENVS, env_spacing=0.0, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.sim.dt = LOW_LEVEL_ENV_CFG.sim.dt
        self.decimation = LOW_LEVEL_ENV_CFG.decimation * 10          # 5 Hz navigator
        # One viewport render per navigator step; only matters with --viz.
        self.sim.render_interval = self.decimation
        if os.environ.get("WH_SHOW_SPLAT", "0") == "1":
            _add_splat_visual(self)
        self.episode_length_s = K.EPISODE_S
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.range_scanner.update_period = self.sim.dt * self.decimation
        self.viewer.eye = (self.scene.robot.init_state.pos[0] - 6.0, self.scene.robot.init_state.pos[1] - 6.0, 5.0)
        self.viewer.lookat = (self.scene.robot.init_state.pos[0], self.scene.robot.init_state.pos[1], 0.5)


@configclass
class G1WarehouseNavEnvCfg_PLAY(G1WarehouseNavEnvCfg):
    """Viewer variant: loads the full NuRec USDZ so the RTX viewport shows the splat."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = int(os.environ.get("WH_PLAY_ENVS", 8))
        self.sim.render_interval = LOW_LEVEL_ENV_CFG.decimation
        _add_splat_visual(self)
        self.scene.range_scanner.debug_vis = True


def _add_splat_visual(cfg: G1WarehouseNavEnvCfg) -> None:
    """Show the NuRec splat in the RTX viewport (visual only; physics uses the obstacle mesh)."""
    if getattr(cfg.scene, "splat", None) is not None:
        return
    pos, rot = _splat_pose()
    with open(os.path.join(SCENE_DIR, "alignment.json")) as f:
        usdz = json.load(f)["usdz"]
    cfg.scene.splat = AssetBaseCfg(
        prim_path="/World/Splat",
        spawn=sim_utils.UsdFileCfg(usd_path=usdz),
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
    )
    cfg.scene.obstacles.spawn.visible = False
