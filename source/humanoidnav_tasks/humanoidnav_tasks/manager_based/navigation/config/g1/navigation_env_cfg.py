"""G1 room-navigation environment configuration.

Architecture (two-layer):
  High-level policy  →  (v_x, v_y, ω_z)  →  PreTrainedPolicyAction
  Low-level walker   →  joint PD targets  →  G1FlatEnvCfg

Scene:
  - Floor, walls, table: collision meshes only (PhysX RigidBody).
  - Gaussian splat / NuRec: visual prim, collision disabled (added in Play).

Policy paths:
  LOW_LEVEL_POLICY_PATH  – TorchScript actor from NVIDIA's published
                           Isaac-Velocity-Flat-G1-v0 checkpoint (Isaac 6.0).
                           Set HUMANOIDNAV_G1_POLICY to override.
"""

from __future__ import annotations

import math
import os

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
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.manager_based.navigation.mdp as mdp
from humanoidnav_tasks.manager_based.navigation.mdp import raycast as ray_mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg

# ---------------------------------------------------------------------------
# Tunable knobs – the only file the autoresearch loop changes.
# ---------------------------------------------------------------------------
import importlib, os as _os, sys as _sys
_RESEARCH_DIR = _os.path.join(_os.path.dirname(__file__), *[".."] * 7, "research")
if _RESEARCH_DIR not in _sys.path:
    _sys.path.insert(0, _RESEARCH_DIR)
import nav_knobs as _K

# ---------------------------------------------------------------------------
# Low-level env config (walker)
# ---------------------------------------------------------------------------
LOW_LEVEL_ENV_CFG = G1FlatEnvCfg()

# ---------------------------------------------------------------------------
# Low-level G1 velocity policy.
# Default is NVIDIA's published Isaac-Velocity-Flat-G1-v0 actor, exported to
# TorchScript (obs 123, actions 37, hidden [256, 128, 128]).
# Override via: export HUMANOIDNAV_G1_POLICY=/abs/path/to/policy.pt
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 7))
LOW_LEVEL_POLICY_PATH: str = os.environ.get(
    "HUMANOIDNAV_G1_POLICY",
    os.path.join(_REPO_ROOT, "assets/policies/isaac_velocity_flat_g1_policy.pt"),
)

# ---------------------------------------------------------------------------
# Room dimensions (metres).
# Adjust these to match the actual scan/real lab layout.
# Goals are sampled from the free floor rectangle, excluding the table AABB.
# ---------------------------------------------------------------------------
ROOM_LENGTH = 6.0   # X
ROOM_WIDTH  = 4.0   # Y
ROOM_HEIGHT = 2.5   # Z
WALL_THICKNESS = 0.1

TABLE_X = 1.0        # table centre, world X
TABLE_Y = 0.5        # table centre, world Y
TABLE_LENGTH = 1.2   # X extent
TABLE_WIDTH  = 0.6   # Y extent
TABLE_HEIGHT = 0.75  # top surface Z

# Goal sampling rectangle (floor-level free space, minus table footprint).
# Shrink by robot radius (≈0.3 m) and wall buffer.
GOAL_X_RANGE = (-ROOM_LENGTH / 2 + 0.5, ROOM_LENGTH / 2 - 0.5)
GOAL_Y_RANGE = (-ROOM_WIDTH  / 2 + 0.5, ROOM_WIDTH  / 2 - 0.5)


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

@configclass
class RoomSceneCfg(InteractiveSceneCfg):
    """Room scene: G1 robot + floor + walls + table + (visual splat placeholder)."""

    # Inherit robot USD from the G1 low-level env.
    robot: AssetBaseCfg = LOW_LEVEL_ENV_CFG.scene.robot

    # Flat ground (contact sensor base).
    terrain = LOW_LEVEL_ENV_CFG.scene.terrain

    # Contact-forces sensor (re-used for fall detection on robot base).
    contact_forces = LOW_LEVEL_ENV_CFG.scene.contact_forces

    # ---- room collision meshes ----
    # Floor slab (thin box under the ground plane to give PhysX a rigid surface).
    floor: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Floor",
        spawn=sim_utils.CuboidCfg(
            size=(ROOM_LENGTH, ROOM_WIDTH, WALL_THICKNESS),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,  # static – not simulated
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.7, 0.7)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, -WALL_THICKNESS / 2),
        ),
    )

    # Table (rigid body with collision; kinematic so it cannot be pushed).
    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=(TABLE_LENGTH, TABLE_WIDTH, TABLE_HEIGHT),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.35, 0.15)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(TABLE_X, TABLE_Y, TABLE_HEIGHT / 2),
        ),
    )

    # North wall (+X)
    wall_north: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/WallNorth",
        spawn=sim_utils.CuboidCfg(
            size=(WALL_THICKNESS, ROOM_WIDTH, ROOM_HEIGHT),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.85)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(ROOM_LENGTH / 2 + WALL_THICKNESS / 2, 0.0, ROOM_HEIGHT / 2),
        ),
    )

    # South wall (-X)
    wall_south: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/WallSouth",
        spawn=sim_utils.CuboidCfg(
            size=(WALL_THICKNESS, ROOM_WIDTH, ROOM_HEIGHT),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.85)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(-ROOM_LENGTH / 2 - WALL_THICKNESS / 2, 0.0, ROOM_HEIGHT / 2),
        ),
    )

    # East wall (+Y)
    wall_east: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/WallEast",
        spawn=sim_utils.CuboidCfg(
            size=(ROOM_LENGTH + 2 * WALL_THICKNESS, WALL_THICKNESS, ROOM_HEIGHT),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.85)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, ROOM_WIDTH / 2 + WALL_THICKNESS / 2, ROOM_HEIGHT / 2),
        ),
    )

    # West wall (-Y)
    wall_west: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/WallWest",
        spawn=sim_utils.CuboidCfg(
            size=(ROOM_LENGTH + 2 * WALL_THICKNESS, WALL_THICKNESS, ROOM_HEIGHT),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.85, 0.85)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, -ROOM_WIDTH / 2 - WALL_THICKNESS / 2, ROOM_HEIGHT / 2),
        ),
    )

    # Horizontal fan at about hip height. Hits the table and walls, stays
    # above the floor, and rotates with the torso so the scan is body-frame.
    range_scanner: MultiMeshRayCasterCfg = MultiMeshRayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.12, 0.0, -0.35)),
        ray_alignment="base",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-90.0, 90.0),
            horizontal_res=15.0,
        ),
        max_distance=_K.RANGE_MAX_DIST,
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Table",
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/WallNorth",
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/WallSouth",
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/WallEast",
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/WallWest",
                track_mesh_transforms=True,
            ),
        ],
        debug_vis=False,
    )

    # NOTE: Gaussian splat / NuRec prim goes here with collision disabled.
    # Add as a UsdFileCfg referencing the .usda exported from NuRec,
    # with rigid_props=None (no physics) and visual_material only.
    # Example (fill in your actual splat path):
    #
    #   splat: AssetBaseCfg = AssetBaseCfg(
    #       prim_path="/World/Splat",
    #       spawn=sim_utils.UsdFileCfg(
    #           usd_path="assets/splat/lab_room.usda",
    #           rigid_props=None,
    #           collision_props=None,
    #       ),
    #   )


# ---------------------------------------------------------------------------
# MDP components
# ---------------------------------------------------------------------------

@configclass
class EventCfg:
    """Reset matching Isaac Lab navigation: a 1 m square about the origin.

    The reference task uses x, y in (-0.5, 0.5) and yaw in (-pi, pi).
    The table occupies x in [0.4, 1.6] and y in [0.2, 0.8], so y is
    capped at 0.15 m to keep the spawn off the tabletop.
    """

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.15),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )


@configclass
class ActionsCfg:
    """High-level action: high-level nav policy outputs (v_x, v_y, ω_z).

    PreTrainedPolicyAction wraps the frozen G1 velocity walker internally
    and runs it at ``low_level_decimation`` times the nav step rate.

    Set HUMANOIDNAV_G1_POLICY to override the published walker.
    """

    pre_trained_policy_action: mdp.PreTrainedPolicyActionCfg = mdp.PreTrainedPolicyActionCfg(
        asset_name="robot",
        policy_path=LOW_LEVEL_POLICY_PATH,
        low_level_decimation=4,
        low_level_actions=LOW_LEVEL_ENV_CFG.actions.joint_pos,
        low_level_observations=LOW_LEVEL_ENV_CFG.observations.policy,
        # Command clip from knobs (walker training range).
        low_level_cmd_clip=_K.CMD_CLIP_MAX,
        low_level_cmd_min=_K.CMD_CLIP_MIN,
    )


@configclass
class ObservationsCfg:
    """High-level observations.

    The nav policy sees:
      - base_lin_vel         (3)
      - projected_gravity    (3)
      - pose_command         (4: body-frame dx, dy, dz, heading)
      - forward_range        (13: 180 deg fan, 1 = clear, 0 = contact)
    """

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel   = ObsTerm(func=mdp.base_lin_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        pose_command   = ObsTerm(func=mdp.generated_commands, params={"command_name": "pose_command"})
        forward_range  = ObsTerm(
            func=ray_mdp.forward_range,
            params={
                "sensor_cfg": SceneEntityCfg("range_scanner"),
                "max_distance": _K.RANGE_MAX_DIST,
            },
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """Rewards: reach pose goal, penalise heading error, penalise falls.

    Weights come from research/nav_knobs.py.
    """

    termination_penalty = RewTerm(
        func=mdp.is_terminated, weight=_K.TERM_PENALTY_WEIGHT
    )

    position_tracking = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=_K.POS_TRACK_WEIGHT,
        params={"std": _K.POS_TRACK_STD, "command_name": "pose_command"},
    )

    position_tracking_fine_grained = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=_K.POS_TRACK_FINE_WEIGHT,
        params={"std": _K.POS_TRACK_FINE_STD, "command_name": "pose_command"},
    )

    # forward_velocity: set to None in knobs to disable.
    forward_velocity = RewTerm(
        func=mdp.base_forward_vel,
        weight=_K.FORWARD_VEL_WEIGHT if _K.FORWARD_VEL_WEIGHT is not None else 0.0,
    )

    orientation_tracking = RewTerm(
        func=mdp.heading_command_error_abs,
        weight=_K.HEADING_WEIGHT,
        params={"command_name": "pose_command"},
    )

    obstacle_proximity = RewTerm(
        func=ray_mdp.obstacle_proximity,
        weight=_K.OBSTACLE_PROX_WEIGHT,
        params={
            "sensor_cfg": SceneEntityCfg("range_scanner"),
            "margin": _K.OBSTACLE_MARGIN,
            "max_distance": _K.RANGE_MAX_DIST,
        },
    )


@configclass
class CommandsCfg:
    """2-D pose goal command sampled uniformly from the room free space.

    The position_success_threshold (0.5 m) triggers goal resampling.
    debug_vis=True draws the goal marker in the viewport.
    """

    pose_command = mdp.UniformPose2dCommandCfg(
        asset_name="robot",
        simple_heading=False,
        resampling_time_range=(8.0, 8.0),
        debug_vis=True,
        position_success_threshold=0.5,
        ranges=mdp.UniformPose2dCommandCfg.Ranges(
            pos_x=GOAL_X_RANGE,
            pos_y=GOAL_Y_RANGE,
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class TerminationsCfg:
    """Episode ends on timeout or if the robot torso touches the ground."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # Detect torso-ground contact (same as Anymal nav; sensor name matches
    # contact_forces in LOW_LEVEL_ENV_CFG.scene).
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso_link"),
            "threshold": 1.0,
        },
    )


# ---------------------------------------------------------------------------
# Full environment config
# ---------------------------------------------------------------------------

@configclass
class G1RoomNavEnvCfg(ManagerBasedRLEnvCfg):
    """G1 room-navigation: high-level nav policy + frozen G1 velocity walker."""

    sim: SimulationCfg = LOW_LEVEL_ENV_CFG.sim
    scene: RoomSceneCfg = RoomSceneCfg(num_envs=4, env_spacing=8.0)

    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()

    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        """Wire timing between walker step and nav step."""
        # Nav step = walker step × 10 (same ratio as Anymal nav)
        self.sim.dt = LOW_LEVEL_ENV_CFG.sim.dt
        self.sim.render_interval = LOW_LEVEL_ENV_CFG.decimation
        self.decimation = LOW_LEVEL_ENV_CFG.decimation * 10

        # Keep contact sensor update rate aligned with physics.
        if self.scene.contact_forces is not None:
            self.scene.contact_forces.update_period = self.sim.dt
        self.scene.range_scanner.update_period = self.sim.dt * self.decimation

        # Episode length = goal resampling interval.
        self.episode_length_s = self.commands.pose_command.resampling_time_range[1]


class G1RoomNavEnvCfg_PLAY(G1RoomNavEnvCfg):
    """Play variant: fewer envs, no corruption, no pushes.

    Launch with:
        pixi run play-nav-g1-room
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 10.0
        # Disable observation noise for clean evaluation.
        self.observations.policy.enable_corruption = False
        # Draw the range returns so obstacle hits are visible in the viewer.
        self.scene.range_scanner.debug_vis = True
