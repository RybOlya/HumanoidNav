"""G1 stair walker: Isaac Lab's rough-terrain G1 velocity task, rebuilt around stairs.

The walker takes the navigator's (vx, vy, wz) command, like the flat Isaac walker, and sees a
1.6 x 1.0 m height scan around the torso. Phase 1 (this file) trains the teacher on the simulator's
scan, degraded like an estimated elevation map. Knobs: ``STAIRS_*`` in research/warehouse_knobs.py.
"""

import os
import sys

import isaaclab.terrains as terrain_gen
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils.configclass import configclass

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.rough_env_cfg import G1RoughEnvCfg

from humanoidnav_tasks.manager_based.navigation.mdp import stairs as st

_RESEARCH_DIR = os.path.join(os.path.dirname(__file__), *[".."] * 7, "research")
if _RESEARCH_DIR not in sys.path:
    sys.path.insert(0, _RESEARCH_DIR)
import warehouse_knobs as K  # noqa: E402

_RISER = tuple(K.STAIRS_RISER)

STAIRS_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,               # difficulty levels (riser height grows along the rows)
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "stairs_up": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.3, step_height_range=_RISER, step_width=K.STAIRS_TREAD,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "stairs_down": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.3, step_height_range=_RISER, step_width=K.STAIRS_TREAD,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        # steeper, shallower treads at the same riser
        "stairs_up_narrow": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.1, step_height_range=_RISER, step_width=K.STAIRS_TREAD - 0.04,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        "rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1, noise_range=(0.01, 0.05), noise_step=0.01, border_width=0.25,
        ),
        "slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, slope_range=(0.0, 0.3), platform_width=2.0, border_width=0.25,
        ),
    },
)


@configclass
class G1StairsEnvCfg(G1RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = K.STAIRS_NUM_ENVS
        self.scene.terrain.terrain_generator = STAIRS_TERRAINS_CFG
        self.scene.terrain.max_init_terrain_level = 3

        # the navigator's command envelope; half the robots steer by heading so they cross the terrain
        # (the terrain curriculum promotes on distance walked)
        cmd = self.commands.base_velocity
        (x0, y0, w0), (x1, y1, w1) = K.STAIRS_CMD_MIN, K.STAIRS_CMD_MAX
        cmd.ranges.lin_vel_x, cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (x0, x1), (y0, y1), (w0, w1)
        cmd.heading_command = True
        cmd.rel_heading_envs = K.STAIRS_HEADING_ENVS
        cmd.rel_standing_envs = 0.05

        self.observations.policy.height_scan = ObsTerm(
            func=st.height_scan_dr,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "bias": K.STAIRS_SCAN_BIAS,
                    "noise": K.STAIRS_SCAN_NOISE, "dropout": K.STAIRS_SCAN_DROPOUT},
        )

        # stepping: toes against risers, knees and shins on the step nosing
        self.rewards.feet_stumble = RewTerm(
            func=st.feet_stumble, weight=K.STAIRS_STUMBLE_WEIGHT,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link")},
        )
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts, weight=-1.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*knee.*"), "threshold": 1.0},
        )
        self.rewards.feet_air_time.weight = 0.5


@configclass
class G1StairsEnvCfg_PLAY(G1StairsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.episode_length_s = 40.0
        self.scene.terrain.max_init_terrain_level = None
        gen = self.scene.terrain.terrain_generator
        gen.num_rows, gen.num_cols, gen.curriculum = 5, 5, False
        self.observations.policy.enable_corruption = False
        self.observations.policy.height_scan.params.update({"bias": 0.0, "noise": 0.0, "dropout": 0.0})
        self.events.base_external_force_torque = None
        self.events.push_robot = None
