"""PPO runner for the G1 stair walker: Isaac Lab's G1 rough-terrain settings."""

import os
import sys

from isaaclab.utils.configclass import configclass

from isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg import G1RoughPPORunnerCfg

_RESEARCH_DIR = os.path.join(os.path.dirname(__file__), *[".."] * 8, "research")
if _RESEARCH_DIR not in sys.path:
    sys.path.insert(0, _RESEARCH_DIR)
import warehouse_knobs as K  # noqa: E402


@configclass
class G1StairsPPORunnerCfg(G1RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "g1_stairs"
        self.run_name = "teacher"
        self.max_iterations = K.STAIRS_MAX_ITERATIONS
