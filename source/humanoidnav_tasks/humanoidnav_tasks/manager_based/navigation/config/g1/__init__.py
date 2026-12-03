"""G1 room-navigation task registrations.

Training task (many envs, headless):
    pixi run train-nav-g1-room

Play task (1 env, viewport, real-time):
    pixi run play-nav-g1-room

Prerequisites:
    1. Train the G1 flat velocity walker:
           pixi run train-g1-flat --max_iterations 500
    2. Set the checkpoint path:
           export HUMANOIDNAV_G1_POLICY=logs/rsl_rl/g1_flat/<run>/model_<N>.pt
       or add it to pixi.toml [activation.env].
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Navigation-Room-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.navigation_env_cfg:G1RoomNavEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoomNavPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Navigation-Room-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.navigation_env_cfg:G1RoomNavEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:G1RoomNavPPORunnerCfg",
    },
)

# Flexion-style RGB navigation in the Linden warehouse gaussian splat.
gym.register(
    id="Isaac-Navigation-Warehouse-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.warehouse_env_cfg:G1WarehouseNavEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_warehouse_ppo_cfg:G1WarehouseNavPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Navigation-Warehouse-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.warehouse_env_cfg:G1WarehouseNavEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_warehouse_ppo_cfg:G1WarehouseNavPPORunnerCfg",
    },
)

# Stair walker: perceptive velocity-command locomotion on procedural stairs (the separate skill
# under the navigator where SONIC can't go)
gym.register(
    id="Isaac-Stairs-Walker-G1-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:G1StairsEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_stairs_ppo_cfg:G1StairsPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Stairs-Walker-G1-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stairs_env_cfg:G1StairsEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_stairs_ppo_cfg:G1StairsPPORunnerCfg",
    },
)
