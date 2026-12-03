"""The G1 exactly as GEAR-SONIC was trained with it (URDF, actuators, joint orders), loaded from the
upstream checkout so it can't drift from the released checkpoints.

``HUMANOIDNAV_SONIC_ROOT`` points at the GR00T-WholeBodyControl clone (default: external/). The
URDF is converted once to a link-flat USD by ``scripts/sonic/convert_robot.py``.
"""

from __future__ import annotations

import importlib.util
import os

import isaaclab.sim as sim_utils

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
SONIC_ROOT = os.environ.get("HUMANOIDNAV_SONIC_ROOT", os.path.join(_REPO_ROOT, "external", "GR00T-WholeBodyControl"))
USD_CACHE = os.path.join(SONIC_ROOT, "usd_cache")
FLAT_USD = os.path.join(USD_CACHE, "g1_sonic_flat.usda")

_spec = importlib.util.spec_from_file_location(
    "gear_sonic_g1", os.path.join(SONIC_ROOT, "gear_sonic", "envs", "manager_env", "robots", "g1.py")
)
_g1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_g1)

_UPSTREAM = _g1.G1_CYLINDER_MODEL_12_DEX_CFG
#: the upstream URDF spawn, with the URDF path made absolute (input of convert_robot.py)
URDF_SPAWN = _UPSTREAM.spawn.replace(
    asset_path=os.path.join(SONIC_ROOT, _g1.ASSET_DIR, "robot_description", "urdf", "g1", "main.urdf")
)

G1_SONIC_CFG = _UPSTREAM.replace(
    spawn=sim_utils.UsdFileCfg(
        usd_path=FLAT_USD,
        activate_contact_sensors=URDF_SPAWN.activate_contact_sensors,
        rigid_props=URDF_SPAWN.rigid_props,
        articulation_props=URDF_SPAWN.articulation_props,
    )
)

#: dof index maps between Isaac Lab (breadth-first) and MuJoCo (body-tree) joint orders
ISAACLAB_TO_MUJOCO_DOF: list[int] = list(_g1.G1_ISAACLAB_TO_MUJOCO_DOF)
MUJOCO_TO_ISAACLAB_DOF: list[int] = list(_g1.G1_MUJOCO_TO_ISAACLAB_DOF)
#: per-joint action scale 0.25 * effort / stiffness, keyed by joint-name regex
ACTION_SCALE: dict[str, float] = dict(_g1.G1_MODEL_12_ACTION_SCALE)
