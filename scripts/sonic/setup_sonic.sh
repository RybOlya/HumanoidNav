#!/usr/bin/env bash
# Fresh GEAR-SONIC setup for HumanoidNav: upstream clone, robot meshes, released models,
# batched tracker models, link-flat robot USD. Needs ~2.5 GB (the 30 GB SMPL motion data is not downloaded).
#
#   scripts/sonic/setup_sonic.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DST="$ROOT/external/GR00T-WholeBodyControl"
PY="$ROOT/.pixi/envs/default/bin/python"

if [[ ! -d "$DST/.git" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/NVlabs/GR00T-WholeBodyControl.git "$DST"
fi
cd "$DST"
git lfs pull --include="gear_sonic/data/assets/robot_description/**"
"$PY" download_from_hf.py
"$PY" download_from_hf.py --training --no-smpl
cd "$ROOT"
"$PY" scripts/sonic/prepare_models.py
pixi run isaacsim-python scripts/sonic/convert_robot.py --headless
echo "SONIC ready in $DST ($(git -C "$DST" rev-parse --short HEAD))"
