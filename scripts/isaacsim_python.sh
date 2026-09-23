#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACLAB_ROOT="$PROJECT_ROOT/external/IsaacLab"
ISAACSIM_PATH="${ISAACSIM_PATH:-/home/orybe/isaacsim}"
KIT_SITE_DIR="$PROJECT_ROOT/scripts/isaacsim_kit_site"

if [[ ! -x "$ISAACSIM_PATH/python.sh" ]]; then
    echo "Isaac Sim python.sh not found. Set ISAACSIM_PATH (tried: $ISAACSIM_PATH)" >&2
    exit 1
fi

# Locate Pixi's Python site-packages from the currently active Pixi process.
PIXI_SITE_PACKAGES="$(
    python -c 'import site; print(site.getsitepackages()[0])'
)"

if [[ ! -d "$PIXI_SITE_PACKAGES" ]]; then
    echo "Pixi site-packages not found: $PIXI_SITE_PACKAGES" >&2
    exit 1
fi

if [[ ! -f "$KIT_SITE_DIR/sitecustomize.py" ]]; then
    echo "Missing Kit sitecustomize helper: $KIT_SITE_DIR/sitecustomize.py" >&2
    exit 1
fi

# Verified Isaac Lab source roots: only packages that exist as importable trees.
# PYTHONPATH entries are not processed as site dirs, so this is complementary
# to sitecustomize.py (which runs Pixi *.pth editable finders).
ISAACLAB_SOURCE_PATHS=()
# Core Isaac Lab source packages from this checkout (isaaclab.sh -i core).
for pkg in \
    isaaclab isaaclab_ppisp isaaclab_assets isaaclab_contrib isaaclab_experimental \
    isaaclab_newton isaaclab_ov isaaclab_ovphysx isaaclab_physx isaaclab_rl \
    isaaclab_tasks isaaclab_tasks_experimental isaaclab_visualizers isaaclab_mimic isaaclab_teleop; do
    pkg_root="$ISAACLAB_ROOT/source/$pkg"
    if [[ -f "$pkg_root/$pkg/__init__.py" ]]; then
        ISAACLAB_SOURCE_PATHS+=("$pkg_root")
    fi
done

# Project-specific task packages (under source/ in HumanoidNav root).
for pkg in humanoidnav_tasks; do
    pkg_root="$PROJECT_ROOT/source/$pkg"
    if [[ -f "$pkg_root/$pkg/__init__.py" ]]; then
        ISAACLAB_SOURCE_PATHS+=("$pkg_root")
    fi
done

PYTHONPATH_PARTS=("$KIT_SITE_DIR" "$PIXI_SITE_PACKAGES")
PYTHONPATH_PARTS+=("${ISAACLAB_SOURCE_PATHS[@]}")
if [[ -n "${PYTHONPATH:-}" ]]; then
    PYTHONPATH_PARTS+=("$PYTHONPATH")
fi

export HUMANOIDNAV_PIXI_SITE_PACKAGES="$PIXI_SITE_PACKAGES"
export ISAACSIM_PATH
export ISAAC_PATH="${ISAAC_PATH:-$ISAACSIM_PATH}"
export CARB_APP_PATH="${CARB_APP_PATH:-$ISAACSIM_PATH/kit}"
export EXP_PATH="${EXP_PATH:-$ISAACSIM_PATH/apps}"
# Prefer local nucleus mirror over live S3 so pretrained policies load without network.
export ISAACLAB_NUCLEUS_DIR="${ISAACLAB_NUCLEUS_DIR:-$PROJECT_ROOT/assets/nucleus_mirror}"

# Pixi exports CONDA_PREFIX. Isaac Sim's python.sh only warns; it still uses
# Kit Python and does not rewrite PYTHONPATH. Unset the prefix for the child
# so the warning is not treated as a mixed conda/Kit interpreter launch.
unset CONDA_PREFIX

IFS=':'
export PYTHONPATH="${PYTHONPATH_PARTS[*]}"
unset IFS

exec "$ISAACSIM_PATH/python.sh" "$@"
