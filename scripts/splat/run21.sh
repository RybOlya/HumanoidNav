#!/usr/bin/env bash
# Run 21 (SNAP ideas, see research/warehouse/sonic_run21.env): 3-iteration smoke test, then 1000 iterations
# from Run 18 model_7046. Launch through scripts/train_tmux.sh.
set -u
cd "$(dirname "$0")/../.."
src() { for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done; set -a; . research/warehouse/sonic_run21.env; set +a; }
train() {  # run_name, iterations, extra env...
  local name=$1 it=$2; shift 2
  src; export "$@"
  pixi run isaacsim-python external/IsaacLab/scripts/reinforcement_learning/train.py --rl_library rsl_rl \
    --task Isaac-Navigation-Warehouse-G1-v0 --headless --max_iterations "$it" --run_name "$name" \
    --resume --load_run 2026-10-16_23-53-56_rgb_dinov3_sonic_people --checkpoint model_7046.pt < /dev/null
}
train smoke21 3 WH_NUM_ENVS=16 > /tmp/smoke21.log 2>&1
if ! grep -q "Episode_Reward/social_proximity" /tmp/smoke21.log || ! ls logs/rsl_rl/g1_warehouse_nav/*_smoke21/model_*.pt > /dev/null 2>&1; then
  echo "== smoke test failed, see /tmp/smoke21.log"; grep -n -A8 Traceback /tmp/smoke21.log | head -40; exit 1
fi
grep -E "social_proximity|command_range" /tmp/smoke21.log | tail -2
rm -rf logs/rsl_rl/g1_warehouse_nav/*_smoke21
echo "== $(date +%T) smoke ok, training"
train rgb_dinov3_sonic_snap 1000
