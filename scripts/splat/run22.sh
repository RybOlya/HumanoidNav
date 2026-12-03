#!/usr/bin/env bash
# Run 22 (see research/warehouse/sonic_run22.env): waits for a running showcase recording to finish, then a
# 3-iteration smoke test and 1000 iterations from Run 21 model_8045. Launch through scripts/train_tmux.sh.
set -u
cd "$(dirname "$0")/../.."
idle=0
while [ $idle -lt 3 ]; do   # absent for a minute: the showcase starts its next recording within seconds
  if pgrep -f "^[^ ]*python[^ ]* .*eval_nav.py" > /dev/null; then idle=0; else idle=$((idle + 1)); fi
  sleep 20
done
src() { for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done; set -a; . research/warehouse/sonic_run22.env; set +a; }
train() {  # run_name, iterations, extra env...
  local name=$1 it=$2; shift 2
  src; export "$@"
  pixi run isaacsim-python external/IsaacLab/scripts/reinforcement_learning/train.py --rl_library rsl_rl \
    --task Isaac-Navigation-Warehouse-G1-v0 --headless --max_iterations "$it" --run_name "$name" \
    --resume --load_run 2026-11-09_20-03-42_rgb_dinov3_sonic_snap --checkpoint model_8045.pt < /dev/null
}
echo "== $(date +%T) smoke test"
train smoke22 3 WH_NUM_ENVS=16 > /tmp/smoke22.log 2>&1
if ! grep -q "Episode_Reward/limb_clearance" /tmp/smoke22.log || ! ls logs/rsl_rl/g1_warehouse_nav/*_smoke22/model_*.pt > /dev/null 2>&1; then
  echo "== smoke test failed, see /tmp/smoke22.log"; grep -n -A12 Traceback /tmp/smoke22.log | head -50; exit 1
fi
grep -E "\[adapt\]|limb_clearance|contact_steps|Curriculum/crowd|hazard_recall" /tmp/smoke22.log | sort -u | tail -12
rm -rf logs/rsl_rl/g1_warehouse_nav/*_smoke22
echo "== $(date +%T) smoke ok, training"
train rgb_dinov3_sonic_body 1000
