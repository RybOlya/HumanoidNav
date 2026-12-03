#!/usr/bin/env bash
# Run 24 (see research/warehouse/isaac_run24.env): smoke test, 800 iterations from Run 10 model_3550 on the
# Isaac Lab walker, then the thesis 4.6 benchmark for the new model (realistic, stress, low light; 3 x 120
# routes each), the failure classifier, and a chained-goal side video.
#   scripts/train_tmux.sh run24 research/warehouse/run24.log scripts/splat/run24.sh
set -u
cd "$(dirname "$0")/../.."
while pgrep -f "^[^ ]*python[^ ]* .*(eval_nav|train).py" > /dev/null; do sleep 30; done
L=logs/rsl_rl/g1_warehouse_nav
E24=research/warehouse/isaac_run24.env
ITERS=${ITERS:-800}
src() { for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done; set -a; . "$E24"; set +a; }
train() {  # run_name, iterations, extra env...
  local name=$1 it=$2; shift 2
  src; export "$@"
  pixi run isaacsim-python external/IsaacLab/scripts/reinforcement_learning/train.py --rl_library rsl_rl \
    --task Isaac-Navigation-Warehouse-G1-v0 --headless --max_iterations "$it" --run_name "$name" \
    --resume --load_run 2026-10-01_22-55-04_rgb_dinov3_dock_10cm --checkpoint model_3550.pt < /dev/null
}
echo "== $(date +%T) smoke test"
train smoke24 3 WH_NUM_ENVS=16 > /tmp/smoke24.log 2>&1
if ! ls $L/*_smoke24/model_*.pt > /dev/null 2>&1; then
  echo "== smoke test failed, see /tmp/smoke24.log"; grep -n -A12 Traceback /tmp/smoke24.log | head -50; exit 1
fi
grep -E "agent_proximity|agent_speed|social|Episode_Termination" /tmp/smoke24.log | sort -u | tail -12
rm -rf $L/*_smoke24
echo "== $(date +%T) smoke ok, training $ITERS iterations"
train rgb_dinov3_social06 "$ITERS"
echo "== $(date +%T) training done"

R24=$(ls -d $L/*_rgb_dinov3_social06 | tail -1)
CK=$(ls $R24/model_*.pt | sort -V | tail -1)
echo "== checkpoint $CK"
OUT=final_eval/run24
mkdir -p $OUT
ev() {  # layout seed tag extra-env...
  local lay=$1 seed=$2 tag=$3; shift 3
  [ -f $OUT/policy${tag}_eval.json ] && return
  (
    src
    export WH_SCENE_LAYOUT=$lay WH_CROWD_LEVEL_INIT=1.0 WH_NUM_ENVS=16 WH_DOCK_LEVEL=1 \
           WH_DR_DARK_PROB=0.0 WH_DR_LIGHT_POOLS=0.0 WH_DR_EXPOSURE_EV=0.0 WH_DR_GAMMA=0.0 WH_DR_WHITE_BALANCE=0.0 "$@"
    rec=""; [ $seed = 11 ] && rec="--record 1500"
    pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 --obstacle_prob 1.0 \
      --seed $seed --out $OUT --checkpoint "$CK" --tag $tag --trace $rec < /dev/null > $OUT/log${tag}.txt 2>&1 &
    pid=$!
    for i in $(seq 1 240); do
      sleep 10
      grep -q '"success_rate"' $OUT/log${tag}.txt && { sleep 20; break; }
      kill -0 $pid 2>/dev/null || break
    done
    pkill -f eval_nav.py
  )
  grep -o '"success_rate[^,]*,[^,]*,[^,]*,[^,]*' $OUT/log${tag}.txt | head -1 | sed "s/^/$tag /"
}
DARK=(WH_DR_DARK_PROB=1.0 WH_DR_LAMP=1 WH_DR_AUTO_EXPOSURE=1.0 WH_DR_LOWLIGHT_NOISE=0.03)
for s in 11 12 13; do ev realistic $s _m24_realistic_s$s; done
for s in 11 12 13; do ev stress $s _m24_stress_s$s; done
for s in 11 12 13; do ev realistic $s _m24_dark_s$s "${DARK[@]}"; done
# baseline at the same 0.6 m/s cap: Run 10 unchanged, realistic layout
R10=$L/2026-10-01_22-55-04_rgb_dinov3_dock_10cm/model_3550.pt
for s in 11 12 13; do CK=$R10 ev realistic $s _m10cap06_realistic_s$s WH_DR_LAMP=0 WH_DR_AUTO_EXPOSURE=0 WH_DR_LOWLIGHT_NOISE=0; done
for lay in realistic stress dark; do
  echo "== failures $lay"
  python3 scripts/splat/failure_check.py $OUT _m24_${lay}_s11 _m24_${lay}_s12 _m24_${lay}_s13 | sed -n '/failures of/,$p'
done
(
  src; export WH_NUM_ENVS=1 WH_DOCK_LEVEL=1 WH_SCENE_LAYOUT=realistic
  timeout 2400 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 1 --waypoints 6 \
    --obstacle_prob 1.0 --seed 3 --new_obstacles --checkpoint "$CK" --out $OUT --tag _m24_side \
    --chase side --chase_res 1920x1080 --stills_every 5 < /dev/null > $OUT/log_side.txt 2>&1
)
echo "== run 24 finished $(date +%T)"
