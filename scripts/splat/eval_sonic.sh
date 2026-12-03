#!/usr/bin/env bash
# Fixed-route eval of one checkpoint on seeds 11-13 (120 routes each, obstacles on every route), shield off
# and on; seed 11 records video. Kills Isaac Sim when it hangs in shutdown after writing its results.
#
#   scripts/splat/eval_sonic.sh <env file> <checkpoint> <tag> <out dir>
set -u
cd "$(dirname "$0")/../.."
envf=$1 ck=$2 base=$3 out=$4
mkdir -p "$out"
ev() {  # tag, seed, extra env...
  local tag=$1 s=$2; shift 2
  for v in $(env | grep -oE '^WH_[A-Z_0-9]+'); do unset "$v"; done
  set -a; . "$envf"; set +a
  # the fixed benchmark: full-speed scripted traffic as in runs 14-21, procedural boxes, strict contacts
  export WH_NUM_ENVS=16 WH_CROWD_LEVEL_INIT=1.0 WH_DYNAMIC_REACT=0.0 WH_SOFT_CONTACT_STEPS=0 WH_BOX_PHOTO_PROB=0.0 "$@"
  local rec=""; [ "$s" = 11 ] && rec="--record 3000"
  timeout 2700 pixi run isaacsim-python scripts/splat/eval_nav.py --headless --num_envs 16 --episodes 120 \
    --obstacle_prob 1.0 --seed "$s" --out "$out" --checkpoint "$ck" --tag "_${tag}_s$s" $rec < /dev/null &
  local pid=$! f="$out/policy_${tag}_s${s}_eval.json"
  while kill -0 $pid 2>/dev/null; do
    if [ -f "$f" ] && [ $(( $(date +%s) - $(stat -c %Y "$f") )) -gt 90 ]; then
      pkill -9 -f "eval_nav.py.*--tag _${tag}_s$s"; break
    fi
    sleep 15
  done
  wait $pid
  echo "== done $tag s$s"
}
for s in 11 12 13; do ev "$base" $s WH_HAZARD_SHIELD=0; done
for s in 11 12 13; do ev "${base}_shield" $s WH_HAZARD_SHIELD=1; done
echo "== all evals finished"
