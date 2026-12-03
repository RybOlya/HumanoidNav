#!/usr/bin/env bash
# Run a long job (training, eval) in a detached tmux session that survives closing Cursor,
# the terminal or logging out, with suspend on idle and on lid close blocked while it runs.
#
#   WH_MEMORY=bev ... scripts/train_tmux.sh <session> <log> <command...>
#
# WH_* and PYTORCH_* variables of the calling shell are passed into the session; output goes
# to the tmux pane and to <log>. The pane stays open after the job ends.
#
#   tmux ls                                  list sessions
#   tmux attach -t <session>                 watch (detach again: Ctrl-b d)
#   tmux send-keys -t <session> C-c          stop (wait for the next model_*.pt first)
#   tmux kill-session -t <session>           close the pane after the job ended
set -euo pipefail
if [ $# -lt 3 ]; then
    sed -n 2,13p "$0"
    exit 1
fi
session=$1
log=$2
shift 2
cd "$(dirname "$0")/.."
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "tmux session '$session' already exists"
    exit 1
fi
mkdir -p "$(dirname "$log")"

envs=""
while IFS= read -r kv; do
    envs+="$(printf '%q' "$kv") "
done < <(env | grep -E '^(WH_|PYTORCH_)' | sort || true)

job="env $envs systemd-inhibit --what=sleep:idle:handle-lid-switch --who=HumanoidNav --why=$(printf '%q' "$session") $(printf '%q ' "$@")"
script="$job 2>&1 | tee $(printf '%q' "$log"); echo; echo \"[$session finished, exit \${PIPESTATUS[0]}]\"; exec bash"
tmux new-session -d -s "$session" -c "$PWD" bash -c "$script"
echo "started tmux session '$session' (log: $log)"
echo "  env: ${envs:-none}"
echo "  attach: tmux attach -t $session"
