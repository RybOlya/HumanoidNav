#!/usr/bin/env bash
# Renders TikZ figures to <name>_en / <name>_uk (.pdf and .png); arch_fig.tex becomes arch_en / arch_uk.
#   ./build_fig.sh                 all figures
#   ./build_fig.sh fig_memory      one figure
set -euo pipefail
cd "$(dirname "$0")"
figs=("$@"); [ ${#figs[@]} -eq 0 ] && figs=(arch_fig fig_memory fig_training fig_behaviour)
for fig in "${figs[@]}"; do
  base=${fig%_fig}
  for lang in en uk; do
    pre=""; [ $lang = uk ] && pre='\def\uk{1}'
    job="${base}_$lang"
    if ! lualatex -interaction=nonstopmode -halt-on-error -jobname="$job" "$pre\input{$fig.tex}" > /dev/null; then
      grep -m3 -A4 "^!" "$job.log"; exit 1
    fi
    pdftocairo -png -r 300 -singlefile "$job.pdf" "$job"
    rm -f "$job.aux" "$job.log"
  done
done
echo ok
