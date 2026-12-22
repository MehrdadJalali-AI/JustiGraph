#!/usr/bin/env bash
# JustiGraph v2: robust certificates on the graphs and models of version 1 (resumable; no training).
#
#   bash run_justigraph.sh --smoke         # quick check on 100 visits (run_tag smoke)
#   bash run_justigraph.sh                 # full run (run_tag main)
#   bash run_justigraph.sh --set explain.n_stays=1000      # any config override
#
# Re-run a finished step:  rm outputs/logs/<run_tag>/done/<step>
# Reads only ~/justigraph/JustiGraph/outputs/... (version 1); writes only ~/justigraph/JustiGraph_v2/outputs/...
set -euo pipefail
cd "$(dirname "$0")"
ARGS=()
for a in "$@"; do
  if [[ "$a" == "--smoke" ]]; then ARGS+=(--extra-config configs/smoke.yaml); else ARGS+=("$a"); fi
done

# optional conda environment; without it, the current python is used
if [[ -z "${CONDA_PREFIX:-}" && -d "$HOME/justigraph/env" ]]; then
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"; conda activate "$HOME/justigraph/env" || true
  fi
fi
PY="${PYTHON:-python}"
$PY - <<'PYEOF'
import importlib.util, sys
missing = [m for m in ("numpy", "pandas", "pyarrow", "scipy", "sklearn", "torch", "yaml", "matplotlib")
           if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("missing python packages: " + ", ".join(missing) + "  (activate ~/justigraph/env)")
import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (will run on CPU, much slower)")
PYEOF

LOGS="$($PY scripts/_paths.py ${ARGS[@]+"${ARGS[@]}"})"
DONE="$LOGS/done"; mkdir -p "$DONE"
step() {
  local name="$1"; shift
  if [[ -f "$DONE/$name" ]]; then echo "== skip $name (done)"; return; fi
  echo "== $(date '+%F %T') START $name"
  "$@" 2>&1 | tee -a "$LOGS/run_justigraph.out"
  touch "$DONE/$name"
  echo "== $(date '+%F %T') DONE  $name"
}
step 00_check      $PY scripts/00_check.py ${ARGS[@]+"${ARGS[@]}"}
step 04_explain    $PY scripts/04_explain.py ${ARGS[@]+"${ARGS[@]}"}
step 05_narratives $PY scripts/05_narratives.py ${ARGS[@]+"${ARGS[@]}"}
rm -f "$DONE/06_report"
step 06_report     $PY scripts/06_report.py ${ARGS[@]+"${ARGS[@]}"}
echo
echo "Finished. Summary: JustiGraph_v2/outputs/results/<run_tag>/SUMMARY.md"
echo "Aggregate export (only this may leave the server): JustiGraph_v2/outputs/export/<run_tag>/JustiGraph_v2_Results_<date>.zip"
