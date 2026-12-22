#!/usr/bin/env bash
# JustiGraph v2.1: supplement to version 2 (resumable; no training; versions 1 and 2 are only read).
#
#   bash run_justigraph.sh --smoke         # quick check (run_tag smoke)
#   bash run_justigraph.sh                 # Tree-of-Evidence baseline, direct comparisons, new narratives (run_tag main)
#   bash run_justigraph.sh --temporal      # OPTIONAL: E1 and E2 on the temporal test set (run_tag temporal, no narratives)
#
# Re-run a finished step:  rm outputs/logs/<run_tag>/done/<step>
# Writes only ~/justigraph/JustiGraph_v2_1/outputs/...
set -euo pipefail
cd "$(dirname "$0")"
ARGS=(); TEMPORAL=0; SMOKE=0
for a in "$@"; do
  case "$a" in
    --smoke) ARGS+=(--extra-config configs/smoke.yaml); SMOKE=1 ;;
    --temporal) ARGS+=(--extra-config configs/temporal.yaml); TEMPORAL=1 ;;
    *) ARGS+=("$a") ;;
  esac
done
if [[ $SMOKE == 1 && $TEMPORAL == 1 ]]; then echo "Use --smoke or --temporal, not both."; exit 1; fi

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
step 04_baseline   $PY scripts/04_baseline.py ${ARGS[@]+"${ARGS[@]}"}
if [[ $TEMPORAL == 0 ]]; then
  step 05_narratives $PY scripts/05_narratives.py ${ARGS[@]+"${ARGS[@]}"}
fi
rm -f "$DONE/06_report"
step 06_report     $PY scripts/06_report.py ${ARGS[@]+"${ARGS[@]}"}
echo
echo "Finished. Summary: JustiGraph_v2_1/outputs/results/<run_tag>/SUMMARY.md"
echo "Aggregate export (only this may leave the server): JustiGraph_v2_1/outputs/export/<run_tag>/JustiGraph_v2_1_*Results_<date>.zip"
