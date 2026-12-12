#!/usr/bin/env bash
# R0 v3: re-run the PROSAIL/SRF optical gates for all five platforms after PR #12
# (six shared bands incl. S2 B8A/nir08a, platform-keyed decoders, magnitude-gated
# sign criterion). Thresholds are unchanged (RMSE <= 0.01, corr >= 0.95,
# gated sign agreement >= 0.95, relMAE <= 0.20). This script only runs the
# committed runner and records its reports; it never edits a threshold.
set -uo pipefail
cd /home/mahdi/RS/Thesis/PINN

PY=/home/mahdi/micromamba/envs/geo/bin/python
export PYTHONPATH=scratch/experimental_wcfm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=scratch/results/radiant_r0_optical/v3
mkdir -p "$OUT"

status=0
for sensor in L8_OLI L9_OLI S2A_MSI S2B_MSI S2C_MSI; do
  echo "[r0-v3] $sensor $(date -u +%FT%TZ)" | tee -a "$OUT/run.log"
  "$PY" -X utf8 scratch/radiant_aux/run_optical_gates.py \
    --sensor "$sensor" --out-dir "$OUT" 2>&1 | tee -a "$OUT/${sensor}.log"
  rc=${PIPESTATUS[0]}
  echo "[r0-v3] $sensor exit=$rc" | tee -a "$OUT/run.log"
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 3 ]; then status=1; fi
done

echo "[r0-v3] sign summary" | tee -a "$OUT/run.log"
"$PY" -X utf8 scratch/radiant_aux/summarize_r0_signs.py \
  --out "$OUT/sign_summary.json" \
  "$OUT/r0_optical_l8_oli.json" "$OUT/r0_optical_l9_oli.json" \
  "$OUT/r0_optical_s2a_msi.json" "$OUT/r0_optical_s2b_msi.json" \
  "$OUT/r0_optical_s2c_msi.json" 2>&1 | tee -a "$OUT/sign_summary.log"
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then status=1; fi

echo "[r0-v3] overall status=$status (0 = all five gates + sign summary passed)" \
  | tee -a "$OUT/run.log"
exit "$status"
