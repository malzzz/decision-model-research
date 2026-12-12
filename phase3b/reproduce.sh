#!/bin/bash
# Audit the published files and rebuild derived output. No inference.
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum --quiet --check PHASE_II_MANIFEST.sha256
sha256sum --quiet --check PHASE_III_A_MANIFEST.sha256
sha256sum --quiet --check PHASE_III_B_LOCK.sha256
sha256sum --quiet --check PHASE_III_B_MANIFEST.sha256
cd phase3b
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python3 -m unittest tests_pipeline tests_effects tests_extensions bf_tests
python3 verify_pins.py
if [[ -n "${CLEF_ENCODER:-}" ]]; then
  workspace=$(mktemp -d)
  trap 'find "$workspace" -depth -delete' EXIT
  "${ENCODER_PYTHON:-python3}" selection.py lock --dest "$workspace/in" --manifest "$workspace/check"
  for file in "$workspace"/check/*; do cmp "$file" "manifest/$(basename "$file")"; done
fi
python3 audit_run.py final
python3 performance.py final
python3 baselines.py
python3 effects.py --stage final
python3 plots_effects.py
python3 extensions.py
python3 bf_panel.py select
python3 bf_analysis.py
