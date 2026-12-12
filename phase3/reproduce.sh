#!/usr/bin/env bash
# Verify the frozen artifact from a checkout. No API requests or model predictions.
set -euo pipefail
cd "$(dirname "$0")"
: "${CLEF_ENCODER:?Set CLEF_ENCODER to the absolute directory containing joint_schema_model.py}"
py="${PYTHON:-python3}"
out="$(mktemp -d)"
trap 'find "$out" -depth -delete' EXIT
"$py" provenance.py
"$py" index.py "$out/INDEX.md"
cmp "$out/INDEX.md" INDEX.md
"$py" -m unittest discover -s tests -v
"$py" validate.py --out "$out/property.json"
cmp "$out/property.json" manifests/property.json
"$py" design/inventory.py "$out/cost.json"
cmp "$out/cost.json" provenance/cost.json
PYTHONHASHSEED=398 "$py" build.py --model "$CLEF_ENCODER" --out "$out/canonical" --release
diff -qr "$out/canonical" canonical
"$py" audit.py "$out/canonical" "$out/statistics.json"
cmp "$out/statistics.json" manifests/statistics.json
"$py" diagnostics.py "$out/canonical" "$out/diagnostics.json"
cmp "$out/diagnostics.json" manifests/diagnostics.json
cd ..
sha256sum -c --quiet PHASE_III_A_MANIFEST.sha256
sha256sum -c --quiet PHASE_II_MANIFEST.sha256
echo "Release and Phase II integrity checks passed."
