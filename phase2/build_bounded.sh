#!/bin/bash
# Run in the Phase II working directory after validating the traced build.
set -euo pipefail
cd "$(dirname "$0")"
mkdir lab
cp -R llama.cpp lab/
cp build-mac.sh lab/
git -C lab/llama.cpp apply ../../bounded.patch
./lab/build-mac.sh
if [[ -d build/bin/kernels ]]; then cp -R build/bin/kernels lab/build/bin/; fi
