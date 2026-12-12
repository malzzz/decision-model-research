#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/bin:/opt/homebrew/bin:$PATH
export DEVELOPER_DIR=/Library/Developer/CommandLineTools
test "$(git -C llama.cpp rev-parse HEAD)" = 1579b02545274244eb159d204218d8dfab37baf0
cmake -S llama.cpp -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DBUILD_SHARED_LIBS=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
 -DTOSH_ENABLE_DYNAMIC_MOE=ON -DGGML_NATIVE=OFF -DCMAKE_OSX_ARCHITECTURES=x86_64 \
 -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DCMAKE_CXX_FLAGS=-DTOSH_VERSION=0.89.0 \
 -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_IS_DEV=OFF -DLLAMA_BUILD_UI=OFF \
 -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON \
 -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF
cmake --build build --config Release -j 24 -t llama-server -- -k 12
