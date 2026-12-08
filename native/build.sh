#!/usr/bin/env bash
# Build the native engine (Apple Silicon, Command Line Tools only).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
clang -O3 -mmacosx-version-min=14.0 -mcpu=apple-m1+fp16+fp16fml -Wall -Wextra -dynamiclib engine.c -o build/libtinyllm.dylib
