#!/usr/bin/env bash
# Build a self-contained folder and zip of the native server with a model.
#   native/package.sh [model-dir]   -> exports/tinyllm-v9-jarvis2-native.zip
set -euo pipefail
cd "$(dirname "$0")/.."
model="${1:-exports/tinyllm-v9-jarvis2/tinyllm-v9}"
name="tinyllm-v9-jarvis2-native"
native/build.sh
rm -rf "exports/$name" "exports/$name.zip"
mkdir -p "exports/$name/build" "exports/$name/tinyllm-v9"
cp native/{engine.c,engine.py,tokenizer.py,server.py,bench.py,build.sh} "exports/$name/"
cp native/dist/{run.sh,test.sh,README.md} "exports/$name/"
cp src/tinyllm/tools.py "exports/$name/"
cp native/build/libtinyllm.dylib "exports/$name/build/"
cp "$model"/{config.json,model.safetensors,tokenizer.json} "exports/$name/tinyllm-v9/"
(cd exports && COPYFILE_DISABLE=1 zip -qr -X "$name.zip" "$name")
ls -lh "exports/$name.zip"
