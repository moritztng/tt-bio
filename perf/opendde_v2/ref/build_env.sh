#!/bin/bash
# OpenDDE v2 upstream CPU fp32 reference venv (row opendde-v2-ref). CONFIDENTIAL.
set -euo pipefail
R=$HOME/conf/opendde-v2/ref
SRC=$HOME/conf/opendde-v2/upstream/OpenDDE-beta-opendde-v2-release-rc
cd "$R"
python3.12 -m venv venv
venv/bin/python -m pip install -q --upgrade pip
venv/bin/python -m pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
venv/bin/python -m pip install -q "$SRC"
venv/bin/python -m pip freeze > freeze.txt
sha256sum freeze.txt > freeze.sha256
# kalign for template features (upstream calls it on template hits)
mkdir -p tools && [ -x tools/kalign/build/src/kalign ] || {
  git clone -q --depth 1 --branch v3.4.0 https://github.com/TimoLassmann/kalign.git tools/kalign
  cmake -S tools/kalign -B tools/kalign/build -DCMAKE_BUILD_TYPE=Release && make -C tools/kalign/build -j2; }
echo BUILD_OK
