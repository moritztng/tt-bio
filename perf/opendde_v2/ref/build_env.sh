#!/bin/bash
# OpenDDE-v2 upstream CPU fp32 reference venv (row opendde-v2-ref). CONFIDENTIAL.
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
echo BUILD_OK
