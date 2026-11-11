#!/bin/bash
# Kestrel upstream CPU fp32 reference venv (row kestrel-ref). CONFIDENTIAL.
set -euo pipefail
R=$HOME/conf/kestrel/ref
SRC=$HOME/conf/kestrel/upstream/OpenDDE-beta-opendde-v2-release-rc
cd "$R"
python3.12 -m venv venv
venv/bin/python -m pip install -q --upgrade pip
venv/bin/python -m pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
venv/bin/python -m pip install -q "$SRC"
venv/bin/python -m pip freeze > freeze.txt
sha256sum freeze.txt > freeze.sha256
echo BUILD_OK
