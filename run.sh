#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    python3.11 -m venv .venv
fi
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONNOUSERSITE=1
python -m pip install --disable-pip-version-check -q \
    --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
exec python main.py "$@"
