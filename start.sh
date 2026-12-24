#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [ -x .venv/bin/python ]; then exec .venv/bin/python -m agent3d.studio "$@"; fi
exec python3 -m agent3d.studio "$@"
