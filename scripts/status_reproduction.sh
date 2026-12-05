#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
exec "${REPRO_PYTHON:-$root/.venv-gpu/bin/python}" "$root/scripts/reproduction.py" status "$@"
