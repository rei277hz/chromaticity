#!/usr/bin/env bash
set -euo pipefail

script_dir="$(python3 -c 'import os, sys; print(os.path.dirname(os.path.realpath(sys.argv[1])))' "${BASH_SOURCE[0]}")"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
cd "$repo_root"

exec python3 "$repo_root/tools/ci/format.py" \
    --buildifier "$BUCK_DEFAULT_RUNTIME_RESOURCES/tools/ci/buildifier" \
    --ruff "$BUCK_DEFAULT_RUNTIME_RESOURCES/tools/ci/ruff" \
    --taplo "$BUCK_DEFAULT_RUNTIME_RESOURCES/tools/ci/taplo" \
    "$@"
