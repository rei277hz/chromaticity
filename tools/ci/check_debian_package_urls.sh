#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd)"
cd "$repo_root"

isolation_dir="debian-url-preflight-$(date +%s)-${RANDOM}-${RANDOM}"

cleanup() {
    local exit_status=$?
    trap - EXIT
    buck2 clean --isolation-dir="$isolation_dir" >/dev/null 2>&1 || true
    exit "$exit_status"
}

trap cleanup EXIT

buck2 build \
    --remote-only \
    --no-remote-cache \
    --keep-going \
    --target-platforms=toolchains//:linux \
    --isolation-dir="$isolation_dir" \
    //tools/ci:debian_package_url_preflight
