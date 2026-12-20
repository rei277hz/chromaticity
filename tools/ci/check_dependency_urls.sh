#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../.." && pwd -P)"
cd "$repo_root"

project="$(mktemp -d "${TMPDIR:-/tmp}/dependency-url-preflight-XXXXXXXX")"
project="$(cd -- "$project" && pwd -P)"
isolation_dir="dependency-url-preflight-$$"

cleanup() {
    local exit_status=$?
    trap - EXIT
    if [[ "$PWD" == "$project" ]]; then
        buck2 clean --isolation-dir="$isolation_dir" >/dev/null 2>&1 || true
    fi
    rm -rf -- "$project"
    exit "$exit_status"
}

trap cleanup EXIT

# --no-remote-cache disables the action cache. Buck2 can still satisfy a
# download from the CAS after just a HEAD request. Start a fresh daemon
# without a CAS address so every http_file must fetch and verify the body.
mkdir -p "$project/tools" "$project/toolchains"
cp -R tools/ci "$project/tools/"
cp toolchains/remote_execution.bzl "$project/toolchains/"
cat > "$project/toolchains/BUCK" <<'EOF'
load(":remote_execution.bzl", "register_remote_platforms")
register_remote_platforms()
EOF

# Follow the pin maps imported by the real target, including any new ones.
buck2 audit includes tools/ci/BUCK | while IFS= read -r path; do
    case "$path" in
        "$repo_root"/prelude/*|"$repo_root"/tools/ci/*) continue ;;
        "$repo_root"/*)
            relative="${path#"$repo_root"/}"
            mkdir -p "$project/$(dirname -- "$relative")"
            cp "$path" "$project/$relative"
            ;;
    esac
done

awk '/^\[/ { client = ($1 == "[buck2_re_client]") } !client' .buckconfig > "$project/.buckconfig"
cat >> "$project/.buckconfig" <<'EOF'

[buck2]
  file_watcher = fs_hash_crawler

[http]
  connect_timeout_ms = 30000
  read_timeout_ms = 60000
  max_concurrent_requests = 8
EOF

cd "$project"
if [[ "$(buck2 root --kind project)" != "$project" ]]; then
    echo "Set TMPDIR to a directory outside a Buck2 project for fresh downloads." >&2
    exit 1
fi
buck2 build \
    --remote-only \
    --no-remote-cache \
    --materializations=all \
    --keep-going \
    --target-platforms=toolchains//:linux \
    --isolation-dir="$isolation_dir" \
    //tools/ci:dependency_url_preflight
