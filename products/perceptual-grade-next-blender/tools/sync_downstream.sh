#!/usr/bin/env bash
set -euo pipefail

[[ "$#" == 0 ]] || {
    printf 'This script takes no arguments.\n' >&2
    exit 2
}

readonly upstream_repository="rei277hz/chromaticity"
readonly downstream_repository="rei277hz/perceptual-grade"
readonly upstream_url="https://github.com/${upstream_repository}.git"
readonly downstream_url="https://github.com/${downstream_repository}.git"
readonly downstream_main="refs/heads/main"
readonly manifest_path="products/perceptual-grade-next-blender/blender_manifest.toml"

fail() {
    printf 'Perceptual Grade sync stopped: %s\n' "$1" >&2
    exit 1
}

for tool in awk base64 buck2 gh git gpg mktemp realpath sl tty; do
    command -v "$tool" >/dev/null 2>&1 || fail "Required command is missing: $tool"
done
[[ -t 0 && -t 1 ]] || fail 'Run this script in an interactive terminal for GPG pinentry.'

script_path="$(realpath -- "${BASH_SOURCE[0]}")"
repo_root="$(cd -- "$(dirname -- "$script_path")/../../.." && pwd -P)"
cd -- "$repo_root"
[[ "$(sl root)" == "$repo_root" ]] || fail 'The script is not inside the expected Chromaticity Sapling checkout.'

[[ "$(sl config gpg.enabled)" == true ]] || fail 'Sapling GPG signing is disabled.'
[[ "$(sl config signing.backend)" == gpg ]] || fail 'Sapling is not configured to use GPG signing.'
signing_key="$(sl config signing.key)"
[[ -n "$signing_key" ]] || fail 'Sapling has no configured GPG signing key.'
gpg_binary="$(realpath -- "$(command -v gpg)")"
signing_records="$(gpg --batch --with-colons --list-secret-keys "$signing_key")" || fail 'The configured GPG secret key is unavailable.'
signing_fingerprint="$(awk -F: '$1 == "sec" { primary = 1; next } primary && $1 == "fpr" { print $10; exit }' <<<"$signing_records")"
[[ "$signing_fingerprint" =~ ^[[:xdigit:]]{40,64}$ ]] || fail 'Could not identify the configured GPG primary-key fingerprint.'
GPG_TTY="$(tty)" || fail 'Could not determine the terminal for GPG pinentry.'
export GPG_TTY GH_PROMPT_DISABLED=1 GIT_NO_REPLACE_OBJECTS=1 GIT_TERMINAL_PROMPT=0

[[ "$(gh api user --jq '.login')" == "rei277hz" ]] || fail 'Authenticate gh as rei277hz before running this script.'
[[ "$(gh api "repos/${upstream_repository}" --jq '.default_branch')" == main ]] || fail 'Chromaticity GitHub default branch is not main.'
[[ "$(gh api "repos/${downstream_repository}" --jq '.default_branch')" == main ]] || fail 'Perceptual Grade GitHub default branch is not main.'

upstream_sha="$(gh api "repos/${upstream_repository}/commits/main" --jq '.sha')"
[[ "$upstream_sha" =~ ^[0-9a-f]{40}$ ]] || fail 'GitHub returned an invalid upstream main SHA.'
downstream_sha="$(gh api "repos/${downstream_repository}/commits/main" --jq '.sha')"
[[ "$downstream_sha" =~ ^[0-9a-f]{40}$ ]] || fail 'GitHub returned an invalid downstream main SHA.'
downstream_message="$(gh api "repos/${downstream_repository}/commits/${downstream_sha}" --jq '.commit.message')"
if [[ "$downstream_message" =~ ^Sync\ from\ https://github\.com/rei277hz/chromaticity/commit/([0-9a-f]{40})$ ]]; then
    synced_sha="${BASH_REMATCH[1]}"
else
    fail 'Downstream main does not end at a sync commit. Review its manual changes before publishing.'
fi

comparison="$(gh api "repos/${upstream_repository}/compare/${synced_sha}...${upstream_sha}" --jq '.status')"
[[ "$comparison" == ahead ]] || fail "Upstream main is not a strict descendant of the latest downstream sync source ($synced_sha)."

manifest_encoded="$(gh api "repos/${upstream_repository}/contents/${manifest_path}?ref=${upstream_sha}" --jq '.content')"
manifest="$(base64 --decode <<<"$manifest_encoded")" || fail 'Could not decode the pinned upstream manifest.'
manifest_id="$(awk -F'"' '$1 == "id = " { print $2 }' <<<"$manifest")"
version="$(awk -F'"' '$1 == "version = " { print $2 }' <<<"$manifest")"
[[ "$manifest_id" == perceptual_grade ]] || fail 'The pinned upstream manifest is not the Perceptual Grade extension.'
[[ "$version" =~ ^[0-9]+(\.[0-9]+){2}([.-][0-9A-Za-z.-]+)?$ ]] || fail 'The pinned upstream manifest has an invalid extension version.'

github_git() {
    git -c credential.interactive=never -c credential.helper= -c 'credential.helper=!gh auth git-credential' "$@"
}

temporary_root="$(mktemp -d "${TMPDIR:-/tmp}/perceptual-grade-sync.XXXXXX")" || fail 'Could not create the temporary publication directory.'
upstream_checkout="$temporary_root/chromaticity"
downstream_checkout="$temporary_root/perceptual-grade"
cleanup() {
    if [[ -d "$upstream_checkout" ]]; then
        (cd -- "$upstream_checkout" && buck2 kill) >/dev/null 2>&1 || true
    fi
    rm -rf -- "$temporary_root" || true
}
trap cleanup EXIT
github_git clone --quiet --depth 1 --single-branch --branch main --no-tags "$upstream_url" "$upstream_checkout" || fail 'Could not clone Chromaticity GitHub main.'
[[ "$(git -C "$upstream_checkout" rev-parse HEAD)" == "$upstream_sha" ]] || fail 'Chromaticity main changed while it was being cloned.'
github_git clone --quiet --depth 1 --single-branch --branch main --no-tags "$downstream_url" "$downstream_checkout" || fail 'Could not clone downstream GitHub main.'
[[ "$(git -C "$downstream_checkout" rev-parse HEAD)" == "$downstream_sha" ]] || fail 'Downstream main changed while it was being cloned.'
[[ "$(git -C "$downstream_checkout" rev-parse --show-toplevel)" == "$downstream_checkout" ]] || fail 'The temporary downstream clone is not at its worktree root.'
[[ "$(git -C "$downstream_checkout" status --porcelain=v1 --untracked-files=all)" == "" ]] || fail 'The temporary downstream clone is not clean.'

printf 'Building Perceptual Grade %s from Chromaticity main at %s\n' "$version" "$upstream_sha"
(cd -- "$upstream_checkout" && buck2 run --remote-only //products/perceptual-grade-next-blender:publish -- --source-commit "$upstream_sha" --destination "$downstream_checkout") || fail 'The pinned extension build or installation failed.'

git -C "$downstream_checkout" add -f -A -- . || fail 'Could not stage the installed extension snapshot.'
reviewed_tree="$(git -C "$downstream_checkout" write-tree)" || fail 'Could not compute the staged snapshot tree.'
[[ "$reviewed_tree" =~ ^[0-9a-f]{40}$ ]] || fail 'Git returned an invalid downstream snapshot tree.'
commit_message="Sync from https://github.com/${upstream_repository}/commit/${upstream_sha}"
parent="$(git -C "$downstream_checkout" rev-parse HEAD)"

[[ "$(gh api "repos/${upstream_repository}/commits/main" --jq '.sha')" == "$upstream_sha" ]] || fail 'Chromaticity main changed while the snapshot was building.'
[[ "$(gh api "repos/${downstream_repository}/commits/main" --jq '.sha')" == "$downstream_sha" ]] || fail 'Perceptual Grade main changed while the snapshot was building.'

git -C "$downstream_checkout" \
    -c gpg.format=openpgp \
    -c gpg.program="$gpg_binary" \
    -c user.signingkey="$signing_key" \
    commit --allow-empty "-S${signing_key}" --cleanup=verbatim \
    --message "$commit_message" || fail 'GPG signing the downstream sync commit failed.'
candidate="$(git -C "$downstream_checkout" rev-parse HEAD)"
[[ "$(git -C "$downstream_checkout" show -s --format='%P' "$candidate")" == "$parent" ]] || fail 'The signed sync commit has an unexpected parent.'
[[ "$(git -C "$downstream_checkout" show -s --format='%T' "$candidate")" == "$reviewed_tree" ]] || fail 'The signed sync commit has an unexpected snapshot tree.'
[[ "$(git -C "$downstream_checkout" show -s --format='%B' "$candidate")" == "$commit_message" ]] || fail 'The signed sync commit message is incorrect.'
git -C "$downstream_checkout" -c gpg.format=openpgp -c gpg.program="$gpg_binary" verify-commit "$candidate" || fail 'Git could not verify the new sync commit signature.'
[[ "$(git -C "$downstream_checkout" -c gpg.format=openpgp -c gpg.program="$gpg_binary" show -s --format='%GP' "$candidate")" == "$signing_fingerprint" ]] || fail 'The sync commit was signed by a different GPG key.'

[[ "$(gh api "repos/${upstream_repository}/commits/main" --jq '.sha')" == "$upstream_sha" ]] || fail 'Chromaticity main changed before the downstream push.'
[[ "$(gh api "repos/${downstream_repository}/commits/main" --jq '.sha')" == "$downstream_sha" ]] || fail 'Perceptual Grade main changed before the downstream push.'
github_git -C "$downstream_checkout" push --no-follow-tags --recurse-submodules=no "$downstream_url" "${candidate}:${downstream_main}" || fail 'The normal downstream push failed. No force push was attempted.'

[[ "$(gh api "repos/${downstream_repository}/commits/main" --jq '.sha')" == "$candidate" ]] || fail 'Could not verify the published downstream main SHA.'
[[ "$(gh api "repos/${downstream_repository}/commits/${candidate}" --jq '.commit.verification.verified')" == true ]] || fail 'GitHub did not verify the published sync commit signature.'
printf 'Published signed downstream sync %s\n' "$candidate"
printf 'Source commit: %s\n' "$upstream_sha"
