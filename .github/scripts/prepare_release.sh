#!/usr/bin/env bash
set -euo pipefail

required=(
  dist/sha256sum.txt
  dist/Ollama-darwin.zip
  dist/OllamaSetup.exe
  dist/install.ps1
  dist/install.sh
  dist/ollama-windows-amd64.zip
  dist/ollama-windows-arm64.zip
)
for payload in "${required[@]}"; do
  if [ ! -s "$payload" ]; then
    echo "::error::Missing or empty release artifact: $payload"
    exit 1
  fi
done

retry() {
  local attempt
  for attempt in 1 2 3; do
    if "$@"; then
      return 0
    fi
    if [ "$attempt" -lt 3 ]; then
      echo "::warning::Attempt $attempt failed; retrying in $((attempt * 15))s: $*" >&2
      sleep "$((attempt * 15))"
    fi
  done
  echo "::error::Failed after 3 attempts: $*" >&2
  return 1
}

# An earlier RC may still be offered to clients. Never move its release
# or replace its downloads, even if both tags have the same base version.
tag=$GITHUB_REF_NAME
if ! release=$(gh release view "$tag" --json databaseId,isDraft); then
  gh release create "$tag" --verify-tag --title "$tag" --draft --generate-notes --prerelease
  release=$(gh release view "$tag" --json databaseId,isDraft)
fi
if ! id=$(jq -er 'select(.isDraft) | .databaseId' <<< "$release"); then
  echo "::error::Refusing to replace a published release for $tag"
  exit 1
fi

# Only a complete draft should have a checksum manifest, including on reruns.
endpoint="repos/${GITHUB_REPOSITORY}/releases/$id"
manifest_id=$(gh api "$endpoint" --jq '.assets[] | select(.name == "sha256sum.txt") | .id')
if [[ -n "$manifest_id" ]]; then
  gh api --method DELETE "repos/${GITHUB_REPOSITORY}/releases/assets/$manifest_id"
fi

shopt -s nullglob
pids=()
payloads=()
for payload in dist/*.txt dist/*.zip dist/*.tgz dist/*.tar.zst dist/*.exe dist/*.dmg dist/*.ps1 dist/*.sh; do
  [[ "$payload" == dist/sha256sum.txt ]] && continue
  payloads+=("$payload")
  retry gh release upload "$tag" "$payload" --clobber &
  pids+=($!)
  sleep 1
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if ((failed)); then
  echo "::error::One or more uploads failed"
  exit 1
fi

draft=$(retry gh api "$endpoint")
for payload in "${payloads[@]}"; do
  if ! jq -e --arg name "${payload##*/}" --argjson size "$(wc -c < "$payload")" '
    .draft and any(.assets[]; .name == $name and .state == "uploaded" and .size == $size)
  ' <<< "$draft" >/dev/null; then
    echo "::error::Incomplete draft upload for $payload"
    exit 1
  fi
done
retry gh release upload "$tag" dist/sha256sum.txt --clobber
