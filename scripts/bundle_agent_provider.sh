#!/bin/sh
set -eu

revision=0352fc4db051fa933430fb6c75723efb7fe903dc
source_dir=${1:?usage: scripts/bundle_agent_provider.sh /path/to/pi-ollama}
dir=$(cd "$(dirname "$0")/../internal/agent/provider" && pwd)
archive=$(mktemp "$dir/agent-provider.XXXXXX")
trap 'rm -f "$archive"' EXIT
git -C "$source_dir" archive --format=zip --output="$archive" "$revision" -- index.ts src package.json LICENSE
mv "$archive" "$dir/agent-provider.zip"
