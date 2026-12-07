#!/usr/bin/env bash
# Usage: bash rsi_collect/analyze.sh OUTPUT ANALYSIS_IMAGE [COMMAND ...]
set -euo pipefail
root=$(realpath "${1:?collection output required}")
image=${2:?analysis image required}
shift 2
test -d "$root/exports/search"
exec docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges \
  --read-only --tmpfs /tmp --mount "type=bind,src=$root/exports/search,dst=/episodes,readonly" \
  "$image" "$@"
