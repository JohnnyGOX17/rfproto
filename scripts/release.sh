#!/usr/bin/env bash
# Tag HEAD of main and push both; the tag push triggers publish-to-pypi.yml.
# Usage: scripts/release.sh [X.Y.Z] [message]   (default: bump patch of latest tag)
set -euo pipefail

[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || { echo "ERROR: not on main" >&2; exit 1; }

last="$(git describe --tags --abbrev=0)"
next="${1:-${last%.*}.$(( ${last##*.} + 1 ))}"

git tag -am "${2:-$next}" "$next"
# atomic: main and the tag land together or not at all; drop the local tag on failure so a rerun works
git push --atomic origin main "$next" || { git tag -d "$next"; exit 1; }
echo "Released $next (previous $last)"
