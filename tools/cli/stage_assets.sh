#!/usr/bin/env bash
#
# Copy the version-controlled figures into the site: assets/figures -> site/assets/images.
# The videos and posters are written straight to site/media by tools/ffmpeg/encode_clips.sh.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SOURCE="${PROJECT_ROOT}/assets/figures"
DEST="${PROJECT_ROOT}/site/assets/images"

mkdir -p "${DEST}"
cp -a "${SOURCE}/." "${DEST}/"
echo "Figures copied to ${DEST}"
