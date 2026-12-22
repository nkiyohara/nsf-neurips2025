#!/usr/bin/env bash
#
# Build every generated file of the site, in order:
#   1. manim/render_scenes.sh   Manim renders        -> build/manim/<theme>
#   2. ffmpeg/encode_clips.sh   clips and posters    -> site/media/<theme>
#   3. cli/stage_assets.sh      figures              -> site/assets/images
#
# Theme arguments (light, dark) are passed on to the first two steps.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/../manim/render_scenes.sh" "$@"
"${SCRIPT_DIR}/../ffmpeg/encode_clips.sh" "$@"
"${SCRIPT_DIR}/stage_assets.sh"

echo "Media build complete."
