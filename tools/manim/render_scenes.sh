#!/usr/bin/env bash
#
# Render the Manim scenes of the project page: 1920x1080, 30 fps, one file per scene.
#   ./tools/manim/render_scenes.sh [theme ...]     themes: light dark (default: both)
#   MANIM_QUALITY=ql ./tools/manim/render_scenes.sh light    quick preview
#   MANIM_UV_PROJECT=/path/to/project ./tools/manim/render_scenes.sh
#       use the environment of another uv project that already has manim, without syncing
#
# Output: build/manim/<theme>/<Scene>.mp4. tools/ffmpeg/encode_clips.sh turns these into
# the clips and posters under site/media.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SCENES_FILE="${SCRIPT_DIR}/nsf_sde_scenes/scenes.py"
BUILD_ROOT="${PROJECT_ROOT}/build/manim"
RESOLUTION="${MANIM_RESOLUTION:-1920,1080}"
QUALITY="${MANIM_QUALITY:-qh}"
FPS="${MANIM_FPS:-30}"

SCENES=(EulerMaruyama EnsemblePathsToDensity ChapmanKolmogorovConsistency)

if [[ -n "${MANIM_UV_PROJECT:-}" ]]; then
  RUN=(uv run --no-sync --project "${MANIM_UV_PROJECT}")
else
  RUN=(uv run --project "${SCRIPT_DIR}")
fi

THEMES=("$@")
[[ ${#THEMES[@]} -eq 0 ]] && THEMES=(dark light)

for theme in "${THEMES[@]}"; do
  out="${BUILD_ROOT}/${theme}"
  mkdir -p "${out}"
  for scene in "${SCENES[@]}"; do
    echo "-> ${scene} [${theme}, ${RESOLUTION}, ${QUALITY}, ${FPS} fps]"
    SDE_ANIMATION_THEME="${theme}" "${RUN[@]}" manim "${SCENES_FILE}" "${scene}" \
      -r "${RESOLUTION}" "-${QUALITY}" --fps "${FPS}" \
      --media_dir "${out}/media/${scene}" --disable_caching -v WARNING --progress_bar none \
      -o "${scene}.mp4"
    cp "$(find "${out}/media/${scene}/videos" -name "${scene}.mp4" | head -1)" "${out}/${scene}.mp4"
  done
done
