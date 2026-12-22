#!/usr/bin/env bash
#
# Turn the Manim renders into the clips and posters the page uses.
#   ./tools/ffmpeg/encode_clips.sh [theme ...]     themes: light dark (default: both)
#
# Input:  build/manim/<theme>/<Scene>.mp4 (1920x1080, from tools/manim/render_scenes.sh)
# Output: site/media/<theme>/<clip>.mp4 (1280x720, H.264) and <clip>.webp (poster)
#
# js/main.js loads media/<theme>/<clip>.mp4 for every <video data-clip="<clip>">, so the
# clip names below are the ones used in site/index.html. The poster is the frame that
# shows the most of what the clip is about, counted in frames of the 30 fps render.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# clip  scene  poster-frame
CLIPS=(
  "euler-maruyama      EulerMaruyama                 222"
  "ensemble-density    EnsemblePathsToDensity        510"
  "chapman-kolmogorov  ChapmanKolmogorovConsistency  355"
)

THEMES=("$@")
[[ ${#THEMES[@]} -eq 0 ]] && THEMES=(dark light)

for theme in "${THEMES[@]}"; do
  out="${PROJECT_ROOT}/site/media/${theme}"
  mkdir -p "${out}"
  for entry in "${CLIPS[@]}"; do
    read -r clip scene poster <<< "${entry}"
    src="${PROJECT_ROOT}/build/manim/${theme}/${scene}.mp4"
    ffmpeg -y -loglevel error -i "${src}" \
      -vf "scale=1280:720:flags=lanczos" \
      -an -c:v libx264 -preset slow -crf 23 -pix_fmt yuv420p -movflags +faststart \
      "${out}/${clip}.mp4" < /dev/null
    ffmpeg -y -loglevel error -i "${out}/${clip}.mp4" \
      -vf "select=eq(n\,${poster})" -frames:v 1 -c:v libwebp -quality 82 \
      "${out}/${clip}.webp" < /dev/null
    echo "${theme}/${clip}"
  done
done
