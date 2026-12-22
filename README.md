# Neural Stochastic Flows – project page

[Visit the project page](https://nkiyohara.github.io/nsf-neurips2025/)

This repository hosts the NeurIPS 2025 project page for *Neural Stochastic
Flows*. The codebase is organised to keep reproducible build steps separate
from the lightweight site that gets deployed.

## Layout

- `site/` – the deployed page
  - `css/style.css`, `js/main.js` – stylesheet and script shared by the three project
    pages; keep them byte-identical to the Interdomain Attention copy. They hold every
    shared component: top bar, header, cards, tables, clips, accordion, picture grids,
    lightbox, BibTeX box
  - `css/page.css` – what only this page has (table variants, status marks); there is no
    page script
  - `media/<theme>/` – the clips and their posters, light and dark (committed)
  - `og.png`, `sitemap.xml` – link preview image and sitemap
- `assets/` – version-controlled figures, copied to `site/assets/images` on deploy
- `tools/` – media pipeline and checks
  - `manim/` – Manim project (`nsf_sde_scenes`) and render script
  - `ffmpeg/encode_clips.sh` – H.264 clips and WebP posters
  - `cli/` – orchestration scripts (render → encode → copy figures)
  - `build_og.py` – builds `site/og.png`
  - `check_wording.py` – compares the visible text and links of two versions of the page
  - `verify_page.py` – loads the page in Chromium at two widths and both themes
  - `check_shared.py` – the same for any of the three pages, and exercises every accordion
    entry and lightbox picture
- `build/` – throw-away render outputs
- `docs/` – notes and review reports

## Typical workflow

```bash
# Render scenes into build/manim/<theme>
./tools/manim/render_scenes.sh [light|dark]

# Encode the clips and posters into site/media/<theme>
./tools/ffmpeg/encode_clips.sh [light|dark]

# Run the whole pipeline (render, encode, copy figures)
./tools/cli/build_media.sh [light|dark]

# Preview and check the page
./tools/cli/stage_assets.sh
python3 -m http.server -d site 8765
uv run --with playwright python tools/verify_page.py http://127.0.0.1:8765/ /tmp/shots
```

The scripts rely on `uv` and `ffmpeg`. The render step resolves Manim from
`tools/manim/pyproject.toml`; set `MANIM_UV_PROJECT` to render with another
uv project that already has Manim installed.

## Continuous integration

`deploy.yml` copies the figures into `site/` and publishes it; the clips are
committed, so nothing is rendered on deploy. `build-media.yml` re-renders the
clips on demand and uploads them as an artefact.

## Local development tips

- Render outputs live under `build/`; wipe the directory to start fresh.
- Keep long-lived source artefacts (SVG, reference data) under `assets/`.
- After changing a scene, re-run the pipeline and commit `site/media/`.

## License

MIT License — feel free to use, modify, or share this project, as long as the original license is included.
