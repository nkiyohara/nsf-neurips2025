# Unified design: implementation report

Branch `feat/unified-design` (from `main`, not pushed, not merged). The page is rebuilt on the
Interdomain Attention (IA) page design, the three clips are re-rendered in the IA Manim style
in light and dark, and the head carries the link-preview and citation tags.

## What changed

| Area | Change |
| --- | --- |
| `site/css/style.css` | Replaced by the IA stylesheet, byte-identical (`cmp` against `interdomain-attention-iclr2027/site/css/style.css` reports no difference). |
| `site/css/page.css` | New. Everything this page needs beyond the shared file (list below). |
| `site/js/main.js` | Replaced by the IA `main.js`, byte-identical: theme toggle, KaTeX auto-render, `video[data-clip]` sources per theme, copy button. |
| `site/js/page.js` | New. The parts of the old `main.js` this page still needs: expand all / collapse all, opening a result when linked by `#id`, the figure lightbox. |
| `site/index.html` | Rebuilt: top bar with section links and theme toggle, centred header (venue, title, authors, affiliations, Paper / Code / BibTeX buttons), one card per topic, IA table / figure / video / BibTeX components. |
| `site/media/<theme>/` | New, committed: three clips and their posters, light and dark. |
| `site/og.png`, `site/sitemap.xml` | New. `og.png` is 1200x630, built by `tools/build_og.py` in the layout of the IA one: venue, title and subtitle on the left, a clip poster on the right. |
| `site/assets/icons.svg` | Removed; the old icon sprite is no longer referenced. |
| `tools/manim/nsf_sde_scenes/scenes.py` | Rewritten in the IA palette, fonts and line weights. See the note on the author's uncommitted edit below. |
| `tools/manim/render_scenes.sh` | 1920x1080 at 30 fps, explicit scene list, `MANIM_UV_PROJECT` to render with another uv project. |
| `tools/ffmpeg/encode_clips.sh` | New; replaces `encode_webm.sh` and `posters.sh`. 1280x720 H.264 (crf 23) and WebP posters, the recipe of the IA `cut_clips.sh`. |
| `tools/cli/*.sh` | `build_media.sh` runs render, encode, copy figures; `stage_assets.sh` only copies the figures. |
| `tools/check_wording.py`, `tools/verify_page.py`, `tools/build_og.py` | New: wording diff, Chromium check, link-preview image. |
| `.github/workflows/` | `deploy.yml` no longer renders; it copies the figures and uploads `site/`. `build-media.yml` uploads `site/media`. |
| `.gitignore`, `README.md`, `tools/manim/README.md` | Brought in line with the above. |
| `tools/manim/uv.lock` | Manim 0.19.0 to 0.22.1 (the version that rendered the clips), with its dependencies. |

### The author's uncommitted files

- `tools/manim/nsf_sde_scenes/scenes.py` was modified in the working tree: the uncommitted
  edit had **emptied the file** (0 bytes; `HEAD` has 1159 lines). There was nothing in the
  edit to build on, so the new scenes were written into the file starting from the `HEAD`
  version. If the empty file was the start of something else, that intent is not preserved.
- `tools/manim/prompt.txt` (untracked) is untouched and not committed.

### Head

Kept: title, description, `google-site-verification`, the Plausible script, the JSON-LD
`ScholarlyArticle`. Added or changed: canonical link, `og:*` and `twitter:*` pointing at
`og.png` (was `assets/images/teaser.jpg`) with width and height, `citation_title`,
three `citation_author`, `citation_publication_date` 2025, `citation_conference_title`
"Advances in Neural Information Processing Systems" (the booktitle of the page's BibTeX),
`citation_arxiv_id` 2510.25769 and `citation_pdf_url` (both from the page's arXiv link).
JSON-LD `image` now points at `og.png`. Every value comes from the present page.
Indexing is as before: no `robots` meta, no `robots.txt` (the IA page's `robots.txt`
disallows everything and was deliberately not copied).

## Wording check

`tools/check_wording.py` extracts, from each version, the visible text, the links
(target and text), the images (source and alt), the `aria-label` / `title` / `alt` texts
and the title and description, and prints a diff of each. Two notations are normalised
before comparing: `$…$` and `\(…\)`, and `_\boldsymbol{x}` and `_{\boldsymbol{x}}` (see
"KaTeX" under decisions).

    git show main:site/index.html > /tmp/before.html
    python3 tools/check_wording.py /tmp/before.html site/index.html

Full output: [`wording-diff.txt`](wording-diff.txt). Every difference:

| Difference | Kind |
| --- | --- |
| + "Neural Stochastic Flows", "Abstract", "Method", "Results", "Related work", "BibTeX" with links `#top`, `#abstract`, `#motivation`, `#results`, `#related-work`, `#bibtex` | top-bar labels |
| + `nav[aria-label]` "Page sections" | top bar |
| + `button[aria-label]` "Switch between light and dark theme" | theme-toggle label |
| + "Copy"; − `button[aria-label]` and `button[title]` "Copy BibTeX" | copy button (was an icon, is now the IA text button) |
| lightbox placeholder image: `src="about:blank"` removed | not visible; the empty source caused a failed request |

Nothing else differs: 307 text entries, 54 links, 13 content images and the title and
description are the same, including the fallback sentence inside each `<video>`.

## Videos

Same three clips, same content, same on-screen text, same durations. Style now follows the
IA scenes: Inter for text, LaTeX for maths, backgrounds `#ffffff` / `#0b1120`, the IA
palette (primary `#2563eb` / `#60a5fa`, tertiary `#0f766e` / `#2dd4bf`, highlight
`#dc2626` / `#fb7185`, muted `#64748b` / `#94a3b8`), axes 1.5, paths 2.0, arrows 3.4.

| Clip (`data-clip`) | Scene | Duration | Size | Light | Dark |
| --- | --- | --- | --- | --- | --- |
| `euler-maruyama` | `EulerMaruyama` | 14.9 s | 1280x720, 30 fps | 246 kB | 248 kB |
| `ensemble-density` | `EnsemblePathsToDensity` | 17.4 s | 1280x720, 30 fps | 568 kB | 513 kB |
| `chapman-kolmogorov` | `ChapmanKolmogorovConsistency` | 12.0 s | 1280x720, 30 fps | 169 kB | 155 kB |

(Sizes after the phase 1 re-render; see "Phase 1 fixes".)

Each has a `.webp` poster per theme. The live clips were 1280x720 at 60 fps, WebM and MP4.

### Layout defects fixed

Chapman–Kolmogorov:

1. "Match these distributions" ended about 12 px from the right frame edge; the panels are
   now narrower and shifted left so the note has a margin.
2. The tick label "t" collided with its tick mark and with the "Time" label below it.
3. The top panel's "Time" label was jammed against the "Two-step" title of the panel below.
4. The bottom "Time" label touched the bottom frame edge.

Euler–Maruyama:

5. While the grid is compressed to small steps, faint grid lines were drawn outside the
   plot, to the right of the axis; they are now clipped to the plot.

Ensemble to density:

6. "t =1.00" had uneven spacing around "=", and the text jittered because it was laid out
   again on every frame; it is now one formula with a fixed anchor.
7. The moving "Distribution at t" label nearly touched the top of the plot, and came within
   about 16 px of the right frame edge at t = 1; it now sits clear of the plot and is
   clamped inside the frame.

Style changes that are not defects (for information): text that mixed LaTeX serif and Inter
is now Inter throughout with maths in LaTeX; the heavy axes are thinner and muted; the
density is one filled outline with a guide line instead of bars; the two-step formula uses
a text-style integral so it fits the line; 30 fps instead of 60; MP4 only.

### Contact sheets

Nine frames per clip (first, every eighth, last):
[`sheets/`](sheets/) — `euler-maruyama-{light,dark}.jpg`, `ensemble-density-{light,dark}.jpg`,
`chapman-kolmogorov-{light,dark}.jpg`. All six were looked at; no overlap, clipping or
off-frame text found.

## Page check

`tools/verify_page.py` in Chromium (Playwright, chromium-1243) against a local server:

| Width | Theme | Scroll width | Equations | Images | Videos | Console / failed requests |
| --- | --- | --- | --- | --- | --- | --- |
| 1280 | light | 1280 / 1280 | 93 | 13 | 3 | none |
| 1280 | dark | 1280 / 1280 | 93 | 13 | 3 | none |
| 390 | light | 390 / 390 | 93 | 13 | 3 | none |
| 390 | dark | 390 / 390 | 93 | 13 | 3 | none |

It checks: no horizontal scroll, no console error or warning, no failed request, no KaTeX
error and no unrendered maths, every image decoded, every video 1280 wide from
`media/<theme>/` with its poster, and the toggle switching the video sources.
Screenshots, results expanded: [`screenshots/`](screenshots/) —
`page-1280-light.png`, `page-1280-dark.png`, `page-390-light.png`, `page-390-dark.png`.
The 1280 light page was read by eye from top to bottom; of 1280 dark and 390 light, the
header, the method sections, the results tables and the related-work table were read.
390 dark was checked by the script only.

### Not checked

- The GitHub workflows were edited but not run (nothing was pushed).
- `uv sync --project tools/manim` does not build on this machine (pangocairo headers are
  missing for the manimpango source build), so the clips were rendered with the IA
  animations project's environment, which has the same Manim 0.22.1:
  `MANIM_UV_PROJECT=/data/nk523/projects/interdomain-attention-animations ./tools/manim/render_scenes.sh`.
  The lock file was updated to that version but the project's own environment was not exercised.
- Only Chromium; no Firefox or Safari. No screen-reader pass.
- That KaTeX and MathJax draw each equation identically was not compared pixel by pixel;
  all 93 equations render without error and were read on the screenshots.
- Link-preview rendering on X, Slack and the like (needs the deployed URL).
- The analytics request is blocked in the check. The script URL in the head
  (`plausible.io/js/pa-bt4rw8IO2JnJxjapJaa2f.js`) returns HTTP 404; it does so on the live
  page too and was left as it is.

## What the shared stylesheet lacks

Listed instead of changing the shared file; each is in `page.css` for now.

- Space between a `figure.wide` and text that follows it in the same card.
- A grid of small images with captions (`.image-grid`) and a framed result figure.
- A small button size (`.button.small`) and a right-aligned toolbar.
- Collapsible result sections with a summary line (`details.results-accordion`).
- A figure lightbox.
- Yes / no status marks and centred status columns in a table; a denser table variant.
- A link style for the venue line, and a tagline under the title.
- A way to invert a dark-on-transparent SVG figure in the dark theme.
- On a phone, a caption of a wide table scrolls sideways with the table and is cut off
  until scrolled. This is in the shared `table.data caption` rule and affects the IA page
  as well; it was left alone.

## Decisions to confirm

1. **Clips are committed** under `site/media/` (2.0 MB) and the deploy workflow no longer
   renders them, as on the IA page. Before, each deploy rendered them in CI.
2. **KaTeX replaces MathJax**, because the shared `main.js` renders with KaTeX. KaTeX
   rejects a bare `_\boldsymbol{x}`, so 27 subscripts gained braces (`_{\boldsymbol{x}}`);
   the rendered maths is the same. Inline `$…$` became `\(…\)`.
3. **`scenes.py`** was built from the `HEAD` version because the uncommitted edit was an
   empty file (see above).
4. **`og:image` is now `og.png`** instead of `teaser.jpg`; its alt text "Teaser
   illustration for Neural Stochastic Flows" is kept from the present page although the
   image is now the title beside the flow-consistency poster.
5. **Top bar**: "Method" links to the first method section (`#motivation`); the sections
   between it and Results have no entry of their own.
6. **Results** stay in one card with the collapsible sections; expand / collapse all kept.
7. **No highlighted "ours" rows** in the tables: the present page marks them only in bold,
   and bold is kept.
8. **Icons**: the Paper button uses the IA arXiv icon and Code a GitHub mark; the old sprite
   is deleted. The lightbox close button is unchanged.
9. **Clip names** `euler-maruyama`, `ensemble-density`, `chapman-kolmogorov`; 30 fps, MP4 only.
10. **`<meta name="color-scheme">` dropped**, since the shared theme script sets the theme.
11. **Lock file**: Manim 0.19.0 to 0.22.1.
12. Left in place although unused: the scene `EnsemblePathsToDensityFinalFrame` (not
    rendered) and `tools/manim/nsf_sde_scenes/utils/`.

## Phase 1 fixes

After the first review (`r1_opus.md`, `r1_astra.md`, `r1_neon.md`; all three "approve with
changes"). Only findings that concern this page alone are applied here; what the pages
share is left for phase 2 and listed at the end.

### Applied

| Finding | Reviewer | What was done |
| --- | --- | --- |
| Clip labels and equations unreadable at 390 px, smaller than on the old page | Opus 1, Astra 5, Neon 6 | Text in `scenes.py` raised by 1.4x: axis labels 20 to 28 pt, body lines 22 to 30 pt, titles 24/26 to 34 pt, maths scales 0.65/0.70/0.75 to 0.90/1.00/1.05, "Match these distributions" 24 to 30 pt. Word gaps scaled with the text. To make room, the single-plot scenes use a plot 4.6 instead of 5 units high, and the Chapman–Kolmogorov panels are 7.4 x 1.8 instead of 8.2 x 2.0 with the tick and "Time" labels spaced further. Both themes re-rendered and re-encoded, posters and `og.png` rebuilt, contact sheets replaced. Same content, text and durations (14.9, 17.4, 12.0 s). |
| — the Chapman–Kolmogorov panel titles | Opus 1, Astra 5 | **Only 1.2x, not 1.4x** (26 pt, maths 0.84; Astra proposed 0.82). The two-step line is the widest element: at 1.2x it spans from about 26 px inside the left frame edge to just before the comparison arrow, and anything larger runs into the arrow and "Match these distributions". The one-step title has the same size so the pair matches. The two-step line is centred in the space between the left margin and the arrow, as Astra asked, so it is no longer centred on its panel. |
| Expectation subscripts beside the E instead of under it | Opus 3, Neon 3 | `\limits` added after `\mathop{\mathbb{E}}` in the four displayed equations (L_flow 1-to-2, L_flow 2-to-1, L_β-NELBO, L_skip). The subscripts are under the E again, as with MathJax, and the two flow lines are narrower. This is a change to the TeX source of four equations and shows as four changed lines in `wording-diff.txt`; the rendered mathematics is that of the old page. |
| `og:image:alt` describes the old teaser | Opus 2, Neon 4 | Now "Neural Stochastic Flows, NeurIPS 2025: one-step and two-step transitions whose distributions are matched"; `twitter:image:alt` added with the same text. |
| Lightbox drops `.invert-dark`, so the three diagrams open on white in the dark theme | Neon 1, Astra 2 | `openLightbox` copies the class to the dialog image, `closeLightbox` removes it, and `page.css` applies the inversion inside the dialog. Checked in Chromium, dark, 1280 and 390 px: transparent background, `filter: invert(1)`. |
| Black SMMNIST grids get white frames in the dark theme | Neon 1 | The four `smmnist/*.png` images carry `class="dark-media"`; in the dark theme their frame is black, on the page and in the dialog. The matplotlib plots keep their white cards. |
| Dead `figure.figure-one` selector; result plots cannot be zoomed | Neon 2, Astra 3, Opus 6 | Selector is now `figure.result-figure`: the motion-capture and Fréchet-distance plots open in the dialog (13 triggers instead of 11), with the zoom cursor and hover border of the grid figures. |
| The dialog shows a formula in a caption more than once ("Δt\Delta tΔt.") | Astra 1 | The dialog copies the caption's nodes instead of its text content. The figure's accessible name now comes from the image's alt text, so it never contains TeX delimiters. Checked: the Latent NSF caption shows one typeset Δt. |
| Analytics script returns 404 | all three | The Plausible `<script>` pair is removed from the head. |
| `<main>` lost `id="main-content"` | Astra 4 | Restored. |
| `build-media.yml` renders on every pull request that touches `site/` | Neon 6 | `paths` narrowed to `tools/manim/**`, `tools/ffmpeg/**`, `tools/cli/build_media.sh` and the workflow file. Not run. |

### Not applied, and why

| Finding | Reviewer | Why |
| --- | --- | --- |
| Axis labels "less muted" | Astra 5 | The muted colour for axis labels is the reference palette (`#64748b` / `#94a3b8`); changing it would separate these clips from the other pages'. The labels are 1.4x larger instead. |
| Native controls cover the lower time axis of the Chapman–Kolmogorov clip when paused on a phone | Astra 5 | The browser draws the controls over the bottom of every video; the frame has no room to keep its lower sixth empty. Left as is. |
| Close button covers the top-right of a diagram in the dialog on phones; wide motion-capture plot should scroll in the dialog | Astra 2, 3 | Lightbox behaviour beyond the bugs above: phase 2, when the lightbox moves into the shared files. |
| Table captions cut off at 390 px; `table.landscape` first column too wide at 390 px; no cue that wide equations scroll | Opus 4, Astra 3, Neon 5 | Mobile captions and wide tables: phase 2, in the shared stylesheet. |
| Move generic rules into `style.css` (`figure.wide` spacing, `.venue a`, `button.button:hover`, `.table-note`, `.invert-dark`); topbar hides the fourth link by position | Opus 6, Neon 6 | Shared stylesheet: phase 2. |
| `span.nowrap` around two β terms not listed in `wording-diff.txt` | Opus 5 | No change needed, as the reviewer says; recorded here: `\(\beta\)-weighted`, `\(\beta\)-NELBO` (twice) are wrapped in `<span class="nowrap">` so the line does not break after the β. The script compares text, not markup. Also new and invisible: ids on the three clip captions. |
| First frame of the ensemble clip is empty axes; old `assets/videos/…` URLs will 404 after deploy; `teaser.jpg` still copied though unreferenced | Opus, Astra, Neon (notes) | Observations without a requested change. |

### Rules and functions that belong to the shared components (phase 2)

`site/css/page.css`:

- **Accordion**: `.results-accordion details`, `.results-accordion summary` (with
  `::-webkit-details-marker` and `:hover`), `.summary-left`, `.summary-right`, `.chev`,
  `details[open] > summary .chev`, `.result-body` and its `:first-child` / `:last-child`
  rules, `.results-toolbar`; in the 720 px block the `.results-accordion summary` and
  `.result-body` rules; in the reduced-motion block `.chev`.
- **Lightbox**: `.lightbox`, `.lightbox.is-active`, `.lightbox__backdrop`,
  `.lightbox__content`, `.lightbox__content figure`, `.lightbox__content img`,
  `.lightbox__close` (with `:hover` and `svg`), `body.lightbox-open`,
  `.image-grid figure.is-lightbox-trigger` and `.result-figure.is-lightbox-trigger` (with
  `:hover img`), the two `[data-theme="dark"] .lightbox__content img.*` selectors; in the
  reduced-motion block the `.lightbox` rule.
- **Small button**: `.button.small`, `button.button:hover`.
- **Image grid**: `.image-grid`, `.image-grid figure`, `.image-grid img`, the part of
  `.image-grid img, .result-figure img` that frames a picture,
  `[data-theme="dark"] .invert-dark`, `[data-theme="dark"] .image-grid img.dark-media`; in
  the 720 px block the `.image-grid` rules.
- **Tables at 390 px** (untouched): `table.dense`, `table.landscape` and the shared
  `table.data caption`.

`site/js/page.js`:

- **Accordion**: the first function (expand / collapse all, `setAll`) and the second
  (open the `<details>` named by the URL fragment).
- **Lightbox**: the third function with `openLightbox`, `closeLightbox`, the trigger setup
  (class, `tabindex`, `role`, `aria-label`, click and key handlers) and the dismiss handlers.

Nothing else is in `page.js`. What stays local to this page in `page.css`: `--no`, `.venue a`,
`.tagline`, `.table-note`, `.flow-list` / `.checks` / `.flow-badge` / `.check`,
`figure.wide:not(:last-child)`, `.result-figure`, `table.data sup`, the status cells.

### Checks after the fixes

- `tools/check_wording.py`: the differences are those of the first round plus the four
  `\limits` lines; no word, number, citation label or link target changed.
- `tools/verify_page.py`, 1280 and 390 px, light and dark: all four pass (scroll width equals
  the viewport, 93 equations, 13 images, 3 videos, no console message, no failed request;
  with Plausible gone there is no request left to filter). Screenshots replaced.
- The 390 px dark screenshot was read from the header to the end of the latent section and
  through the results (clips, the four expectations, diagrams, plots, SMMNIST grids); the
  related-work table at the bottom only as far as its caption.
- Lightbox in Chromium, dark, at 1280 and 390 px: a diagram, an SMMNIST grid and the
  motion-capture plot opened and closed with Escape; classes, backgrounds and captions as
  described above.
- Contact sheets of all six new clips made; the dark Chapman–Kolmogorov, dark ensemble and
  light Euler–Maruyama and light Chapman–Kolmogorov sheets were read frame by frame; the
  light ensemble and dark Euler–Maruyama sheets were not opened (same scene code, other theme).
- Not run: the workflows; the repo's own Manim environment (clips rendered with the
  reference environment as before); browsers other than Chromium.

