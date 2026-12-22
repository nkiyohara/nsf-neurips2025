# Phase 2: one shared stylesheet and script for the three project pages

Three local branches, nothing pushed:

| Page | Repository | Branch |
| --- | --- | --- |
| Interdomain Attention (IA) | `interdomain-attention-iclr2027` | `feat/shared-components` (new, from `main`) |
| Neural Stochastic Flows (NSF) | `nsf-neurips2025` | `feat/unified-design` |
| OHSVGP | `hipposvgp-neurips2025` | `feat/unified-design` |

`site/css/style.css` and `site/js/main.js` are byte-identical in the three repositories
(`cmp` clean; sha256 `a24e374c…3a35d` and `365c7035…512c7`). The IA copy is the source.
Neither older page has a `page.js` any more, and their `page.css` holds only what that page
alone has.

## Decisions per component

Each component existed twice, in the NSF and the OHSVGP `page.css` / `page.js`. "Taken
from" names the version the shared one follows.

| Component | Taken from | Why, and what changes on the other page |
| --- | --- | --- |
| **Accordion** (`.accordion`, `.accordion-toolbar`, `.accordion-title`, `.accordion-note`, `.accordion-body`, `.chev`) | OHSVGP, with two NSF parts | OHSVGP had the phase 1 fixes: on phones the note moves to its own row instead of being squeezed beside the title, and a link to an entry waits for fonts and maths before it scrolls. From NSF: the fixed-size chevron box and the `details[open] > summary .chev` selector (does not reach into nested `details`), and a body whose first and last child lose their outer margin, which replaces OHSVGP's extra `.result-block` wrapper. Added: a link followed inside the page (`hashchange`) also opens its entry. Class names are new on both pages (`results-accordion`, `results-toolbar`, `summary-left/right`, `result-body`, `panel-inner` are gone). |
| **Small button** (`.button.small`, `button.button:hover`) | OHSVGP | Its `font: 500 0.8125rem` and padding match the shared copy button; NSF's was 600 weight with 0.05 rem more padding for no stated reason. |
| **Image grid** (`.image-grid`, `.two`, `.small`, `figure.framed`) | OHSVGP, with an NSF variant | The frame is on the figure, so the caption sits inside it and the frame is not inverted together with an `.invert-dark` drawing (on NSF the inverted border showed as a bright line in the dark theme). Pictures keep their own height; NSF's fixed 13 rem box is gone. NSF's small square pictures need more columns: `.image-grid.small` (10 rem minimum, two columns on phones), where the default is 14 rem and one column. OHSVGP's `image-grid--two` is now `image-grid two`. A single framed picture outside a grid is `figure.framed` (NSF's two result plots, formerly `.result-figure`). Grid captions are 0.8125 rem on both pages. |
| **Lightbox** (`.lightbox*`) | merged | From OHSVGP: a top row reserved for the close button, so it never covers the picture at any width; the dialog scrolls if it is taller than the screen; sideways panning on phones. From NSF: the fade (now also correct for keyboard focus, see below), the darker backdrop, the reduced-motion rule, `.invert-dark` and `.dark-media` carried from the thumbnail, the caption copied as nodes so a formula appears once, the accessible name taken from the alt text. Changed: which pictures pan on a phone is decided by shape (wider than 2.5 : 1) instead of by two file names in OHSVGP's `page.css`; this also covers NSF's motion-capture plot, as its reviewer asked. |
| **Tables on phones** | new, in the 720 px block | `.table-wrap` becomes a size container and `table.data > caption` is sticky and as wide as the card, so a caption wraps and stays in view while a wide table scrolls under it (Astra's proposal, r1). Wide tables already scrolled inside `.table-wrap`. The one table with a column pushed off screen was NSF's related-work table, by a rule of its own (`min-width: 14rem`); that is fixed in the NSF `page.css`, since only that page has the table. |
| **Also moved**, because both older pages had them | | `.venue a` (identical); `.tagline` for a sentence under the title (OHSVGP's size and width; it used an override of `.subtitle`); `.table-note` (identical); `figure.wide:not(:last-child)` (identical); the marker lists `.numbered` + `.badge` and `.checks` + `.check-line` + `.check` (OHSVGP's spacing, NSF's outlined muted badge: the tinted accent badge was a second accent style next to the buttons). `flow-list` / `flow-badge` and `contrib-list` / `contrib-badge` are gone. |
| **Top bar on phones** | new | `.topbar-links .hide-mobile` replaces hiding the first and fourth link by position (and OHSVGP's extra rule for the second). The same links are hidden as before on all three pages. |

Two defects found while merging and fixed in the shared files:

- The lightbox faded in with a transition on `visibility`, so the close button could not take
  the keyboard focus when the dialog opened (focus stayed on the picture behind it). This was
  in the NSF version since phase 1. The dialog is now visible at once and only its opacity
  fades in.
- A picture that had not finished loading counted as "wide"; the shape test now uses the
  picture's natural size.

### What a reader will notice on the older pages

NSF: the sentence under the title is slightly larger (1.0625 rem); grid pictures have a frame
around picture and caption and are no longer letter-boxed to one height; the numbered list is
a little tighter; on phones the accordion notes sit under the titles and the related-work
table shows all four columns (its two text columns wrap); the lightbox has a row for the close
button and the motion-capture plot pans sideways on phones.

OHSVGP: the numbered badges are outlined instead of tinted blue; the lightbox fades and has a
darker backdrop; on phones 12 of the 16 pictures pan sideways in the lightbox (every strip
wider than 2.5 : 1) instead of 2; the figures' accessible names come from the alt text instead
of the caption.

IA: nothing (see the pixel comparison).

## What remains page-specific

**IA** — no `page.css`, no `page.js`. Its inline script that sets the first clip's source
before `main.js` runs is unchanged.

**NSF** — `site/css/page.css` (70 lines), no `page.js`:

- `--no` (the red of the ✗ marks), `.status`, `.status-yes`, `.target-ito`, `.status-no`
- `figure.framed.small` (the single-panel Fréchet-distance plot)
- `table.data sup` (footnote marks in the tables)
- `table.dense` (the nine-column Lorenz table)
- `table.landscape` (the related-work table), with its phone rule

**OHSVGP** — `site/css/page.css`, no `page.js`:

- `.affiliations` as running text with its own separators, and the "equal contribution" line
- `h4.result-label`, `.highlight`, `.math-highlight`
- the MathJax (SVG) rules: colour, inline formulas that shrink, display formulas that scroll
- the algorithm boxes: `.algorithm-container`, `.algorithm-code`, `.algo-line`, `.algo-list`,
  `.algo-steps`, `.algo-comment`, `.comment-inline`, and the box padding at 720 px
- `#streaming-regression table.data :is(th, td)` at 400 px (the runtime table is 3 px too wide)
- in the head: the MathJax configuration with this paper's macros

## Head tags and top bar

Top bar: the markup and classes were already the same (`nav.topbar` > `.topbar-inner` >
`a.topbar-name`, `ul.topbar-links`, `button.theme-toggle`); now also the `hide-mobile` class.

Head, same set on all three after this phase: `title`, `description`, canonical; `og:type`,
`og:site_name`, `og:url`, `og:title`, `og:description`, `og:image` with width, height and
alt; `twitter:card`, `twitter:title`, `twitter:description`, `twitter:image`,
`twitter:image:alt`; `citation_title`, `citation_author` per author,
`citation_publication_date`, `citation_conference_title`, `citation_arxiv_id`,
`citation_pdf_url`; JSON-LD `ScholarlyArticle` with `name`, `headline`, `description`, `url`,
`inLanguage`, `datePublished`, `image`, `sameAs`, `author`.

Added for that: `twitter:image:alt` on IA and OHSVGP (the text of their `og:image:alt`), and
`description` in the OHSVGP JSON-LD (the text of its meta description). Nothing was invented.

Differences that remain, and why:

- IA has `<meta name="robots" content="noindex, nofollow">` and a `robots.txt`: it is not
  released. The older pages are indexed, as before.
- NSF has `google-site-verification`, from the live page.
- JSON-LD: the older pages have `abstract` and `publisher` (from their live pages), NSF also
  the authors' affiliations; IA has `isPartOf` (the conference) instead of `publisher`, and a
  year-only `datePublished`. I did not rewrite these facts into one form.
- IA and NSF load KaTeX; OHSVGP keeps MathJax, as decided for that page in the first round.
- `og:site_name` is each page's top-bar name ("OHSVGP" is the author's choice to confirm).

## Wording

| Page | Compared with | Tool | Result |
| --- | --- | --- | --- |
| IA | `main` | `tools/check_wording.py` | no difference in text, links, images, attribute texts ([`phase2/wording-ia.txt`](phase2/wording-ia.txt)). The tool does not list `twitter:image:alt`, the one head tag added. |
| NSF | `origin/main` (= `main`) | `tools/check_wording.py` | identical to the phase 1 result: top-bar labels and links, theme-toggle label, "Copy", the lightbox placeholder, the four `\limits` ([`phase2/wording-nsf.txt`](phase2/wording-nsf.txt)) |
| OHSVGP | `origin/main` | its `tools/page_text.py` | text, links and attribute texts as in phase 1 (8 words and 7 links of chrome added); in the head one new line, `twitter:image:alt` ([`phase2/wording-hipposvgp.txt`](phase2/wording-hipposvgp.txt)) |

Class names and wrappers changed in the markup of both older pages; no text node, `href`,
`alt`, `aria-label` or `title` did.

## Checks

### IA before and after, pixel by pixel

Full-page screenshots of `main` and of the branch at 1280 and 390 px, light and dark
(`phase2/shots.py`, reduced motion so that no clip plays; compared with `phase2/pixdiff.py`):
**all four identical, zero differing pixels**, including the phone pages: no IA table is
wider than its card at 390 px, so the phone table rule changes nothing there.

Two notes on the method. The very first screenshot run after starting the browser differed
from every later run of the same commit in text antialiasing (1280 light only); the
comparison uses the second "before" run. And repeated runs of one commit at 390 px sometimes
differ in a 10 x 4 px area at rows 1689–1692, inside the first clip's native controls. Neither
is a difference between `main` and the branch.

### All three pages in Chromium

`tools/check_shared.py` (new, in this repository; output in [`phase2/check.txt`](phase2/check.txt)),
at 1280 and 390 px (touch emulated), light and dark. All twelve runs pass:

| Page | Scroll width | Videos | Accordion entries | Lightbox pictures | Tables (scrolling at 390) |
| --- | --- | --- | --- | --- | --- |
| IA | 1280/1280, 390/390 | 8 | 0 | 0 | 6 (0) |
| NSF | 1280/1280, 390/390 | 3 | 3 | 13 | 4 (1, the Lorenz table) |
| OHSVGP | 1280/1280, 390/390 | 4 | 3 | 16 | 1 (0) |

What each run checks: no horizontal scroll; no console error or warning, page error, failed
request or HTTP error; every video loads its metadata from the theme's folder with the
theme's poster; no maths error; no table caption reaches outside its card. Accordion:
"Expand all", "Collapse all", each summary by click and by Enter, and for each entry a fresh
load of `#id` opens it and puts it within 120 px of the top. Lightbox, for every picture:
opens (by click or by Enter, alternating), the picture loads, the caption text equals the
thumbnail's caption (so a formula appears once), the close button does not overlap the
picture, the dark-theme class is carried over and the inversion follows it, the close button
has the focus, the name is "Expand figure: …" without TeX delimiters, at 390 px exactly the
pictures marked wide pan sideways and at 1280 px none does; then it closes (Escape, the close
button, a click on the backdrop, in turn) and the focus returns to the picture.

The older scripts still pass: `tools/verify_page.py` (NSF) and `tools/check_page.py` (OHSVGP).

Screenshots of all three pages, entries expanded:
[`phase2/screenshots/`](phase2/screenshots/) — `interdomain-attention/`, `nsf/`, `hipposvgp/`,
each with `page-1280-light.jpg`, `page-1280-dark.jpg`, `page-390-light.jpg`,
`page-390-dark.jpg` (JPEG to keep the repository small). The screenshots in
`docs/review/unified-design/screenshots/` are those of phase 1 and now out of date.

Looked at by eye: NSF at 1280 light (Lorenz grid and table, numbered list) and 390 light and
dark (accordion header, Lorenz grid and caption, latent diagrams, related-work table, the
motion-capture plot in the lightbox); OHSVGP at 1280 light (numbered list, a strip in the
lightbox) and 390 dark (header, accordion header, grids). The twelve full-page screenshots
were not read from top to bottom.

### Not checked

- Browsers other than Chromium; real phones; screen readers.
- The lightbox does not trap the Tab key (it did not before either): Tab can reach the page
  behind the dialog.
- The `hashchange` path of the accordion (a link clicked inside the page) has no test; no
  page links to an entry from its own text.
- The GitHub workflows; nothing was pushed or deployed.
- Clips were not touched in this phase.
- Whether the JSON-LD passes a structured-data validator (it parses as JSON on all three).

## For the reviewers to decide

1. The badge style (outlined, NSF) and the backdrop (dark, NSF) were choices between two
   looks; the other choice is a one-rule change in `style.css`.
2. The 2.5 : 1 rule makes 12 OHSVGP pictures pan on phones instead of the 2 chosen by hand in
   phase 1.
3. `figure.framed` is in the shared file although only NSF uses it, because it shares the
   frame and the lightbox with the grid.
4. The JSON-LD differences listed above were left as they are.
5. The IA repository has an untracked `shots/` folder that is not mine; it is untouched.

## Phase 2 fixes

Changes after the three reviews (`p2_opus.md`, `p2_astra.md`, `p2_neon.md`; all three approved
with changes). Nothing was pushed.

### 1. Keyboard focus stays inside the open lightbox (all three reviewers)

In the shared `site/js/main.js`, inside the lightbox block:

- the dialog gets `aria-modal="true"`;
- while it is open, every other child of `<body>` is `inert`, so neither Tab nor a screen
  reader reaches the page behind; this is undone on close, before focus goes back to the
  picture that opened it;
- Tab and Shift+Tab move between the close button and the picture when the picture pans
  sideways, and stay on the close button otherwise. A wide picture that fits at desktop width
  is therefore no longer a Tab stop (Astra's note).

The attribute is set by the script, so neither `index.html` changed. The file is byte-identical
in the three repositories again (sha256 `8e997f8b…31cee`, replacing the `365c7035…` given at
the top of this report). `style.css` is unchanged (`a24e374c…3a35d`).

`tools/check_shared.py` now tests this for every picture: three Tab and three Shift+Tab
presses must stay inside the lightbox in the expected order, the dialog must have
`aria-modal`, the rest of the page must be inert while it is open and not inert after it
closes. Escape, the close button and a backdrop click still close it, and focus returns to
the opener. Run against the NSF page with the previous `main.js`, the check fails for all 13
pictures at both widths and in both themes (52 "Tab order" failures); with the new file it
passes.

### 2. No commit loads a deleted `page.js` (Astra, Neon, Opus)

On the two local, unpushed `feat/unified-design` branches the commit that deleted
`site/js/page.js` and the later commit that stopped loading it were folded into one commit,
"refactor: move the accordion, picture grid and lightbox to the shared stylesheet and script".
The other commits follow unchanged in content. The branches were rewritten with `commit-tree`,
so no working-tree file was touched.

| Repository | Head before | Tree before | Head after the rewrite | Tree after the rewrite |
|---|---|---|---|---|
| NSF | `c92498d` | `b89df0824ae1a95eec379028e267d8add291907e` | `8677aa4` | `b89df0824ae1a95eec379028e267d8add291907e` |
| OHSVGP | `078bef0` | `b20472f35b32d7dfbd2d775051af0f3874d86346` | `4648ee7` | `b20472f35b32d7dfbd2d775051af0f3874d86346` |

The trees are identical before and after the rewrite. The commits added on top change only:

- NSF: `site/js/main.js` (item 1, `7278406`), `tools/check_shared.py` (`72ec48e`), and this
  section of the report;
- OHSVGP: `site/js/main.js` (item 1, `c52b4b6`, tree `fbec9aeb989826ab72c1d1041ba7faa8fbd25555`);
  `git diff --stat 078bef0 c52b4b6` lists that one file;
- IA: `site/js/main.js` (`61f7dd1` on `feat/shared-components`), committed by explicit path.
  The other editor's files under `site/media/`, `tools/cut_clips.sh` and `shots/` were not
  staged, stashed or changed.

Every commit between `origin/main` and the head of each branch (16 on NSF at the time of the
check, 19 on OHSVGP) was checked: none has an `index.html` that loads `js/page.js` without the
file being present.

### 3. Sticky first column for wide tables on phones (Opus, optional): not done

The rule cannot go into the shared stylesheet with the IA tables unchanged. A pinned cell
needs an opaque background, or the scrolled numbers show through it. IA's `tr.ours` rows carry
a translucent accent tint on the row, and its rows change background on hover; an opaque
first cell would cover the tint, which changes IA pixels at 390 px although no IA table
scrolls there. Avoiding that needs extra rules for the tinted, hovered and group-heading rows,
which is more than a small change this close to publishing. The NSF Lorenz table behaves as on
the live page: the caption stays in view, the method names scroll away.

### Not applied

- Neon's finding 4 (remove `is-wide` and the dark-theme classes on close; the lazy-image case
  in the 2.5 : 1 test): marked non-blocking by the reviewer, and `open()` resets both each
  time.
- Neon's finding 3 is a note for the merge: on OHSVGP merge into `origin/main`, not the stale
  local `main`; on IA do not sweep in the other editor's uncommitted media.

### Checks rerun

- Wording, same tools and references as above: the three outputs are byte-identical to
  [`phase2/wording-ia.txt`](phase2/wording-ia.txt), [`phase2/wording-nsf.txt`](phase2/wording-nsf.txt)
  and [`phase2/wording-hipposvgp.txt`](phase2/wording-hipposvgp.txt). No `index.html` changed
  in this round.
- The twelve Chromium runs (three pages, 1280 and 390 px, light and dark) with the extended
  `tools/check_shared.py`: all "ok", the same twelve lines as
  [`phase2/check.txt`](phase2/check.txt).
- `cmp` of `style.css` and `main.js` across the three repositories: identical.
- The IA pixel comparison was not rerun: `style.css` is unchanged and the new script lines sit
  inside the block that runs only when a page has `#figure-lightbox`, which IA does not.
- The screenshots in `phase2/screenshots/` were not regenerated; the pages look the same.
- Not checked, as before: Safari, Firefox, real phones, screen-reader output.
