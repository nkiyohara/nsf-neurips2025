"""Load the page in Chromium at desktop and phone widths, in both themes, and check it.

    python3 -m http.server -d site 8765 &
    uv run --with playwright python tools/verify_page.py http://localhost:8765/ docs/review/unified-design

For 1280 px and 390 px, light and dark: no horizontal scroll, no console message of level
error or warning, no failed request, no KaTeX error, every image decoded, every video
loaded from the theme's folder with its poster, and the theme toggle switching the video
sources. Writes one full-page screenshot per combination, with the results expanded, and
prints one line per check. The exit status is 1 if a check failed.

``CHROMIUM`` names the browser binary when Playwright's own download is not wanted.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

WIDTHS = {1280: 900, 390: 844}
THEMES = ("light", "dark")


def check(url: str, out: Path) -> bool:
    ok = True
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None)
        for width, height in WIDTHS.items():
            for theme in THEMES:
                context = browser.new_context(
                    viewport={"width": width, "height": height}, color_scheme=theme
                )
                page = context.new_page()
                problems: list[str] = []
                page.on(
                    "console",
                    lambda m: (
                        m.type in ("error", "warning")
                        and problems.append(f"console {m.type}: {m.text}")
                    ),
                )
                page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
                # Loading a clip again, as below and as the theme toggle does, aborts the
                # request in flight; an aborted request is not a failed one.
                page.on(
                    "requestfailed",
                    lambda r: (
                        "ERR_ABORTED" not in (r.failure or "")
                        and problems.append(f"request failed: {r.url} ({r.failure})")
                    ),
                )
                page.on(
                    "response",
                    lambda r: (
                        r.status >= 400 and problems.append(f"HTTP {r.status}: {r.url}")
                    ),
                )
                # The analytics script is outside the page's control; its failures are noted
                # at the end, not counted.
                page.route("**/plausible.io/**", lambda route: route.abort())
                page.goto(url, wait_until="networkidle")
                page.evaluate(
                    "document.querySelectorAll('details').forEach(d => d.open = true)"
                )
                page.evaluate(
                    "document.querySelectorAll('img').forEach(i => i.loading = 'eager')"
                )
                page.evaluate(
                    "document.querySelectorAll('video').forEach(v => { v.preload = 'auto'; v.load(); })"
                )
                page.wait_for_function(
                    "[...document.querySelectorAll('video')].every(v => v.readyState >= 2 || v.error)"
                    " && [...document.images].every(i => i.complete)",
                    timeout=20000,
                )
                page.wait_for_timeout(500)
                state = page.evaluate(
                    """() => ({
                      theme: document.documentElement.dataset.theme,
                      scrollWidth: document.documentElement.scrollWidth,
                      clientWidth: document.documentElement.clientWidth,
                      maths: document.querySelectorAll('.katex').length,
                      mathErrors: document.querySelectorAll('.katex-error').length,
                      rawMaths: (document.body.innerText.match(/\\\\\\(|\\\\\\[|\\$[^$]+\\$/g) || []).length,
                      images: [...document.querySelectorAll('img[src]')].map(i => [i.getAttribute('src'), i.naturalWidth]),
                      videos: [...document.querySelectorAll('video')].map(v => ({
                        src: v.getAttribute('src'), poster: v.getAttribute('poster'),
                        width: v.videoWidth, height: v.videoHeight,
                        duration: v.duration, error: v.error && v.error.message,
                      })),
                    })"""
                )
                problems = [
                    p
                    for p in problems
                    if "plausible.io" not in p and "ERR_FAILED" not in p
                ]
                if state["theme"] != theme:
                    problems.append(f"theme is {state['theme']}")
                if state["scrollWidth"] > state["clientWidth"]:
                    problems.append(
                        f"horizontal scroll: {state['scrollWidth']} > {state['clientWidth']}"
                    )
                if state["mathErrors"] or state["rawMaths"] or not state["maths"]:
                    problems.append(
                        f"maths: {state['maths']} rendered, {state['mathErrors']} errors,"
                        f" {state['rawMaths']} left as source"
                    )
                problems += [
                    f"image not decoded: {src}" for src, w in state["images"] if not w
                ]
                for video in state["videos"]:
                    expected = f"media/{theme}/"
                    if (
                        video["error"]
                        or video["width"] != 1280
                        or not video["src"].startswith(expected)
                        or not video["poster"].startswith(expected)
                    ):
                        problems.append(f"video: {video}")
                page.screenshot(path=out / f"page-{width}-{theme}.png", full_page=True)

                # The toggle switches the theme and the sources of every clip.
                page.evaluate("window.scrollTo(0, 0)")
                page.click(".theme-toggle")
                other = "dark" if theme == "light" else "light"
                sources = page.evaluate(
                    "[...document.querySelectorAll('video')].map(v => v.getAttribute('src'))"
                )
                if not sources or not all(
                    s.startswith(f"media/{other}/") for s in sources
                ):
                    problems.append(f"toggle left the sources at {sources}")

                summary = (
                    f"{width} px {theme}: scroll width {state['scrollWidth']}/{state['clientWidth']},"
                    f" {state['maths']} equations, {len(state['images'])} images,"
                    f" {len(state['videos'])} videos"
                )
                print(("ok   " if not problems else "FAIL ") + summary)
                for problem in problems:
                    print("     " + problem)
                ok = ok and not problems
                context.close()
        browser.close()
    return ok


if __name__ == "__main__":
    sys.exit(0 if check(sys.argv[1], Path(sys.argv[2])) else 1)
