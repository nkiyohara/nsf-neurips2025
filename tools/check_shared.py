"""Check a project page that uses the shared stylesheet and script, in Chromium.

    python3 -m http.server -d site -b 127.0.0.1 <port> &
    CHROMIUM=/path/to/chrome uv run --with playwright python tools/check_shared.py \
        http://127.0.0.1:<port>/ out/dir

At 1280 and 390 px, in the light and the dark theme, it checks: no horizontal scroll; no
console error or warning and no failed request; every video loads from the theme's folder;
no table caption is clipped; every accordion entry opens and closes by its summary and by
"Expand all" / "Collapse all", and a link to it opens it and brings it to the top; every
lightbox picture opens by click and by Enter, shows its caption once, is not covered by the
close button, keeps its dark-theme treatment, pans sideways on a phone when it is a strip,
keeps Tab and Shift+Tab inside it while the page behind is inert, and closes with Escape,
with the close button and with a click on the backdrop. It writes one full-page screenshot
per width and theme, entries expanded, and prints one line per check that fails and one
summary line per combination. Exit status 1 if anything failed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

WIDTHS = {1280: 900, 390: 844}
THEMES = ("light", "dark")


def check_videos(page: Page, theme: str, fail) -> int:
    results = page.evaluate(
        """async () => Promise.all([...document.querySelectorAll('video')].map(v => new Promise(done => {
            const report = () => done({src: v.getAttribute('src'), poster: v.getAttribute('poster'),
                                       state: v.readyState, width: v.videoWidth, error: v.error && v.error.code});
            if (v.readyState >= 1) return report();
            v.addEventListener('loadedmetadata', report, {once: true});
            v.addEventListener('error', report, {once: true});
            setTimeout(report, 8000);
            v.preload = 'metadata'; v.load();
        })))"""
    )
    for video in results:
        if video["state"] < 1 or video["error"] or not video["width"]:
            fail(f"video did not load: {video}")
        if f"media/{theme}/" not in (video["src"] or "") or f"media/{theme}/" not in (video["poster"] or ""):
            fail(f"video not from the {theme} folder: {video}")
    return len(results)


def check_tables(page: Page, fail) -> str:
    tables = page.evaluate(
        """() => [...document.querySelectorAll('.table-wrap')].map(wrap => {
            const caption = wrap.querySelector('caption');
            const box = wrap.getBoundingClientRect();
            const c = caption && caption.getBoundingClientRect();
            return {scroll: wrap.scrollWidth, client: wrap.clientWidth, visible: box.width > 0,
                    caption: caption && caption.textContent.trim().slice(0, 40),
                    clipped: !!c && box.width > 0 && (c.right > box.right + 1 || c.left < box.left - 1)};
        })"""
    )
    for table in tables:
        if table["clipped"]:
            fail(f"table caption clipped: {table}")
    wide = sum(1 for t in tables if t["visible"] and t["scroll"] > t["client"] + 1)
    return f"{len(tables)} tables ({wide} scroll sideways)"


def check_accordion(page: Page, url: str, fail) -> int:
    ids = page.evaluate("[...document.querySelectorAll('.accordion > details')].map(d => d.id)")
    if not ids:
        return 0
    states = lambda: page.evaluate("[...document.querySelectorAll('.accordion > details')].map(d => d.open)")
    page.click("[data-toggle-details=open]")
    if not all(states()):
        fail("Expand all left an entry closed")
    page.click("[data-toggle-details=close]")
    if any(states()):
        fail("Collapse all left an entry open")
    for entry_id in ids:
        summary = page.locator(f"#{entry_id} > summary")
        summary.click()
        if not page.evaluate(f"document.getElementById('{entry_id}').open"):
            fail(f"#{entry_id} did not open on click")
        summary.press("Enter")
        if page.evaluate(f"document.getElementById('{entry_id}').open"):
            fail(f"#{entry_id} did not close with Enter")
    for entry_id in ids:
        linked = page.context.new_page()
        linked.goto(f"{url}#{entry_id}", wait_until="load")
        linked.wait_for_timeout(1500)
        state = linked.evaluate(
            f"(() => {{ const d = document.getElementById('{entry_id}');"
            " return {open: d.open, top: Math.round(d.getBoundingClientRect().top)}; })()"
        )
        if not state["open"] or not 0 <= state["top"] <= 120:
            fail(f"link to #{entry_id}: {state}")
        linked.close()
    return len(ids)


def check_lightbox(page: Page, width: int, theme: str, fail) -> int:
    if not page.query_selector("#figure-lightbox"):
        return 0
    page.evaluate("document.querySelectorAll('.accordion > details').forEach(d => { d.open = true; })")
    count = page.locator(".image-grid figure, figure.framed").count()
    active = "document.getElementById('figure-lightbox').classList.contains('is-active')"
    for index in range(count):
        figure = page.locator(".image-grid figure, figure.framed").nth(index)
        figure.scroll_into_view_if_needed()
        how = ("click", "Enter", "click")[index % 3]
        if how == "click":
            figure.click()
        else:
            figure.focus()
            page.keyboard.press("Enter")
        page.wait_for_timeout(350)
        state = page.evaluate(
            """(index) => {
                const source = document.querySelectorAll('.image-grid figure, figure.framed')[index];
                const box = document.getElementById('figure-lightbox');
                const img = box.querySelector('img'), cap = box.querySelector('figcaption');
                const frame = box.querySelector('figure'), close = box.querySelector('.lightbox__close');
                const a = img.getBoundingClientRect(), b = close.getBoundingClientRect();
                const style = getComputedStyle(img), thumb = source.querySelector('img');
                const sourceCaption = source.querySelector('figcaption');
                return {
                    name: thumb.getAttribute('src').split('/').pop(),
                    active: box.classList.contains('is-active'),
                    loaded: img.complete && img.naturalWidth > 0,
                    caption: cap.innerText.trim() === (sourceCaption ? sourceCaption.innerText.trim() : ''),
                    covered: !(b.left >= a.right || b.right <= a.left || b.top >= a.bottom || b.bottom <= a.top),
                    treatment: ['invert-dark', 'dark-media'].every(
                        c => img.classList.contains(c) === thumb.classList.contains(c)),
                    inverted: style.filter.includes('invert'),
                    wide: box.classList.contains('is-wide'),
                    pans: frame.scrollWidth > frame.clientWidth + 1,
                    focus: document.activeElement === close,
                    label: source.getAttribute('aria-label') || '',
                    inside: a.width > 0 && box.querySelector('.lightbox__content').getBoundingClientRect().right
                        <= window.innerWidth,
                };
            }""",
            index,
        )
        name = state["name"]
        for key in ("active", "loaded", "caption", "treatment", "focus", "inside"):
            if not state[key]:
                fail(f"lightbox {name}: {key} is false")
        if state["covered"]:
            fail(f"lightbox {name}: close button covers the picture")
        if (
            not state["label"].startswith("Expand figure: ")
            or "$" in state["label"]
            or "\\(" in state["label"]
        ):
            fail(f"lightbox {name}: accessible name {state['label']!r}")
        if theme == "dark" and state["inverted"] != (
            "invert-dark" in (figure.locator("img").get_attribute("class") or "")
        ):
            fail(f"lightbox {name}: inversion does not follow the page")
        if state["wide"] != state["pans"] and width == 390:
            fail(f"lightbox {name}: wide={state['wide']} but pans={state['pans']}")
        if width != 390 and state["pans"]:
            fail(f"lightbox {name}: pans sideways at {width} px")
        # Keyboard focus stays inside the open lightbox: Tab and Shift+Tab move between the close
        # button and, when the picture pans, the picture; the rest of the page cannot be reached.
        stops = []
        for key in ("Tab", "Tab", "Tab", "Shift+Tab", "Shift+Tab", "Shift+Tab"):
            page.keyboard.press(key)
            stops.append(
                page.evaluate(
                    """() => {
                    const box = document.getElementById('figure-lightbox'), at = document.activeElement;
                    if (!box.contains(at)) return 'outside';
                    return at.matches('.lightbox__close') ? 'close' : at.tagName.toLowerCase();
                }"""
                )
            )
        expected = ["figure", "close"] * 3 if state["pans"] else ["close"] * 6
        if stops != expected:
            fail(f"lightbox {name}: Tab order {stops}, expected {expected}")
        modal = page.evaluate(
            """() => {
                const box = document.getElementById('figure-lightbox');
                return box.getAttribute('aria-modal') === 'true'
                    && [...document.body.children].every(e => e === box || e.inert);
            }"""
        )
        if not modal:
            fail(f"lightbox {name}: the page behind is not inert")
        if index % 3 == 0:
            page.keyboard.press("Escape")
        elif index % 3 == 1:
            page.click(".lightbox__close")
        else:
            page.mouse.click(3, 3)
        page.wait_for_timeout(300)
        if page.evaluate(active):
            fail(f"lightbox {name}: did not close")
        if not page.evaluate(
            "(index) => document.activeElement === document.querySelectorAll('.image-grid figure, figure.framed')[index]",
            index,
        ):
            fail(f"lightbox {name}: focus did not return to the picture")
        if page.evaluate("[...document.body.children].some(e => e.inert)"):
            fail(f"lightbox {name}: the page stays inert after closing")
    return count


def check(url: str, out: Path) -> bool:
    ok = True
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None)
        for width, height in WIDTHS.items():
            for theme in THEMES:
                problems: list[str] = []
                fail = problems.append
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    color_scheme=theme,
                    has_touch=width == 390,
                    is_mobile=width == 390,
                )
                context.on(
                    "console",
                    lambda m: (
                        m.type in ("error", "warning") and problems.append(f"console {m.type}: {m.text}")
                    ),
                )
                context.on(
                    "requestfailed",
                    lambda r: (
                        "ERR_ABORTED" not in (r.failure or "") and problems.append(f"request failed: {r.url}")
                    ),
                )
                context.on(
                    "response",
                    lambda r: r.status >= 400 and problems.append(f"HTTP {r.status}: {r.url}"),
                )
                page = context.new_page()
                page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
                page.goto(url, wait_until="networkidle")
                page.evaluate("async () => { if (window.MathJax?.startup) await MathJax.startup.promise; }")
                if page.evaluate("document.documentElement.dataset.theme") != theme:
                    fail("theme does not follow the colour scheme")
                videos = check_videos(page, theme, fail)
                entries = check_accordion(page, url, fail)
                pictures = check_lightbox(page, width, theme, fail)
                page.evaluate(
                    "document.querySelectorAll('.accordion > details').forEach(d => { d.open = true; })"
                )
                tables = check_tables(page, fail)
                scroll, client = page.evaluate(
                    "[document.documentElement.scrollWidth, document.documentElement.clientWidth]"
                )
                if scroll > client:
                    fail(f"horizontal scroll: {scroll} > {client}")
                if page.query_selector(".katex-error, mjx-merror"):
                    fail("maths error on the page")
                page.evaluate(
                    """async () => { for (const i of document.images) i.loading = 'eager';
                    await Promise.all([...document.images].map(i => i.decode().catch(() => {}))); }"""
                )
                page.evaluate("window.scrollTo(0, 0)")
                page.wait_for_timeout(500)
                page.screenshot(path=str(out / f"page-{width}-{theme}.png"), full_page=True)
                context.close()
                print(
                    f"{'ok  ' if not problems else 'FAIL'} {width} px {theme}: scroll width {scroll}/{client}, "
                    f"{videos} videos, {entries} accordion entries, {pictures} lightbox pictures, {tables}"
                )
                for problem in problems:
                    print(f"       {problem}")
                ok = ok and not problems
        browser.close()
    return ok


if __name__ == "__main__":
    sys.exit(0 if check(sys.argv[1], Path(sys.argv[2])) else 1)
