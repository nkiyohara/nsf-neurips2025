"""Full-page screenshots at 1280 and 390 px, light and dark. usage: shots.py URL OUTDIR [--open]"""
import os, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
url, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
expand = "--open" in sys.argv
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ["CHROMIUM"])
    for w, h in ((1280, 900), (390, 844)):
        for theme in ("light", "dark"):
            ctx = b.new_context(viewport={"width": w, "height": h}, color_scheme=theme, reduced_motion="reduce",
                                has_touch=w == 390, is_mobile=w == 390)
            pg = ctx.new_page()
            pg.goto(url, wait_until="networkidle")
            pg.evaluate("document.fonts.ready")
            if expand:
                pg.evaluate("document.querySelectorAll('details').forEach(d=>d.open=true)")
            pg.evaluate("""async () => { for (const i of document.images) { i.loading='eager'; }
               await Promise.all([...document.images].map(i => i.decode().catch(()=>{})));
               if (window.MathJax && MathJax.startup) await MathJax.startup.promise; }""")
            pg.wait_for_timeout(800)
            pg.screenshot(path=str(out / f"page-{w}-{theme}.png"), full_page=True)
            ctx.close()
    b.close()
