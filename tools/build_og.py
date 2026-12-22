"""Build the 1200x630 link-preview image ``site/og.png``.

Left: venue, title and subtitle, as on the page. Right: the light poster of one clip.

Usage: uv run --with pillow python tools/build_og.py
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = Path.home() / ".local/share/fonts/inter"
POSTER = ROOT / "site/media/light/chapman-kolmogorov.webp"

SIZE = (1200, 630)
BG, FG, PRIMARY = "#ffffff", "#0f172a", "#2563eb"
LEFT = 56

VENUE = "NeurIPS 2025"
TITLE = ["Neural", "Stochastic", "Flows"]
SUBTITLE = ["Solver-Free Modelling", "and Inference for", "SDE Solutions"]


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"Inter-{weight}.ttf"), size)


def main() -> None:
    image = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(image)

    lines = [(VENUE, font("SemiBold", 24), PRIMARY, 22)]
    lines += [(text, font("Bold", 64), FG, 8) for text in TITLE]
    lines[-1] = (*lines[-1][:3], 24)
    lines += [(text, font("SemiBold", 26), FG, 8) for text in SUBTITLE]

    heights = [draw.textbbox((0, 0), "Hg", font=f)[3] for _, f, _, _ in lines]
    total = sum(heights) + sum(gap for *_, gap in lines[:-1])
    y = (SIZE[1] - total) // 2
    for (text, f, colour, gap), height in zip(lines, heights):
        draw.text((LEFT, y), text, font=f, fill=colour)
        y += height + gap

    poster = Image.open(POSTER).convert("RGB")
    width = 720
    poster = poster.resize(
        (width, round(poster.height * width / poster.width)), Image.LANCZOS
    )
    image.paste(poster, (SIZE[0] - width - 24, (SIZE[1] - poster.height) // 2))

    image.save(ROOT / "site/og.png", optimize=True)


if __name__ == "__main__":
    main()
