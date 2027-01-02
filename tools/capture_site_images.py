"""Retake the two pictures of the site: the Play screenshot and the share card.

Drives the real page in headless Chromium. In the Play view it opens 1.e4,
plays the Hint suggestion for four more moves, then asks for one last hint, so every
move, evaluation and suggestion shown is the engine's own. The share card uses the site's own board, fonts and wood.

    python tools/capture_site_images.py                       # from https://rlchess.xyz
    python tools/capture_site_images.py http://127.0.0.1:8000 # from a local server

Writes assets/screenshot_play.png (README, 1600x984) and web/static/share.png
(link previews, 1200x630). Needs: pip install playwright pillow,
then playwright install chromium.
"""
import io
import os
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MOVES = 5
CARD = """() => {
  const board = document.querySelector('.hero-frame');
  board.style.setProperty('--size', '486px');
  board.style.setProperty('--pad', '22px');
  const card = document.createElement('div');
  card.style.cssText = 'width:1200px;height:630px;display:flex;align-items:center;' +
    'justify-content:space-between;padding:0 50px 0 64px;overflow:hidden';
  const h = 'font-family:var(--serif);font-weight:600;font-size:92px;line-height:.98;letter-spacing:-.01em;margin:0 0 28px';
  card.innerHTML = '<div style="width:500px"><div style="' + h + '">RL Chess<br>Engine</div>' +
    '<div style="font-size:25px;line-height:1.45;color:var(--ink-2);margin-bottom:36px">' +
    'An AlphaZero-style engine,<br>written from scratch.</div>' +
    '<div style="font-size:25px;font-weight:600;color:var(--brass)">rlchess.xyz</div></div>';
  card.appendChild(board);
  document.body.replaceChildren(card);
}"""


def save(png, *path):
    """256 colours: a third of the size, and no visible change on wood."""
    out = os.path.join(ROOT, *path)
    Image.open(io.BytesIO(png)).convert("RGB").quantize(256, dither=Image.Dither.FLOYDSTEINBERG).save(out, optimize=True)
    print(f"{os.path.relpath(out, ROOT)}: {os.path.getsize(out) // 1024} KB")


def play(browser, site):
    page = browser.new_page(viewport={"width": 1280, "height": 787}, device_scale_factor=1.25)
    page.goto(site + "/#play", wait_until="load")
    my_turn = "() => typeof game !== 'undefined' && game.turn() === 'w' && !thinking"
    page.wait_for_function(my_turn, timeout=60000)
    move = "e2e4"
    for _ in range(MOVES):
        for square in (move[:2], move[2:4]):
            page.click(f'#board [data-sq="{square}"]')
        page.wait_for_function(my_turn, timeout=90000)
        page.click("#hintBtn")
        page.wait_for_function("() => hintMove && /^Hint: play/.test(document.getElementById('status').textContent)",
                               timeout=90000)
        move = page.evaluate("() => hintMove.from + hintMove.to")
    page.mouse.move(5, 700)
    page.wait_for_timeout(1500)
    png = page.screenshot()
    save(png, "assets", "screenshot_play.png")
    save(png, "web", "static", "screenshot_play.png")     # older links still point here
    page.close()


def card(browser, site):
    page = browser.new_page(viewport={"width": 1200, "height": 630})
    page.goto(site + "/", wait_until="load")
    # The home board plays the Italian Game; stop on a position with pieces out.
    page.wait_for_function("() => document.getElementById('hbMove').textContent === '8. O-O'", timeout=90000)
    page.evaluate(CARD)
    page.wait_for_timeout(900)      # the last piece finishes sliding
    save(page.screenshot(), "web", "static", "share.png")
    page.close()


def main():
    site = (sys.argv[1] if len(sys.argv) > 1 else "https://rlchess.xyz").rstrip("/")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        play(browser, site)
        card(browser, site)
        browser.close()


if __name__ == "__main__":
    main()
