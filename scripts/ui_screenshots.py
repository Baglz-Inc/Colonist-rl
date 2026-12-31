"""Capture main game and insights screenshots for the README."""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ART = Path("/opt/cursor/artifacts")
URL = "http://127.0.0.1:5173/"


def click_btn(page, name: str) -> bool:
    loc = page.get_by_role("button", name=name, exact=True)
    if loc.count() and loc.first.is_visible():
        loc.first.click()
        return True
    return False


def click_legal_settle(page) -> bool:
    spots = page.locator('svg.board circle[fill="#ffffffdd"], svg.board circle.pulse-ring')
    # Fallback: white circles on the board
    if spots.count() == 0:
        spots = page.locator("svg.board circle[stroke='#222']")
    if spots.count() == 0:
        return False
    spots.first.click(force=True)
    return True


def click_legal_road(page) -> bool:
    lines = page.locator("svg.board line[stroke-dasharray]")
    if lines.count() == 0:
        return False
    lines.first.click(force=True)
    return True


def click_robber(page) -> bool:
    marks = page.locator("svg.board circle.pulse-ring")
    if marks.count() == 0:
        marks = page.locator("svg.board circle[stroke-dasharray]")
    if marks.count() == 0:
        return False
    marks.first.click(force=True)
    return True


def play_human_setup(page, limit: int = 40) -> None:
    for _ in range(limit):
        page.wait_for_timeout(80)
        phase_el = page.locator(".actions .phase")
        if not phase_el.count():
            # Bots may be moving.
            if page.locator(".insights").count():
                return
            continue
        phase = phase_el.inner_text()
        if "SetupSettlement" in phase and click_legal_settle(page):
            continue
        if "SetupRoad" in phase and click_legal_road(page):
            continue
        break


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 920})
        page.goto(URL, wait_until="networkidle")
        page.wait_for_selector(".lobby", timeout=15000)
        page.screenshot(path=str(DOCS / "lobby.png"), full_page=True)
        page.screenshot(path=str(ART / "lobby.png"), full_page=True)

        # Human + bots, fast bots, fixed seed.
        page.locator('input[placeholder="optional"]').fill("42")
        page.locator('input[type="number"]').fill("0.05")
        for i, name in enumerate(["Human", "Medium", "Easy", "Easy"]):
            page.locator("select").nth(i).select_option(name)
        page.get_by_role("button", name="Start game").click()
        page.wait_for_selector(".game-shell", timeout=20000)
        play_human_setup(page)
        # Wait for insights panel data.
        for _ in range(40):
            if page.locator(".insight-block").count() >= 2:
                break
            page.wait_for_timeout(250)
        page.wait_for_timeout(800)
        page.screenshot(path=str(DOCS / "web-app.png"), full_page=True)
        page.screenshot(path=str(ART / "web-app.png"), full_page=True)
        page.locator(".insights").screenshot(path=str(DOCS / "insights-panel.png"))
        page.locator(".insights").screenshot(path=str(ART / "insights-panel.png"))

        # All-bot game for a fuller board mid-game screenshot.
        page.get_by_role("button", name="New game").click()
        page.wait_for_selector(".lobby")
        for i, name in enumerate(["Medium", "Easy", "Easy", "Easy"]):
            page.locator("select").nth(i).select_option(name)
        page.locator('input[placeholder="optional"]').fill("99")
        page.locator('input[type="number"]').fill("0")
        page.get_by_role("button", name="Start game").click()
        page.wait_for_selector(".game-shell", timeout=20000)
        # Let bots play for a bit.
        for _ in range(60):
            page.wait_for_timeout(200)
            turn = page.locator(".board-meta").first.inner_text() if page.locator(".board-meta").count() else ""
            if "game over" in turn.lower():
                break
            if "Turn" in turn:
                try:
                    n = int(turn.split("Turn")[1].split("·")[0].strip())
                    if n >= 12:
                        break
                except ValueError:
                    pass
        page.wait_for_timeout(500)
        page.screenshot(path=str(DOCS / "game-mid.png"), full_page=True)
        page.screenshot(path=str(ART / "game-mid.png"), full_page=True)
        if page.locator(".insights").count():
            page.locator(".insights").screenshot(path=str(DOCS / "insights-live.png"))
            page.locator(".insights").screenshot(path=str(ART / "insights-live.png"))
        browser.close()
    print("wrote screenshots to", DOCS)


if __name__ == "__main__":
    main()
