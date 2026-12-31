"""Drive the web UI to the trade panel and save a screenshot."""

from __future__ import annotations

import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("/opt/cursor/artifacts/trade-panel.png")
URL = "http://127.0.0.1:5173/"


def click_btn(page, name: str) -> bool:
    loc = page.get_by_role("button", name=name, exact=True)
    if loc.count() and loc.first.is_visible():
        loc.first.click()
        return True
    return False


def click_legal_settle(page) -> bool:
    spots = page.locator('svg.board circle[fill="#ffffffcc"]')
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
    marks = page.locator("svg.board circle[stroke-dasharray]")
    if marks.count() == 0:
        return False
    marks.first.click(force=True)
    return True


def play_until_trade(page, limit: int = 800) -> None:
    for step in range(limit):
        page.wait_for_timeout(60)
        if page.get_by_role("button", name="Propose trade").count():
            return
        phase = page.locator(".actions .phase").inner_text() if page.locator(".actions .phase").count() else ""
        if "SetupSettlement" in phase and click_legal_settle(page):
            continue
        if "SetupRoad" in phase and click_legal_road(page):
            continue
        if "MoveRobber" in phase and click_robber(page):
            continue
        if "Discard" in phase:
            for name in ["wood", "brick", "sheep", "wheat", "ore"]:
                if click_btn(page, name):
                    break
            continue
        if "Steal" in phase:
            btns = page.locator(".actions .row button")
            if btns.count():
                btns.first.click()
            continue
        if any(x in phase for x in ("YearOfPlenty", "Monopoly")):
            for name in [f"take {r}" for r in ("ore", "wheat", "wood", "brick", "sheep")] + [
                f"monopoly {r}" for r in ("ore", "wheat", "wood", "brick", "sheep")
            ]:
                if click_btn(page, name):
                    break
            continue
        if click_btn(page, "Roll dice"):
            continue
        if click_btn(page, "Play knight"):
            continue
        if click_legal_settle(page) or click_legal_road(page) or click_robber(page):
            continue
        if click_btn(page, "Buy dev card"):
            continue
        if click_btn(page, "End turn"):
            continue
        btns = page.locator(".actions button")
        if btns.count():
            btns.first.click()


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        page.goto(URL, wait_until="networkidle")
        page.locator('input[type="number"]').first.fill("0")
        for i, name in enumerate(["Human", "Balanced", "OwsPlus", "CityEngine"]):
            page.locator("select").nth(i).select_option(name)
        page.get_by_role("button", name="Start").click()
        page.wait_for_selector(".game", timeout=15000)
        play_until_trade(page)
        page.get_by_role("button", name="Propose trade").click()
        page.wait_for_selector(".trade-panel", timeout=5000)
        plus = page.locator(".trade-panel button", has_text="+")
        plus.nth(0).click()
        time.sleep(0.15)
        plus = page.locator(".trade-panel button", has_text="+")
        for i in range(plus.count()):
            if plus.nth(i).inner_text() != plus.nth(0).inner_text():
                plus.nth(i).click()
                break
        time.sleep(0.25)
        page.locator(".trade-panel").screenshot(path=str(OUT))
        page.screenshot(path=str(OUT.with_name("trade-panel-full.png")))
        browser.close()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
