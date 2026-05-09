"""Generic auto-apply skeleton using Playwright.

Important:
- Many job boards prohibit automated submissions. Use responsibly and comply with site terms.
- This runner is generic: it executes a JSON-defined sequence of browser actions.
"""

from pathlib import Path
import json
from typing import Dict, Any

try:
    from playwright.sync_api import sync_playwright
except Exception:
    sync_playwright = None

def run_site_flow(site_config: Dict[str, Any], job_url: str, resume_path: str, cover_path: str) -> None:
    if sync_playwright is None:
        raise RuntimeError("Playwright not installed. Install: pip install playwright && playwright install")

    steps = site_config.get("steps", [])
    headless = bool(site_config.get("headless", True))

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page = browser.new_page()
        page.goto(job_url, wait_until="domcontentloaded")

        for step in steps:
            action = step.get("action")
            sel = step.get("selector")
            val = step.get("value")

            if action == "click":
                page.click(sel)
            elif action == "fill":
                page.fill(sel, val or "")
            elif action == "upload_resume":
                page.set_input_files(sel, resume_path)
            elif action == "upload_cover":
                page.set_input_files(sel, cover_path)
            elif action == "wait":
                page.wait_for_timeout(int(val or 1000))
            else:
                raise ValueError(f"Unknown action: {action}")

        if site_config.get("pause_at_end", False):
            page.pause()
        browser.close()

def run_from_config(config_path: Path, job_url: str, resume_path: str, cover_path: str) -> None:
    cfg = json.loads(config_path.read_text())
    run_site_flow(cfg, job_url, resume_path, cover_path)
