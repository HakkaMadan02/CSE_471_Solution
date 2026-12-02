from datetime import datetime, timezone
from pathlib import Path
import json

from playwright.sync_api import sync_playwright


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output" / "browser_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

URL = (
    "https://www.kayak.com/flights/"
    "CDG-PHX/2026-12-20/1adults?cabin=e"
)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=False)
    page = browser.new_page(
        viewport={"width": 1440, "height": 1000}
    )

    try:
        page.goto(
            URL,
            wait_until="domcontentloaded",
            timeout=90000,
        )

        input(
            "\nWait for the page to finish loading. "
            "Check whether flight prices appear.\n"
            "Then return to this terminal and press Enter "
            "to save the page—even if no prices appeared..."
        )

        text = page.locator("body").inner_text(timeout=30000)

        (OUTPUT_DIR / "page_text.txt").write_text(
            text,
            encoding="utf-8",
        )

        page.screenshot(
            path=str(OUTPUT_DIR / "page.png"),
            full_page=True,
        )

        metadata = {
            "requested_url": URL,
            "final_url": page.url,
            "title": page.title(),
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "text_characters": len(text),
        }

        (OUTPUT_DIR / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        # Preserve the page using the extraction structure our
        # existing verification pipeline already understands.
        extraction = {
            "results": [
                {
                    "url": page.url,
                    "title": metadata["title"],
                    "raw_content": text,
                    "retrieval_timestamp": metadata["captured_at"],
                    "retrieval_method": "playwright",
                }
            ]
        }

        (OUTPUT_DIR / "extraction.json").write_text(
            json.dumps(extraction, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print(f"\nCaptured {len(text)} characters.")
        print(f"Saved browser evidence to: {OUTPUT_DIR}")
        print("\nFirst 2,000 characters:\n")
        print(text[:2000])

    finally:
        browser.close()