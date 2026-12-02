import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from langchain_core.tools import tool
from playwright.sync_api import (
    TimeoutError as PlaywrightTimeoutError,
    sync_playwright,
)


PROJECT_DIR = Path(__file__).resolve().parent
BROWSER_LOCK = threading.Lock()

LOADING_BUDGET_SECONDS = 20

ALLOWED_DOMAINS = {
    "kayak.com",
    "expedia.com",
    "hertz.com",
    "enterprise.com",
    "avis.com",
    "budget.com",
    "alamo.com",
    "nationalcar.com",
    "sixt.com",
    "amtrak.com",
    "wanderu.com",
    "rome2rio.com",
}


@tool
def browser_extract(url: str) -> str:
    """Automatically capture a public travel page in a visible browser.

    Supports permitted flight, car-rental, and rail research sites.
    Use when normal extraction does not expose the required content.
    Allows 20 seconds for navigation and rendering, then captures.
    Does not fill forms, click search buttons, book, pay, log in,
    or bypass access challenges.
    Use a complete search-results URL when possible.
    Captured text does not guarantee completed results or valid quotes.
    """
    try:
        parsed = urlparse(url)
        hostname = (parsed.hostname or "").lower()

        allowed = any(
            hostname == domain
            or hostname.endswith("." + domain)
            for domain in ALLOWED_DOMAINS
        )

        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.password is not None
            or not allowed
        ):
            return json.dumps({
                "results": [],
                "error": (
                    "URL is outside this prototype's permitted "
                    "travel-site domains."
                ),
                "allowed_domains": sorted(ALLOWED_DOMAINS),
            })

    except ValueError as exc:
        return json.dumps({
            "results": [],
            "error": f"Invalid URL: {exc}",
        })

    # Process browser captures sequentially.
    with BROWSER_LOCK:
        capture_id = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S_%fZ"
        )
        capture_dir = (
            PROJECT_DIR
            / "output"
            / "browser_captures"
            / capture_id
        )
        capture_dir.mkdir(parents=True, exist_ok=True)

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=False)

                try:
                    page = browser.new_page(
                        viewport={
                            "width": 1440,
                            "height": 1000,
                        }
                    )

                    print(f"\nBrowser capture: {url}")
                    print(
                        "Capturing automatically after "
                        f"{LOADING_BUDGET_SECONDS} seconds..."
                    )

                    started = time.monotonic()
                    navigation_timed_out = False

                    try:
                        page.goto(
                            url,
                            wait_until="domcontentloaded",
                            timeout=LOADING_BUDGET_SECONDS * 1000,
                        )
                    except PlaywrightTimeoutError:
                        navigation_timed_out = True
                        print(
                            "Navigation timed out; attempting to "
                            "capture available page content."
                        )

                    remaining_seconds = (
                        LOADING_BUDGET_SECONDS
                        - (time.monotonic() - started)
                    )

                    if remaining_seconds > 0:
                        page.wait_for_timeout(
                            remaining_seconds * 1000
                        )

                    text = page.locator("body").inner_text(
                        timeout=5000
                    )

                    captured_at = datetime.now(
                        timezone.utc
                    ).isoformat()

                    screenshot_error = None

                    try:
                        page.screenshot(
                            path=str(capture_dir / "page.png"),
                            full_page=True,
                            timeout=5000,
                        )
                    except Exception as exc:
                        # Retain captured text even if the screenshot fails.
                        screenshot_error = (
                            f"{type(exc).__name__}: {exc}"
                        )

                    result = {
                        "results": [
                            {
                                "url": page.url,
                                "requested_url": url,
                                "title": page.title(),
                                "raw_content": text,
                                "retrieval_timestamp": captured_at,
                                "retrieval_method": "playwright",
                                "capture_mode": "automatic",
                                "loading_budget_seconds": (
                                    LOADING_BUDGET_SECONDS
                                ),
                                "navigation_timed_out": (
                                    navigation_timed_out
                                ),
                                "search_completion": "not_verified",
                            }
                        ],
                        "capture_directory": str(capture_dir),
                        "screenshot_error": screenshot_error,
                    }

                    (capture_dir / "page_text.txt").write_text(
                        text,
                        encoding="utf-8",
                    )

                    (capture_dir / "extraction.json").write_text(
                        json.dumps(
                            result,
                            indent=2,
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )

                    print(
                        f"Captured {len(text)} characters. "
                        f"Saved to: {capture_dir}"
                    )

                    return json.dumps(
                        result,
                        ensure_ascii=False,
                    )

                finally:
                    browser.close()

        except Exception as exc:
            error_result = {
                "results": [],
                "error": f"{type(exc).__name__}: {exc}",
                "requested_url": url,
                "capture_directory": str(capture_dir),
            }

            (capture_dir / "error.json").write_text(
                json.dumps(
                    error_result,
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            print(f"Browser capture failed: {error_result['error']}")

            return json.dumps(
                error_result,
                ensure_ascii=False,
            )