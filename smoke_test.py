"""Check the Chromium installation and HTTPS access to example.com."""

from urllib.parse import urlsplit
from urllib.request import getproxies

from playwright.sync_api import Error, sync_playwright


def main() -> int:
    stage = "driver startup"
    try:
        with sync_playwright() as playwright:
            stage = "Chromium launch"
            proxies = getproxies()
            upstream = proxies.get("https") or proxies.get("all") or proxies.get("http")
            if upstream and (
                urlsplit(upstream).username or urlsplit(upstream).password
            ):
                print("Smoke test blocked by a configured authenticated proxy.")
                return 1
            proxy = {"server": upstream} if upstream else None
            browser = playwright.chromium.launch(
                headless=True, chromium_sandbox=True, proxy=proxy
            )
            try:
                stage = "HTTPS navigation"
                page = browser.new_page()
                response = page.goto(
                    "https://example.com", wait_until="domcontentloaded", timeout=15_000
                )
                if response is None or not response.ok:
                    print(
                        f"Chromium launched, but example.com returned HTTP {response.status if response else 'unavailable'}."
                    )
                    return 1
                title = page.title()
                if title != "Example Domain":
                    print(
                        "Chromium reached example.com, but the title did not match Example Domain."
                    )
                    return 1
                print(
                    f"Chromium smoke test passed. HTTP {response.status}, title {title!r}."
                )
            finally:
                browser.close()
    except (Error, OSError) as exc:
        if "Executable doesn't exist" in str(exc):
            print("Chromium is missing. Run `uv run playwright install chromium`.")
        else:
            print(f"Smoke test failed during {stage}. {str(exc).splitlines()[0]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
