import asyncio
import json
import re
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

from playwright.async_api import Page, async_playwright

BASE_URL = "https://apmrealtymakers.com"
OUTPUT_DIR = Path("data/raw")
CONCURRENCY_LIMIT = 3

SEED_URLS = [
    "https://apmrealtymakers.com/",
    "https://apmrealtymakers.com/projects",
    "https://apmrealtymakers.com/get-in-touch",
    "https://apmrealtymakers.com/privacy-policy",
    "https://apmrealtymakers.com/terms-and-conditions",
    "https://apmrealtymakers.com/services/nri-hni-property-management",
    "https://apmrealtymakers.com/services/buy-and-sell-properties",
    "https://apmrealtymakers.com/services/land-development",
    "https://apmrealtymakers.com/services/real-estate-advisory",
    "https://apmrealtymakers.com/post-property",
]

EXCLUDED_PATTERNS = re.compile(
    r"(/_next/|/api/|/auth|/images/|\.js$|\.css$|\.png$|\.jpg$|\.jpeg$|\.svg$|\.ico$|\.woff|\.webp$|tel:|mailto:|#)"
)


@dataclass
class PageData:
    url: str
    title: str
    category: str
    raw_html: str
    timestamp: str


def categorize_url(url: str) -> str:
    path = urlparse(url).path.lower().rstrip("/")
    if any(s in path for s in ["/services/nri", "/services/buy", "/services/land", "/services/real"]):
        return "services"
    if "/projects" in path:
        return "projects"
    if "/get-in-touch" in path or "/contact" in path:
        return "contact"
    if "/privacy" in path or "/terms" in path:
        return "legal"
    if "/property/" in path or path == "/properties" or "/post-property" in path:
        return "properties"
    return "company"


def extract_internal_links(html: str, base_url: str) -> list[str]:
    pattern = re.compile(r'href=["\']([^"\']+)["\']')
    links = []
    for match in pattern.finditer(html):
        href = match.group(1).strip()
        if not href or EXCLUDED_PATTERNS.search(href):
            continue
        absolute = urljoin(base_url, href)
        parsed = urlparse(absolute)
        if parsed.netloc == urlparse(BASE_URL).netloc and parsed.scheme in ("http", "https"):
            # Normalize: strip query/fragment
            clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
            links.append(clean)
    return list(set(links))


async def crawl_page(page: Page, url: str) -> PageData | None:
    try:
        await page.goto(url, wait_until="networkidle", timeout=30_000)

        # Handle CSR "Loading..." state (Next.js pages)
        try:
            await page.wait_for_function(
                "() => !document.body.innerText.includes('Loading...')",
                timeout=10_000,
            )
        except Exception:
            pass  # proceed with whatever rendered

        # Extra wait for project/property card grids
        if any(seg in url for seg in ["/projects", "/post-property"]):
            try:
                await page.wait_for_selector(
                    "[class*='card'], [class*='project'], [class*='property'], article",
                    timeout=8_000,
                )
            except Exception:
                pass

        html = await page.content()
        title = await page.title()
        return PageData(
            url=url,
            title=title,
            category=categorize_url(url),
            raw_html=html,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
    except Exception as exc:
        print(f"  [WARN] Failed to crawl {url}: {exc}")
        return None


async def crawl_all_pages() -> list[PageData]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    visited: set[str] = set()
    queue: deque[str] = deque(SEED_URLS)
    results: list[PageData] = []
    sem = asyncio.Semaphore(CONCURRENCY_LIMIT)

    async def crawl_with_sem(context, url: str) -> PageData | None:
        async with sem:
            page = await context.new_page()
            try:
                return await crawl_page(page, url)
            finally:
                await page.close()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (compatible; APM-RAG-Bot/1.0)",
            viewport={"width": 1280, "height": 720},
        )

        while queue:
            batch = []
            while queue and len(batch) < CONCURRENCY_LIMIT:
                url = queue.popleft()
                norm = url.rstrip("/")
                if norm not in visited:
                    visited.add(norm)
                    batch.append(url)

            if not batch:
                break

            print(f"Crawling batch: {batch}")
            tasks = [crawl_with_sem(context, url) for url in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=False)

            for page_data in batch_results:
                if page_data is None:
                    continue
                results.append(page_data)
                # Discover new links
                new_links = extract_internal_links(page_data.raw_html, BASE_URL)
                for link in new_links:
                    if link.rstrip("/") not in visited:
                        queue.append(link)

        await browser.close()

    return results


def save_raw_pages(pages: list[PageData]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for page in pages:
        slug = urlparse(page.url).path.strip("/").replace("/", "_") or "home"
        path = OUTPUT_DIR / f"{slug}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(page), f, ensure_ascii=False, indent=2)
        print(f"  Saved: {path}  ({len(page.raw_html):,} chars, category={page.category})")


async def _test_single(url: str) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (compatible; APM-RAG-Bot/1.0)",
            viewport={"width": 1280, "height": 720},
        )
        page = await context.new_page()
        result = await crawl_page(page, url)
        await browser.close()
    if result:
        slug = urlparse(result.url).path.strip("/").replace("/", "_") or "home"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"{slug}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, ensure_ascii=False, indent=2)
        print(f"Saved {path} ({len(result.raw_html):,} chars)")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--test-url":
        asyncio.run(_test_single(sys.argv[2]))
    else:
        pages = asyncio.run(crawl_all_pages())
        save_raw_pages(pages)
        print(f"\nTotal pages scraped: {len(pages)}")
        for cat in ["properties", "projects", "services", "company", "contact", "legal"]:
            n = sum(1 for p in pages if p.category == cat)
            print(f"  {cat}: {n} pages")
