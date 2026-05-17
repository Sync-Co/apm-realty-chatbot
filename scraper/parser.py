import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Tag

BOILERPLATE_SELECTORS = [
    "nav", "footer", "script", "style", "noscript",
    "[aria-hidden='true']", "[class*='cookie']", "[class*='banner']",
    "[class*='popup']", "[class*='modal']", "[id*='cookie']",
    ".__next_data__",
]

HEADING_TAGS = ["h1", "h2", "h3", "h4"]


@dataclass
class Section:
    heading: str
    body: str


@dataclass
class ParsedPage:
    url: str
    title: str
    category: str
    sections: list[Section] = field(default_factory=list)
    raw_text: str = ""
    metadata: dict = field(default_factory=dict)


def clean_text(raw: str) -> str:
    text = unicodedata.normalize("NFKD", raw)
    text = re.sub(r"[​­﻿]", "", text)  # zero-width / soft-hyphen
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def remove_boilerplate(soup: BeautifulSoup) -> BeautifulSoup:
    for selector in BOILERPLATE_SELECTORS:
        for el in soup.select(selector):
            el.decompose()
    # Remove Next.js __NEXT_DATA__ script
    for script in soup.find_all("script", id="__NEXT_DATA__"):
        script.decompose()
    return soup


def extract_sections(soup: BeautifulSoup) -> list[Section]:
    sections: list[Section] = []
    current_heading = "Introduction"
    current_body_parts: list[str] = []

    for el in soup.body.descendants if soup.body else []:
        if not isinstance(el, Tag):
            continue
        if el.name in HEADING_TAGS:
            heading_text = clean_text(el.get_text())
            if heading_text:
                # Save previous section
                body = clean_text(" ".join(current_body_parts))
                if body:
                    sections.append(Section(heading=current_heading, body=body))
                current_heading = heading_text
                current_body_parts = []
        elif el.name in ["p", "li", "span", "td", "div"]:
            # Only collect leaf-ish text nodes (avoid double-counting nested divs)
            if not el.find(HEADING_TAGS + ["p"]):
                text = clean_text(el.get_text())
                if len(text) > 20:
                    current_body_parts.append(text)

    # Flush last section
    body = clean_text(" ".join(current_body_parts))
    if body:
        sections.append(Section(heading=current_heading, body=body))

    return sections


def extract_property_cards(soup: BeautifulSoup) -> list[str]:
    card_selectors = [
        "[class*='card']", "[class*='property']", "[class*='listing']",
        "[class*='project']", "article",
    ]
    cards: list[str] = []
    seen: set[str] = set()
    for selector in card_selectors:
        for el in soup.select(selector):
            text = clean_text(el.get_text())
            if len(text) > 30 and text not in seen:
                seen.add(text)
                cards.append(text)
    return cards


def extract_contact_structured(soup: BeautifulSoup) -> dict:
    full_text = soup.get_text(" ", strip=True)

    phone_pattern = re.compile(r"(\+91[\s\-]?\d{3}[\s\-]?\d{3}[\s\-]?\d{4}|\d{10})")
    email_pattern = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
    phones = list(set(phone_pattern.findall(full_text)))
    emails = list(set(email_pattern.findall(full_text)))

    # Try to find address near "address" keyword
    address = ""
    addr_match = re.search(r"(?i)address[:\s]+([^\.]{10,150})", full_text)
    if addr_match:
        address = clean_text(addr_match.group(1))

    return {"phones": phones, "emails": emails, "address": address}


def _categorize_url(url: str) -> str:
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


SKIP_URL_PATTERNS = re.compile(r"(/images/|/auth|\.webp|\.jpg|\.jpeg|\.png|\.svg|\.woff)")


def parse_page(page_data: dict) -> ParsedPage | None:
    url = page_data["url"]

    # Skip non-content URLs discovered during crawl
    if SKIP_URL_PATTERNS.search(url):
        return None

    title = page_data.get("title", "")
    # Always re-derive category from URL — overrides stale stored value
    category = _categorize_url(url)
    html = page_data.get("raw_html", "")

    soup = BeautifulSoup(html, "lxml")
    soup = remove_boilerplate(soup)

    sections = extract_sections(soup)

    # For card-heavy pages, supplement with individual card texts
    if category in ("properties", "projects"):
        cards = extract_property_cards(soup)
        if cards:
            combined = " | ".join(cards)
            sections.append(Section(heading="Property/Project Listings", body=combined))

    # Full page raw text as fallback
    raw_text = clean_text(soup.get_text(" ", strip=True))

    metadata: dict = {}
    if category == "contact":
        metadata = extract_contact_structured(soup)

    return ParsedPage(
        url=url,
        title=title,
        category=category,
        sections=sections,
        raw_text=raw_text,
        metadata=metadata,
    )


def parse_all_raw(raw_dir: Path = Path("data/raw")) -> list[ParsedPage]:
    pages: list[ParsedPage] = []
    for json_file in sorted(raw_dir.glob("*.json")):
        with open(json_file, encoding="utf-8") as f:
            page_data = json.load(f)
        parsed = parse_page(page_data)
        if parsed is None:
            print(f"  Skipped: {json_file.name}")
            continue
        print(f"  Parsed: {json_file.name} -> {len(parsed.sections)} sections")
        pages.append(parsed)
    return pages


if __name__ == "__main__":
    pages = parse_all_raw()
    for page in pages:
        print(f"\n=== {page.title} [{page.category}] ===")
        for sec in page.sections[:3]:
            print(f"  [{sec.heading}] {sec.body[:80]}...")
        if page.metadata:
            print(f"  Contact metadata: {json.dumps(page.metadata, indent=2)}")
