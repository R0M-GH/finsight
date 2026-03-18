"""
FinSight News Fetcher
=====================
Fetches recent news headlines for a ticker from free RSS feeds.
No API key required — uses Yahoo Finance RSS + Google News RSS.

Sources:
  1. Yahoo Finance RSS — ticker-specific financial headlines
  2. Google News RSS — company name + up to 2 macro themes from the filing summary

The filing_summary is scanned for macro keywords (AI, China, capex, etc.)
and additional Google News queries are run for those themes so the reactor
loop has context about the broader narrative the market is paying attention to.

Graceful degradation: every fetch is wrapped in try/except.
If all fetches fail, returns "" and the pipeline continues normally.
"""

import re
import time
import xml.etree.ElementTree as ET

import requests

# ── Constants ─────────────────────────────────────────────────────────────────

_TIMEOUT        = 8     # fail fast — news is non-critical
_MAX_PER_FEED   = 8
_MAX_HEADLINES  = 20    # cap before formatting
_MAX_CHARS      = 3000  # protect LLM context budget

_YAHOO_RSS  = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
_GOOGLE_RSS = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; FinSight/1.0; research@finsight-demo.ai)",
    "Accept": "application/rss+xml, application/xml, text/xml, */*",
}

# Macro theme keywords → Google News search phrase
# When one of these appears in the filing_summary, we run a themed search
_THEME_KEYWORDS: dict[str, str] = {
    "data center":      "data center AI infrastructure demand",
    "artificial intel": "artificial intelligence chip demand",
    "cloud":            "cloud computing growth slowdown",
    "china":            "China revenue risk restrictions",
    "guidance":         "earnings guidance outlook analyst",
    "capex":            "capital expenditure AI infrastructure spending",
    "regulation":       "antitrust regulation tech risk",
    "layoff":           "tech layoffs workforce reduction",
    "iphone":           "iPhone demand sales cycle",
    "metaverse":        "metaverse Reality Labs losses",
    "activision":       "Activision gaming integration Microsoft",
    "azure":            "Azure cloud growth momentum",
    "gaming":           "gaming market demand weakness",
    "buyback":          "share buyback repurchase program",
}


# ── Theme extraction ──────────────────────────────────────────────────────────

def _extract_themes(filing_summary: str) -> list[str]:
    """
    Scan the scanner's filing_summary for macro themes worth searching.
    Returns up to 2 Google News query phrases.
    """
    lower = filing_summary.lower()
    found = []
    for keyword, phrase in _THEME_KEYWORDS.items():
        if keyword in lower:
            found.append(phrase)
        if len(found) >= 2:
            break
    return found


# ── RSS parsing ───────────────────────────────────────────────────────────────

def _parse_rss(xml_text: str, source_label: str, max_items: int) -> list[dict]:
    """
    Parse RSS 2.0 XML into a list of dicts.
    Uses stdlib xml.etree.ElementTree — no extra dependencies.
    Returns [] on any parse error.
    """
    items: list[dict] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    for item_el in root.iter("item"):
        if len(items) >= max_items:
            break

        title = (item_el.findtext("title") or "").strip()
        date  = (item_el.findtext("pubDate") or "")[:22].strip()
        url   = (item_el.findtext("link") or "").strip()
        raw_desc = item_el.findtext("description") or ""

        # Strip HTML tags (Google News RSS wraps description in CDATA with <a> etc.)
        desc = re.sub(r"<[^>]+>", " ", raw_desc)
        desc = re.sub(r"\s{2,}", " ", desc).strip()[:160]

        if len(title) < 8:
            continue

        items.append({
            "title":   title,
            "date":    date,
            "snippet": desc,
            "source":  source_label,
            "url":     url,
        })

    return items


# ── Individual feed fetchers ──────────────────────────────────────────────────

def _fetch(url: str, source_label: str) -> list[dict]:
    """Fetch one RSS feed. Returns [] on any error — never raises."""
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=_TIMEOUT)
        resp.raise_for_status()
        return _parse_rss(resp.text, source_label, _MAX_PER_FEED)
    except Exception as e:
        print(f"[News] Feed failed ({source_label}): {e}")
        return []


# ── Deduplication ─────────────────────────────────────────────────────────────

def _deduplicate(items: list[dict]) -> list[dict]:
    """Remove near-duplicate headlines (compare first 60 lowercased chars)."""
    seen: set[str] = set()
    result: list[dict] = []
    for item in items:
        key = item["title"].lower()[:60]
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


# ── Formatter ─────────────────────────────────────────────────────────────────

def _format_block(items: list[dict], ticker: str, company_name: str) -> str:
    """Format the collected items as a markdown block (links clickable in UI, readable by LLM)."""
    lines = [
        f"RECENT NEWS — {ticker} ({company_name})",
        f"({len(items)} headlines · Yahoo Finance + Google News RSS)",
        "",
    ]
    for i, item in enumerate(items, 1):
        date_str = f" [{item['date']}]" if item["date"] else ""
        url = item.get("url", "")
        title_md = f"[{item['title']}]({url})" if url else item["title"]
        lines.append(f"{i}. [{item['source']}]{date_str} {title_md}")
        if item["snippet"] and item["snippet"] != item["title"]:
            lines.append(f"   → {item['snippet']}")

    return "\n".join(lines)


# ── Main entry point ──────────────────────────────────────────────────────────

def fetch_news_context(
    ticker: str,
    company_name: str,
    filing_summary: str = "",
) -> str:
    """
    Fetch recent news headlines for a ticker.

    Queries (all free, no API key):
      1. Yahoo Finance RSS — ticker-specific headlines
      2. Google News RSS — company name + "stock earnings financial results"
      3. Google News RSS — up to 2 macro themes extracted from filing_summary

    Returns:
      Formatted text block (str), capped at ~3000 chars.
      Returns "" if all fetches fail — caller handles gracefully.
    """
    ticker = ticker.upper().strip()
    # Use just the first word of company name for Google searches
    company_short = company_name.split()[0] if company_name else ticker

    all_items: list[dict] = []

    # ── 1. Yahoo Finance RSS (most reliable for ticker-specific news) ──────────
    yahoo_url = _YAHOO_RSS.format(ticker=ticker)
    all_items += _fetch(yahoo_url, "Yahoo Finance")
    time.sleep(0.3)

    # ── 2. Google News RSS — company name search ───────────────────────────────
    company_query = requests.utils.quote(
        f"{company_short} stock earnings financial results"
    )
    all_items += _fetch(_GOOGLE_RSS.format(query=company_query), "Google News")
    time.sleep(0.3)

    # ── 3. Google News RSS — macro themes from filing_summary ─────────────────
    for theme in _extract_themes(filing_summary)[:2]:
        theme_query = requests.utils.quote(f"{company_short} {theme}")
        label = f"Google News ({theme[:22]})"
        all_items += _fetch(_GOOGLE_RSS.format(query=theme_query), label)
        time.sleep(0.2)

    # ── Deduplicate + cap ──────────────────────────────────────────────────────
    unique = _deduplicate(all_items)
    capped = unique[:_MAX_HEADLINES]

    if not capped:
        print(f"[News] No headlines retrieved for {ticker}.")
        return ""

    result = _format_block(capped, ticker, company_name)

    # Hard cap on characters to protect token budget
    if len(result) > _MAX_CHARS:
        result = result[:_MAX_CHARS] + "\n[...truncated]"

    print(f"[News] Retrieved {len(capped)} headlines ({len(result)} chars) for {ticker}.")
    return result
