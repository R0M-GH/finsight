"""
SEC EDGAR API Client
====================
Fetches the latest 10-K or 10-Q filing for a given ticker from SEC EDGAR.

EDGAR endpoints used:
  - https://www.sec.gov/files/company_tickers.json  → ticker → CIK mapping
  - https://data.sec.gov/submissions/CIK{cik}.json  → filing history
  - https://www.sec.gov/Archives/edgar/data/{cik}/  → actual documents

Rate limit: SEC asks for ≤10 req/sec with a User-Agent header.
We use a delay + proper User-Agent to be a good citizen.

Fallback: if EDGAR is unavailable or slow, the retriever node falls back
to preloaded .txt files in the data/ directory.
"""

import os
import re
import time
import requests
from typing import Optional
from pathlib import Path

# ── Constants ─────────────────────────────────────────────────────────────────

EDGAR_BASE = "https://www.sec.gov"
EDGAR_DATA = "https://data.sec.gov"

# SEC requires a descriptive User-Agent — must include app name and contact
USER_AGENT = "FinSight/1.0 research@finsight-demo.ai"

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/json, text/html, */*",
}

REQUEST_TIMEOUT = 15   # seconds
EDGAR_DELAY = 0.15     # 150ms between requests — stay under 10 req/sec

# Fallback data directory (relative to project root)
DATA_DIR = Path(__file__).parent.parent / "data"

# Tickers that have preloaded fallback files
FALLBACK_TICKERS = {
    "NVDA": DATA_DIR / "nvda_10k_2024.txt",
    "AAPL": DATA_DIR / "aapl_10k_2024.txt",
    "META": DATA_DIR / "meta_10k_2024.txt",
    "MSFT": DATA_DIR / "msft_10k_2024.txt",
}


# ── CIK Resolution ────────────────────────────────────────────────────────────

def get_cik_for_ticker(ticker: str) -> Optional[str]:
    """
    Resolve a ticker symbol to its SEC CIK (Central Index Key).
    Uses EDGAR's authoritative company_tickers.json file.
    Returns a zero-padded 10-digit CIK string, or None if not found.
    """
    url = f"{EDGAR_BASE}/files/company_tickers.json"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        ticker_upper = ticker.upper()
        for _, company in data.items():
            if company.get("ticker", "").upper() == ticker_upper:
                cik = str(company["cik_str"]).zfill(10)
                return cik

        time.sleep(EDGAR_DELAY)
    except Exception as e:
        print(f"[EDGAR] CIK lookup failed for {ticker}: {e}")

    return None


# ── Filing Discovery ──────────────────────────────────────────────────────────

def get_latest_filing_info(cik: str, form_types: list = None) -> Optional[dict]:
    """
    Get metadata for the most recent 10-K or 10-Q for a company.

    Returns dict with:
        accession_number, form_type, filing_date, company_name, cik
    """
    if form_types is None:
        form_types = ["10-K", "10-Q"]

    url = f"{EDGAR_DATA}/submissions/CIK{cik}.json"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()

        company_name = data.get("name", "Unknown Company")
        recent = data.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        dates = recent.get("filingDate", [])
        periods = recent.get("reportDate", [])

        primary_docs = recent.get("primaryDocument", [])

        # Find the most recent 10-K first, then 10-Q
        for preferred in ["10-K", "10-Q"]:
            if preferred not in form_types:
                continue
            for i, form in enumerate(forms):
                if form == preferred:
                    return {
                        "accession_number": accessions[i],
                        "form_type": form,
                        "filing_date": dates[i] if i < len(dates) else "",
                        "period": periods[i] if i < len(periods) else "",
                        "company_name": company_name,
                        "cik": cik,
                        "primary_document": primary_docs[i] if i < len(primary_docs) else None,
                    }

        time.sleep(EDGAR_DELAY)
    except Exception as e:
        print(f"[EDGAR] Filing discovery failed for CIK {cik}: {e}")

    return None


# ── Document Fetching ─────────────────────────────────────────────────────────

def fetch_filing_index(cik: str, accession_number: str) -> Optional[dict]:
    """
    Fetch the filing index page to find the main document URL.
    Returns dict with primary_doc_url and supporting_docs.
    """
    cik_int = str(int(cik))
    accession_clean = accession_number.replace("-", "")
    index_url = (
        f"{EDGAR_BASE}/Archives/edgar/data/{cik_int}/"
        f"{accession_clean}/{accession_number}-index.htm"
    )

    try:
        resp = requests.get(index_url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        time.sleep(EDGAR_DELAY)

        # Parse the index page to find the primary document
        html = resp.text
        docs = []

        # Look for table rows with document links
        row_pattern = re.compile(
            r"<td[^>]*>([^<]*)</td>\s*<td[^>]*>[^<]*</td>\s*"
            r"<td[^>]*><a href=\"([^\"]+)\"",
            re.IGNORECASE
        )
        for match in row_pattern.finditer(html):
            doc_type = match.group(1).strip()
            doc_path = match.group(2).strip()
            if not doc_path.startswith("http"):
                doc_path = EDGAR_BASE + doc_path
            docs.append({"type": doc_type, "url": doc_path})

        # Prioritize: primary 10-K/10-Q document (usually largest .htm file)
        primary_url = None
        for doc in docs:
            dtype = doc["type"].upper()
            if dtype in ("10-K", "10-Q", "10K", "10Q"):
                primary_url = doc["url"]
                break

        # Fallback: any .htm that's not an exhibit
        if not primary_url:
            for doc in docs:
                url = doc["url"].lower()
                if (url.endswith(".htm") or url.endswith(".html")) and \
                        "ex-" not in url and "exhibit" not in url:
                    primary_url = doc["url"]
                    break

        return {"primary_url": primary_url, "all_docs": docs}

    except Exception as e:
        print(f"[EDGAR] Index fetch failed: {e}")

    return None


def fetch_document_text(url: str, max_chars: int = 150_000) -> Optional[str]:
    """
    Fetch and return the text content of an EDGAR document.
    Handles both HTML and plain text formats.
    """
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        time.sleep(EDGAR_DELAY)

        content = resp.text

        # If HTML, strip tags for plain text
        if "<html" in content.lower() or "<!DOCTYPE" in content.lower():
            # Basic HTML stripping
            content = re.sub(r"<style[^>]*>.*?</style>", " ", content, flags=re.DOTALL | re.IGNORECASE)
            content = re.sub(r"<script[^>]*>.*?</script>", " ", content, flags=re.DOTALL | re.IGNORECASE)
            content = re.sub(r"<[^>]+>", " ", content)
            content = re.sub(r"&nbsp;", " ", content)
            content = re.sub(r"&amp;", "&", content)
            content = re.sub(r"&lt;", "<", content)
            content = re.sub(r"&gt;", ">", content)
            content = re.sub(r"&#\d+;", " ", content)
            content = re.sub(r"\s{3,}", "\n\n", content)

        return content[:max_chars]

    except Exception as e:
        print(f"[EDGAR] Document fetch failed for {url}: {e}")

    return None


# ── Fallback Files ────────────────────────────────────────────────────────────

def load_fallback_filing(ticker: str) -> Optional[tuple[str, str, str, str]]:
    """
    Load a preloaded fallback filing from the data/ directory.
    Returns (text, company_name, filing_type, period) or None.
    """
    ticker_upper = ticker.upper()
    filepath = FALLBACK_TICKERS.get(ticker_upper)

    if filepath is None:
        # Try to find any file matching the ticker
        pattern = list(DATA_DIR.glob(f"{ticker_upper.lower()}_*.txt"))
        if pattern:
            filepath = pattern[0]

    if filepath and filepath.exists():
        try:
            text = filepath.read_text(encoding="utf-8")
            # Extract metadata from the first few lines
            lines = text.split("\n")[:5]
            company_name = ticker_upper
            filing_type = "10-K"
            period = "FY2024"
            for line in lines:
                if "COMPANY:" in line:
                    company_name = line.split(":", 1)[1].strip()
                elif "FORM TYPE:" in line:
                    filing_type = line.split(":", 1)[1].strip()
                elif "PERIOD:" in line:
                    period = line.split(":", 1)[1].strip()
            return text, company_name, filing_type, period
        except Exception as e:
            print(f"[Fallback] Failed to load {filepath}: {e}")

    return None


# ── XBRL Structured Data ──────────────────────────────────────────────────────

# GAAP XBRL tags to try for each metric, in priority order
_XBRL_TAGS = {
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
    ],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsAndShortTermInvestments",
    ],
    "total_debt": ["LongTermDebtNoncurrent", "LongTermDebt"],
}


def _latest_annual(entries: list, min_year: int = 0) -> tuple:
    """
    From a list of XBRL unit entries, return (current_val, prior_val) for the
    two most recent distinct annual 10-K periods.

    Robustness fixes vs naive approach:
    1. Duration filter: only entries spanning ~330-400 days (full fiscal year).
       Removes quarterly breakdowns that sometimes appear in 10-K XBRL with fp=FY.
    2. Largest-value dedup: when multiple entries share the same end date AND filed
       date (segment vs. consolidated both tagged identically), keep the largest.
       Consolidated total is always >= any segment.
    3. min_year guard: if the most recent entry is older than min_year, return
       (None, None) so fetch_xbrl_metrics can fall through to a better tag.
    """
    from datetime import datetime

    annual = [e for e in entries if e.get("form") == "10-K" and e.get("fp") == "FY"]
    if not annual:
        return None, None

    # 1. Duration filter — full fiscal year ≈ 330-400 days
    def _full_year(e):
        start, end = e.get("start", ""), e.get("end", "")
        if start and end:
            try:
                days = (datetime.strptime(end, "%Y-%m-%d") -
                        datetime.strptime(start, "%Y-%m-%d")).days
                return 330 <= days <= 400
            except ValueError:
                pass
        return True  # no start date — can't filter, keep it

    filtered = [e for e in annual if _full_year(e)]
    if not filtered:
        filtered = annual  # fallback: duration filter wiped everything

    # 2. Deduplicate by end date: prefer most recently filed;
    #    tie-break by largest value (consolidated > segment)
    by_end: dict = {}
    for e in filtered:
        end = e["end"]
        if end not in by_end:
            by_end[end] = e
        else:
            prev = by_end[end]
            if e["filed"] > prev["filed"]:
                by_end[end] = e
            elif e["filed"] == prev["filed"] and abs(e["val"]) > abs(prev["val"]):
                by_end[end] = e  # same filing, same period → take consolidated (larger)

    sorted_vals = sorted(by_end.values(), key=lambda x: x["end"], reverse=True)

    # 3. min_year guard: reject tag if its data is too stale
    if min_year and sorted_vals:
        most_recent_year = int(sorted_vals[0]["end"][:4])
        if most_recent_year < min_year:
            return None, None

    current = sorted_vals[0]["val"] if sorted_vals else None
    prior   = sorted_vals[1]["val"] if len(sorted_vals) > 1 else None
    return current, prior


def fetch_xbrl_metrics(cik: str) -> Optional[dict]:
    """
    Fetch key financial metrics from EDGAR's XBRL company facts API.
    Returns a partial metrics dict (numeric fields only), or None if unavailable.
    Values are in millions (USD).
    """
    import datetime as _dt
    if not cik or not cik.strip():
        return None

    # Reject any tag whose most recent annual entry predates this year
    _min_year = _dt.datetime.now().year - 3

    url = f"{EDGAR_DATA}/api/xbrl/companyfacts/CIK{cik}.json"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        time.sleep(EDGAR_DELAY)

        gaap = data.get("facts", {}).get("us-gaap", {})
        result: dict = {}

        def _m(val):
            """Convert USD to millions, rounded to 1 decimal."""
            return round(val / 1_000_000, 1) if val is not None else None

        # Revenue
        for tag in _XBRL_TAGS["revenue"]:
            if tag in gaap:
                cur, pri = _latest_annual(gaap[tag].get("units", {}).get("USD", []), _min_year)
                if cur is not None:
                    yoy = round((cur - pri) / abs(pri) * 100, 1) if pri else None
                    result["revenue"] = {
                        "current": _m(cur), "prior": _m(pri),
                        "unit": "millions", "yoy_change_pct": yoy,
                    }
                    break

        # Gross profit + computed margin
        for tag in _XBRL_TAGS["gross_profit"]:
            if tag in gaap:
                cur, pri = _latest_annual(gaap[tag].get("units", {}).get("USD", []), _min_year)
                if cur is not None:
                    result["gross_profit"] = {"current": _m(cur), "prior": _m(pri)}
                    rev = result.get("revenue", {})
                    if rev.get("current"):
                        result["gross_margin_pct"] = {
                            "current": round(_m(cur) / rev["current"] * 100, 1),
                            "prior": round(_m(pri) / rev["prior"] * 100, 1)
                            if (pri and rev.get("prior")) else None,
                        }
                    break

        # Operating income + computed margin
        for tag in _XBRL_TAGS["operating_income"]:
            if tag in gaap:
                cur, pri = _latest_annual(gaap[tag].get("units", {}).get("USD", []), _min_year)
                if cur is not None:
                    result["operating_income"] = {"current": _m(cur), "prior": _m(pri)}
                    rev = result.get("revenue", {})
                    if rev.get("current"):
                        result["operating_margin_pct"] = {
                            "current": round(_m(cur) / rev["current"] * 100, 1),
                            "prior": round(_m(pri) / rev["prior"] * 100, 1)
                            if (pri and rev.get("prior")) else None,
                        }
                    break

        # Net income
        for tag in _XBRL_TAGS["net_income"]:
            if tag in gaap:
                cur, pri = _latest_annual(gaap[tag].get("units", {}).get("USD", []), _min_year)
                if cur is not None:
                    result["net_income"] = {"current": _m(cur), "prior": _m(pri)}
                    break

        # Operating cash flow
        for tag in _XBRL_TAGS["operating_cash_flow"]:
            if tag in gaap:
                cur, pri = _latest_annual(gaap[tag].get("units", {}).get("USD", []), _min_year)
                if cur is not None:
                    result["operating_cash_flow"] = {"current": _m(cur), "prior": _m(pri)}
                    break

        # Capex
        for tag in _XBRL_TAGS["capex"]:
            if tag in gaap:
                cur, pri = _latest_annual(gaap[tag].get("units", {}).get("USD", []), _min_year)
                if cur is not None:
                    result["capex"] = {
                        "current": _m(abs(cur)), "prior": _m(abs(pri)) if pri else None,
                    }
                    break

        # Cash
        for tag in _XBRL_TAGS["cash"]:
            if tag in gaap:
                cur, _ = _latest_annual(gaap[tag].get("units", {}).get("USD", []), _min_year)
                if cur is not None:
                    result["cash_and_equivalents"] = _m(cur)
                    break

        # Debt
        for tag in _XBRL_TAGS["total_debt"]:
            if tag in gaap:
                cur, _ = _latest_annual(gaap[tag].get("units", {}).get("USD", []), _min_year)
                if cur is not None:
                    result["total_debt"] = _m(cur)
                    break

        if result:
            print(f"[XBRL] Fetched {len(result)} metric categories.")
            return result

    except Exception as e:
        print(f"[XBRL] Failed: {e}")

    return None


# ── Main Entry Point ──────────────────────────────────────────────────────────

def fetch_filing_for_ticker(
    ticker: str,
    force_fallback: bool = False,
) -> dict:
    """
    Main function: fetch the latest 10-K or 10-Q for a ticker.

    Tries EDGAR first, falls back to preloaded files if:
      - EDGAR is unavailable
      - force_fallback is True (useful for demo mode)
      - No filing found on EDGAR

    Returns:
        {
            "text":         str,   # raw filing text
            "company_name": str,
            "filing_type":  str,   # "10-K" or "10-Q"
            "period":       str,   # e.g. "FY2024"
            "source":       str,   # "EDGAR" or "fallback"
            "cik":          str,   # zero-padded 10-digit CIK (empty for fallback)
            "error":        str | None
        }
    """
    ticker = ticker.upper().strip()
    force = force_fallback or os.getenv("FORCE_FALLBACK", "false").lower() == "true"

    # ── Try EDGAR (skip if force_fallback) ───────────────────────────────────
    if not force:
        print(f"[EDGAR] Looking up CIK for {ticker}...")
        cik = get_cik_for_ticker(ticker)

        if cik:
            print(f"[EDGAR] Found CIK: {cik}. Fetching filing list...")
            filing_info = get_latest_filing_info(cik)

            if filing_info:
                accession = filing_info["accession_number"]
                form_type = filing_info["form_type"]
                company_name = filing_info["company_name"]
                period = filing_info.get("period", "")
                primary_doc = filing_info.get("primary_document")
                print(f"[EDGAR] Found {form_type} filed {filing_info.get('filing_date', '')}. Fetching document...")

                # Build direct URL from primaryDocument field (no HTML parsing needed)
                doc_url = None
                if primary_doc:
                    cik_int = str(int(cik))
                    accession_clean = accession.replace("-", "")
                    doc_url = f"{EDGAR_BASE}/Archives/edgar/data/{cik_int}/{accession_clean}/{primary_doc}"

                # Fallback to index parsing if no primaryDocument
                if not doc_url:
                    index_info = fetch_filing_index(cik, accession)
                    if index_info:
                        doc_url = index_info.get("primary_url")

                if doc_url:
                    print(f"[EDGAR] Fetching: {doc_url}")
                    text = fetch_document_text(doc_url)
                    if text and len(text) > 5000:
                        print(f"[EDGAR] Successfully fetched {len(text):,} chars from EDGAR.")
                        return {
                            "text": text,
                            "company_name": company_name,
                            "filing_type": form_type,
                            "period": period,
                            "source": "EDGAR",
                            "cik": cik,
                            "error": None,
                        }

        print(f"[EDGAR] Could not retrieve filing from EDGAR. Trying fallback...")

    # ── Fallback to preloaded files ───────────────────────────────────────────
    result = load_fallback_filing(ticker)
    if result:
        text, company_name, filing_type, period = result
        source_msg = "fallback (preloaded)" if not force else "fallback (demo mode)"
        print(f"[Fallback] Loaded preloaded filing for {ticker} ({len(text):,} chars).")
        return {
            "text": text,
            "company_name": company_name,
            "filing_type": filing_type,
            "period": period,
            "source": source_msg,
            "cik": "",
            "error": None,
        }

    # ── Complete failure ──────────────────────────────────────────────────────
    return {
        "text": "",
        "company_name": ticker,
        "filing_type": "unknown",
        "period": "unknown",
        "source": "none",
        "cik": "",
        "error": f"Could not retrieve filing for {ticker} from EDGAR or fallback files.",
    }
