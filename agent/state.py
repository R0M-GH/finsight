"""
AgentState — the single shared data structure that flows through every node
in the FinSight LangGraph pipeline.

LangGraph passes this TypedDict between nodes; each node receives the full
state and returns a dict containing only the keys it wants to update.
"""

from typing import TypedDict, Optional, List, Dict, Any


class AgentState(TypedDict):
    # ── Input ─────────────────────────────────────────────────────────────────
    ticker: str                    # e.g. "NVDA"
    company_name: str              # resolved from EDGAR, e.g. "NVIDIA Corp"

    # ── Retrieved data ────────────────────────────────────────────────────────
    cik: str                       # SEC CIK (10-digit padded), used for XBRL fetch
    filing_text: str               # raw text of the 10-K / 10-Q
    filing_type: str               # "10-K" or "10-Q"
    filing_period: str             # e.g. "FY2024" or "Q3 2024"
    data_source: str               # "EDGAR" or "fallback"

    # ── Scanner output (quick skim before planner) ────────────────────────────
    filing_summary: str            # 3-4 sentence headline from first read of filing

    # ── News context (news_node output) ───────────────────────────────────────
    news_context: str              # recent headlines — Yahoo Finance + Google News RSS

    # ── Planner output ────────────────────────────────────────────────────────
    investigation_plan: str        # Nemotron's buy-side investigation blueprint

    # ── Extractor output ──────────────────────────────────────────────────────
    extracted_metrics: dict        # structured JSON: revenue, margins, guidance…

    # ── ReAct loop (visible to judges) ────────────────────────────────────────
    reasoning_steps: List[str]     # each step: Thought / Action / Observation
    flags: List[str]               # anomalies and signals the agent surfaced
    iteration_count: int           # current loop iteration (max 5)

    # ── Final output ──────────────────────────────────────────────────────────
    thesis: str                    # structured bull/bear thesis in markdown
    error: Optional[str]           # populated if a node fails gracefully
