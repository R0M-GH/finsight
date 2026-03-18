"""
FinSight Analyst Tools
======================
These are the four tools the Nemotron ReAct agent can call during its
investigation loop. Each tool:
  1. Accepts a natural-language description from the LLM
  2. Attempts to extract and compute real numbers where possible
  3. Returns a formatted analytical observation

Tool call format the LLM uses:
    Action: <tool_name> | <description / arguments>

The reactor node parses this and dispatches to the right function here.
"""

import re
from typing import Optional


# ── Number extraction helpers ─────────────────────────────────────────────────

def _extract_numbers(text: str) -> list[float]:
    """Pull all financial figures out of a string, handling B/M suffixes."""
    results = []

    # Match patterns like $60.9B, 26.974B, $1,234M, 45.6%
    patterns = [
        r"\$?([\d,]+\.?\d*)\s*[Bb]illion",   # e.g. 60.9 billion / 60.9B
        r"\$?([\d,]+\.?\d*)\s*[Mm]illion",   # e.g. 26,974 million
        r"\$?([\d,]+\.?\d*)\s*[Bb]",          # e.g. $60.9B
        r"\$?([\d,]+\.?\d*)\s*[Mm]",          # e.g. $26.9M
        r"([\d,]+\.?\d+)%",                   # percentages
        r"\$?([\d,]+\.?\d+)",                  # plain numbers
    ]
    multipliers = {
        0: 1e9, 1: 1e6, 2: 1e9, 3: 1e6, 4: 1.0, 5: 1.0
    }

    for i, pattern in enumerate(patterns):
        for match in re.finditer(pattern, text, re.IGNORECASE):
            raw = match.group(1).replace(",", "")
            try:
                value = float(raw) * multipliers[i]
                results.append(value)
            except ValueError:
                pass

    return results


def _fmt(value: float) -> str:
    """Format a large number for display."""
    if abs(value) >= 1e12:
        return f"${value / 1e12:.2f}T"
    elif abs(value) >= 1e9:
        return f"${value / 1e9:.2f}B"
    elif abs(value) >= 1e6:
        return f"${value / 1e6:.1f}M"
    else:
        return f"{value:.2f}"


# ── Tool 1: compare_metrics ───────────────────────────────────────────────────

def compare_metrics(description: str) -> str:
    """
    Compare two financial figures and return a quantitative assessment.

    The LLM passes a description like:
        "Revenue: $26.974B (FY2023) vs $60.922B (FY2024)"

    The tool extracts the two numbers, computes the change, and returns
    an analytical statement the agent can reason over.
    """
    numbers = _extract_numbers(description)

    if len(numbers) >= 2:
        # Use the first two numbers found as the comparison pair
        a, b = numbers[0], numbers[1]

        # Detect which is earlier vs later (assume description order = chronological)
        if a != 0:
            pct_change = ((b - a) / abs(a)) * 100
            direction = "increase" if pct_change > 0 else "decrease"
            magnitude = abs(pct_change)

            # Qualitative interpretation
            if magnitude > 100:
                quality = "extraordinary — suggests a structural step-change, not organic growth"
            elif magnitude > 50:
                quality = "very strong — significantly outpacing typical sector growth"
            elif magnitude > 20:
                quality = "solid — healthy growth above most benchmarks"
            elif magnitude > 5:
                quality = "modest — in line with or slightly above market expectations"
            elif magnitude > -5:
                quality = "essentially flat — stagnation risk worth monitoring"
            else:
                quality = "contraction — red flag requiring explanation"

            return (
                f"Comparison: {_fmt(a)} → {_fmt(b)} "
                f"({pct_change:+.1f}% {direction}). "
                f"Magnitude is {quality}."
            )

    # Fallback: return the description with a note
    return (
        f"Qualitative comparison noted: {description}. "
        f"Exact computation requires explicit numeric values."
    )


# ── Tool 2: flag_anomaly ──────────────────────────────────────────────────────

def flag_anomaly(finding: str) -> str:
    """
    Log a significant finding — either a red flag or a positive signal.
    Returns a confirmation that the finding has been recorded and will
    appear in the final thesis.
    """
    # Classify as red flag vs positive signal based on keywords
    red_flag_keywords = [
        "decline", "drop", "loss", "risk", "concern", "inconsistent",
        "mismatch", "lower", "below", "negative", "warning", "weak",
        "slowing", "deteriorat", "shrink", "miss", "debt", "burn"
    ]
    positive_keywords = [
        "growth", "expand", "increase", "beat", "exceed", "strong",
        "record", "margin", "efficient", "accelerat", "outperform"
    ]

    lower = finding.lower()
    is_red = any(kw in lower for kw in red_flag_keywords)
    is_pos = any(kw in lower for kw in positive_keywords)

    if is_red and not is_pos:
        tag = "🚨 RED FLAG"
    elif is_pos and not is_red:
        tag = "✅ POSITIVE SIGNAL"
    else:
        tag = "⚠️  NOTABLE FINDING"

    return f"{tag} recorded: {finding}"


# ── Tool 3: check_narrative_vs_numbers ───────────────────────────────────────

def check_narrative_vs_numbers(description: str) -> str:
    """
    Cross-reference a management narrative claim against actual reported numbers.

    The LLM passes a description like:
        "Management claims 'strong demand across all segments' but gaming
         revenue declined 4% YoY to $10.4B vs $10.8B prior year"

    The tool assesses the alignment and flags discrepancies.
    """
    # Check for alignment vs tension keywords
    tension_phrases = [
        "but", "however", "yet", "despite", "although", "while", "versus",
        "vs", "declined", "fell", "dropped", "missed", "below", "contrast"
    ]
    alignment_phrases = [
        "consistent", "confirmed", "supported", "aligns", "matches",
        "indeed", "as stated", "accurate"
    ]

    lower = description.lower()
    has_tension = any(phrase in lower for phrase in tension_phrases)
    has_alignment = any(phrase in lower for phrase in alignment_phrases)

    numbers = _extract_numbers(description)
    has_numbers = len(numbers) >= 2

    if has_tension:
        verdict = (
            "NARRATIVE TENSION DETECTED — management's public statements "
            "appear inconsistent with the reported numbers. This is a material "
            "finding that should be prominently featured in the bear case."
        )
    elif has_alignment:
        verdict = (
            "NARRATIVE ALIGNED WITH NUMBERS — management's claims are "
            "supported by the reported figures. Adds credibility to the bull case."
        )
    else:
        verdict = (
            "MIXED SIGNAL — partial alignment. Needs further context to assess "
            "whether management is being aggressive with their characterization."
        )

    context = f" ({len(numbers)} data points found)" if has_numbers else ""
    return f"Narrative check{context}: {verdict} | Context: {description}"


# ── Tool 4: get_yoy_delta ─────────────────────────────────────────────────────

def get_yoy_delta(description: str) -> str:
    """
    Compute and interpret a year-over-year change.

    The LLM passes a description like:
        "Gross margin: 56.9% (FY2023) to 72.7% (FY2024)"

    The tool computes the delta and interprets it in an investment context.
    """
    numbers = _extract_numbers(description)

    if len(numbers) >= 2:
        prior, current = numbers[0], numbers[1]

        # Determine if these are percentages (both < 100) or absolute values
        is_pct = (0 < prior < 100) and (0 < current < 100) and "%" in description

        if is_pct:
            delta_pp = current - prior
            direction = "expansion" if delta_pp > 0 else "compression"
            magnitude = abs(delta_pp)

            if magnitude > 10:
                interp = "exceptional — structural improvement in business quality"
            elif magnitude > 5:
                interp = "significant — meaningful shift in unit economics"
            elif magnitude > 2:
                interp = "moderate — worth monitoring for trend confirmation"
            else:
                interp = "marginal — within normal quarterly fluctuation range"

            return (
                f"YoY delta: {prior:.1f}% → {current:.1f}% "
                f"({delta_pp:+.1f} percentage points of {direction}). "
                f"Magnitude: {interp}."
            )
        else:
            if prior != 0:
                pct = ((current - prior) / abs(prior)) * 100
                direction = "growth" if pct > 0 else "decline"

                if abs(pct) > 50:
                    interp = "hyper-growth / severe decline — requires explanation"
                elif abs(pct) > 20:
                    interp = "strong momentum — significantly above or below baseline"
                elif abs(pct) > 10:
                    interp = "healthy trajectory — tracking above typical benchmarks"
                else:
                    interp = "moderate change — within normal operating range"

                return (
                    f"YoY delta: {_fmt(prior)} → {_fmt(current)} "
                    f"({pct:+.1f}% {direction}). "
                    f"Assessment: {interp}."
                )

    return (
        f"YoY analysis requested for: {description}. "
        f"Provide explicit prior and current period values for quantitative output."
    )


# ── Tool 5: check_exec_vs_news ────────────────────────────────────────────────

def check_exec_vs_news(description: str) -> str:
    """
    Detect 3-way tensions between executive voice, current news coverage,
    and actual filing numbers.

    The LLM passes a single description containing all three elements:
        "Exec claims 'strong AI demand across all regions' (Item 7 MD&A).
         News shows hyperscaler capex cuts per Google News.
         Numbers: data center revenue +122% YoY per filing."

    The tool classifies the tension pattern and returns an investment verdict.

    LLM call format:
        Action: check_exec_vs_news | exec claims [X]. News shows [Y]. Numbers show [Z].
    """
    lower = description.lower()

    # ── Signal detection ──────────────────────────────────────────────────────

    exec_positive = any(s in lower for s in [
        "exec claims", "management states", "management says", "ceo said",
        "md&a states", "company claims", "bullish", "strong demand", "record",
        "confident", "optimistic", "we believe", "we expect", "our outlook",
        "guidance raised", "outperform", "accelerat",
    ])
    exec_negative = any(s in lower for s in [
        "exec acknowledges", "management warned", "management flagged",
        "company cautioned", "risk", "headwind", "pressure", "slowdown",
        "uncertainty", "challenging", "difficult environment", "guidance cut",
    ])

    news_negative = any(s in lower for s in [
        "news shows", "news reports", "news:", "headlines show", "press reports",
        "analysts warn", "cut", "delay", "reduce", "slowdown", "concern",
        "miss", "below expectations", "disappoint", "weak demand", "decline",
        "losing share", "regulatory probe", "investigation", "layoff",
        "capex cuts", "budget cuts", "order delays", "inventory",
    ])
    news_positive = any(s in lower for s in [
        "news confirms", "coverage highlights", "analysts bullish",
        "beat", "outperform", "record sales", "strong demand confirmed",
        "new contract", "partnership win", "gaining share",
    ])

    num_positive = any(s in lower for s in [
        "numbers show", "filing numbers", "grew", "increase", "expanded",
        "higher", "beat", "record revenue", "margin expansion", "+",
    ])
    num_negative = any(s in lower for s in [
        "numbers show decline", "fell", "dropped", "missed", "below guidance",
        "contracted", "margin compression", "operating loss", "negative",
        "lower than", "decreased", "deteriorat",
    ])

    numbers      = _extract_numbers(description)
    has_numbers  = len(numbers) >= 1
    num_note     = f" ({len(numbers)} numeric data points referenced)" if has_numbers else ""

    # ── Tension classification (priority order) ───────────────────────────────

    if exec_positive and news_negative and num_negative:
        tag     = "🚨🚨 CRITICAL TENSION"
        verdict = (
            "Executive is publicly optimistic but BOTH the filing numbers AND current "
            "news coverage tell a negative story. Management may be papering over "
            "deteriorating fundamentals with bullish language. This is a strong bear "
            "case signal — flag as a material credibility risk."
        )
    elif exec_positive and news_negative and num_positive:
        tag     = "🚨 HIGH TENSION — FORWARD RISK SIGNAL"
        verdict = (
            "Executive voice and filing numbers both appear positive, but current news "
            "coverage is negative. The filing data may be a lagging indicator — "
            "conditions have deteriorated since the reporting period. The bear case "
            "should highlight that the news environment contradicts management's tone."
        )
    elif exec_positive and news_positive and num_negative:
        tag     = "⚠️  MODERATE TENSION — NARRATIVE DIVERGES FROM DATA"
        verdict = (
            "Both management and the press are bullish, but the actual filing numbers "
            "are negative or disappointing. This suggests narrative-driven sentiment "
            "not yet anchored by results. Emphasize the gap between perception and "
            "filing reality in the bear case."
        )
    elif exec_positive and news_positive and num_positive:
        tag     = "✅ ALL THREE ALIGNED — BULL CASE SUPPORTED"
        verdict = (
            "Executive claims, current news coverage, and filing numbers all tell a "
            "consistent positive story. Strong confirmation for the bull case. "
            "Low credibility risk — management narrative is fully supported."
        )
    elif exec_negative and news_negative and num_negative:
        tag     = "🚨 BEAR CONFIRMED — ALL THREE ALIGNED"
        verdict = (
            "Management acknowledged risks, news coverage is negative, and filing "
            "numbers are weak. High-conviction bear case with three-source confirmation. "
            "No narrative mismatch — the company itself is signaling caution."
        )
    elif news_negative and (exec_positive or num_positive):
        tag     = "⚠️  PARTIAL TENSION — RECENCY RISK"
        verdict = (
            "Current news sentiment is negative while the filing (or executive voice) "
            "presents a positive picture. This is a recency risk: conditions may have "
            "changed since the filing period. Monitor whether next quarter's results "
            "confirm the news narrative or the filing."
        )
    else:
        tag     = "ℹ️  INSUFFICIENT SIGNALS"
        verdict = (
            "The description does not map clearly to a known tension pattern. "
            "For a complete 3-way assessment, include: (1) an explicit executive claim "
            "from the filing, (2) a specific news headline or theme, and (3) a filing number. "
            f"Signals detected — exec_pos:{exec_positive} news_neg:{news_negative} num_pos:{num_positive}."
        )

    return f"{tag}{num_note}: {verdict}"


# ── Tool dispatcher ───────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    "compare_metrics":            compare_metrics,
    "flag_anomaly":               flag_anomaly,
    "check_narrative_vs_numbers": check_narrative_vs_numbers,
    "get_yoy_delta":              get_yoy_delta,
    "check_exec_vs_news":         check_exec_vs_news,
}


def execute_tool(action_str: str) -> str:
    """
    Parse an action string of the form:
        <tool_name> | <arguments>
    and dispatch to the correct tool function.

    Returns the tool's string output, or an error message if parsing fails.
    """
    action_str = action_str.strip()

    # Split on pipe separator
    parts = action_str.split("|", 1)
    tool_name = parts[0].strip().lower().replace(" ", "_")
    args = parts[1].strip() if len(parts) > 1 else action_str

    # Also handle formats like: compare_metrics(arg1, arg2)
    if "(" in tool_name:
        match = re.match(r"(\w+)\((.*)\)", tool_name, re.DOTALL)
        if match:
            tool_name = match.group(1).strip()
            args = match.group(2).strip()

    # Fuzzy match tool names
    for registered_name in TOOL_REGISTRY:
        if registered_name in tool_name or tool_name in registered_name:
            tool_fn = TOOL_REGISTRY[registered_name]
            try:
                return tool_fn(args)
            except Exception as e:
                return f"Tool error ({registered_name}): {e}"

    # Unknown tool — return a graceful message
    return (
        f"Tool '{tool_name}' not found. Available tools: "
        + ", ".join(TOOL_REGISTRY.keys())
    )
