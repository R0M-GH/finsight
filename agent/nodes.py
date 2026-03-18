"""
FinSight Agent Nodes
====================
Each function here is a node in the LangGraph pipeline. Nodes:
  - Receive the full AgentState
  - Do their work (call LLM, fetch data, execute tools, etc.)
  - Return a dict with ONLY the keys they want to update in state

Node execution order:
  planner → retriever → extractor → reactor (loop) → thesis

The reactor node is special: it's called repeatedly in a loop
(up to MAX_ITERATIONS times) via a conditional edge in the graph.
"""

import os
import json
import re
import time
from typing import Optional

from openai import OpenAI
from dotenv import load_dotenv

from agent.state import AgentState
from agent.prompts import (
    SCANNER_SYSTEM, SCANNER_USER,
    PLANNER_SYSTEM, PLANNER_USER,
    EXTRACTOR_SYSTEM, EXTRACTOR_USER,
    REACTOR_SYSTEM, REACTOR_USER,
    REACTOR_DONE_INSTRUCTION, REACTOR_CONTINUE_INSTRUCTION,
    THESIS_SYSTEM, THESIS_USER,
    NEWS_CONTEXT_UNAVAILABLE_MSG,
)
from agent.tools import execute_tool
from utils.edgar import fetch_filing_for_ticker, fetch_xbrl_metrics
from utils.news import fetch_news_context
from utils.parser import get_filing_context, extract_key_sections, clean_filing_text

load_dotenv()

# ── Safe format helper ────────────────────────────────────────────────────────

# SEC filings and LLM outputs can contain { } characters which would break
# Python's str.format(). This helper escapes them in user-provided values.
_LB = "\x01LBRACE\x01"
_RB = "\x01RBRACE\x01"


def _safe_format(template: str, **kwargs) -> str:
    """
    Like str.format() but safe when kwargs values may contain { or }.
    Braces in values are temporarily replaced with unique placeholders,
    format() is called on the template, then they're restored.
    """
    safe_kwargs = {
        k: v.replace("{", _LB).replace("}", _RB) if isinstance(v, str) else v
        for k, v in kwargs.items()
    }
    result = template.format(**safe_kwargs)
    return result.replace(_LB, "{").replace(_RB, "}")


# ── LLM Configuration ─────────────────────────────────────────────────────────

MAX_ITERATIONS = 5
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096"))

# Model IDs as specified by the NVIDIA GTC 2026 hackathon page:
#   OpenRouter Super:  nvidia/llama-3.3-nemotron-super-49b-v1.5
#   OpenRouter Nano:   nvidia/nvidia-nemotron-nano-9b-v2        (cheaper, faster)
#   OpenRouter NEW:    nvidia/nemotron-super-120b-a12b          (newest, best)
#   NVIDIA direct:     nvidia/llama-3.3-nemotron-super-49b-v1.5 (same model, /think mode)
_OPENROUTER_DEFAULT = "nvidia/llama-3.3-nemotron-super-49b-v1.5"
_NVIDIA_DIRECT_DEFAULT = "nvidia/llama-3.3-nemotron-super-49b-v1.5"


def _get_provider() -> tuple:
    """
    Auto-detect which API provider to use from environment variables.

    Priority:
      1. NVIDIA_API_KEY (nvapi-...) → integrate.api.nvidia.com, /think mode ON
      2. OPENROUTER_API_KEY (sk-or-...) → openrouter.ai, /think mode OFF

    Returns (client, model_name, think_mode_enabled).
    """
    nvidia_key = os.getenv("NVIDIA_API_KEY", "")
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "")
    model_override = os.getenv("NEMOTRON_MODEL", "")

    # NVIDIA direct — supports /think extended reasoning + streaming
    if nvidia_key and nvidia_key.startswith("nvapi-"):
        model = model_override or _NVIDIA_DIRECT_DEFAULT
        client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=nvidia_key,
            timeout=180.0,
        )
        print(f"[LLM] Provider: NVIDIA direct | Model: {model} | /think: ON")
        return client, model, True

    # OpenRouter — hackathon voucher access, streaming works, /think not needed
    if openrouter_key and len(openrouter_key) > 10:
        model = model_override or _OPENROUTER_DEFAULT
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=openrouter_key,
            timeout=180.0,
        )
        print(f"[LLM] Provider: OpenRouter | Model: {model} | /think: OFF")
        return client, model, False

    raise ValueError(
        "No API key found. Add one of these to your .env file:\n"
        "  OPENROUTER_API_KEY=sk-or-...  (from openrouter.ai — hackathon voucher)\n"
        "  NVIDIA_API_KEY=nvapi-...       (from build.nvidia.com)"
    )


def _strip_thinking(content: str) -> tuple:
    """
    Nemotron Super with /think outputs:
        <think>[internal reasoning]</think>
        [actual response]

    Returns (thinking_text, response_text).
    If no <think> block is found, returns ("", full_content).
    """
    match = re.search(r"<think>(.*?)</think>\s*", content, re.DOTALL)
    if match:
        thinking = match.group(1).strip()
        response = content[match.end():].strip()
        return thinking, response
    return "", content.strip()


def _call_llm(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = MAX_TOKENS,
    temperature: float = 0.6,
    return_thinking: bool = False,
) -> str:
    """
    Call Nemotron via NVIDIA direct or OpenRouter — auto-detected from .env.

    NVIDIA direct path:
      - Prepends /think to system message for extended CoT reasoning
      - Uses streaming (as in the NVIDIA reference implementation)
      - Strips <think>...</think> block; surfaces it in UI if return_thinking=True

    OpenRouter path:
      - Standard (non-streaming) call, no /think prefix
      - Works with hackathon voucher keys out of the box
    """
    client, model, think_mode = _get_provider()

    # /think mode: prepend to system message to activate Nemotron's CoT
    full_system = f"/think\n\n{system_prompt}" if think_mode else system_prompt

    try:
        if think_mode:
            # NVIDIA direct: use streaming as in the reference implementation
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": full_system},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=temperature,
                top_p=0.95,
                max_tokens=max_tokens,
                frequency_penalty=0,
                presence_penalty=0,
                stream=True,
            )
            content = ""
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta is not None:
                    content += delta
        else:
            # OpenRouter: use streaming to collect content tokens.
            # Both 49b and 120b on OpenRouter use internal reasoning tokens that
            # run first — if max_tokens is too small, reasoning consumes everything.
            # Enforce a minimum so there's always budget left for actual content.
            effective_max = max(max_tokens, 512)
            stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": full_system},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=effective_max,
                extra_headers={
                    "HTTP-Referer": "https://finsight-demo.ai",
                    "X-Title": "FinSight - Financial Document Analyst",
                },
                stream=True,
            )
            content = ""
            reasoning_content = ""
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content is not None:
                    content += delta.content
                # OpenRouter reasoning models stream thinking in model_extra.reasoning
                if delta.model_extra:
                    r = delta.model_extra.get("reasoning", "")
                    if r:
                        reasoning_content += r
            # If the model spent all tokens reasoning and output nothing to content,
            # use the reasoning text — it typically contains the full structured response
            if not content.strip() and reasoning_content.strip():
                content = reasoning_content

        thinking, response_text = _strip_thinking(content)

        if thinking:
            print(f"[LLM] /think: {len(thinking)} chars | response: {len(response_text)} chars")
        else:
            print(f"[LLM] Response: {len(content)} chars")

        if return_thinking:
            return thinking, response_text
        return response_text

    except Exception as e:
        raise RuntimeError(f"LLM call failed ({model}): {e}") from e


# ── Helper: company context hints ─────────────────────────────────────────────

COMPANY_CONTEXT = {
    "NVDA": (
        "NVIDIA Corporation — leading GPU/accelerated computing company. "
        "FY2024 saw explosive 122% revenue growth driven by AI data center demand. "
        "Key tension: Can this hyper-growth sustain? Customer concentration (hyperscalers). "
        "Blackwell GPU transition. Gaming recovery. Margins at record highs."
    ),
    "AAPL": (
        "Apple Inc. — consumer electronics + services ecosystem. "
        "Revenue growth near-flat in FY2024 (+2%). Services growing fast (+13%) "
        "while hardware lags. Key tension: Services margin expansion vs hardware saturation. "
        "China revenue risk. Antitrust pressure on App Store. AI positioning (Apple Intelligence)."
    ),
    "META": (
        "Meta Platforms — social media (Facebook, Instagram, WhatsApp) + Reality Labs. "
        "FY2024: Revenue +22%, Net Income nearly doubled. 'Year of Efficiency' narrative "
        "vs explosive capex for AI/Metaverse. Key tension: $17.7B Reality Labs losses "
        "with no monetization timeline. AI ad tech gains vs long-term metaverse bet."
    ),
    "MSFT": (
        "Microsoft Corporation — cloud (Azure), productivity (Office 365), gaming (Xbox/Activision). "
        "FY2024: Revenue +16%, Azure growing ~29%. Key tension: Activision integration costs, "
        "AI Copilot monetization timeline, OpenAI partnership risks and rewards."
    ),
}


def _get_company_context(ticker: str) -> str:
    return COMPANY_CONTEXT.get(ticker.upper(), f"{ticker} — technology company")


# ── Node 1: Retriever ─────────────────────────────────────────────────────────
# (moved to be first in the pipeline — scanner needs the filing before planner)

def retriever_node(state: AgentState) -> dict:
    """
    RETRIEVER NODE (now runs first)
    ================================
    Fetches the most recent 10-K or 10-Q from SEC EDGAR.
    Falls back to preloaded .txt files if EDGAR is unavailable.
    Stores the CIK for downstream XBRL fetching.
    """
    ticker = state["ticker"].upper()
    print(f"\n[Retriever] Fetching SEC filing for {ticker}...")

    result = fetch_filing_for_ticker(ticker)

    if result.get("error"):
        print(f"[Retriever] ERROR: {result['error']}")
        return {
            "filing_text": f"ERROR: {result['error']}",
            "company_name": ticker,
            "filing_type": "unknown",
            "filing_period": "unknown",
            "data_source": "none",
            "cik": "",
            "error": result["error"],
        }

    text = result["text"]
    company_name = result.get("company_name", ticker)
    filing_type = result.get("filing_type", "10-K")
    period = result.get("period", "FY2024")
    source = result.get("source", "unknown")
    cik = result.get("cik", "")

    print(
        f"[Retriever] Got {filing_type} for {company_name} "
        f"(period: {period}, source: {source}, {len(text):,} chars)"
    )

    return {
        "filing_text": text,
        "company_name": company_name,
        "filing_type": filing_type,
        "filing_period": period,
        "data_source": source,
        "cik": cik,
    }


# ── Node 2: Scanner ───────────────────────────────────────────────────────────

def scanner_node(state: AgentState) -> dict:
    """
    SCANNER NODE — fast skim before the planner
    =============================================
    Reads the first ~4,000 chars of the cleaned filing to extract the headline
    story: key numbers, main narrative, notable risks.

    This gives the planner real grounding in the actual filing before it creates
    its investigation plan — preventing generic, filing-blind analysis.
    """
    ticker = state["ticker"]
    filing_text = state.get("filing_text", "")
    filing_type = state.get("filing_type", "10-K")

    if not filing_text or filing_text.startswith("ERROR:"):
        return {"filing_summary": ""}

    print(f"\n[Scanner] Quick-reading filing for {ticker}...")

    from utils.parser import clean_filing_text, extract_key_sections
    cleaned = clean_filing_text(filing_text)
    # Use extract_key_sections to skip EDGAR header / XBRL metadata at the top
    # and land in the business overview / MD&A where readable content lives
    excerpt = extract_key_sections(cleaned, max_chars=4000)

    user_prompt = _safe_format(
        SCANNER_USER,
        ticker=ticker,
        filing_type=filing_type,
        filing_excerpt=excerpt,
    )

    summary = _call_llm(
        system_prompt=SCANNER_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=2048,  # reasoning model needs headroom before actual content
        temperature=0.3,
    )

    # Keep only the first 5 sentences — prevents raw reasoning leaking into state
    sentences = [s.strip() for s in summary.split(".") if s.strip()]
    clean_summary = ". ".join(sentences[:5]) + ("." if sentences else "")
    print(f"[Scanner] Summary: {clean_summary[:120]}...")
    return {"filing_summary": clean_summary}


# ── Node 3: Planner ───────────────────────────────────────────────────────────

def planner_node(state: AgentState) -> dict:
    """
    PLANNER NODE (now runs after retriever + scanner)
    ==================================================
    Nemotron creates a targeted investigation plan using:
    - Company sector context (hardcoded hints for known tickers)
    - The scanner's headline summary from the actual filing

    This means the plan is grounded in what's actually in the filing,
    not just generic sector knowledge.
    """
    ticker = state["ticker"].upper()
    context = _get_company_context(ticker)
    filing_summary = state.get("filing_summary", "Not yet scanned.")

    print(f"\n{'='*60}")
    print(f"[Planner] Creating investigation plan for {ticker}...")
    print(f"{'='*60}")

    user_prompt = _safe_format(
        PLANNER_USER,
        ticker=ticker,
        context=context,
        filing_summary=filing_summary,
    )

    plan = _call_llm(
        system_prompt=PLANNER_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=2048,
    )

    print(f"[Planner] Investigation plan created ({len(plan)} chars).")

    return {"investigation_plan": plan}


# ── Node 4: Extractor ─────────────────────────────────────────────────────────

def extractor_node(state: AgentState) -> dict:
    """
    EXTRACTOR NODE
    ==============
    Two-stage extraction:

    Stage 1 — XBRL (deterministic, zero LLM tokens):
      Fetches exact financial numbers from EDGAR's structured XBRL API.
      Revenue, margins, cash flow, etc. — always accurate if CIK is available.

    Stage 2 — LLM (for text fields only):
      Extracts forward guidance, risk factors, management claims from filing text.
      Much cheaper now because numeric fields are already populated.

    Result: accurate numbers + AI-extracted qualitative insights.
    """
    ticker = state["ticker"]
    filing_text = state["filing_text"]
    cik = state.get("cik", "")

    if not filing_text or filing_text.startswith("ERROR:"):
        print(f"[Extractor] No valid filing text to extract from.")
        return {"extracted_metrics": {}, "error": "No filing text available"}

    print(f"\n[Extractor] Extracting financial metrics from {ticker} filing...")

    # ── Stage 1: XBRL structured data ────────────────────────────────────────
    xbrl_metrics = {}
    if cik:
        print(f"[Extractor] Fetching XBRL data for CIK {cik}...")
        xbrl_metrics = fetch_xbrl_metrics(cik) or {}

    # ── Stage 2: LLM extraction for text fields ───────────────────────────────
    filing_excerpt = get_filing_context(filing_text, extractor_max_chars=20000)
    user_prompt = _safe_format(EXTRACTOR_USER, filing_excerpt=filing_excerpt)

    raw_response = _call_llm(
        system_prompt=EXTRACTOR_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=8192,
        temperature=0.1,
    )

    llm_metrics = _parse_json_response(raw_response)

    # ── Merge: XBRL numbers take precedence over LLM-extracted numbers ────────
    merged = {**llm_metrics, **xbrl_metrics}

    # Always populate identity fields
    if not merged.get("company_name"):
        merged["company_name"] = state.get("company_name", ticker)
    if not merged.get("filing_type"):
        merged["filing_type"] = state.get("filing_type", "10-K")
    if not merged.get("period"):
        merged["period"] = state.get("filing_period", "FY2024")

    # Preserve text fields from LLM if XBRL doesn't have them
    for text_key in ("forward_guidance", "key_risk_factors",
                     "management_bullish_claims", "notable_items"):
        if not merged.get(text_key) and llm_metrics.get(text_key):
            merged[text_key] = llm_metrics[text_key]

    print(f"[Extractor] Final metrics: {len(xbrl_metrics)} from XBRL, "
          f"{len(llm_metrics)} from LLM → {len(merged)} total fields.")

    return {"extracted_metrics": merged}


def _parse_json_response(raw: str) -> dict:
    """
    Parse a JSON response from the LLM, handling common formatting issues:
    - Markdown code fences (```json ... ```)
    - Leading/trailing whitespace
    - Truncated JSON (partial object)
    """
    # Strip markdown fences
    raw = re.sub(r"```json\s*", "", raw)
    raw = re.sub(r"```\s*", "", raw)
    raw = raw.strip()

    # Try direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try to find JSON object within the string
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Return empty dict with raw response for debugging
    print(f"[Extractor] JSON parse failed. Raw response:\n{raw[:200]}...")
    return {"raw_response": raw[:500], "parse_error": True}


# ── Node 4b: News (runs after extractor, before reactor) ─────────────────────

def news_node(state: AgentState) -> dict:
    """
    NEWS NODE
    =========
    Fetches recent headlines for the ticker from Yahoo Finance RSS and Google
    News RSS (no API key required). Runs after extractor so the reactor loop
    has both structured metrics AND current market narrative when it begins.

    Also queries Google News for macro themes found in the filing_summary
    (e.g., "AI data center demand", "China revenue risk") so the reactor can
    surface 3-way tensions between executive claims, live news, and filing data.

    Graceful degradation: returns {"news_context": ""} on any failure — the
    pipeline continues and the reactor simply notes no news is available.
    """
    ticker         = state["ticker"]
    company_name   = state.get("company_name", ticker)
    filing_summary = state.get("filing_summary", "")

    print(f"\n[News] Fetching news context for {ticker}...")

    try:
        news_context = fetch_news_context(
            ticker=ticker,
            company_name=company_name,
            filing_summary=filing_summary,
        )
    except Exception as e:
        print(f"[News] Fetch failed entirely: {e}. Continuing without news.")
        news_context = ""

    return {"news_context": news_context}


# ── Node 4c (was 4): Reactor (ReAct Loop) ─────────────────────────────────────

def reactor_node(state: AgentState) -> dict:
    """
    REACTOR NODE — THE HEART OF FINSIGHT
    =====================================
    Implements the ReAct (Reason-Act-Observe) loop.

    Each invocation:
    1. Builds context from current state (plan, metrics, previous steps)
    2. Calls Nemotron with the ReAct prompt
    3. Parses the response for Thought / Action / Observation / Decision
    4. Executes the specified tool
    5. Appends the complete step to reasoning_steps
    6. Returns updated state

    The conditional edge in the graph calls this node repeatedly
    until Decision: DONE or max iterations reached.

    This loop is the primary thing judges see — make it good.
    """
    ticker = state["ticker"]
    iteration = state["iteration_count"] + 1

    print(f"\n[Reactor] ── Iteration {iteration}/{MAX_ITERATIONS} ──")

    # ── Build context ─────────────────────────────────────────────────────────

    # Use a rotating window of the filing — different sections each iteration
    filing_text = state["filing_text"]
    total_len = len(filing_text)
    # Each iteration looks at a different 4K window of the filing
    window_size = 4000
    window_start = min(
        (iteration - 1) * (total_len // MAX_ITERATIONS),
        max(0, total_len - window_size)
    )
    filing_excerpt = clean_filing_text(
        filing_text[window_start:window_start + window_size]
    )

    # Format previous steps (last 3 only to avoid context bloat)
    prev_steps = state["reasoning_steps"]
    prev_steps_str = (
        "\n\n".join(f"[Step {i+1}]\n{step}" for i, step in enumerate(prev_steps[-3:]))
        if prev_steps
        else "No previous steps — this is the first iteration."
    )

    # Format extracted metrics as readable text
    metrics = state["extracted_metrics"]
    metrics_str = _format_metrics(metrics)

    # Format flags raised so far
    flags = state["flags"]
    flags_str = (
        "\n".join(f"• {f}" for f in flags)
        if flags
        else "No flags raised yet."
    )

    # Choose done instruction
    done_instruction = (
        REACTOR_DONE_INSTRUCTION
        if iteration >= MAX_ITERATIONS
        else REACTOR_CONTINUE_INSTRUCTION
    )

    # News context (fetched by news_node, empty string if unavailable)
    news_ctx         = state.get("news_context", "")
    news_context_str = news_ctx.strip() if news_ctx.strip() else NEWS_CONTEXT_UNAVAILABLE_MSG

    user_prompt = _safe_format(
        REACTOR_USER,
        ticker=ticker,
        iteration_count=iteration,
        max_iterations=MAX_ITERATIONS,
        investigation_plan=state["investigation_plan"],
        extracted_metrics_str=metrics_str,
        previous_steps_str=prev_steps_str,
        flags_str=flags_str,
        news_context_str=news_context_str,
        filing_excerpt=filing_excerpt,
        done_instruction=done_instruction,
    )

    # ── Call Nemotron ─────────────────────────────────────────────────────────

    llm_result = _call_llm(
        system_prompt=REACTOR_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=4096,
        return_thinking=True,  # expose Nemotron's deep reasoning in the UI
    )
    # _call_llm returns (thinking, response) when return_thinking=True
    nemotron_thinking, raw_response = llm_result if isinstance(llm_result, tuple) else ("", llm_result)

    print(f"[Reactor] Got response ({len(raw_response)} chars).")

    # ── Parse ReAct components ────────────────────────────────────────────────

    thought = _extract_react_section(raw_response, "Thought")
    action_str = _extract_react_section(raw_response, "Action")
    observation = _extract_react_section(raw_response, "Observation")
    decision = _extract_decision(raw_response, iteration)

    # ── Execute tool ──────────────────────────────────────────────────────────

    tool_result = ""
    if action_str:
        print(f"[Reactor] Executing tool: {action_str[:80]}...")
        tool_result = execute_tool(action_str)
        print(f"[Reactor] Tool result: {tool_result[:120]}...")

        # If the LLM didn't write an Observation, use the tool result
        if not observation and tool_result:
            observation = tool_result
        elif tool_result and tool_result not in observation:
            # Augment the observation with computed tool output
            observation = f"{observation}\n[Tool output: {tool_result}]"

    # ── Build formatted reasoning step ───────────────────────────────────────
    # Include Nemotron's <think> block so judges can see the deep reasoning.
    # The thinking is prefixed with a marker so the UI can render it distinctly.
    thinking_prefix = (
        f"NEMOTRON_THINKING_START\n{nemotron_thinking}\nNEMOTRON_THINKING_END\n"
        if nemotron_thinking else ""
    )
    step = thinking_prefix + _format_reasoning_step(
        iteration, thought, action_str, observation, decision
    )
    print(f"[Reactor] Step {iteration} complete. Decision: {decision}")

    # ── Extract flags from tool calls ────────────────────────────────────────
    # Capture flag_anomaly findings AND check_exec_vs_news tension verdicts

    new_flags = list(state["flags"])
    if action_str and tool_result:
        tool_lower = action_str.lower()
        if "flag_anomaly" in tool_lower:
            finding_match = re.search(r"flag_anomaly\s*\|?\s*(.+)", action_str, re.IGNORECASE)
            if finding_match:
                new_flags.append(finding_match.group(1).strip() + f" [{tool_result}]")
            else:
                new_flags.append(tool_result)
        elif "check_exec_vs_news" in tool_lower:
            # Surface tension verdicts as flags so the UI always shows signals
            _tension_tags = ["🚨🚨", "🚨 HIGH", "🚨 BEAR", "⚠️", "✅"]
            if any(t in tool_result for t in _tension_tags):
                verdict_line = tool_result.split(":")[0].strip()
                arg = action_str.split("|", 1)[-1].strip()[:90] if "|" in action_str else ""
                new_flags.append(f"{verdict_line}" + (f" — {arg}…" if arg else ""))

    return {
        "reasoning_steps": state["reasoning_steps"] + [step],
        "flags": new_flags,
        "iteration_count": iteration,
    }


def _extract_react_section(text: str, label: str) -> str:
    """
    Extract a labeled section from a ReAct-formatted response.
    Handles variations like "Thought:", "THOUGHT:", "**Thought:**", etc.
    Also strips leading ** and backtick artifacts the model sometimes emits.
    """
    pattern = re.compile(
        rf"(?:^|\n)\s*\*{{0,2}}{label}\*{{0,2}}:\s*(.*?)(?=\n\s*\*{{0,2}}(?:Thought|Action|Observation|Decision)\*{{0,2}}:|\Z)",
        re.IGNORECASE | re.DOTALL
    )
    match = pattern.search(text)
    if match:
        result = match.group(1).strip()
        # Strip leading AND trailing backticks/asterisks the model leaks through
        result = re.sub(r"^[\*`\s]+|[\*`\s]+$", "", result).strip()
        return result

    # Fallback: split by newlines and find the label
    for line in text.split("\n"):
        if re.match(rf"^\s*{label}\s*:", line, re.IGNORECASE):
            result = line.split(":", 1)[1].strip()
            result = re.sub(r"^[\*`\s]+|[\*`\s]+$", "", result).strip()
            return result

    return ""


def _extract_decision(text: str, iteration: int) -> str:
    """
    Extract the CONTINUE/DONE decision from the response.
    Defaults to DONE on the final iteration regardless of LLM output.
    """
    if iteration >= MAX_ITERATIONS:
        return "DONE"

    # Look for explicit decision
    match = re.search(
        r"Decision\s*:\s*(DONE|CONTINUE)",
        text,
        re.IGNORECASE
    )
    if match:
        return match.group(1).upper()

    # Infer from language
    text_lower = text.lower()
    if any(phrase in text_lower for phrase in [
        "sufficient evidence", "enough to write", "ready to synthesize",
        "complete investigation", "decision: done"
    ]):
        return "DONE"

    return "CONTINUE"


def _format_reasoning_step(
    iteration: int,
    thought: str,
    action: str,
    observation: str,
    decision: str,
) -> str:
    """Format a single ReAct step for human-readable display in the UI."""
    decision_icon = "✅ DONE" if decision == "DONE" else "➡️  CONTINUE"

    parts = [f"**Step {iteration}**"]
    if thought:
        parts.append(f"\n🤔 **Thought:** {thought}")
    if action:
        parts.append(f"\n🔧 **Action:** `{action}`")
    if observation:
        parts.append(f"\n📊 **Observation:** {observation}")
    parts.append(f"\n{decision_icon}")

    return "\n".join(parts)


def _format_metrics(metrics: dict) -> str:
    """Format extracted metrics dict as readable text for LLM context."""
    if not metrics:
        return "No metrics extracted yet."

    lines = []
    for key, value in metrics.items():
        if key in ("raw_response", "parse_error"):
            continue
        if isinstance(value, dict):
            current = value.get("current")
            prior = value.get("prior")
            unit = value.get("unit", "")
            if current is not None or prior is not None:
                lines.append(f"  {key}: current={current} {unit}, prior={prior} {unit}")
        elif isinstance(value, list):
            if value:
                lines.append(f"  {key}:")
                for item in value[:3]:  # Limit to 3 items
                    lines.append(f"    • {item}")
        elif value is not None:
            lines.append(f"  {key}: {value}")

    return "\n".join(lines) if lines else "Metrics extracted but unparseable."


# ── Node 5: Thesis ────────────────────────────────────────────────────────────

def thesis_node(state: AgentState) -> dict:
    """
    THESIS NODE
    ===========
    Nemotron synthesizes all investigation findings into a structured
    bull/bear investment thesis.

    This is the final output — a professional-grade research note that
    cites specific filing sections for every claim.
    """
    ticker = state["ticker"]
    company_name = state.get("company_name", ticker)
    filing_type = state.get("filing_type", "10-K")
    period = state.get("filing_period", "FY2024")

    print(f"\n[Thesis] Generating investment thesis for {ticker}...")

    # Format all collected evidence
    metrics_str = _format_metrics(state["extracted_metrics"])
    flags_str = (
        "\n".join(f"• {f}" for f in state["flags"])
        if state["flags"]
        else "No specific flags raised."
    )
    steps_str = "\n\n".join(
        f"[Step {i+1}]\n{step}"
        for i, step in enumerate(state["reasoning_steps"])
    )

    user_prompt = _safe_format(
        THESIS_USER,
        ticker=ticker,
        company_name=company_name,
        filing_type=filing_type,
        period=period,
        investigation_plan=state["investigation_plan"],
        extracted_metrics_str=metrics_str,
        flags_str=flags_str,
        reasoning_steps_str=steps_str,
    )

    thesis = _call_llm(
        system_prompt=THESIS_SYSTEM,
        user_prompt=user_prompt,
        max_tokens=3000,
    )

    print(f"[Thesis] Generated thesis ({len(thesis)} chars).")

    return {"thesis": thesis}


# ── Conditional Edge Logic ────────────────────────────────────────────────────

def retriever_ok(state: AgentState) -> str:
    """
    Conditional edge after retriever_node.
    If the filing could not be retrieved, stop the pipeline immediately
    rather than letting downstream nodes hallucinate on empty text.
    """
    if state.get("error") or not state.get("filing_text", "").strip():
        print(f"[Graph] Retriever failed — stopping pipeline: {state.get('error')}")
        return "error"
    return "ok"


def should_continue(state: AgentState) -> str:
    """
    LangGraph conditional edge function for the reactor loop.

    Returns:
        "continue" → route back to reactor_node for another iteration
        "done"     → route to thesis_node to generate the final thesis

    Logic:
    1. Hard stop at MAX_ITERATIONS (safety guardrail)
    2. Check if the last reasoning step contains Decision: DONE
    3. Otherwise, continue
    """
    iteration = state.get("iteration_count", 0)

    # Hard limit
    if iteration >= MAX_ITERATIONS:
        print(f"[Graph] Max iterations ({MAX_ITERATIONS}) reached → routing to thesis")
        return "done"

    # Check last step for explicit DONE signal
    steps = state.get("reasoning_steps", [])
    if steps:
        last_step = steps[-1]
        if "DONE" in last_step and ("✅" in last_step or "Decision" in last_step):
            print(f"[Graph] Agent decided DONE after {iteration} iterations → routing to thesis")
            return "done"

    print(f"[Graph] Iteration {iteration} complete → continuing reactor loop")
    return "continue"
