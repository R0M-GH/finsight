# FinSight — Autonomous Financial Document Analyst Agent

> **NVIDIA GTC 2026 · Agents for Impact Hackathon**
> Built with NVIDIA Nemotron Super 49B · LangGraph · SEC EDGAR

FinSight is an **autonomous AI agent** that takes a stock ticker as input, retrieves the company's latest SEC filing, and runs a multi-step ReAct reasoning loop to produce a structured bull/bear investment thesis — without any additional user input.

This is not a chatbot. It is a fully autonomous agentic workflow.

---

## Quick Start

```bash
# 1. Clone and enter the project
cd finsight

# 2. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure your API key
cp .env.example .env
# Edit .env — set NVIDIA_API_KEY=nvapi-...
# Get your key at https://build.nvidia.com

# 4. Run the app
streamlit run main.py
```

Then open http://localhost:8501, enter `NVDA` (or `AAPL` / `META`), and click Analyze.

---

## Agent Pipeline

```
Ticker Input
     │
     ▼
┌─────────┐   Nemotron reasons about what matters for this company
│ Planner │   and sector — creates a buy-side investigation plan
└────┬────┘
     │
     ▼
┌──────────┐   Fetches latest 10-K / 10-Q from SEC EDGAR
│ Retriever│   Falls back to preloaded files if EDGAR is slow
└────┬─────┘
     │
     ▼
┌──────────┐   Nemotron extracts structured financial metrics:
│ Extractor│   revenue, margins, guidance, risks → JSON
└────┬─────┘
     │
     ▼ ◄──────────────────────────┐
┌─────────┐                       │ (loop, max 5 iterations)
│ Reactor │   ReAct: Thought →    │
│  Loop   │   Action (tool) →     │
│         │   Observation → decide│
└────┬────┘   CONTINUE or DONE ──►┘
     │ DONE
     ▼
┌─────────┐   Bull/Bear thesis with cited evidence
│  Thesis │   from specific filing sections
└─────────┘
```

### Agent Tools (called autonomously in the reactor loop)

| Tool | What it does |
|------|--------------|
| `compare_metrics` | Quantitative comparison of two financial figures with magnitude interpretation |
| `flag_anomaly` | Records a red flag or positive signal for the thesis |
| `check_narrative_vs_numbers` | Detects tension between management claims and actual data |
| `get_yoy_delta` | Computes and interprets year-over-year change |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | **NVIDIA Nemotron Super 49B** via `integrate.api.nvidia.com` |
| Agent Framework | **LangGraph** (StateGraph with conditional edges) |
| Data Source | **SEC EDGAR** public API + preloaded fallback files |
| UI | **Streamlit** |
| LLM Client | **OpenAI Python SDK** (OpenRouter-compatible) |

---

## Project Structure

```
finsight/
├── main.py                  # Streamlit UI entry point
├── requirements.txt
├── .env.example
├── agent/
│   ├── state.py             # AgentState TypedDict — shared state across all nodes
│   ├── graph.py             # LangGraph graph definition (nodes + edges)
│   ├── nodes.py             # All node functions + should_continue routing
│   ├── tools.py             # 4 analyst tools (compare, flag, narrative check, yoy)
│   └── prompts.py           # All system + user prompts for each node
├── utils/
│   ├── edgar.py             # SEC EDGAR API client with fallback logic
│   └── parser.py            # Filing text chunking and section extraction
└── data/
    ├── nvda_10k_2024.txt    # NVIDIA FY2024 10-K (preloaded fallback)
    ├── aapl_10k_2024.txt    # Apple FY2024 10-K (preloaded fallback)
    ├── meta_10k_2024.txt    # Meta FY2024 10-K (preloaded fallback)
    └── msft_10k_2024.txt    # Microsoft FY2024 10-K (preloaded fallback)
```

---

## Environment Variables

```bash
# Required
NVIDIA_API_KEY=nvapi-your_key_here

# Optional
NEMOTRON_MODEL=nvidia/llama-3.3-nemotron-super-49b-v1.5   # default
FORCE_FALLBACK=false     # set to "true" to skip EDGAR (demo mode)
MAX_TOKENS=4096          # /think mode needs headroom for reasoning tokens
```

Get your NVIDIA API key at [build.nvidia.com](https://build.nvidia.com).

**How /think mode works:** The system message starts with `/think`, which activates Nemotron Super's extended chain-of-thought reasoning. The model outputs a `<think>...</think>` block (internal reasoning) followed by the actual response. FinSight strips the thinking from functional responses but surfaces it in the UI's "Nemotron Deep Reasoning" expanders so judges can see every reasoning step.

---

## Demo Companies

These tickers have preloaded fallback files and are tuned for compelling demos:

| Ticker | Story | Key Tension |
|--------|-------|-------------|
| **NVDA** | AI-driven 122% revenue explosion | Sustainability of hyper-growth + customer concentration |
| **AAPL** | Services vs hardware | Management says "growth story" — numbers show +2% total revenue |
| **META** | "Year of Efficiency" narrative | $37.7B capex + $17.7B Reality Labs losses tell a different story |

---

## How to Present This (3-Minute Pitch Guide)

### Opening Line
> "Every analyst on Wall Street reads the same 10-K. FinSight reads it like a short-seller and a bull at the same time — autonomously, in under 2 minutes, powered by Nemotron's reasoning capabilities."

### Narrating the Agent Loop Live

As the Reactor steps appear on screen:
1. Point to the **Thought** — "This is Nemotron reasoning about what to investigate next, based on its own investigation plan"
2. Point to the **Action** — "It's calling a tool — not because we told it to, but because its own reasoning decided this was the right next step"
3. Point to the **Observation** — "The tool returns a computed result, which Nemotron then reasons over to decide whether to continue or synthesize"
4. When **Decision: DONE** appears — "Nemotron decided it has enough evidence. We never prompted it again after the ticker."

### Why Nemotron Super, Not GPT-4?
> "Nemotron Super is purpose-built for multi-step structured reasoning. Its strength isn't just generating text — it's maintaining a coherent investigation across 5 iterative steps, calling tools in the right order, and synthesizing contradictory evidence into a confident verdict. That's exactly what financial analysis requires."

### The Impact Angle
> "Every hedge fund employs analysts at $200K-$500K/year to do exactly what FinSight does. FinSight democratizes institutional-grade financial analysis for retail investors, small fund managers, and financial journalists who can't afford a research desk. The barrier to entry for sophisticated investment analysis just dropped to zero."

### Technical Depth Points
- **Why LangGraph?** — "The conditional edge is what makes this truly agentic. The reactor loops until the agent itself decides it has enough evidence. There's no fixed script."
- **Why EDGAR over a financial data API?** — "Real analyst work starts with the primary source. EDGAR filings contain everything — the narrative, the numbers, the risks — in context. APIs give you tables; we give Nemotron the full document."
- **Why citations matter?** — "Every claim in the thesis cites a specific filing section. This is how you prevent hallucination in high-stakes domains: force the model to show its work."

---

## Architecture Decisions

### Why LangGraph Instead of a Simple LLM Loop?

LangGraph's StateGraph gives us:
1. **Persistent state** — every node reads and writes to a shared `AgentState`
2. **Conditional routing** — the `should_continue()` function decides whether to loop or exit
3. **Streaming** — we can stream node-by-node updates to the Streamlit UI
4. **Guardrails** — the `recursion_limit` prevents infinite loops

A simple `while loop` couldn't give us the same streaming, observability, or composability.

### Why OpenRouter for Nemotron Access?

OpenRouter provides unified API access to NVIDIA's Nemotron models with:
- Standard OpenAI-compatible API (drop-in with the `openai` Python SDK)
- Automatic fallback routing
- Usage tracking and cost management
- No separate NVIDIA API account required during hackathon

### Why Fallback Files?

SEC EDGAR is a free public API but can be slow (3-10s per request) during
high-traffic periods. Having preloaded 10-K excerpts for the demo companies
ensures a smooth live demo regardless of EDGAR availability. The agent pipeline
is identical whether it uses EDGAR or a fallback file.

---

## Extending FinSight

**Add more tickers:** Create `data/{ticker_lower}_10k_2024.txt` following the same format.

**Add more tools:** Add a function to `agent/tools.py` and register it in `TOOL_REGISTRY`. Update the `REACTOR_USER` prompt to mention the new tool.

**Change the model:** Set `NEMOTRON_MODEL=nvidia/nemotron-nano-9b-v2` in `.env` for faster (but less capable) analysis.

**Add multi-filing comparison:** Add a second retriever node that fetches the prior year's filing and adds it to state for trend analysis.

---

## License

MIT. Built for the NVIDIA GTC 2026 "Agents for Impact" Hackathon.
