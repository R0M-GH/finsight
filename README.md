# FinSight — Autonomous Financial Document Analyst

> Built for the **NVIDIA GTC 2026 · Agents for Impact Hackathon**
> Powered by NVIDIA Nemotron Super 49B · LangGraph · SEC EDGAR

FinSight is an **autonomous AI agent** that takes a stock ticker, retrieves the company's latest SEC filing, fetches live news context, and runs a multi-step ReAct reasoning loop to produce a structured BUY/SELL/HOLD investment thesis — with no additional input from you.

This is not a chatbot. It is a fully autonomous agentic pipeline.

---

## Quick Start

```bash
# 1. Clone and enter the project
git clone https://github.com/your-username/finsight.git
cd finsight

# 2. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure your API key
cp .env.example .env
# Edit .env — set OPENROUTER_API_KEY=sk-or-...
# Get your key at https://openrouter.ai

# 4. Run
streamlit run main.py
```

Open http://localhost:8501, enter `NVDA` (or `AAPL` / `META` / `MSFT`), and click Analyze.

---

## Agent Pipeline

```
Ticker Input
     │
     ▼
┌───────────┐   Fetches latest 10-K / 10-Q from SEC EDGAR
│ Retriever │   Falls back to preloaded files if EDGAR is unavailable
└─────┬─────┘
      │
      ▼
┌───────────┐   Quick-reads the filing — extracts headline story
│  Scanner  │   in 3-4 sentences (informs the planner)
└─────┬─────┘
      │
      ▼
┌───────────┐   Creates a filing-informed, company-specific
│  Planner  │   buy-side investigation plan with 5 key questions
└─────┬─────┘
      │
      ▼
┌───────────┐   2-stage extraction: XBRL API for numbers (zero LLM tokens)
│ Extractor │   + LLM for narrative fields → structured JSON metrics
└─────┬─────┘
      │
      ▼
┌───────────┐   Fetches live headlines from Yahoo Finance RSS
│   News    │   + Google News RSS (no API key required)
└─────┬─────┘
      │
      ▼ ◄──────────────────────────┐
┌───────────┐                      │ (loop, max 5 iterations)
│  Reactor  │   ReAct: Thought →   │
│   Loop    │   Action (tool) →    │
│           │   Observation →      │
└─────┬─────┘   CONTINUE / DONE ──►┘
      │ DONE
      ▼
┌───────────┐   Structured BUY/SELL/HOLD thesis with cited evidence,
│  Thesis   │   quarter outlook, and price direction
└───────────┘
```

### Analyst Tools (called autonomously in the reactor loop)

| Tool | What it does |
|------|-------------|
| `compare_metrics` | Quantitative comparison of two financial figures with magnitude interpretation |
| `flag_anomaly` | Records a red flag or positive signal to surface in the thesis |
| `check_narrative_vs_numbers` | Detects tension between management claims and actual reported data |
| `get_yoy_delta` | Computes and interprets year-over-year change with sector context |
| `check_exec_vs_news` | **3-way tension detector** — cross-references executive voice in the filing, current news coverage, and actual filing numbers |

---

## What Makes It Agentic

- **No fixed script** — the Reactor loops until *Nemotron itself* decides it has enough evidence (via `should_continue()` conditional edge in LangGraph)
- **Self-directed tool use** — the model chooses which tool to call and what to pass it at each step
- **Cross-source reasoning** — the `check_exec_vs_news` tool surfaces 3-way tensions between what management *says*, what the press *reports*, and what the numbers *show* — the most powerful bear-case signal in financial analysis
- **Hallucination guardrail** — if EDGAR returns nothing, the graph routes to END before any LLM node runs

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | **NVIDIA Nemotron Super 49B** via OpenRouter |
| Agent Framework | **LangGraph** `StateGraph` with conditional edges |
| Filing Data | **SEC EDGAR** public API (XBRL + full-text) |
| News Data | **Yahoo Finance RSS + Google News RSS** (free, no key) |
| UI | **Streamlit** |
| LLM Client | **OpenAI Python SDK** (OpenRouter-compatible) |

---

## Project Structure

```
finsight/
├── main.py                  # Streamlit UI — 3-state machine (landing / analyzing / done)
├── requirements.txt
├── .env.example
├── agent/
│   ├── state.py             # AgentState TypedDict — shared state across all nodes
│   ├── graph.py             # LangGraph graph definition (7 nodes + conditional edges)
│   ├── nodes.py             # All node functions + routing logic
│   ├── tools.py             # 5 analyst tools callable by the reactor loop
│   └── prompts.py           # All system + user prompts for each node
├── utils/
│   ├── edgar.py             # SEC EDGAR API client (submissions + XBRL + full-text)
│   ├── news.py              # RSS news fetcher — Yahoo Finance + Google News
│   └── parser.py            # Filing text chunking and key-section extraction
└── data/
    ├── nvda_10k_2024.txt    # NVIDIA FY2024 10-K (preloaded fallback)
    ├── aapl_10k_2024.txt    # Apple FY2024 10-K (preloaded fallback)
    ├── meta_10k_2024.txt    # Meta FY2024 10-K (preloaded fallback)
    └── msft_10k_2024.txt    # Microsoft FY2024 10-K (preloaded fallback)
```

---

## Environment Variables

```bash
# Required — choose one provider
OPENROUTER_API_KEY=sk-or-...      # Primary: https://openrouter.ai
NVIDIA_API_KEY=nvapi-...           # Alternative: https://build.nvidia.com

# Optional overrides
NEMOTRON_MODEL=nvidia/llama-3.3-nemotron-super-49b-v1.5   # default
FORCE_FALLBACK=false    # set "true" to skip EDGAR and use preloaded files (demo mode)
MAX_TOKENS=4096
```

---

## Demo Tickers

These have preloaded fallback files for offline / demo use:

| Ticker | Story | Key Tension |
|--------|-------|-------------|
| **NVDA** | 122% revenue explosion driven by data center AI | Hyper-growth sustainability + customer concentration risk |
| **AAPL** | Services narrative vs hardware reality | Management claims "growth story" — numbers show +2% total revenue |
| **META** | "Year of Efficiency" cost discipline | $37.7B capex + $17.7B Reality Labs losses tell a different story |
| **MSFT** | Azure AI momentum + Activision integration | Capex surge and acquisition dilution vs cloud growth |

---

## Architecture Notes

**Why LangGraph over a simple loop?**
LangGraph's `StateGraph` gives persistent shared state, conditional routing, and node-level streaming to the UI. The `should_continue()` conditional edge is what makes this genuinely agentic — the model decides when to stop, not the code.

**Why EDGAR over a financial data API?**
Real analyst work starts with the primary source. SEC filings contain the narrative, the numbers, and the risks in context. Financial APIs give you tables; FinSight gives Nemotron the full document — MD&A, risk factors, footnotes, guidance language — and lets it reason over the whole picture.

**Why RSS for news (no API key)?**
Yahoo Finance RSS and Google News RSS are free and require no credentials, keeping the setup frictionless. The news node also extracts macro themes from the scanner's filing summary and runs targeted searches — so if the filing mentions "data center demand," it fetches current headlines on that theme specifically.

**Why citations in the thesis?**
Every bull/bear point cites a specific filing section (e.g., "Item 7, MD&A"). This is the core hallucination-prevention mechanism: the model is forced to anchor every claim to a source rather than reasoning in the abstract.

---

## Deploying

**Streamlit Community Cloud (recommended — free)**
1. Push this repo to GitHub (public)
2. Connect at [share.streamlit.io](https://share.streamlit.io)
3. Set secrets in the dashboard (Settings → Secrets):
   ```toml
   OPENROUTER_API_KEY = "sk-or-..."
   ```
4. Optional: map a custom domain (e.g. `finsight.yourdomain.com`) via CNAME

---

## License

MIT. Built for the NVIDIA GTC 2026 "Agents for Impact" Hackathon.
