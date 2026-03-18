"""
FinSight Smoke Test
===================
Run this BEFORE the hackathon to verify everything works end-to-end.

    .venv/bin/python test_smoke.py

Tests:
  1. API key is configured and the LLM responds
  2. EDGAR fallback files are loadable
  3. Full agent graph runs on NVDA (using fallback data)
  4. Thesis is generated and non-empty
"""

import sys
import time

print("=" * 60)
print("FinSight Pre-Demo Smoke Test")
print("=" * 60)


# ── Test 1: API Key + LLM ─────────────────────────────────────────────────────
print("\n[1/4] Testing LLM connection...")

from dotenv import load_dotenv
load_dotenv()

try:
    from agent.nodes import _get_provider, _call_llm

    client, model, think_mode = _get_provider()
    print(f"  ✓ Provider: {'NVIDIA direct' if think_mode else 'OpenRouter'}")
    print(f"  ✓ Model:    {model}")
    print(f"  ✓ /think:   {think_mode}")

    t0 = time.time()
    response = _call_llm(
        system_prompt="You are a financial analyst. Be concise.",
        user_prompt="In one sentence, what is NVIDIA's main business?",
        max_tokens=60,
    )
    elapsed = time.time() - t0

    if not response or len(response) < 10:
        print(f"  ✗ LLM returned empty response: {repr(response)}")
        sys.exit(1)

    print(f"  ✓ LLM responded in {elapsed:.1f}s: {response[:100]}")

except Exception as e:
    print(f"  ✗ LLM test FAILED: {e}")
    print("\nFix: Make sure OPENROUTER_API_KEY or NVIDIA_API_KEY is set in .env")
    sys.exit(1)


# ── Test 2: Fallback files ────────────────────────────────────────────────────
print("\n[2/4] Testing fallback filing files...")

from utils.edgar import FALLBACK_TICKERS

for ticker, path in FALLBACK_TICKERS.items():
    if path.exists():
        size = path.stat().st_size
        print(f"  ✓ {ticker}: {path.name} ({size:,} bytes)")
    else:
        print(f"  ✗ {ticker}: MISSING — {path}")
        sys.exit(1)


# ── Test 3: Full agent run (NVDA, fallback mode) ──────────────────────────────
print("\n[3/4] Running full agent pipeline on NVDA (fallback mode)...")
print("      This will take 60-120 seconds depending on model speed.\n")

import os
os.environ["FORCE_FALLBACK"] = "true"  # Use preloaded data for speed

from agent.graph import create_graph, get_initial_state

graph = create_graph()
state = get_initial_state("NVDA")

nodes_completed = []
thesis = ""
t0 = time.time()

try:
    for event in graph.stream(state, config={"recursion_limit": 50}):
        for node_name, updates in event.items():
            elapsed = time.time() - t0
            nodes_completed.append(node_name)

            if node_name == "planner":
                plan = updates.get("investigation_plan", "")
                print(f"  ✓ planner    ({elapsed:.1f}s) — {len(plan)} chars")

            elif node_name == "retriever":
                source = updates.get("data_source", "?")
                text_len = len(updates.get("filing_text", ""))
                print(f"  ✓ retriever  ({elapsed:.1f}s) — {text_len:,} chars [{source}]")

            elif node_name == "extractor":
                metrics = updates.get("extracted_metrics", {})
                n = sum(1 for v in metrics.values() if v)
                print(f"  ✓ extractor  ({elapsed:.1f}s) — {n} metric fields")

            elif node_name == "reactor":
                iteration = updates.get("iteration_count", "?")
                steps = updates.get("reasoning_steps", [])
                print(f"  ✓ reactor    ({elapsed:.1f}s) — iteration {iteration}, {len(steps)} steps")

            elif node_name == "thesis":
                thesis = updates.get("thesis", "")
                print(f"  ✓ thesis     ({elapsed:.1f}s) — {len(thesis)} chars")

except Exception as e:
    print(f"\n  ✗ Pipeline FAILED at step {nodes_completed[-1] if nodes_completed else 'start'}: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)


# ── Test 4: Thesis quality check ──────────────────────────────────────────────
print("\n[4/4] Checking thesis quality...")
# Reuse thesis captured from step 3 — no second pipeline run needed

checks = {
    "Non-empty":             len(thesis) > 200,
    "Has Executive Summary": "EXECUTIVE SUMMARY" in thesis.upper() or "executive summary" in thesis.lower(),
    "Has Bull Case":         "BULL" in thesis.upper(),
    "Has Bear Case":         "BEAR" in thesis.upper(),
    "Has Verdict":           "VERDICT" in thesis.upper() or "verdict" in thesis.lower(),
    "Has NVDA":              "NVDA" in thesis or "NVIDIA" in thesis,
}

all_pass = True
for check, result in checks.items():
    icon = "✓" if result else "✗"
    print(f"  {icon} {check}")
    if not result:
        all_pass = False

print()
print("=" * 60)
total = time.time() - t0
if all_pass:
    print(f"ALL TESTS PASSED in {total:.0f}s")
    print()
    print("You're ready for the hackathon!")
    print()
    print("Demo tips:")
    print("  • Set FORCE_FALLBACK=true in .env before going on stage")
    print("  • Use NVDA for the live demo (NVIDIA event — home turf)")
    print("  • Point judges to the 'Nemotron Deep Reasoning' expanders")
    print("  • Have META ready as backup (narrative vs numbers tension)")
else:
    print(f"SOME TESTS FAILED — fix before the hackathon")
    sys.exit(1)
print("=" * 60)
