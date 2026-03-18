"""
FinSight LangGraph Pipeline
============================
Defines the agent's execution graph using LangGraph's StateGraph.

Graph topology (updated — retriever runs first so planner is filing-informed):

                    ┌──────────┐
                    │ retriever│  ← entry point: fetch SEC filing
                    └────┬─────┘
                         │ ok / error
                    ┌────▼─────┐
                    │ scanner  │  ← quick skim: extract headline story
                    └────┬─────┘
                         │
                    ┌────▼─────┐
                    │ planner  │  ← now informed by the actual filing
                    └────┬─────┘
                         │
                    ┌────▼─────┐
                    │extractor │  ← XBRL + LLM extraction
                    └────┬─────┘
                         │
                    ┌────▼─────┐
                    │  news    │  ← Yahoo Finance + Google News RSS [NEW]
                    └────┬─────┘
                         │
              ┌──────────▼──────────┐
              │       reactor       │  ← ReAct loop (max 5 iterations)
              └──┬──────────────────┘
                 │ DONE or max iterations
            ┌────▼────┐
            │ thesis  │  ← generate final bull/bear thesis
            └────┬────┘
                 │
               [END]
"""

from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes import (
    retriever_node,
    scanner_node,
    planner_node,
    extractor_node,
    news_node,
    reactor_node,
    thesis_node,
    should_continue,
    retriever_ok,
)


def create_graph():
    """
    Build and compile the FinSight LangGraph pipeline.
    """

    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("retriever", retriever_node)
    builder.add_node("scanner", scanner_node)
    builder.add_node("planner", planner_node)
    builder.add_node("extractor", extractor_node)
    builder.add_node("news", news_node)
    builder.add_node("reactor", reactor_node)
    builder.add_node("thesis", thesis_node)

    # ── Define edges ──────────────────────────────────────────────────────────

    # Entry point: retriever runs first
    builder.set_entry_point("retriever")

    # Stop immediately if retriever failed — no hallucination on empty text
    builder.add_conditional_edges(
        "retriever",
        retriever_ok,
        {"ok": "scanner", "error": END},
    )

    # scanner → planner → extractor → news → reactor
    builder.add_edge("scanner", "planner")
    builder.add_edge("planner", "extractor")
    builder.add_edge("extractor", "news")
    builder.add_edge("news", "reactor")

    # Conditional edge: reactor loops back to itself OR proceeds to thesis
    # The should_continue function returns "continue" or "done"
    builder.add_conditional_edges(
        "reactor",           # source node
        should_continue,     # routing function (returns string key)
        {
            "continue": "reactor",  # loop back for another ReAct iteration
            "done": "thesis",       # exit loop and generate final thesis
        },
    )

    # Terminal edge
    builder.add_edge("thesis", END)

    # ── Compile ───────────────────────────────────────────────────────────────
    # recursion_limit=50 allows up to 50 node invocations total
    # (5 reactor iterations + 4 other nodes = well within this)
    graph = builder.compile()

    return graph


def get_initial_state(ticker: str) -> AgentState:
    """
    Create the initial AgentState for a new analysis run.
    All fields are set to their empty/default values.
    """
    return AgentState(
        ticker=ticker.upper().strip(),
        company_name="",
        cik="",
        filing_text="",
        filing_type="",
        filing_period="",
        data_source="",
        filing_summary="",
        news_context="",
        investigation_plan="",
        extracted_metrics={},
        reasoning_steps=[],
        flags=[],
        iteration_count=0,
        thesis="",
        error=None,
    )
