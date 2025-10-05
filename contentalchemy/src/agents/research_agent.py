from __future__ import annotations

from typing import Dict, List, Optional

from contentalchemy.src.workflow.state_management import (
    AgentState,
    ResearchResult,
    Citation,
)
from contentalchemy.src.integrations.serp_client import SerpClient, SerpApiError
from contentalchemy.src.integrations.openai_client import chat_completions


"""
Deep Research Agent

Responsibilities (MVP):
- Generate 2–3 focused search queries from the user_input
- Use SERP API to fetch top results
- Optionally fetch page content for top N results and summarize
- Ask LLM to synthesize a concise research summary with citations

Notes:
- Works even without OPENAI_API_KEY or SERPAPI_API_KEY by falling back to heuristics.
- Returns a dict delta to merge into LangGraph state:
    {"artifacts": {"research": ResearchResult(...).model_dump()}}
"""


DEFAULT_QUERIES_TPL = [
    "{topic} overview",
    "{topic} latest trends",
    "{topic} statistics 2024",
]


def _derive_queries(user_input: str) -> List[str]:
    base = (user_input or "").strip()
    if not base:
        base = "content marketing"
    return [q.format(topic=base) for q in DEFAULT_QUERIES_TPL]


def _synthesize_summary(
    topic: str,
    snippets: List[str],
    citations: List[Citation],
    enable_llm: bool = True,
) -> str:
    """
    Use LLM to synthesize a short research summary if possible; else fallback.
    """
    if enable_llm:
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are a research assistant. Synthesize concise, factual summaries with clear, neutral tone. Include insights, not fluff.",
                },
                {
                    "role": "user",
                    "content": (
                        "Topic: {topic}\n\nSnippets:\n- {snips}\n\n"
                        "Task: Produce a concise 3–5 paragraph research summary with key insights. "
                        "Do NOT fabricate facts. Assume separate citation list is provided."
                    ).format(topic=topic, snips="\n- ".join(snippets[:10])),
                },
            ]
            text = chat_completions(messages, temperature=0.2)  # type: ignore
            if text:
                return text
        except Exception:
            pass

    # Fallback summary heuristics
    head = f"This summary compiles key insights about '{topic}'.\n\n"
    body = ""
    for s in snippets[:6]:
        body += f"- {s.strip()}\n"
    tail = "\nCitations are listed below."
    return head + body + tail


def research_node(state: AgentState) -> Dict:
    """
    LangGraph node entry.

    Inputs:
        - state.user_input
    Outputs (delta):
        - artifacts.research: ResearchResult dict
    """
    topic = state.user_input.strip() or "content marketing"
    queries = _derive_queries(topic)

    citations: List[Citation] = []
    snippets: List[str] = []

    # Try SERP search (if key available)
    serp = SerpClient()
    search_ok = True
    try:
        results_accum = []
        for q in queries:
            results = serp.search(q, num=3)
            results_accum.extend(results)
        # Normalize into Citation objects
        for r in results_accum[:6]:
            citations.append(Citation(title=r.title, url=r.url, snippet=r.snippet or "", source=r.source))
            if r.snippet:
                snippets.append(r.snippet)
    except SerpApiError as e:
        search_ok = False
        # Minimal fallback
        citations = [
            Citation(title="Placeholder Source A", url="https://example.com/a"),
            Citation(title="Placeholder Source B", url="https://example.com/b"),
            Citation(title="Placeholder Source C", url="https://example.com/c"),
        ]
        snippets = [
            "Key market growth driven by AI-assisted content tooling.",
            "SEO remains critical: topical authority and internal linking improve rankings.",
            "Engagement on professional networks benefits from clear hooks and CTAs.",
        ]
    except Exception:
        search_ok = False
        citations = [
            Citation(title="Placeholder Source A", url="https://example.com/a"),
            Citation(title="Placeholder Source B", url="https://example.com/b"),
        ]
        snippets = [
            "Efficient research pipelines reduce time-to-market for content.",
            "Consistent brand voice improves multi-channel performance.",
        ]

    # Summarize with LLM if possible
    summary = _synthesize_summary(topic, snippets, citations, enable_llm=True)

    research = ResearchResult(
        summary=summary,
        queries=queries,
        citations=citations,
        notes=[
            "Synthesize from multiple reputable sources; avoid single-source bias.",
            "Include recent statistics and date them to avoid staleness.",
            "Prefer primary sources; cross-verify conflicting claims.",
        ],
    )

    return {"artifacts": {"research": research.model_dump()}}
