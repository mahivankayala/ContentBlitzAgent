from __future__ import annotations

from typing import Dict, List, Optional

from langgraph.graph import StateGraph, END

from contentalchemy.src.workflow.state_management import (
    AgentState,
    Message,
    QualityReport,
    new_state as build_state,
)
from contentalchemy.src.core.config import AppSettings, get_settings
from contentalchemy.src.agents.query_handler import query_handler_node
from contentalchemy.src.agents.research_agent import research_node
from contentalchemy.src.agents.blog_writer import blog_writer_node
from contentalchemy.src.agents.linkedin_writer import linkedin_writer_node
from contentalchemy.src.agents.image_generator import image_generator_node


"""
LangGraph workflow assembly for the Content Marketing Assistant (MVP).

Pipelines:
- research: query_handler -> research -> quality -> END
- blog:    query_handler -> research -> blog_writer -> quality -> END
- linkedin: query_handler -> research -> linkedin_writer -> quality -> END
- image:   query_handler -> research -> image_generator -> quality -> END
- strategy/unknown: query_handler -> research -> blog_writer -> linkedin_writer -> image_generator -> quality -> END

Notes:
- This graph uses dict-based state internally. Each node adapts dict->AgentState, runs, and returns a delta dict to merge.
- Quality node is included to generate a simple score and suggestions (MVP implementation).
"""


# -----------------------------
# Adapters and utility nodes
# -----------------------------
def _wrap(node_fn):
    """
    Adapter: langgraph node signature expects a function that accepts and returns dict-like state updates.
    Our agent nodes accept AgentState and return a delta dict; this wrapper converts state dict to AgentState.
    """
    def _inner(state: Dict) -> Dict:
        st = AgentState.from_public_dict(state)
        delta = node_fn(st)

        # Deep-merge nested 'artifacts' to avoid clobbering previously produced fields
        # LangGraph's default dict merge is shallow; returning {"artifacts": {"quality": ...}}
        # would replace the entire artifacts object. Preserve existing and update keys.
        if isinstance(delta, dict) and "artifacts" in delta and isinstance(delta["artifacts"], dict):
            merged_artifacts = st.artifacts.model_dump()
            merged_artifacts.update(delta["artifacts"])
            delta = {**delta, "artifacts": merged_artifacts}

        return delta
    return _inner


def quality_node(state: AgentState) -> Dict:
    score = 0
    if state.artifacts.blog_post:
        score += 30
    if state.artifacts.linkedin_posts:
        score += 30
    if state.artifacts.research:
        score += 30
    if state.artifacts.image_prompts:
        score += 10
    report = QualityReport(
        score=min(score, 100),
        suggestions=[
            "Ensure consistent voice and tone across all formats.",
            "Add specific data points with citations to increase credibility.",
            "Tighten headlines and meta descriptions for SEO.",
        ],
    )
    return {"artifacts": {"quality": report.model_dump()}}


# -----------------------------
# Routing conditions
# -----------------------------
def route_from_query_handler(state: Dict) -> str:
    st = AgentState.from_public_dict(state)
    # Always start with research for all intents; research-only goes direct to quality from research
    if st.intent in ("research", "blog", "linkedin", "image", "strategy", "unknown"):
        return st.intent
    return "unknown"


def route_after_research(state: Dict) -> str:
    st = AgentState.from_public_dict(state)
    if st.intent == "research":
        return "to_quality"
    if st.intent == "blog":
        return "to_blog"
    if st.intent == "linkedin":
        return "to_linkedin"
    if st.intent == "image":
        return "to_image"
    # strategy/unknown: proceed with broader pipeline (start with blog)
    return "to_blog"


def route_after_blog(state: Dict) -> str:
    st = AgentState.from_public_dict(state)
    if st.intent in ("strategy", "unknown"):
        return "to_linkedin"
    return "to_quality"


def route_after_linkedin(state: Dict) -> str:
    st = AgentState.from_public_dict(state)
    if st.intent in ("strategy", "unknown"):
        return "to_image"
    return "to_quality"


# -----------------------------
# Graph assembly
# -----------------------------
def compile_graph():
    graph = StateGraph(dict)

    # Nodes
    graph.add_node("query_handler", _wrap(query_handler_node))
    graph.add_node("research", _wrap(research_node))
    graph.add_node("blog_writer", _wrap(blog_writer_node))
    graph.add_node("linkedin_writer", _wrap(linkedin_writer_node))
    graph.add_node("image_generator", _wrap(image_generator_node))
    graph.add_node("quality", _wrap(quality_node))

    # Entry
    graph.set_entry_point("query_handler")

    # From query handler -> research (all intents begin with research for MVP)
    graph.add_conditional_edges(
        "query_handler",
        route_from_query_handler,
        {
            "research": "research",
            "blog": "research",
            "linkedin": "research",
            "image": "research",
            "strategy": "research",
            "unknown": "research",
        },
    )

    # After research, choose next step based on intent
    graph.add_conditional_edges(
        "research",
        route_after_research,
        {
            "to_quality": "quality",
            "to_blog": "blog_writer",
            "to_linkedin": "linkedin_writer",
            "to_image": "image_generator",
        },
    )

    # Blog -> either quality or continue pipeline (strategy)
    graph.add_conditional_edges(
        "blog_writer",
        route_after_blog,
        {
            "to_quality": "quality",
            "to_linkedin": "linkedin_writer",
        },
    )

    # LinkedIn -> either quality or continue pipeline (strategy)
    graph.add_conditional_edges(
        "linkedin_writer",
        route_after_linkedin,
        {
            "to_quality": "quality",
            "to_image": "image_generator",
        },
    )

    # Image -> quality -> END
    graph.add_edge("image_generator", "quality")
    graph.add_edge("quality", END)

    return graph.compile()


# Singleton compiled app (lazy)
_app_cache = None


def get_app():
    global _app_cache
    if _app_cache is None:
        _app_cache = compile_graph()
    return _app_cache


# -----------------------------
# Public runner
# -----------------------------
def run_chat(
    user_input: str,
    settings: Optional[AppSettings] = None,
    history: Optional[List[Message]] = None,
) -> AgentState:
    cfg = settings or get_settings()
    st = build_state(
        user_input=user_input,
        model=cfg.model,
        temperature=cfg.temperature,
        history=history,
    )
    app = get_app()
    result = app.invoke(st.to_public_dict())
    return AgentState.from_public_dict(result)
