from __future__ import annotations

from typing import Literal

from contentalchemy.src.workflow.state_management import AgentState, Message


"""
Query Handler Agent

- Classifies user intent based on the latest user_input (heuristic for MVP)
- Updates state.intent
- Optionally can enrich the prompt/spec for downstream nodes

Intents: "research", "blog", "linkedin", "image", "strategy", "unknown"
"""


Intent = Literal["research", "blog", "linkedin", "image", "strategy", "unknown"]


KEYWORDS = {
    "research": ["research", "sources", "citations", "reference", "references", "investigate"],
    "blog": ["blog", "article", "seo", "long-form", "long form", "post outline"],
    "linkedin": ["linkedin", "professional social", "networking", "profile post", "carousel"],
    "image": ["image", "visual", "graphic", "illustration", "dalle", "prompt"],
    "strategy": ["strategy", "plan", "outline", "content plan", "calendar", "roadmap"],
}


def classify_intent(text: str) -> Intent:
    t = (text or "").lower()
    for intent, words in KEYWORDS.items():
        if any(w in t for w in words):
            return intent  # type: ignore
    return "unknown"


def query_handler_node(state: AgentState) -> dict:
    """
    LangGraph node function signature:
      - Accepts state (AgentState)
      - Returns a delta dict to merge into the graph state

    For MVP we classify based on user_input with heuristics.
    """
    intent = classify_intent(state.user_input)
    return {"intent": intent}
