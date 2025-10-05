from __future__ import annotations

from typing import Dict, List, Optional

from contentalchemy.src.workflow.state_management import (
    AgentState,
    BlogPost,
)
from contentalchemy.src.integrations.openai_client import chat_completions


"""
SEO Blog Writer Agent

Responsibilities (MVP):
- Use user_input (topic + constraints) and optional research to produce:
  - Title
  - Meta description
  - Keywords
  - Outline (H2/H3)
  - Markdown content
- Prefer outline-first prompt and section-by-section instructions for structured output.

Returns a delta dict to merge into LangGraph state:
    {"artifacts": {"blog_post": BlogPost(...).model_dump()}}
"""


BLOG_SYSTEM_PROMPT = """You are an expert SEO content writer. You create engaging, factual, and well-structured long-form articles.
Follow best practices:
- Clear H1 title, informative meta description (~150 chars)
- Logical H2/H3 hierarchy
- Incorporate keywords naturally (avoid stuffing)
- Short paragraphs, scannable lists, actionable insights
- Neutral, professional tone with specific, verifiable statements
- Do not fabricate citations or statistics"""

OUTLINE_USER_PROMPT = """Topic: {topic}

Context for SEO (optional research summary):
{research_summary}

Task:
1) Propose a strong H1 title
2) Provide a concise meta description (~150 characters)
3) List 6-8 primary keywords/phrases
4) Create an outline with H2/H3 sections covering definition, strategies, pitfalls, examples, and conclusion

Return JSON with keys: title, meta_description, keywords (list), outline (list of strings)
"""

CONTENT_USER_PROMPT = """Topic: {topic}

Research nuggets (if any):
- {bullets}

Outline to follow:
{outline}

Write a complete Markdown article. Rules:
- Start with "# {title}"
- Use H2 (##) and H3 (###) headings per outline
- Provide actionable steps, concrete examples, and practical frameworks
- Keep sentences concise and avoid fluff
- Include a short conclusion with next steps
"""


def _safe_summary(research: Optional[dict]) -> str:
    if not research:
        return "No prior research provided."
    return research.get("summary") or "No prior research summary found."


def _bullets_from_research(research: Optional[dict], limit: int = 6) -> str:
    if not research:
        return "No research bullets."
    notes = research.get("notes") or []
    notes = notes[:limit]
    return "\n- ".join(notes) if notes else "No research bullets."


def _keywords_from_topic(topic: str) -> List[str]:
    base = topic.lower().strip()
    return [base, f"{base} strategies", f"{base} best practices", f"{base} guide", f"{base} examples", f"{base} pitfalls"]


def blog_writer_node(state: AgentState) -> Dict:
    """
    LangGraph node entry for blog generation.

    Inputs:
        - state.user_input
        - state.artifacts.research (optional)
        - state.meta.{model,temperature}
    Outputs (delta):
        - artifacts.blog_post: BlogPost dict
    """
    topic = state.user_input.strip() or "content marketing"
    research = state.artifacts.research.model_dump() if state.artifacts.research else None

    # Stage 1: Outline & meta generation
    outline_resp = {}
    try:
        messages = [
            {"role": "system", "content": BLOG_SYSTEM_PROMPT},
            {"role": "user", "content": OUTLINE_USER_PROMPT.format(topic=topic, research_summary=_safe_summary(research))},
        ]
        outline_text = chat_completions(messages, model=state.meta.model, temperature=0.3)  # type: ignore
        # Best-effort JSON parse
        import json  # local import to avoid overhead at module import
        outline_resp = json.loads(outline_text)
    except Exception:
        # Fallback
        outline_resp = {
            "title": f"Harnessing {topic.title()} for Growth",
            "meta_description": f"Learn how to leverage {topic} with practical strategies and SEO best practices.",
            "keywords": _keywords_from_topic(topic),
            "outline": [
                "Introduction",
                "What It Is and Why It Matters",
                "Key Strategies and Best Practices",
                "Common Pitfalls and How to Avoid Them",
                "Case Studies and Examples",
                "Conclusion and Next Steps",
            ],
        }

    title = outline_resp.get("title") or f"Mastering {topic.title()}: A Practical Guide"
    meta_desc = outline_resp.get("meta_description") or f"A practical guide to {topic} with strategies, pitfalls, and examples."
    keywords = outline_resp.get("keywords") or _keywords_from_topic(topic)
    outline = outline_resp.get("outline") or [
        "Introduction",
        "Definition and Importance",
        "Strategies",
        "Pitfalls",
        "Examples",
        "Conclusion",
    ]

    # Stage 2: Content generation
    try:
        messages = [
            {"role": "system", "content": BLOG_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": CONTENT_USER_PROMPT.format(
                    topic=topic,
                    bullets=_bullets_from_research(research),
                    outline="\n".join(f"- {h}" for h in outline),
                    title=title,
                ),
            },
        ]
        content_md = chat_completions(messages, model=state.meta.model, temperature=state.meta.temperature)  # type: ignore
    except Exception:
        content_md = f"""# {title}

## Introduction
A concise intro tailored to {topic}. This section sets context and outcome expectations.

## Definition and Importance
Clear definition and business relevance.

## Strategies
Actionable steps, frameworks, and tooling suggestions.

## Pitfalls
Common mistakes and how to avoid them.

## Examples
Brief case studies and outcomes.

## Conclusion
Summarize key takeaways and provide next steps.
""".strip()

    blog = BlogPost(
        title=title,
        meta_description=meta_desc,
        keywords=keywords,
        outline=outline,
        content_md=content_md,
        research_used=bool(research),
    )

    return {"artifacts": {"blog_post": blog.model_dump()}}
