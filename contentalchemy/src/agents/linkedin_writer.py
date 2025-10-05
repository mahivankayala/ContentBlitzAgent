from __future__ import annotations

from typing import Dict, List, Optional

from contentalchemy.src.workflow.state_management import AgentState
from contentalchemy.src.integrations.openai_client import chat_completions


"""
LinkedIn Post Writer Agent

Responsibilities (MVP):
- Generate 2–3 engaging LinkedIn post variants for the given topic/user_input
- Optionally leverage prior research notes for credibility
- Include hook, value, CTA, and 3–7 relevant hashtags
- Respect LinkedIn best practices (concise, scannable, actionable)

Returns a delta dict to merge into LangGraph state:
    {"artifacts": {"linkedin_posts": list[str]}}
"""


SYSTEM_PROMPT = """You are an expert LinkedIn content writer.
Rules:
- Lead with a strong hook (1–2 lines)
- Provide actionable value (2–5 lines)
- Include a clear CTA
- Add 3–7 relevant hashtags
- Keep tone professional, concise, and non-salesy
- Avoid emojis unless explicitly requested
- Do not fabricate statistics; avoid buzzword soup
"""

USER_PROMPT = """Topic: {topic}

Context (optional research nuggets):
- {bullets}

Task:
Write {count} LinkedIn post variants. Each variant should:
- Start with a hook
- Provide 2–5 lines of value with concrete tips
- End with a CTA (e.g., "Comment your experience", "Save for later", "Follow for more")
- Include 3–7 relevant hashtags on the last line

Return the posts separated by a delimiter line: "---".
"""


def _bullets_from_research(research: Optional[dict], limit: int = 5) -> str:
    if not research:
        return "No research bullets."
    notes = research.get("notes") or []
    notes = notes[:limit]
    return "\n- ".join(notes) if notes else "No research bullets."


def _fallback_posts(topic: str) -> List[str]:
    t = topic.strip().rstrip(".")
    return [
        f"""Hook: {t.title()} strategies you can apply today.

1) Focus on outcomes, not activities
2) Use a simple framework you can repeat weekly
3) Track one metric that actually drives growth

CTA: What tactic worked best for you recently?
#marketing #growth #strategy #content #business""",
        f"""Hook: {t.title()} is easier when you avoid these pitfalls.

- Chasing too many channels at once
- Measuring vanity metrics instead of outcomes
- Skipping the research step

CTA: Save this for your next planning session.
#productivity #contentmarketing #B2B #startup #ops""",
    ]


def linkedin_writer_node(state: AgentState) -> Dict:
    """
    LangGraph node entry for LinkedIn content generation.

    Inputs:
        - state.user_input
        - state.artifacts.research (optional)
        - state.meta.{model,temperature}
    Outputs (delta):
        - artifacts.linkedin_posts: list[str]
    """
    topic = state.user_input.strip() or "content marketing"
    research = state.artifacts.research.model_dump() if state.artifacts.research else None

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_PROMPT.format(
                    topic=topic,
                    bullets=_bullets_from_research(research),
                    count=2,
                ),
            },
        ]
        text = chat_completions(messages, model=state.meta.model, temperature=min(state.meta.temperature + 0.1, 0.8))  # type: ignore
        # Split by delimiter if present
        variants = [seg.strip() for seg in text.split("---") if seg.strip()]
        # Ensure minimum count
        if len(variants) < 2:
            variants.extend(_fallback_posts(topic))
        posts = variants[:3]
    except Exception:
        posts = _fallback_posts(topic)

    return {"artifacts": {"linkedin_posts": posts}}
