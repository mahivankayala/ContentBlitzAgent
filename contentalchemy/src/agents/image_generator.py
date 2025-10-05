from __future__ import annotations

from typing import Dict, List, Optional

from contentalchemy.src.workflow.state_management import AgentState


"""
Image Generation Agent (Prompt Optimizer Stub)

Responsibilities (MVP):
- Given a topic/user_input and optional research, produce 3–5 high-quality image prompt ideas
- Prompts are optimized for text-to-image models (e.g., DALL·E 3) but do NOT call any API yet
- Each prompt should specify: subject, style, lighting, composition, color, and brand/tone hints

Returns a delta dict to merge into LangGraph state:
    {"artifacts": {"image_prompts": list[str]}}
"""


STYLE_PRESETS = [
    "isometric illustration, vector, high contrast, modern tech aesthetic",
    "photo-realistic, studio lighting, shallow depth of field, cinematic",
    "flat vector infographic, clean layout, accessible color palette",
    "3D render, soft lighting, subtle reflections, product showcase",
    "hand-drawn sketch, monochrome lines, blueprint vibe",
]


def _brand_hint_from_topic(topic: str) -> str:
    topic = topic.lower()
    if any(k in topic for k in ["saas", "startup", "product"]):
        return "brand colors: electric blue and charcoal; minimalist UI elements"
    if any(k in topic for k in ["health", "wellness", "med"]):
        return "brand colors: teal and white; clean, clinical aesthetic"
    if any(k in topic for k in ["fintech", "finance", "crypto"]):
        return "brand colors: dark green and gold; trustworthy, premium feel"
    return "brand colors: primary and neutral accents; clear, modern vibe"


def _prompts(topic: str, research: Optional[dict]) -> List[str]:
    subject = topic.strip().rstrip(".")
    brand_hint = _brand_hint_from_topic(subject)
    research_hint = ""
    if research and research.get("summary"):
        research_hint = "Include subtle motifs derived from research key terms."

    templates = [
        "High-resolution isometric illustration of '{subj}', {style}. {brand} Composition: centered hero element with supporting icons. Colors: vibrant with balanced contrast. {research}",
        "Photo-realistic concept of '{subj}' in a studio environment, {style}. {brand} Composition: rule-of-thirds, soft background bokeh. {research}",
        "Flat vector infographic explaining '{subj}', {style}. {brand} Composition: clear hierarchy, labeled sections, minimal text. {research}",
        "3D render showcasing '{subj}' as a tangible object, {style}. {brand} Composition: three-quarter angle, soft shadows, reflective surface. {research}",
        "Hand-drawn blueprint-style sketch of '{subj}', {style}. {brand} Composition: annotated callouts, technical diagram aesthetic. {research}",
    ]

    out: List[str] = []
    for t, s in zip(templates, STYLE_PRESETS):
        out.append(
            t.format(
                subj=subject,
                style=s,
                brand=brand_hint + ".",
                research=research_hint,
            )
        )
    return out


def image_generator_node(state: AgentState) -> Dict:
    """
    LangGraph node entry for image prompt generation.

    Inputs:
        - state.user_input
        - state.artifacts.research (optional)
    Outputs (delta):
        - artifacts.image_prompts: list[str]
    """
    topic = state.user_input.strip() or "content marketing"
    research = state.artifacts.research.model_dump() if state.artifacts.research else None
    prompts = _prompts(topic, research)
    return {"artifacts": {"image_prompts": prompts}}
