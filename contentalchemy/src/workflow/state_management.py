from __future__ import annotations

from typing import List, Literal, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


"""
State management models for the LangGraph-based Content Marketing Assistant.

This module defines the typed state used across the workflow, aligning with the README plan:
- user_input, messages (chat history)
- intent classification
- research artifacts with citations
- generated content artifacts (blog, LinkedIn, image prompts)
- quality report
- meta/config
- errors list

These models will be used by LangGraph nodes to read/update state as the graph executes.
"""


# ---------- Message & Intent ----------

Role = Literal["user", "assistant", "system", "tool"]
Intent = Literal["research", "blog", "linkedin", "image", "strategy", "unknown"]


class Message(BaseModel):
    role: Role
    content: str


# ---------- Research ----------

class Citation(BaseModel):
    title: str
    url: str
    snippet: Optional[str] = None
    source: Optional[str] = None  # e.g., domain


class ResearchResult(BaseModel):
    summary: str
    queries: List[str]
    citations: List[Citation] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


# ---------- Artifacts ----------

class BlogPost(BaseModel):
    title: str
    meta_description: str
    keywords: List[str]
    outline: List[str]
    content_md: str
    research_used: bool = False


class QualityReport(BaseModel):
    score: int = 0
    suggestions: List[str] = Field(default_factory=list)


class Artifacts(BaseModel):
    research: Optional[ResearchResult] = None
    blog_post: Optional[BlogPost] = None
    linkedin_posts: Optional[List[str]] = None
    image_prompts: Optional[List[str]] = None
    quality: Optional[QualityReport] = None


# ---------- Meta / Config ----------

class Meta(BaseModel):
    model: str = "gpt-4o"
    temperature: float = 0.4
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


# ---------- Graph State ----------

class AgentState(BaseModel):
    user_input: str = ""
    messages: List[Message] = Field(default_factory=list)
    intent: Intent = "unknown"
    artifacts: Artifacts = Field(default_factory=Artifacts)
    meta: Meta = Field(default_factory=Meta)
    errors: List[str] = Field(default_factory=list)

    # Helper: safe dict for serialization
    def to_public_dict(self) -> Dict[str, Any]:
        return self.model_dump()

    @staticmethod
    def from_public_dict(data: Dict[str, Any]) -> "AgentState":
        return AgentState.model_validate(data)


# ---------- Builders / Helpers ----------

def new_state(
    user_input: str,
    model: str = "gpt-4o",
    temperature: float = 0.4,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    history: Optional[List[Message]] = None,
) -> AgentState:
    return AgentState(
        user_input=user_input,
        messages=history or [],
        intent="unknown",
        artifacts=Artifacts(),
        meta=Meta(model=model, temperature=temperature, user_id=user_id, session_id=session_id),
        errors=[],
    )
