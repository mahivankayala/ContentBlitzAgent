from __future__ import annotations

from typing import Iterable, List, Literal, Optional

import os
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


"""
OpenAI client wrapper with streaming support and retries.

- Reads OPENAI_API_KEY from environment (Streamlit UI sets it at runtime)
- Exposes chat_completions() returning either a string (non-stream) or an iterator of chunks (stream)
- Safe to import when openai isn't installed (for environments prior to pip install)

Usage:
    from contentalchemy.src.integrations.openai_client import chat_completions

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a short SEO title about LangGraph."},
    ]
    text = chat_completions(messages, model="gpt-4o", temperature=0.4)
"""


Role = Literal["system", "user", "assistant", "tool"]


def _assert_client() -> OpenAI:
    if OpenAI is None:
        raise RuntimeError("openai package is not available. Install dependencies from requirements.txt.")
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY. Provide it via environment or UI.")
    return OpenAI(api_key=api_key)


def _default_model() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-4o")


OpenAITransientErrors = (  # type: ignore
    TimeoutError,
    ConnectionError,
)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    retry=retry_if_exception_type(OpenAITransientErrors),
)
def _non_stream_call(
    client: OpenAI,
    messages: List[dict],
    model: str,
    temperature: float,
    max_tokens: Optional[int] = None,
) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def _stream_call(
    client: OpenAI,
    messages: List[dict],
    model: str,
    temperature: float,
    max_tokens: Optional[int] = None,
) -> Iterable[str]:
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        if chunk and chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def chat_completions(
    messages: List[dict],
    model: Optional[str] = None,
    temperature: float = 0.4,
    max_tokens: Optional[int] = None,
    stream: bool = False,
) -> str | Iterable[str]:
    """
    Wrapper for OpenAI Chat Completions.

    Args:
        messages: list of dicts with keys {role, content}
        model: model name (default from env or gpt-4o)
        temperature: sampling temperature
        max_tokens: optional max tokens
        stream: if True, returns an iterator yielding text chunks

    Returns:
        - If stream == False: final text (str)
        - If stream == True: iterator[str] yielding incremental tokens
    """
    client = _assert_client()
    mdl = model or _default_model()
    if stream:
        return _stream_call(client, messages, mdl, temperature, max_tokens)
    return _non_stream_call(client, messages, mdl, temperature, max_tokens)
