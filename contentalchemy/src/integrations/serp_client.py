from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import httpx
from bs4 import BeautifulSoup


"""
SERP API + Web Fetch integration

- Uses SERPAPI (https://serpapi.com/) Google Search JSON API.
- Reads SERPAPI_API_KEY from environment.
- Provides:
    - search(query, num=5): normalized search results (title, url, snippet)
    - fetch_url(url): fetch and extract readable text + page title
    - extract_text(html): utility to strip boilerplate and return text

Notes:
- Robust timeouts and simple backoff to handle rate limits.
- Designed to be used by the Research Agent node in LangGraph.

Environment:
    SERPAPI_API_KEY=YOUR_KEY
"""


SERP_ENDPOINT = "https://serpapi.com/search.json"


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: Optional[str] = None
    source: Optional[str] = None  # domain


class SerpApiError(Exception):
    pass


class SerpClient:
    def __init__(self, api_key: Optional[str] = None, default_engine: str = "google") -> None:
        self.api_key = api_key or os.getenv("SERPAPI_API_KEY", "")
        self.engine = default_engine
        if not self.api_key:
            # Allow initialization without key; calls will raise on execution
            pass

        # A single shared client for HTTP/2 and connection reuse
        self._client = httpx.Client(
            headers={
                "User-Agent": "ContentAlchemyBot/1.0 (+https://example.com)",
                "Accept": "application/json, text/html;q=0.9,*/*;q=0.8",
            },
            http2=True,
            timeout=httpx.Timeout(12.0, read=20.0),
            follow_redirects=True,
        )

    def _require_key(self) -> None:
        if not self.api_key:
            raise SerpApiError("Missing SERPAPI_API_KEY. Set it in the environment or UI before calling search().")

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def search(
        self,
        query: str,
        num: int = 5,
        hl: str = "en",
        gl: str = "us",
        safe: str = "active",
        backoff_sec: float = 1.0,
    ) -> List[SearchResult]:
        """
        Execute a SERP API search and normalize results.

        Args:
            query: search query string
            num: desired number of organic results to return (best-effort)
            hl: UI language
            gl: country code
            safe: safe search (active/off)
            backoff_sec: sleep between retries when rate-limited

        Returns:
            list[SearchResult]
        """
        self._require_key()

        params = {
            "engine": self.engine,
            "q": query,
            "api_key": self.api_key,
            "hl": hl,
            "gl": gl,
            "safe": safe,
            "num": min(max(num, 1), 10),  # SERPAPI respects Google semantics; keep modest
        }

        # Retry a couple of times on 429/5xx
        for attempt in range(3):
            resp = self._client.get(SERP_ENDPOINT, params=params)
            if resp.status_code == 200:
                data = resp.json()
                return self._normalize_results(data, limit=num)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(backoff_sec * (attempt + 1))
                continue
            raise SerpApiError(f"SERP API error: HTTP {resp.status_code} - {resp.text[:200]}")
        raise SerpApiError("SERP API repeated failures (rate limit or transient errors).")

    def _normalize_results(self, data: Dict[str, Any], limit: int) -> List[SearchResult]:
        results: List[SearchResult] = []
        organic = data.get("organic_results") or []
        for item in organic:
            link = item.get("link") or item.get("url") or ""
            title = item.get("title") or ""
            snippet = item.get("snippet") or item.get("snippet_highlighted_words") or None
            source = _extract_domain(link) if link else None
            if title and link:
                results.append(SearchResult(title=title, url=link, snippet=snippet if isinstance(snippet, str) else None, source=source))
            if len(results) >= limit:
                break
        return results

    def fetch_url(self, url: str) -> Tuple[str, str]:
        """
        Fetch a URL and return (title, extracted_text)

        - Follows redirects
        - Parses HTML with BeautifulSoup
        - Removes script/style/nav/footer and returns readable text
        """
        resp = self._client.get(url)
        resp.raise_for_status()
        html = resp.text
        title, text = self.extract_text(html)
        # Fallback title from URL if missing
        if not title:
            title = url
        return title, text

    @staticmethod
    def extract_text(html: str) -> Tuple[str, str]:
        """
        Extract (title, text) from raw HTML using BeautifulSoup heuristics.
        """
        soup = BeautifulSoup(html, "lxml")

        # Remove common boilerplate nodes
        for tag in soup(["script", "style", "noscript", "header", "footer", "svg", "form", "nav", "aside"]):
            tag.decompose()

        # Title
        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        # Prefer article/main if present
        main = soup.find("article") or soup.find("main") or soup.body
        text = ""
        if main:
            text = main.get_text(separator="\n", strip=True)
        else:
            text = soup.get_text(separator="\n", strip=True)

        # Normalize whitespace
        text = _normalize_whitespace(text)
        return title, text


def _normalize_whitespace(t: str) -> str:
    t = re.sub(r"\r\n?", "\n", t)
    lines = [ln.strip() for ln in t.split("\n")]
    lines = [ln for ln in lines if ln]
    # Collapse multiple blank lines
    return "\n".join(lines)


def _extract_domain(url: str) -> str:
    # Simple domain extraction
    try:
        host = url.split("//", 1)[-1].split("/", 1)[0]
        return host.lower()
    except Exception:
        return ""
