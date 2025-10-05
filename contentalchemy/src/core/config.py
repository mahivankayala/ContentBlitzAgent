import os
from functools import lru_cache
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field
from dotenv import load_dotenv


"""
Config loader for the Content Marketing Assistant.

This version removes the dependency on pydantic_settings to avoid import issues.
Priority order (highest to lowest):
1) Environment variables in the running process (incl. those set by Streamlit sidebar)
2) .env file (at repo root, if present)
3) YAML defaults (config/services.yaml if present)
4) Hardcoded defaults in this file

Exposes:
- AppSettings: Pydantic BaseModel (not BaseSettings)
- get_settings(): cached singleton accessor
- reload_settings(): clear cache and reload (useful in Streamlit after updating keys)
"""


def _load_yaml_defaults() -> Dict[str, Any]:
    # Attempt to load defaults from config/services.yaml
    # This file is optional; absence is tolerated.
    search_paths = [
        os.path.join(os.getcwd(), "config", "services.yaml"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "config", "services.yaml"),
    ]
    for path in search_paths:
        try:
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
        except Exception:
            # Ignore YAML errors and fall back to defaults
            pass
    return {}


class AppSettings(BaseModel):
    # API Keys
    openai_api_key: Optional[str] = None
    serpapi_api_key: Optional[str] = None

    # Model/config
    model: str = "gpt-4o"
    temperature: float = 0.4
    enable_deep_research: bool = True
    use_langsmith: bool = False

    # Optional LangSmith/LangChain tracing
    langchain_tracing_v2: Optional[str] = None
    langchain_api_key: Optional[str] = None


def _from_env_yaml() -> AppSettings:
    # Load .env once
    load_dotenv(dotenv_path=".env")

    yml = _load_yaml_defaults()

    def yget(path: str, default=None):
        # Simple dot-path getter for two-level keys like "openai.model"
        parts = path.split(".")
        cur = yml
        try:
            for p in parts:
                cur = cur[p]
            return cur
        except Exception:
            return default

    # Environment variables
    openai_api_key = os.getenv("OPENAI_API_KEY") or None
    serpapi_api_key = os.getenv("SERPAPI_API_KEY") or None
    langchain_tracing_v2 = os.getenv("LANGCHAIN_TRACING_V2") or None
    langchain_api_key = os.getenv("LANGCHAIN_API_KEY") or None

    # Model selection: env OPENAI_MODEL > YAML top-level model > YAML openai.model > default
    model = (
        os.getenv("OPENAI_MODEL")
        or yml.get("model")
        or yget("openai.model")
        or "gpt-4o"
    )

    # Temperature: env TEMPERATURE (float) > YAML top-level temperature > YAML openai.temperature > default
    temp_env = os.getenv("TEMPERATURE")
    if temp_env is not None:
        try:
            temperature = float(temp_env)
        except ValueError:
            temperature = 0.4
    else:
        y_temp = yml.get("temperature")
        if not isinstance(y_temp, (int, float)):
            y_temp = yget("openai.temperature", None)
        temperature = float(y_temp) if isinstance(y_temp, (int, float)) else 0.4

    # Flags from YAML with defaults
    enable_deep_research = yml.get("enable_deep_research")
    if not isinstance(enable_deep_research, bool):
        enable_deep_research = True

    use_langsmith = yml.get("use_langsmith")
    if not isinstance(use_langsmith, bool):
        use_langsmith = False

    return AppSettings(
        openai_api_key=openai_api_key,
        serpapi_api_key=serpapi_api_key,
        model=model,
        temperature=temperature,
        enable_deep_research=enable_deep_research,
        use_langsmith=use_langsmith,
        langchain_tracing_v2=langchain_tracing_v2,
        langchain_api_key=langchain_api_key,
    )


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """
    Cached settings accessor. Respects:
    - Runtime environment variables (including any set by the Streamlit UI)
    - .env file if present
    - Optional YAML defaults
    """
    return _from_env_yaml()


def reload_settings() -> AppSettings:
    """
    Clear cache and rebuild settings. Useful if keys are updated at runtime.
    """
    get_settings.cache_clear()
    return get_settings()
