"""
ContentAlchemy src package.

Subpackages:
- agents: specialized agents (query handler, research, blog writer, LinkedIn writer, image prompt generator)
- integrations: external service clients (OpenAI, SERP API)
- workflow: LangGraph state and graph assembly
- web_app: Streamlit UI
- core: configuration and settings
"""
__all__ = ["agents", "integrations", "workflow", "web_app", "core"]
