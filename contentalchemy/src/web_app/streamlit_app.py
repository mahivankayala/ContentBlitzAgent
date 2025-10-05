import os
from datetime import datetime
from typing import Dict, List, Optional

import streamlit as st
import sys
from pathlib import Path

# Ensure 'contentalchemy' package is importable when running via Streamlit
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from contentalchemy.src.workflow.langgraph_workflow import run_chat as run_graph_chat


"""
Streamlit UI: LangGraph-based Content Marketing Assistant (MVP scaffold)

This is a working UI scaffold with:
- Sidebar placeholders for API keys:
  - OPENAI_API_KEY (for GPT-4)
  - SERPAPI_API_KEY (for research)
- Model/settings controls
- Chat interface with basic intent routing and stubbed agent outputs
- Content dashboard panels for research, blog, LinkedIn, and image prompts
- Simple export (Markdown) for generated content

Notes:
- This MVP does NOT call external APIs yet. It provides a structure and UX flow.
- Next steps: plug in LangGraph workflow, OpenAI client, and SERP client per the README plan.
"""


# -----------------------------
# Helpers: Session State & Config
# -----------------------------
def _init_session_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []  # list[{"role": "user"|"assistant", "content": str}]
    if "artifacts" not in st.session_state:
        st.session_state.artifacts = {
            "research": None,
            "blog_post": None,
            "linkedin_posts": None,
            "image_prompts": None,
            "quality": None,
        }
    if "config" not in st.session_state:
        st.session_state.config = {
            "model": "gpt-4o",
            "temperature": 0.4,
            "enable_deep_research": True,
            "use_langsmith": False,
        }
    if "api_keys" not in st.session_state:
        st.session_state["api_keys"] = {
            "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
            "SERPAPI_API_KEY": os.environ.get("SERPAPI_API_KEY", ""),
        }


def _save_keys_to_env(openai_key: str, serp_key: str):
    # Store in session_state
    st.session_state["api_keys"]["OPENAI_API_KEY"] = openai_key or ""
    st.session_state["api_keys"]["SERPAPI_API_KEY"] = serp_key or ""
    # Also set in process env for downstream clients
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
    if serp_key:
        os.environ["SERPAPI_API_KEY"] = serp_key


# -----------------------------
# Workflow runner (LangGraph)
# -----------------------------
def run_workflow(user_input: str) -> Dict:
    state = run_graph_chat(user_input)
    return {
        "intent": state.intent,
        "research": state.artifacts.research.model_dump() if state.artifacts.research else None,
        "blog_post": state.artifacts.blog_post.model_dump() if state.artifacts.blog_post else None,
        "linkedin_posts": state.artifacts.linkedin_posts,
        "image_prompts": state.artifacts.image_prompts,
        "quality": state.artifacts.quality.model_dump() if state.artifacts.quality else None,
    }


# -----------------------------
# Streamlit UI
# -----------------------------
def sidebar():
    st.sidebar.header("Configuration")
    with st.sidebar.expander("API Keys (placeholders)", expanded=True):
        openai_key = st.text_input("OpenAI API Key (GPT-4)", type="password", value=st.session_state["api_keys"].get("OPENAI_API_KEY", ""))
        serp_key = st.text_input("SERP API Key", type="password", value=st.session_state["api_keys"].get("SERPAPI_API_KEY", ""))
        if st.button("Save Keys"):
            _save_keys_to_env(openai_key, serp_key)
            st.success("Keys saved for this session.")

        st.caption("Keys are stored in session for this run. Add them to a .env file or Streamlit secrets in production.")

    st.sidebar.subheader("Model & Settings")
    st.session_state.config["model"] = st.selectbox("Model", ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"], index=0)
    st.session_state.config["temperature"] = st.slider("Temperature", 0.0, 1.0, value=0.4, step=0.1)
    st.session_state.config["enable_deep_research"] = st.toggle("Enable Deep Research", value=True)
    st.session_state.config["use_langsmith"] = st.toggle("Enable LangSmith Tracing (optional)", value=False)

    # Key status indicators
    st.sidebar.markdown("---")
    openai_ok = "✅" if st.session_state["api_keys"].get("OPENAI_API_KEY") else "❌"
    serp_ok = "✅" if st.session_state["api_keys"].get("SERPAPI_API_KEY") else "❌"
    st.sidebar.write(f"OpenAI Key: {openai_ok}")
    st.sidebar.write(f"SERP API Key: {serp_ok}")


def chat_ui():
    st.title("Content Marketing Assistant")
    st.caption("LangGraph-based multi-agent system (MVP scaffold). Keys for OpenAI GPT-4 and SERP can be added in the sidebar.")

    # Display history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Chat input
    user_input = st.chat_input("Describe the content you need (e.g., 'Write an SEO blog about ...', 'Create LinkedIn posts on ...')")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Run stubbed pipeline (replace later with LangGraph workflow runner)
        with st.spinner("Thinking..."):
            results = run_workflow(user_input)

        # Persist artifacts
        st.session_state.artifacts["research"] = results.get("research")
        st.session_state.artifacts["blog_post"] = results.get("blog_post")
        st.session_state.artifacts["linkedin_posts"] = results.get("linkedin_posts")
        st.session_state.artifacts["image_prompts"] = results.get("image_prompts")
        st.session_state.artifacts["quality"] = results.get("quality")

        # Compose assistant message summary
        summary_lines = [f"Intent: {results['intent']}"]
        if results.get("research"):
            summary_lines.append("• Research summary generated with citations.")
        if results.get("blog_post"):
            summary_lines.append("• SEO blog draft created.")
        if results.get("linkedin_posts"):
            summary_lines.append("• LinkedIn post variants generated.")
        if results.get("image_prompts"):
            summary_lines.append("• Image prompt ideas created.")
        summary_lines.append(f"Quality score: {results['quality']['score']}/100")
        assistant_reply = "\n".join(summary_lines)

        st.session_state.messages.append({"role": "assistant", "content": assistant_reply})
        with st.chat_message("assistant"):
            st.write(assistant_reply)

    st.markdown("---")
    st.subheader("Content Dashboard")

    # Research Panel
    with st.expander("Research Summary", expanded=True):
        research = st.session_state.artifacts.get("research")
        if research:
            st.write(research["summary"])
            st.write("Queries:", research["queries"])
            st.write("Citations:")
            for c in research["citations"]:
                st.markdown(f"- [{c['title']}]({c['url']})")
            st.write("Notes:")
            for n in research["notes"]:
                st.markdown(f"- {n}")
        else:
            st.info("No research yet. Ask for research or enable deep research.")

    # Blog Panel
    with st.expander("SEO Blog Draft", expanded=True):
        blog = st.session_state.artifacts.get("blog_post")
        if blog:
            st.text_input("Title", value=blog["title"], key="blog_title")
            st.text_input("Meta Description", value=blog["meta_description"], key="blog_meta")
            st.write("Keywords:", ", ".join(blog["keywords"]))
            content_md = st.text_area("Markdown Content", value=blog["content_md"], height=300, key="blog_content_md")
            # Update in session if edited
            st.session_state.artifacts["blog_post"]["content_md"] = content_md

            # Export
            export_name = f"blog_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            st.download_button(
                label="Download Blog Markdown",
                data=content_md.encode("utf-8"),
                file_name=export_name,
                mime="text/markdown",
            )
        else:
            st.info("No blog draft yet. Ask for a blog.")

    # LinkedIn Panel
    with st.expander("LinkedIn Post Variants", expanded=True):
        posts = st.session_state.artifacts.get("linkedin_posts")
        if posts:
            for i, p in enumerate(posts, start=1):
                st.text_area(f"Variant {i}", value=p, height=120, key=f"linkedin_variant_{i}")
        else:
            st.info("No LinkedIn posts yet. Ask for LinkedIn content.")

    # Image Prompts Panel
    with st.expander("Image Prompt Ideas", expanded=True):
        prompts = st.session_state.artifacts.get("image_prompts")
        if prompts:
            for i, p in enumerate(prompts, start=1):
                st.text_input(f"Prompt {i}", value=p, key=f"image_prompt_{i}")
            st.caption("Hook DALL·E 3 or other image API here in future iterations.")
        else:
            st.info("No image prompts yet. Ask for image ideas.")

    # Quality Panel
    with st.expander("Quality & Suggestions", expanded=True):
        quality = st.session_state.artifacts.get("quality")
        if quality:
            st.write(f"Quality Score: {quality['score']}/100")
            st.write("Suggestions:")
            for s in quality["suggestions"]:
                st.markdown(f"- {s}")
        else:
            st.info("No quality feedback yet.")


def main():
    st.set_page_config(page_title="Content Marketing Assistant", page_icon="🧠", layout="wide")
    _init_session_state()
    sidebar()
    chat_ui()


if __name__ == "__main__":
    main()
