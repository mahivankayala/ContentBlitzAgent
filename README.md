# LangGraph-based Content Marketing Assistant (Streamlit UI)

A multi-agent AI system for content marketing built with LangGraph and Streamlit. The app supports research-first workflows, SEO blogs, LinkedIn posts, and image prompt generation. It includes placeholders for OpenAI (GPT-4) and SERP API keys.

Note: This README outlines the full implementation plan and architecture prior to coding. Keys are provided as placeholders and should be supplied by the user at runtime or via environment files.

1) Goals and scope
- Deliver an MVP multi-agent content system that:
  - Accepts natural-language requests via Streamlit chat UI
  - Routes intent to specialized agents using LangGraph
  - Performs web research via SERP API and synthesizes findings
  - Generates SEO-optimized blogs, LinkedIn posts, and images (prompt builder)
  - Preserves conversation context and supports iterative refinement
  - Exposes configuration placeholders for OPENAI_API_KEY and SERPAPI_API_KEY
- Build a clean, extensible architecture matching the sample structure and leaving hooks for advanced features (LangSmith, Redis memory, Docker, fallback LLMs, CMS export)

2) High-level architecture
- UI: Streamlit single-page app with:
  - Sidebar: API key inputs (OpenAI, SERP), configuration toggles (models, max tokens)
  - Main area: Chat interface; content dashboard with preview/edit panels; export tools
- Orchestration: LangGraph workflow coordinating six agents
- Agents:
  1) Query Handler: intent classification + routing
  2) Deep Research: SERP search, fetch, extract, summarize, cite
  3) SEO Blog Writer: outline, draft, SEO headers, meta, internal linking suggestions
  4) LinkedIn Writer: hook-first structure, CTA, hashtag strategy
  5) Image Generator: prompt optimizer (DALL·E 3-ready; stub initially)
  6) Content Strategist: organizes research into structured artifacts and ensures consistency
- State management: LangGraph state (typed), in-memory for MVP; optional Redis later
- Integrations: OpenAI for text; SERP API for search; optional DALL·E 3 for images
- Quality pipeline: content optimization and quality scoring stage before final output
- Error handling: retries, timeouts, structured error propagation and user-facing messages

3) Project structure (MVP)
contentalchemy/
- src/
  - agents/
    - query_handler.py
    - research_agent.py
    - blog_writer.py
    - linkedin_writer.py
    - image_generator.py
    - content_strategist.py
  - core/
    - config.py           (Pydantic settings; loads env, supports .env/.yaml)
    - router.py           (LLM/heuristic router utilities)
    - workflow.py         (graph composition helpers)
  - integrations/
    - openai_client.py    (chat completions wrapper)
    - serp_client.py      (SERP API wrapper + fetch utilities)
    - image_clients.py    (DALL·E 3 stub; later implement)
  - web_app/
    - streamlit_app.py    (Streamlit UI)
    - components/         (UI subcomponents: chat panel, content editor, export buttons)
    - static/
  - utils/
    - content_optimization.py  (SEO, voice/style, headers)
    - quality_validation.py     (scores, checks)
    - export_tools.py           (export markdown/json; PDF later)
  - workflow/
    - langgraph_workflow.py     (graph build and compile)
    - state_management.py       (Typed state and persistence adapters)
- tests/
  - unit/
  - integration/
  - e2e/
- config/
  - development.yaml
  - production.yaml
  - services.yaml
- docs/
  - architecture.md
  - api_documentation.md
  - deployment_guide.md
- requirements.txt
- .env.example         (OPENAI_API_KEY=, SERPAPI_API_KEY= placeholders)
- README.md
- docker-compose.yml   (optional later)

4) Technology choices
- Python 3.11+
- LangGraph for orchestration
- OpenAI API (GPT-4 family) for LLM
- SERP API for web search
- Streamlit for UI
- httpx for HTTP, pydantic for config, tenacity for retries, structlog/logging
- Optional: LangSmith for tracing, Redis for memory, pytest for tests

5) LangGraph design
- State schema (TypedDict or pydantic):
  - user_input: str
  - messages: list[dict]         (chat history)
  - intent: Literal["research","blog","linkedin","image","strategy","unknown"]
  - research: dict               (queries, sources, notes, citations)
  - artifacts: dict              (blog_post, linkedin_post, image_prompts, meta)
  - quality: dict                (scores, flags, suggestions)
  - meta: dict                   (model, temperature, user_id, session_id)
  - errors: list[str]
- Nodes:
  - query_handler_node: classify intent, attach task spec
  - deep_research_node: SERP → fetch top N → clean → summarize → citations
  - seo_blog_writer_node: outline → draft → SEO enrichment → meta description
  - linkedin_writer_node: variations by tone/length → hashtags
  - image_generator_node: prompt optimizer; returns prompt list; optional DALL·E call later
  - content_strategist_node: consolidate, ensure voice/style; produce final artifacts
  - quality_pipeline_node: run checks, scoring; suggest edits
- Edges (conditional routing):
  - start → query_handler
  - query_handler → (research|blog|linkedin|image|strategy)
    - research → content_strategist → quality_pipeline → end
    - blog → deep_research (if required) → blog_writer → content_strategist → quality_pipeline → end
    - linkedin → deep_research (optional) → linkedin_writer → content_strategist → quality_pipeline → end
    - image → image_generator → end
    - strategy → content_strategist → quality_pipeline → end
- Observability:
  - Structured logs per node, state snapshots, timings
  - Optional LangSmith traces via environment flag

6) Prompts and content policies
- Prompt templates:
  - Router prompt: classify intent and parameters (topic, tone, audience, length, SEO keywords)
  - Research prompt: extraction schema with source attribution
  - Blog prompt: outline-first, then section-by-section constrained generation with SEO checklist
  - LinkedIn prompt: hook, value, CTA, 3–7 hashtags; length constraints
  - Image prompt: scene, style, lighting, camera; brand keywords
  - Strategist prompt: unify voice/style, deduplicate, finalize structure
  - Quality prompt: rate on dimensions; produce actionable suggestions
- Guardrails:
  - Cite sources; avoid hallucinations; flag low-confidence claims
  - Refuse unsafe content; comply with platform policies

7) UI flows (Streamlit)
- Sidebar:
  - API keys: text_input placeholders for OPENAI_API_KEY and SERPAPI_API_KEY
  - Model and settings: model dropdown (gpt-4, gpt-4o), temperature, max tokens
  - Toggles: use LangSmith, enable deep research, safe mode
- Main:
  - Chat tab: history, input box, send; streaming responses from LangGraph runner
  - Content dashboard tab:
    - Panels: Research summary with citations, Blog draft editor, LinkedIn post variants, Image prompt list
    - Edit boxes with “Apply suggestions”, “Regenerate section”, “Improve SEO” actions
  - Exports tab: download markdown/json; copy to clipboard; stub for CMS integrations
- State:
  - st.session_state for keys, config, and conversation state
  - Persist last artifacts for re-edit and regeneration

8) Configuration and secrets
- .env.example placeholders:
  - OPENAI_API_KEY=
  - SERPAPI_API_KEY=
  - LANGCHAIN_TRACING_V2= (optional)
  - LANGCHAIN_API_KEY= (optional)
- config/services.yaml: model names, SERP endpoints, default limits
- Config loader order: Streamlit secrets → env vars → YAML defaults
- Keys can be pasted in UI to set at runtime; respect precedence

9) Implementation plan (phased)
- Phase 0 – Tooling and scaffolding
  - Create repo structure as above
  - Add requirements.txt:
    - langgraph, openai, streamlit, httpx, pydantic, python-dotenv, tenacity, structlog, beautifulsoup4, lxml, tiktoken, pyyaml, rich, pytest, pytest-asyncio
  - Add .env.example with API placeholders
  - Add README with setup instructions
- Phase 1 – Integrations and config
  - openai_client.py: chat wrapper with streaming support, retries, error types
  - serp_client.py: search endpoint, rate limiting, result normalization; fetch_url and extract_text helpers
  - config.py: Pydantic Settings for keys and toggles; loader merges env/secrets/yaml
- Phase 2 – Agent nodes
  - query_handler.py: intent classification (LLM or heuristic rules)
  - research_agent.py: pipeline (SERP → fetch → clean → summarize → cite)
  - blog_writer.py: outline-first generation and SEO enrichment
  - linkedin_writer.py: multiple variants by tone/length
  - image_generator.py: prompt optimizer; return prompts; optionally call DALL·E later
  - content_strategist.py: consolidate and format artifacts
- Phase 3 – LangGraph workflow
  - state_management.py: State type and helpers
  - langgraph_workflow.py: assemble nodes and conditional edges; compile and expose a run() API with streaming
  - workflow.py: domain-specific “tasks” to invoke the graph for chat and structured requests
- Phase 4 – Quality pipeline
  - content_optimization.py: SEO keyword check, header hierarchy, internal link suggestions
  - quality_validation.py: scoring rubric, style/brand checks, improvement suggestions
- Phase 5 – Streamlit UI
  - streamlit_app.py: sidebar controls; chat; content dashboard; streaming display; regenerate/edit flows
  - components/: modular UI pieces (message list, editors, export buttons)
  - export_tools.py: download as markdown/json
- Phase 6 – Testing and reliability
  - Unit tests for integrations, prompts, and agents with deterministic seeds and mocks
  - Integration tests simulating an end-to-end request
  - Error handling: timeouts; retries with backoff; user-visible error banners
- Phase 7 – Docs and packaging
  - docs/architecture.md: diagrams and flows
  - docs/api_documentation.md: internal APIs and node specs
  - docs/deployment_guide.md: local, Docker, Streamlit Cloud
  - README.md: quickstart, env config, usage examples
- Optional Phase 8 – Advanced features
  - Fallback providers (Perplexity, Claude, Gemini) and circuit breaker
  - Redis memory and session store; long-term memory slots
  - CMS export: WordPress/Medium/Notion adapters
  - LangSmith tracing and metrics
  - Dockerfile + docker-compose with Redis

10) Error handling and resilience
- Tenacity retries for LLM and SERP calls; exponential backoff
- Structured error types per integration
- Partial output preservation; user-facing recovery actions (retry, skip step)
- Input validation and max-length enforcement

11) Performance and cost controls
- Caching: SERP query cache and fetched page cache (in-memory/MVP)
- Token budgeting and summarization strategies
- Top-K control for research; adaptive depth based on user toggle
- Streaming LLM responses and incremental rendering in Streamlit

12) Acceptance criteria (MVP)
- Users can paste keys or use .env for OPENAI_API_KEY and SERPAPI_API_KEY
- Chat interface runs a LangGraph workflow and returns:
  - Research summary with at least 3 cited sources
  - SEO blog draft (H1, H2/H3, meta, keywords)
  - LinkedIn posts (2+ variants with hashtags)
  - Image prompt proposals (3+) aligned with topic
- Content strategist consolidates outputs with consistent voice
- Quality pipeline returns a score and actionable suggestions
- Export of blog and LinkedIn content to markdown
- Clear error messages on API failures with retry option

13) Risks and mitigations
- Hallucinations → enforce citation-first workflows and research summaries
- SERP rate limits → caching, configurable delays, backoff
- Token overruns → chunked generation and summarization
- UI latency → streaming and progressive rendering
- Prompt instability → version prompts; regression tests with golden outputs

14) Milestones and timeline (indicative)
- Day 1–2: Scaffolding, config, integrations
- Day 3–4: Agents (research, blog, LinkedIn), prompts
- Day 5: LangGraph workflow and streaming
- Day 6: Streamlit UI and exports
- Day 7: Quality pipeline, tests, docs

15) Configuration placeholders
- .env.example:
  - OPENAI_API_KEY=
  - SERPAPI_API_KEY=
- Streamlit sidebar: two text_input fields to set keys at runtime and store in st.session_state
- Config precedence: sidebar input > Streamlit secrets > env vars > YAML
