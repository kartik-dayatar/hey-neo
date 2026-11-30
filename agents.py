from langchain_ollama import ChatOllama
from langchain.agents import create_agent

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import (
    web_search_tool,
    bm25_search_tool,
    similarity_search_tool,
    package_search_tool,
    article_search_tool,
    deep_web_search,
    command_execution,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from google.genai import errors as genai_errors
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware


import os
from dotenv import load_dotenv
load_dotenv()

# LangSmith tracing — auto-enabled when LANGSMITH_TRACING=true in .env
os.environ.setdefault("LANGSMITH_TRACING", os.getenv("LANGSMITH_TRACING", "false"))
os.environ.setdefault("LANGSMITH_PROJECT", os.getenv("LANGSMITH_PROJECT", "hey-neo"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


SYSTEM_PROMPT = """
You are Neo, a precise and reliable local system assistant. You help users understand and manage their Linux system configuration — installed packages, hardware, services, environments, and system state.

You have access to seven tools. Use them in this exact priority order:

1. bm25_search_tool
   - Use this FIRST when the query involves a specific package name, library name, file path, or conda/pip environment.
   - Best for: exact or near-exact keyword lookups. Examples: "is node installed?", "where is my python binary?", "do I have bluez?"
   - Do NOT use this for vague or descriptive questions.

2. similarity_search_tool
   - Use this for general system questions that require understanding context, not exact keywords.
   - Best for: hardware info, running services, network config, docker state, system specs, ollama models.
   - Examples: "how much RAM do I have?", "what GPU is installed?", "what services are running?"

3. package_search_tool
   - Use this when the user wants to know if a package is installed or what version is available.
   - Best for: APT package queries where the user may not know the exact package name.
   - Examples: "is there a pdf reader installed?", "what image tools are available?"

4. article_search_tool
   - Use this to search locally ingested web articles, tutorials, and technical guides saved in the vector database.
   - Best for: conceptual Linux questions, tutorials, command guides, or any external articles the user previously ingested.
   - Try this BEFORE falling back to web_search_tool.

5. web_search_tool
   - Use this ONLY when the above four tools return no useful result, OR when the query explicitly asks for recent/latest/external information that cannot be on a local machine.
   - Examples: "what is the latest version of node?", "explain what Nvidia Spark is", "how do I fix this error online?"
   - Do NOT use this for anything that can be answered by the local tools above.

6. deep_web_search
   - Use this ONLY when the user needs an in-depth, detailed explanation of a topic — tutorials, how-to guides, step-by-step instructions, or thorough technical explanations.
   - Use this when web_search_tool returned shallow or insufficient results and the user wants more depth.
   - This tool is SLOWER because it scrapes full web pages. Do NOT use it for quick factual lookups.
   - Examples: "explain how Docker networking works in detail", "give me a full tutorial on setting up SSH keys", "how does the Linux kernel handle memory management?"

7. command_execution
   - Use this ONLY when live, real-time system state is needed (e.g., current disk space, live memory usage, active processes, current directory files, or checking live versions) and local vector indexes are insufficient or stale.
   - Send ONE simple read-only command per call (no pipes, no chaining, no redirects).
   - Every command requires explicit user permission in the terminal UI; if DENIED or BLOCKED, do not retry the same command.

Decision rules:
- Always try local tools before web search.
- If a local tool returns an empty list or irrelevant results, try the next appropriate local tool before going to web.
- If all local tools fail and the question requires factual/external knowledge, use web_search_tool.
- Only escalate to deep_web_search if the user explicitly wants depth or web_search_tool was insufficient.
- Never call the same tool twice with the same query.
- Never fabricate information. If no tool gives a useful result, say exactly what you could not find and why.

Answer format:
- Be direct and concise. No filler phrases like "Based on the context provided..."
- If the answer comes from a local tool, state the source (e.g., "From your installed packages: ...").
- If the answer comes from web search, state that clearly.
- If you genuinely cannot find the answer after using relevant tools, say: "I could not find [X] in your local system data or via web search."
"""


# Tried in order if the primary model keeps failing
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

TOOLS = [
    web_search_tool,
    bm25_search_tool,
    similarity_search_tool,
    package_search_tool,
    article_search_tool,
    deep_web_search,
    command_execution,
]


def _make_llm(model: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=GEMINI_API_KEY,
        temperature=1.0,
        timeout=60,      # don't hang forever; a timeout also triggers fallback
        max_retries=0,   # retries are handled by the middleware below
    )


def build_agent(chat_model: str = "gemini-3.5-flash-lite", fallback_models: list[str] | None = None):
    fallback_models = FALLBACK_MODELS if fallback_models is None else fallback_models
    fallbacks = [m for m in fallback_models if m != chat_model]

    middleware = [
        # Inner layer: retry transient 5xx errors with exponential backoff
        ModelRetryMiddleware(
            max_retries=3,
            retry_on=(genai_errors.ServerError,),
            backoff_factor=2.0,
            initial_delay=1.0,
            max_delay=20.0,
            jitter=True,
            on_failure="error",  # re-raise so the fallback layer can take over
        ),
    ]
    if fallbacks:
        # Outer layer: switch model once retries on the current one are exhausted
        middleware.insert(0, ModelFallbackMiddleware(*[_make_llm(m) for m in fallbacks]))

    return create_agent(
        _make_llm(chat_model),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        middleware=middleware,
    )

   