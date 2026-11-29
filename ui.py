"""
ui.py -- Hey Neo immersive terminal UI

Owns ALL visual rendering:
  - Matrix-decode intro animation (left-to-right, character-depth staging)
  - Thinking / tool-call trace panel with live reasoning token stream
  - Two-phase streaming: Phase A (trace) commits permanently, Phase B (response) follows
  - Chat history persistence via ingest_chat_turn
  - Input prompt with separator
  - Exit panel with session stats

Entry points:
  python ui.py            -> full immersive terminal UI with streaming
  python ui.py --mock     -> demo only (no API calls, animated mock)
  python main.py          -> plain text mode, no UI elements
"""

import sys
import time
import random
import copy
import json
from contextlib import contextmanager
from typing import TypedDict

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text
from rich.theme import Theme
from rich.table import Table
from rich.columns import Columns
from rich import box

# ─────────────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────────────
NEO_THEME = Theme({
    "neo.prompt":    "bold color(51)",
    "neo.tag":       "bold color(159)",
    "neo.hint":      "color(146) dim",
    "neo.exit":      "bold color(196)",
    "neo.think.hdr": "bold color(99)",
    "neo.think.txt": "color(153)",
    "neo.tool":      "bold color(214)",
    "neo.tool.arg":  "color(222) dim",
    "neo.ok":        "color(82)",
    "neo.err":       "color(203)",
    "neo.sep":       "color(237)",
    "neo.shadow":    "color(57) dim",
    "neo.model":     "bold color(45)",
    "neo.stat":      "color(109)",
    "neo.stat.val":  "bold color(159)",
    "neo.rewrite":   "dim italic color(109)",
})

console = Console(theme=NEO_THEME, highlight=False)

# ─────────────────────────────────────────────────────────────────────────────
# Logo data
# ─────────────────────────────────────────────────────────────────────────────
_LOGO_LINES = [
    "  ███╗   ██╗███████╗ ██████╗ ",
    "  ████╗  ██║██╔════╝██╔═══██╗",
    "  ██╔██╗ ██║█████╗  ██║   ██║",
    "  ██║╚██╗██║██╔══╝  ██║   ██║",
    "  ██║ ╚████║███████╗╚██████╔╝",
    "  ╚═╝  ╚═══╝╚══════╝ ╚═════╝ ",
]
_TAGLINE = "  Your local Linux intelligence."
_GLITCH  = list("█▓▒░▄▀■□▪▫◆◇○●▲▼◀▶╔╗╚╝║═╠╣╦╩╬┌┐└┘│─≡≈∑∞")

EXIT_COMMANDS = {"/exit", "/quit", "exit", "quit"}

_DEPTH_STAGES = ["░", "▒", "▓"]
_SETTLED_CLR  = "bold color(51)"
_STAGE_CLR    = "color(51)"
_GLITCH_CLR   = "color(238)"


# ─────────────────────────────────────────────────────────────────────────────
# Intro animation
# ─────────────────────────────────────────────────────────────────────────────

def animate_intro() -> None:
    """3-phase animated intro: matrix-decode logo -> typewriter tagline -> hint panel."""
    FRAMES       = 36
    FRAME_DELAY  = 0.046
    STAGE_FRAMES = 3
    STAGE_WIDTH  = STAGE_FRAMES / FRAMES
    max_col = max(len(line) - 1 for line in _LOGO_LINES)

    def _frame(progress: float) -> Text:
        out = Text()
        for line in _LOGO_LINES:
            for col, ch in enumerate(line):
                if ch == " ":
                    out.append(" ")
                    continue
                reveal_at = col / max_col if max_col > 0 else 0.0
                if progress < reveal_at:
                    out.append(random.choice(_GLITCH), style=_GLITCH_CLR)
                else:
                    age       = progress - reveal_at
                    stage_idx = int(age / STAGE_WIDTH)
                    if stage_idx < len(_DEPTH_STAGES):
                        out.append(_DEPTH_STAGES[stage_idx], style=_STAGE_CLR)
                    else:
                        out.append(ch, style=_SETTLED_CLR)
            out.append("\n")
        return out

    with Live(_frame(0.0), console=console, refresh_per_second=30, transient=False) as live:
        for i in range(FRAMES + 1):
            live.update(_frame(i / FRAMES))
            time.sleep(FRAME_DELAY)

    sys.stdout.write("\n")
    for ch in _TAGLINE:
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(0.028)
    sys.stdout.write("\n\n")
    sys.stdout.flush()

    console.print(
        Panel(
            "[neo.hint]Ask anything about your system — packages, hardware, services, configs.\n"
            "Type [bold color(51)]/exit[/bold color(51)] to quit.[/neo.hint]",
            border_style="color(57)",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# Input
# ─────────────────────────────────────────────────────────────────────────────

def get_user_input() -> str:
    console.print(Rule(style="neo.sep"))
    return console.input("[neo.prompt]  You >[/neo.prompt]  ").strip()


def is_exit_command(text: str) -> bool:
    return text.lower() in EXIT_COMMANDS


# ─────────────────────────────────────────────────────────────────────────────
# Thinking trace
# ─────────────────────────────────────────────────────────────────────────────

_STEP_STYLE = {
    "think": ("💭", "neo.think.txt"),
    "tool":  ("⚡", "neo.tool"),
    "done":  ("❆", "neo.ok"),
    "error": ("✗", "neo.err"),
    "rewrite": ("✎", "neo.rewrite"),
    "model": ("◈", "neo.model"),
}


class _MockStep(TypedDict, total=False):
    type:   str
    label:  str
    detail: str
    _delay: float


_MAX_REASON = 500  # sliding window: show last N chars of reasoning text

# ── Loading animation frames ──
# Cycles through these while waiting for the first token from the model.
_LOADING_FRAMES = [
    "  ◆  ░░░░░░░░░░  ",
    "  ◆  ▒░░░░░░░░░  ",
    "  ◆  ▓▒░░░░░░░░  ",
    "  ◆  █▓▒░░░░░░░  ",
    "  ◆  ░█▓▒░░░░░░  ",
    "  ◆  ░░█▓▒░░░░░  ",
    "  ◆  ░░░█▓▒░░░░  ",
    "  ◆  ░░░░█▓▒░░░  ",
    "  ◆  ░░░░░█▓▒░░  ",
    "  ◆  ░░░░░░█▓▒░  ",
    "  ◆  ░░░░░░░█▓▒  ",
    "  ◆  ░░░░░░░░█▓  ",
    "  ◆  ░░░░░░░░░█  ",
    "  ◆  ░░░░░░░░░░  ",
]
_LOADING_TIPS = [
    "Searching local indexes...",
    "Querying knowledge base...",
    "Analyzing your system context...",
    "Routing to best tool...",
    "Processing your question...",
]


def _build_loading(frame_idx: int, elapsed: float) -> Text:
    """Build the animated loading indicator shown while waiting for first token."""
    out = Text()
    frame = _LOADING_FRAMES[frame_idx % len(_LOADING_FRAMES)]
    out.append(frame, style="neo.think.hdr")
    out.append("\n\n", style="neo.think.txt")

    # Rotate tips every 3 seconds
    tip_idx = int(elapsed / 3.0) % len(_LOADING_TIPS)
    out.append("  ┊ ", style="neo.sep")
    out.append(_LOADING_TIPS[tip_idx], style="neo.think.txt dim")
    out.append("\n")

    # Show elapsed time after 2 seconds
    if elapsed >= 2.0:
        out.append("  ┊ ", style="neo.sep")
        out.append(f"{elapsed:.1f}s", style="dim")
        out.append("\n")

    return out


def _build_thinking(steps: list, reasoning: str = "") -> Text:
    out = Text()
    out.append("  ◆ ", style="neo.think.hdr")
    out.append("THINKING\n\n", style="neo.think.txt")

    # Live reasoning stream — sliding window of the last _MAX_REASON chars
    if reasoning:
        snippet = reasoning[-_MAX_REASON:]
        # Trim to nearest newline so we don't split mid-sentence
        if len(reasoning) > _MAX_REASON and "\n" in snippet:
            snippet = snippet[snippet.index("\n") + 1:]
        out.append("  ┊ ", style="neo.sep")
        out.append("internal monologue\n", style="dim")
        for line in snippet.splitlines():
            line = line.strip()
            if line:
                out.append("  │  ", style="neo.sep")
                out.append(f"{line[:110]}\n", style="neo.think.txt dim")
        out.append("\n")

    for step in steps:
        stype       = step.get("type", "think")
        icon, style = _STEP_STYLE.get(stype, ("·", "white"))
        label       = step.get("label", "")
        detail      = step.get("detail", "")
        out.append(f"  {icon}  ", style=style)
        out.append(label, style=f"bold {style}")
        if detail:
            out.append("  ›  ", style="dim")
            out.append(f'"{detail}"', style="neo.tool.arg")
        out.append("\n")
    return out


def show_thinking(steps: list) -> None:
    shown: list = []
    with Live(_build_thinking([]), console=console,
              refresh_per_second=15, transient=False) as live:
        for step in steps:
            delay = step.get("_delay", 0.4)
            time.sleep(delay)
            shown.append(step)
            live.update(_build_thinking(shown))
        time.sleep(0.35)
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# Panel factories
# ─────────────────────────────────────────────────────────────────────────────

def _chunk_text(raw) -> str:
    """Normalise chunk.content to a plain string.

    The Gemini API (and some other providers) may return content as:
      - str                          → return as-is
      - list[str]                    → join them
      - list[dict]  (content parts)  → extract each part's 'text' key
    """
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(raw) if raw else ""


def _neo_panel(content: str) -> Panel:
    # Guard: content should always be str, but normalise defensively
    if not isinstance(content, str):
        content = _chunk_text(content)
    return Panel(
        Markdown(content) if content.strip() else Text("▋"),
        title="[neo.tag]  Neo  [/neo.tag]",
        border_style="color(57)",
        box=box.ROUNDED,
        padding=(1, 2),
    )


def _think_panel(steps: list, reasoning: str = "") -> Panel:
    return Panel(
        _build_thinking(steps, reasoning) if (steps or reasoning) else Text(""),
        border_style="color(99)",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def stream_response(text: str, delay: float = 0.045) -> None:
    words = text.split()
    accumulated = ""
    with Live(_neo_panel("▋"), console=console,
              refresh_per_second=20, transient=False) as live:
        for word in words:
            accumulated += word + " "
            live.update(_neo_panel(accumulated.rstrip()))
            time.sleep(delay)
    console.print()


def show_response(response: str) -> None:
    console.print(_neo_panel(response))
    console.print()


# ─────────────────────────────────────────────────────────────────────────────
# Exit
# ─────────────────────────────────────────────────────────────────────────────

def _format_duration(seconds: float) -> str:
    """Format seconds into a human-readable duration string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = int(seconds // 60)
    secs    = int(seconds % 60)
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours = int(minutes // 60)
    mins  = minutes % 60
    return f"{hours}h {mins}m"


def show_exit(turn_count: int = 0, session_start: float | None = None) -> None:
    console.print()

    # Build session stats line
    stats_line = ""
    if turn_count > 0 or session_start is not None:
        parts = []
        if turn_count > 0:
            parts.append(f"[neo.stat.val]{turn_count}[/neo.stat.val] [neo.stat]{'turn' if turn_count == 1 else 'turns'}[/neo.stat]")
        if session_start is not None:
            elapsed = time.time() - session_start
            parts.append(f"[neo.stat.val]{_format_duration(elapsed)}[/neo.stat.val] [neo.stat]session[/neo.stat]")
        stats_line = "  ".join(parts) + "\n"

    console.print(
        Panel(
            f"{stats_line}"
            "[neo.exit]Session ended.[/neo.exit]\n"
            "[neo.hint]Stay curious. — Neo[/neo.hint]",
            border_style="color(196)",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


@contextmanager
def thinking_spinner(message: str = "Neo is thinking..."):
    with console.status(f"[neo.think.txt]{message}[/neo.think.txt]", spinner="dots"):
        yield


# ─────────────────────────────────────────────────────────────────────────────
# Real-mode streaming loop
#
# Phase A — Thinking trace
#   transient=False commits the panel permanently to the terminal when it exits.
#   The trace shows: live reasoning tokens (sliding window) + tool call names.
#
# Phase B — Response streaming
#   A second Live block starts after Phase A exits.
#   Both phases share one generator iterator — Python generators preserve state
#   across context managers, so Phase B continues exactly where Phase A stopped.
# ─────────────────────────────────────────────────────────────────────────────

def _run_real_mode() -> None:
    from langchain_core.messages import AIMessageChunk
    from agents import build_agent
    from tools import rewrite_query, set_approval_handler
    # from ingest.ingest_chat import ingest_chat_turn  # paused for now

    active_live: Live | None = None

    def _ui_command_approval(command: str, verdict: str, reason: str) -> bool:
        """Pause any active Rich Live display, prompt the user for permission, and resume."""
        if active_live is not None:
            active_live.stop()
        try:
            badge = "[neo.ok]SAFE READ-ONLY[/neo.ok]" if verdict == "allow" else "[neo.tool]NEEDS REVIEW[/neo.tool]"
            console.print()
            console.print(
                Panel(
                    f"[bold white]Command:[/bold white] [neo.tool]{command}[/neo.tool]\n"
                    f"[bold white]Status:[/bold white]  {badge} [dim]({reason})[/dim]",
                    title="[neo.tool]  ⚠ Command Permission Request  [/neo.tool]",
                    border_style="color(214)",
                    box=box.ROUNDED,
                    padding=(0, 2),
                )
            )
            answer = console.input("[neo.prompt]  Allow execution? (y/N) > [/neo.prompt]").strip().lower()
            console.print()
            return answer in {"y", "yes"}
        finally:
            if active_live is not None:
                active_live.start()

    set_approval_handler(_ui_command_approval)
    animate_intro()

    session_start = time.time()
    turn_count    = 0
    agent         = None   # lazy-built on first query
    chat_turns: list[tuple[str, str]] = []

    def _prompt_save_session() -> None:
        if not chat_turns:
            return
        try:
            answer = console.input(
                "[neo.prompt]  Save this chat session to vector DB? (y/N) > [/neo.prompt]"
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            console.print()
            return
        if answer not in {"y", "yes"}:
            return
        from ingest.ingest_chat import ingest_chat_session
        try:
            with console.status(
                "[neo.think.txt]  ◆  Saving chat session to Qdrant...[/neo.think.txt]",
                spinner="dots",
                spinner_style="color(99)",
            ):
                total_points, session_id = ingest_chat_session(chat_turns)
            console.print(
                f"  [neo.ok]❆  Saved {len(chat_turns)} turn(s) ({total_points} vector(s)) "
                f"to chat_history (session {session_id[:8]}).[/neo.ok]"
            )
        except Exception as exc:
            console.print(f"  [neo.err]✗  Failed to save chat session: {exc}[/neo.err]")

    while True:
        try:
            user_input = get_user_input()

            if not user_input:
                continue

            if is_exit_command(user_input):
                _prompt_save_session()
                show_exit(turn_count, session_start)
                break

            turn_count += 1

            # Phase 0: Rewrite query + build agent (once)
            with console.status(
                "[neo.think.txt]  ◆  Neo is thinking...[/neo.think.txt]",
                spinner="dots",
                spinner_style="color(99)",
            ):
                rewritten = rewrite_query(user_input)
                if agent is None:
                    agent = build_agent()

            # Show rewritten query if it differs meaningfully
            if rewritten.strip().lower() != user_input.strip().lower():
                console.print(
                    f"  [neo.rewrite]  ✎  Interpreted as: \"{rewritten[:100]}\"[/neo.rewrite]"
                )
                console.print()

            prompt = f"Question: {rewritten}"
            inputs = {"messages": [{"role": "user", "content": prompt}]}

            # Shared iterator — state is preserved across both Live blocks
            stream_iter     = iter(agent.stream(inputs, stream_mode="messages"))
            trace_steps:    list = []
            seen_tool_ids:  set  = set()
            reasoning_text: str  = ""   # accumulated thinking tokens
            first_content:  str  = ""   # first answer chunk, bridges A → B
            got_first_event = False      # tracks if any chunk has arrived yet
            # Tool-call arg accumulation: args stream in as JSON fragments
            # keyed by the tool's positional index in the tool_calls array.
            tool_idx_to_step: dict = {}  # index → position inside trace_steps
            tool_args_acc:    dict = {}  # index → accumulated raw JSON string

            # ── Phase A: Loading animation → Thinking trace ───────────────────
            # Starts with an animated loading bar. Once the first chunk arrives
            # from the model, transitions into the full thinking trace panel.
            # Exits (and permanently commits) when first answer token arrives.
            loading_start = time.time()
            frame_idx     = 0

            with Live(
                Panel(
                    _build_loading(0, 0.0),
                    border_style="color(99)",
                    box=box.ROUNDED,
                    padding=(0, 1),
                ),
                console=console,
                refresh_per_second=12,
                transient=False,
            ) as live_trace:
                active_live = live_trace

                for chunk, metadata in stream_iter:

                    # ── Filter: only process chunks from the model node ───────
                    # Skip chunks from the "tools" node (raw tool output) to
                    # avoid leaking verbose tool results into the trace panel.
                    node_name = metadata.get("langgraph_node", "")
                    if node_name == "tools":
                        continue

                    # ── Loading animation (before first meaningful event) ─────
                    if not got_first_event:
                        # Check if this chunk has anything meaningful
                        has_reasoning = (
                            hasattr(chunk, "additional_kwargs")
                            and chunk.additional_kwargs
                            and chunk.additional_kwargs.get("reasoning_content", "")
                        )
                        has_tool_call = bool(getattr(chunk, "tool_call_chunks", None))
                        has_content   = bool(_chunk_text(getattr(chunk, "content", "") or ""))

                        if has_reasoning or has_tool_call or has_content:
                            got_first_event = True
                            # Transition: replace loading with thinking panel
                            live_trace.update(_think_panel(trace_steps, reasoning_text))
                        else:
                            # Still waiting — advance the loading animation
                            elapsed = time.time() - loading_start
                            frame_idx += 1
                            live_trace.update(
                                Panel(
                                    _build_loading(frame_idx, elapsed),
                                    border_style="color(99)",
                                    box=box.ROUNDED,
                                    padding=(0, 1),
                                )
                            )
                            continue

                    # 1. Reasoning tokens — stream into dim monologue window
                    reasoning = ""
                    if hasattr(chunk, "additional_kwargs") and chunk.additional_kwargs:
                        reasoning = chunk.additional_kwargs.get("reasoning_content", "")
                    if reasoning:
                        reasoning_text += reasoning
                        live_trace.update(_think_panel(trace_steps, reasoning_text))

                    # 2. Tool call planning + live arg streaming
                    #
                    # Tool calls arrive as a stream of small chunks:
                    #   - First chunk for a tool: has `id`, `name`, `index`, partial `args`
                    #   - Follow-up chunks:        have only `index` + more `args` fragments
                    # We accumulate args by index, try to parse JSON, and update the
                    # trace step's `detail` live so the user sees the query as it types in.
                    tc_chunks = getattr(chunk, "tool_call_chunks", None) or []
                    need_redraw = False
                    for tc in tc_chunks:
                        tc_id     = (tc.get("id") or "").strip()
                        name      = (tc.get("name") or "").strip()
                        idx       = tc.get("index", 0)
                        args_frag = tc.get("args", "") or ""

                        # — New tool call: register it
                        if tc_id and tc_id not in seen_tool_ids and name:
                            seen_tool_ids.add(tc_id)
                            tool_args_acc[idx]    = args_frag
                            tool_idx_to_step[idx] = len(trace_steps)
                            trace_steps.append({"type": "tool", "label": name, "detail": ""})
                            need_redraw = True

                        # — Streaming args fragment: accumulate and try to parse
                        elif args_frag and idx in tool_args_acc:
                            tool_args_acc[idx] += args_frag
                            raw = tool_args_acc[idx]
                            # Attempt JSON parse — gives clean value when complete
                            detail = ""
                            try:
                                parsed = json.loads(raw)
                                # Extract the first (usually only) argument value
                                detail = str(next(iter(parsed.values()), ""))
                            except (json.JSONDecodeError, StopIteration):
                                # JSON not complete yet — show a clean partial preview
                                detail = raw.lstrip('{"  ').rstrip('"')
                            detail = detail[:80].strip()
                            step_pos = tool_idx_to_step.get(idx)
                            if step_pos is not None and detail:
                                trace_steps[step_pos]["detail"] = detail
                                need_redraw = True

                    if need_redraw:
                        live_trace.update(_think_panel(trace_steps, reasoning_text))

                    # 3. First answer chunk → finalise trace, hand off to Phase B
                    # _chunk_text normalises list-of-parts (Gemini/Gemma) → plain str
                    content = _chunk_text(getattr(chunk, "content", "") or "")
                    if content and isinstance(chunk, AIMessageChunk) and not tc_chunks:
                        trace_steps.append({"type": "done", "label": "Synthesising answer..."})
                        live_trace.update(_think_panel(trace_steps, reasoning_text))
                        time.sleep(0.15)
                        first_content = content
                        break

            # Trace panel permanently committed to terminal ↑
            active_live = None
            console.print()

            # ── Phase B: Response streaming ───────────────────────────────────
            # stream_iter continues from where Phase A stopped.
            # Filter: only render chunks from the "model" node with real text
            # content, skipping tool-call argument fragments and tool outputs.
            accumulated = first_content
            with Live(
                _neo_panel(accumulated or "▋"),
                console=console,
                refresh_per_second=20,
                transient=False,
            ) as live_resp:

                if accumulated:
                    live_resp.update(_neo_panel(accumulated))

                for chunk, metadata in stream_iter:
                    # Skip tool node output (raw tool results)
                    if metadata.get("langgraph_node", "") == "tools":
                        continue
                    content = _chunk_text(getattr(chunk, "content", "") or "")
                    # Only render actual text content, not tool-call arg chunks
                    tc_chunks = getattr(chunk, "tool_call_chunks", None) or []
                    if content and isinstance(chunk, AIMessageChunk) and not tc_chunks:
                        accumulated += content
                        live_resp.update(_neo_panel(accumulated))

            console.print()

            if accumulated.strip():
                chat_turns.append((user_input, accumulated))

        except KeyboardInterrupt:
            _prompt_save_session()
            show_exit(turn_count, session_start)
            break
        except Exception as e:
            console.print(
                Panel(
                    f"[neo.err]Error: {e}[/neo.err]",
                    border_style="color(203)",
                    box=box.ROUNDED,
                    padding=(0, 2),
                )
            )
            console.print()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    _USE_MOCK = "--mock" in sys.argv

    if _USE_MOCK:
        class _MockScenario(TypedDict):
            steps: list[_MockStep]
            response: str

        _MOCK_SCENARIOS: list[_MockScenario] = [
            {
                "steps": [
                    {"type": "think", "label": "Analyzing query...",                               "_delay": 0.35},
                    {"type": "tool",  "label": "bm25_search_tool",      "detail": "node version",  "_delay": 0.75},
                    {"type": "tool",  "label": "similarity_search_tool", "detail": "node on PATH",  "_delay": 0.85},
                    {"type": "done",  "label": "Synthesizing from 5 results...",                    "_delay": 0.45},
                ],
                "response": (
                    "**Node.js** is installed on your system.\n\n"
                    "| Field   | Value |\n"
                    "|---------|-------|\n"
                    "| Version | `18.17.0` |\n"
                    "| Path    | `/usr/bin/node` |\n"
                    "| Source  | APT |\n\n"
                    "The binary is on your `$PATH`."
                ),
            },
            {
                "steps": [
                    {"type": "think", "label": "Query needs hardware context.",                     "_delay": 0.30},
                    {"type": "tool",  "label": "similarity_search_tool", "detail": "RAM memory",   "_delay": 0.80},
                    {"type": "done",  "label": "Found hardware snapshot.",                          "_delay": 0.35},
                ],
                "response": (
                    "Your system has **16 GB RAM**.\n\n"
                    "- Used: `4.2 GB`\n"
                    "- Free: `11.8 GB`\n"
                    "- Swap: `2 GB` (0 % used)"
                ),
            },
            {
                "steps": [
                    {"type": "think", "label": "Checking all local indexes...",                    "_delay": 0.40},
                    {"type": "tool",  "label": "bm25_search_tool",      "detail": "config",        "_delay": 0.65},
                    {"type": "tool",  "label": "similarity_search_tool", "detail": "config files",  "_delay": 0.70},
                    {"type": "tool",  "label": "web_search_tool",        "detail": "Linux config",  "_delay": 0.95},
                    {"type": "error", "label": "No relevant results found.",                        "_delay": 0.40},
                ],
                "response": "I could not find any information about that in your local system data or via web search.",
            },
        ]
        _idx = 0

        animate_intro()

        while True:
            try:
                user_input = get_user_input()
                if not user_input:
                    continue
                if is_exit_command(user_input):
                    show_exit()
                    break
                scenario = _MOCK_SCENARIOS[_idx % len(_MOCK_SCENARIOS)]
                _idx += 1
                show_thinking(copy.deepcopy(scenario["steps"]))
                stream_response(scenario["response"])
            except KeyboardInterrupt:
                show_exit()
                break

    else:
        _run_real_mode()
