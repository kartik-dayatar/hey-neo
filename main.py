"""
main.py -- Hey Neo plain-text mode (no Rich UI)

A minimal REPL that runs the same agent and tools as ui.py but without
any visual flair: no animations, no Rich panels, no streaming display.
Just raw text input/output.  Useful for piping, scripting, or low-bandwidth
SSH sessions.

Entry point:
  python main.py          -> plain text REPL
  python ui.py            -> full immersive terminal UI
"""

from agents import build_agent
from tools import rewrite_query
from ingest.ingest_chat import ingest_chat_session

from langchain_core.messages import HumanMessage, AIMessage

print("\nWhat the problem dude neo is here......! \n")
print("=" * 100)
agent = build_agent()

chat_memory = []
chat_turns: list[tuple[str, str]] = []


def prep_chat_save() -> str:
    session = ""
    for msg in chat_memory:
        session += f"{msg.content}\n"
    return session


while True:

    query = input(">>>")

    if query.lower() in {"exit", "quit"}:
        break

    #rewritten = rewrite_query(query)
    prompt = f"Question: {query}"

    chat_memory.append(HumanMessage(prompt))

    response = agent.invoke({"messages": chat_memory})
    response = response["messages"][-1]

    if isinstance(response.content, list):
        text = next(
            (block["text"] for block in response.content if block.get("type") == "text"),
            "",
        )
    else:
        text = response.content

    print(f"\n{text}\n")

    chat_memory.append(AIMessage(text))
    chat_turns.append((query, text))


print("Have a great time...")
if chat_turns:
    save = input("Want to save this chat session to vector DB? (y/N): ")
    if save.strip().lower() in {"y", "yes"}:
        try:
            total_points, session_id = ingest_chat_session(chat_turns)
            print(f"Saved {len(chat_turns)} turn(s) ({total_points} vector(s)) to chat_history (session {session_id[:8]}).")
        except Exception as exc:
            print(f"Failed to save chat session: {exc}")
