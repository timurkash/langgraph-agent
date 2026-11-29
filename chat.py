"""Интерактивный чат с агентом: python chat.py

Память сохраняется внутри одной сессии (InMemorySaver + thread_id).
Команды: /reset — начать заново, /exit или Ctrl-D — выход.
"""

from __future__ import annotations

import sys
import uuid

from langchain_core.messages import AIMessage, ToolMessage

from agent import PROVIDER, build_graph

try:  # новые версии
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:  # старые версии
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver


def render(msg) -> None:
    if isinstance(msg, ToolMessage):
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        first = text.splitlines()[0] if text else "(пусто)"
        if len(first) > 160:
            first = first[:160] + "…"
        print(f"  [tool:{msg.name}] {first}")
    elif isinstance(msg, AIMessage):
        calls = getattr(msg, "tool_calls", None) or []
        if calls:
            for c in calls:
                print(f"  [call] {c['name']}({c['args']})")
        elif msg.content:
            print(f"  {msg.content}")


def main() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}

    print("=" * 60)
    print(f" LangGraph-агент · провайдер: {PROVIDER}")
    print(" /reset — новая сессия, /exit — выход")
    print("=" * 60)

    while True:
        try:
            user = input("\nты> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nпока!")
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            print("пока!")
            break
        if user == "/reset":
            config = {"configurable": {"thread_id": uuid.uuid4().hex}}
            print("[сессия сброшена]")
            continue

        if not sys.stdin.isatty():  # при piped-вводе курсор ещё на прошлой строке
            print()
        print("агент> ")
        seen = 0  # сколько сообщений уже показано в этом ответе
        try:
            for state in graph.stream(
                {"messages": [("user", user)], "steps": 0},
                config,
                stream_mode="values",
            ):
                messages = state["messages"]
                for msg in messages[seen:]:
                    render(msg)
                seen = len(messages)
        except Exception as exc:  # noqa: BLE001
            print(f"[ошибка] {exc}")


if __name__ == "__main__":
    main()
