"""Интерактивный чат с агентом: python chat.py

Память хранится в SQLite (checkpoints.db) и переживает перезапуск программы.
Опасные действия агент подтверждает прямо в чате (interrupt -> да/нет).

Команды: /reset — очистить память сессии, /exit или Ctrl-D — выход.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agent import PROVIDER, build_graph

DB_PATH = Path(__file__).resolve().parent / "checkpoints.db"
THREAD_ID = "cli-session"  # постоянный id — поэтому память живёт между запусками


def make_checkpointer() -> SqliteSaver:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return SqliteSaver(conn)


def reset_thread(conn: sqlite3.Connection) -> None:
    """Удаляет сохранённые шаги текущей сессии."""
    for table in ("checkpoints", "writes"):
        try:
            conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (THREAD_ID,))
        except sqlite3.Error:
            pass  # таблицы ещё нет — нечего чистить
    conn.commit()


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


def ask_approval(payload: dict) -> bool:
    print("\n  !!! ЗАПРОС ПОДТВЕРЖДЕНИЯ !!!")
    print(f"  {payload.get('question', 'Опасное действие.')}")
    print(f"  риск: {payload.get('risk', '-')}")
    answer = input("  подтвердить? [да/нет] > ").strip().lower()
    return answer in {"да", "д", "y", "yes", "ok", "+"}


def run_turn(graph, config, user_text: str) -> None:
    """Один ход диалога: крутит граф, пока не закончатся подтверждения."""
    payload: Any = {"messages": [("user", user_text)], "steps": 0}
    while True:
        pending = None
        for update in graph.stream(payload, config, stream_mode="updates"):
            for node, delta in update.items():
                if node == "__interrupt__":
                    pending = delta[0]
                    continue
                for msg in (delta or {}).get("messages", []):
                    render(msg)
        if pending is None:
            return
        payload = Command(resume=ask_approval(pending.value))


def main() -> None:
    checkpointer = make_checkpointer()
    config = {"configurable": {"thread_id": THREAD_ID}}
    graph = build_graph(checkpointer=checkpointer)

    print("=" * 60)
    print(f" LangGraph-агент · провайдер: {PROVIDER}")
    print(" /reset — очистить память, /exit — выход")
    print(f" память: {DB_PATH.name} (переживает перезапуск)")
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
            reset_thread(checkpointer.conn)
            print("[память сессии очищена]")
            continue

        print("агент> ")
        try:
            run_turn(graph, config, user)
        except Exception as exc:  # noqa: BLE001
            print(f"[ошибка] {exc}")


if __name__ == "__main__":
    main()
