"""Интерактивный чат с агентом: python chat.py

Память хранится в SQLite (checkpoints.db) и переживает перезапуск программы.
Опасные действия агент подтверждает прямо в чате (interrupt -> да/нет).
Ответ модели печатается по мере генерации (стриминг токенов).

Команды: /reset — очистить память сессии, /exit или Ctrl-D — выход.
"""

from __future__ import annotations

import re
import sqlite3
import sys
import unicodedata
import warnings
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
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


def chunk_text(msg: Any) -> str:
    """Достаёт текст из токена: content — строка или блоки ({"type":"text",...})."""
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def render_tool(msg: ToolMessage) -> None:
    text = msg.content if isinstance(msg.content, str) else str(msg.content)
    lines = [ln for ln in text.splitlines() if ln.strip()] or ["(пусто)"]
    first = lines[0]
    if len(first) > 160:
        first = first[:160] + "…"
    extra = f"  (+{len(lines) - 1} строк)" if len(lines) > 1 else ""
    print(f"  [tool:{msg.name}] {first}{extra}")


def render_calls(ai: AIMessage) -> None:
    for call in getattr(ai, "tool_calls", None) or []:
        print(f"  [call] {call['name']}({call['args']})")


def ask_approval(payload: dict) -> bool:
    print("\n  !!! ЗАПРОС ПОДТВЕРЖДЕНИЯ !!!")
    print(f"  {payload.get('question', 'Опасное действие.')}")
    print(f"  риск: {payload.get('risk', '-')}")
    answer = input("  подтвердить? [да/нет] > ").strip().lower()
    return answer in {"да", "д", "y", "yes", "ok", "+"}


def run_turn(graph, config, user_text: str) -> None:
    """Один ход диалога: стримит токены, крутит граф, ждёт подтверждения."""
    payload: Any = {"messages": [("user", user_text)], "steps": 0}
    while True:
        pending = None
        streamed = False  # успели ли напечатать текст текущего ответа

        for item in graph.stream(
            payload, config, stream_mode=["messages", "updates"]
        ):
            # stream_mode-список отдаёт кортежи (режим, данные)
            mode, data = item if isinstance(item, tuple) else next(iter(item.items()))

            # --- токены модели, как только они приходят ---
            if mode == "messages":
                msg, _meta = data
                if isinstance(msg, AIMessageChunk):
                    text = chunk_text(msg)
                    if text:
                        print(text, end="", flush=True)
                        streamed = True

            # --- завершённые узлы: инструменты, подтверждения ---
            elif mode == "updates":
                for node, delta in data.items():
                    if node == "__interrupt__":
                        pending = delta[0]
                        continue

                    if node == "agent":
                        messages = (delta or {}).get("messages") or []
                        if not messages:
                            continue
                        ai = messages[0]
                        had_stream, streamed = streamed, False
                        if had_stream:
                            print()
                        if getattr(ai, "tool_calls", None):
                            render_calls(ai)
                        elif not had_stream and ai.content:
                            # стрим не пришёл (провайдер без стриминга) — печатаем целиком
                            print(f"  {ai.content}")

                    elif node == "tools":
                        for msg in (delta or {}).get("messages", []):
                            render_tool(msg)

        if pending is None:
            if streamed:  # ответ обрывается без узла agent — закрываем строку
                print()
            return
        payload = Command(resume=ask_approval(pending.value))


def read_input(prompt: str) -> str:
    """Читает строку так, чтобы битые/недошедшие байты не роняли чат.

    *Недостающие* в конце байты другой кодировки (оборванная кириллица,
    например 'ы' в CP1251) исправляются: декодируем как cp1251 и
    нормализуем в NFC.
    *Лишние* байты — служебные последовательности, которые подмешивает
    терминал (вымеченный текст, отклик на запрос устройства): выкидываем их
    и печатаем предупреждение вместо трейсбека.
    EOF/прерывание пробрасываются выше.
    """
    try:
        return input(prompt)
    except UnicodeDecodeError as exc:
        raw: bytes = exc.object
        cutoff = max(exc.start, 1)
        try:
            head, text = raw[:cutoff], unicodedata.normalize("NFC", raw[cutoff:].decode("cp1251"))
        except UnicodeDecodeError:
            head, text = b"", unicodedata.normalize("NFC", raw.decode("cp1251"))
            warnings.warn(
                f"во вводе были посторонние байты — отброшены "
                "(обычно они появляются, если печатать с включённым "
                "выделением текста: вымеченный текст отправляется в stdin)",
                RuntimeWarning,
                stacklevel=1,
            )
        else:
            warnings.warn(
                f"ввод пришёл не в UTF-8 (хвост {raw[cutoff:exc.start]!r} починен как cp1251 — "
                "это фирменный опрос терминала)\n"
                "           работаю с ним как с cp1251: если текст в чате выглядит абракадаброй,\n"
                "           раз в сессии выполни:  stty -echoctl; export LANG=ru_RU.UTF-8 LC_ALL=ru_RU.UTF-8",
                RuntimeWarning,
                stacklevel=1,
            )
        if text.startswith("\x1b"):
            text = re.sub(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|[OP].|\x1b.)", "", text, flags=re.S)
        text = text.replace("РІР°", "ва")  # двойная перекодировка CP1251↔CP1252
        return head.decode("utf-8") + text


def main() -> None:
    checkpointer = make_checkpointer()
    config = {"configurable": {"thread_id": THREAD_ID}}
    graph = build_graph(checkpointer=checkpointer)
    checkpointer.setup()  # создаём таблицы, пока нет открытой транзакции

    print("=" * 60)
    print(f" LangGraph-агент · провайдер: {PROVIDER}")
    print(" /reset — очистить память, /exit — выход")
    print(f" память: {DB_PATH.name} (переживает перезапуск)")
    print("=" * 60)

    while True:
        try:
            user = read_input("\nты> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nпока!")
            break
        except UnicodeError:  # крайний случай: ни UTF-8, ни cp1251
            print("[ввод не распознан: пришли посторонние байты, строка пропущена]")
            continue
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
