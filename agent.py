"""Простой ReAct-агент на LangGraph + локальная Ollama.

Граф:

    START -> agent (LLM) -> ... -> END
                  |  ^
                  v  |
               tools (вызов инструментов)

Модель решает, нужен ли инструмент. Если да — узел `tools` его
выполняет и возвращает результат модели. Цикл повторяется, пока
не появится обычный текстовый ответ (или не закончится лимит шагов).
"""

from __future__ import annotations

import ast
import operator
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

MAX_STEPS = 8  # защита от бесконечного цикла "модель -> инструмент -> модель"


def load_env_file(path: str = ".env") -> None:
    """Минимальный загрузчик .env: не трогает уже заданные переменные окружения."""
    env_path = Path(__file__).resolve().parent / path
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


load_env_file()

# Провайдер: "ollama" (локально, бесплатно) или "deepseek" (облако, по ключу)
PROVIDER = os.environ.get("LLM_PROVIDER", "ollama").lower()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

SYSTEM_PROMPT = (
    "Ты — полезный ассистент-агент. Отвечай по-русски, коротко и по делу.\n"
    "Для арифметики, времени и погоды ОБЯЗАТЕЛЬНО вызывай инструменты — "
    "не считай в голове и не выдумывай данные.\n"
    "Если инструмент вернул ошибку, попробуй исправить аргументы и повторить."
)


# ---------------------------------------------------------------------------
# Инструменты
# ---------------------------------------------------------------------------

_SAFE_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    """Рекурсивно вычисляет AST-выражение, принимая только числа и операции."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Недопустимое выражение: {ast.dump(node)}")


@tool
def calculate(expression: str) -> str:
    """Вычислить арифметическое выражение. Пример: "(12 + 8) * 3"."""
    try:
        result = _safe_eval(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return "Ошибка: деление на ноль"
    except Exception as exc:  # noqa: BLE001
        return f"Ошибка вычисления: {exc}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


@tool
def current_time(utc_offset_hours: int = 3) -> str:
    """Текущие дата и время в заданном часовом поясе (по умолчанию UTC+3, Москва)."""
    now = datetime.now(timezone(timedelta(hours=utc_offset_hours)))
    return now.strftime("%Y-%m-%d %H:%M:%S %Z")


_FAKE_WEATHER = {
    "москва": ("Облачно", -3),
    "санкт-петербург": ("Небольшой снег", -5),
    "новосибирск": ("Ясно", -12),
    "сочи": ("Дождь", +12),
    "калининград": ("Пасмурно", +4),
}


@tool
def get_weather(city: str) -> str:
    """Погода в городе (демо-данные, реального API нет)."""
    key = city.strip().lower()
    if key not in _FAKE_WEATHER:
        known = ", ".join(sorted(_FAKE_WEATHER))
        return f"Ошибка: для города '{city}' нет данных. Есть: {known}"
    sky, temp = _FAKE_WEATHER[key]
    return f"{city}: {sky.lower()}, {temp:+d}°C"


@tool
def list_files(directory: str = ".") -> str:
    """Список файлов в папке проекта (безопасный выход за пределы запрещён)."""
    root = Path(__file__).resolve().parent
    target = (root / directory).resolve()
    if not target.is_relative_to(root):
        return "Ошибка: выход за пределы проекта запрещён"
    if not target.is_dir():
        return f"Ошибка: '{directory}' — не папка"
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
    return "\n".join(e for e in entries if not e.startswith(".")) or "(пусто)"


TOOLS = [calculate, current_time, get_weather, list_files]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


# ---------------------------------------------------------------------------
# Граф
# ---------------------------------------------------------------------------


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    steps: int  # сколько раз модель уже отвечала на этом шаге


def make_llm() -> Any:
    """Собирает модель по выбранному провайдеру."""
    if PROVIDER == "tokenlavka":
        # OpenAI-совместимый шлюз tokenlavka.com
        from langchain_openai import ChatOpenAI

        api_key = os.environ.get("TOKENLAVKA_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_PROVIDER=tokenlavka, но TOKENLAVKA_API_KEY не задан "
                "(положи его в .env или в переменные окружения)"
            )
        llm = ChatOpenAI(
            model=os.environ.get("TOKENLAVKA_MODEL", "deepseek-v4.1-flash"),
            base_url=os.environ.get(
                "TOKENLAVKA_BASE_URL", "https://tokenlavka.com/v1"
            ),
            api_key=api_key,
            temperature=0,
        )
    elif PROVIDER == "deepseek":
        from langchain_deepseek import ChatDeepSeek

        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_PROVIDER=deepseek, но DEEPSEEK_API_KEY не задан "
                "(положи его в .env или в переменные окружения)"
            )
        llm = ChatDeepSeek(model=DEEPSEEK_MODEL, api_key=api_key, temperature=0)
    else:
        llm = ChatOllama(model=OLLAMA_MODEL, base_url=BASE_URL, temperature=0)
    return llm.bind_tools(TOOLS)


def agent_node(state: State, llm: Any) -> dict:
    """Узел «модель»: смотрит на историю и решает, что делать дальше."""
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [response], "steps": state.get("steps", 0) + 1}


def tools_node(state: State) -> dict:
    """Узел «инструменты»: выполняет все tool_calls из последнего ответа."""
    last: Any = state["messages"][-1]
    outputs = []
    for call in getattr(last, "tool_calls", None) or []:
        name, args = call["name"], call["args"]
        tool = TOOLS_BY_NAME.get(name)
        if tool is None:
            content = f"Ошибка: неизвестный инструмент '{name}'"
        else:
            try:
                content = str(tool.invoke(args))
            except Exception as exc:  # noqa: BLE001
                content = f"Ошибка при вызове '{name}': {exc}"
        outputs.append(
            ToolMessage(content=content, tool_call_id=call.get("id", name), name=name)
        )
    return {"messages": outputs}


def route(state: State) -> str:
    """Если модель просит инструмент — в узел tools, иначе финиш."""
    last: Any = state["messages"][-1]
    if state.get("steps", 0) > MAX_STEPS:
        return END
    if getattr(last, "tool_calls", None):
        return "tools"
    return END


def build_graph(llm: Any | None = None, checkpointer: Any | None = None) -> Any:
    llm = llm or make_llm()

    builder = StateGraph(State)
    builder.add_node("agent", lambda state: agent_node(state, llm))
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer)


def ask(question: str) -> list[AnyMessage]:
    """Одноразовый запуск агента: вопрос -> список сообщений с ответом."""
    graph = build_graph()
    state = graph.invoke({"messages": [("user", question)], "steps": 0})
    return state["messages"]


if __name__ == "__main__":
    for msg in ask("Сколько будет (12 + 8) * 3? Ответь одним числом."):
        msg.pretty_print()
    print()
    for msg in ask("Какая сейчас дата в Москве?"):
        msg.pretty_print()
