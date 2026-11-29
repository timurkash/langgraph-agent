"""Простой ReAct-агент на LangGraph + облачная или локальная модель.

Граф:

    START -> agent (LLM) -> ... -> END
                  |  ^
                  v  |
               tools (вызов инструментов)

Модель решает, нужен ли инструмент. Если да — узел `tools` его
выполняет и возвращает результат модели. Цикл повторяется, пока
не появится обычный текстовый ответ (или не закончится лимит шагов).

Опасные инструменты (см. DANGEROUS_TOOLS) прерывают граф через
langgraph.types.interrupt() и ждут подтверждения пользователя в чате.
"""

from __future__ import annotations

import ast
import json
import operator
import os
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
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
from langgraph.types import interrupt

MAX_STEPS = 8  # защита от бесконечного цикла "модель -> инструмент -> модель"
SANDBOX = Path(__file__).resolve().parent / "sandbox"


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

# Провайдер: "ollama" | "deepseek" | "tokenlavka"
PROVIDER = os.environ.get("LLM_PROVIDER", "ollama").lower()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
SEARCH_PROVIDER = os.environ.get("SEARCH_PROVIDER", "wikipedia").lower()

SYSTEM_PROMPT = (
    "Ты — полезный ассистент-агент на LangGraph. Отвечай по-русски, коротко и по делу.\n"
    "Инструменты:\n"
    "- calculate — арифметика, не считай в голове;\n"
    "- web_search, fetch_url — реальные данные из интернета (Википедия, любые страницы);\n"
    "- get_weather — настоящая погода (Open-Meteo);\n"
    "- current_time, list_files;\n"
    "- delete_file — ОПАСНО: каждое удаление пользователь подтверждает вручную.\n"
    "Для фактов, погоды и арифметики обязательно вызывай инструменты — не выдумывай.\n"
    "Если инструмент вернул ошибку, поправь аргументы и повтори вызов."
)


# ---------------------------------------------------------------------------
# HTTP-помощники
# ---------------------------------------------------------------------------


def _http_get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(
        url, headers={"User-Agent": "langgraph-agent/1.0 (edu demo)"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


class _HTMLTextExtractor(HTMLParser):
    """Вытаскивает читаемый текст из HTML, пропуская скрипты и стили."""

    _SKIP = {"script", "style", "noscript", "svg", "head", "template"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in self._SKIP:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        text = data.strip()
        if text:
            self._parts.append(text)

    def text(self) -> str:
        return " ".join(self._parts)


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


@tool
def web_search(query: str, language: str = "auto", limit: int = 5) -> str:
    """Поиск в интернете: заголовки, ссылки и краткие описания статей.

    Работает через Википедию (без ключа). language: "auto", "ru" или "en".
    При "auto" латинский запрос ищется в en-вики, кириллический — в ru-вики.
    Для конкретной страницы используй fetch_url.
    """
    if SEARCH_PROVIDER == "ddgs":
        try:
            from ddgs import DDGS

            with DDGS() as ddgs:
                hits = ddgs.text(query, max_results=limit)
            return "\n\n".join(
                f"{h.get('title', '')}\n{h.get('href', '')}\n{h.get('body', '')}"
                for h in hits
            )
        except Exception:  # noqa: BLE001  # сеть/блокировки — откатываемся на вики
            pass

    if language == "auto":
        has_cyrillic = any("\u0400" <= ch <= "\u04FF" for ch in query)
        primary, secondary = ("ru", "en") if has_cyrillic else ("en", "ru")
    else:
        primary, secondary = language, ("en" if language == "ru" else "ru")

    pages = _wiki_search(query, primary, limit)
    if not pages and secondary:
        pages = _wiki_search(query, secondary, limit)
    if not pages:
        return f"По запросу «{query}» ничего не найдено."
    blocks = []
    for page in pages:
        extract = (page.get("extract") or "").strip()
        if len(extract) > 400:
            extract = extract[:400] + "…"
        blocks.append(
            f"{page.get('title', '')}\n{page.get('fullurl', '')}\n{extract}".strip()
        )
    return "\n\n".join(blocks)


def _wiki_search(query: str, language: str, limit: int) -> list[dict]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "gsrnamespace": 0,
            "prop": "extracts|info",
            "exintro": 1,
            "explaintext": 1,
            "inprop": "url",
            "format": "json",
            "formatversion": 2,
        }
    )
    url = f"https://{language}.wikipedia.org/w/api.php?{params}"
    try:
        data = json.loads(_http_get(url).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return []
    pages = data.get("query", {}).get("pages") or []
    # MediaWiki отдаёт страницы в произвольном порядке — релевантность в "index"
    pages.sort(key=lambda p: p.get("index", 10**6))
    return pages


@tool
def fetch_url(url: str, max_chars: int = 4000) -> str:
    """Скачать текст веб-страницы по ссылке (http/https) и вернуть её начало."""
    if not url.startswith(("http://", "https://")):
        return "Ошибка: поддерживаются только http:// и https://"
    try:
        raw = _http_get(url, timeout=20)
    except Exception as exc:  # noqa: BLE001
        return f"Ошибка загрузки {url}: {exc}"
    parser = _HTMLTextExtractor()
    try:
        parser.feed(raw.decode("utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return f"Ошибка разбора HTML: {url}"
    text = parser.text()
    if not text:
        return f"Страница {url} пустая или не текстовая."
    if len(text) > max_chars:
        text = text[:max_chars] + " … (обрезано)"
    return text


_WMO_CODES = {
    0: "ясно", 1: "малооблачно", 2: "переменная облачность", 3: "пасмурно",
    45: "туман", 48: "изморозь",
    51: "морось", 53: "морось", 55: "сильная морось",
    56: "ледяная морось", 57: "ледяная морось",
    61: "дождь", 63: "дождь", 65: "сильный дождь",
    66: "ледяной дождь", 67: "ледяной дождь",
    71: "снег", 73: "снег", 75: "сильный снег", 77: "снежные зёрна",
    80: "ливень", 81: "ливень", 82: "сильный ливень",
    85: "снегопад", 86: "сильный снегопад",
    95: "гроза", 96: "гроза с градом", 99: "гроза с градом",
}


@tool
def get_weather(city: str) -> str:
    """Настоящая погода в городе (Open-Meteo, без API-ключа)."""
    geo_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
        {"name": city, "count": 1, "language": "ru"}
    )
    try:
        geo = json.loads(_http_get(geo_url).decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return f"Ошибка геокодера: {exc}"
    results = geo.get("results") or []
    if not results:
        return f"Город '{city}' не найден. Проверь название."
    loc = results[0]
    forecast_url = (
        "https://api.open-meteo.com/v1/forecast?"
        + urllib.parse.urlencode(
            {
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "timezone": "auto",
            }
        )
    )
    try:
        fc = json.loads(_http_get(forecast_url).decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return f"Ошибка прогноза: {exc}"
    cur = fc["current"]
    code = int(cur.get("weather_code", -1))
    return (
        f"{loc['name']}, {loc.get('country', '')}: {_WMO_CODES.get(code, f'код {code}')}, "
        f"{cur['temperature_2m']:.0f}°C (ощущается {cur['apparent_temperature']:.0f}°C), "
        f"ветер {cur['wind_speed_10m']:.0f} км/ч, по данным на {cur['time']}"
    )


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


@tool
def delete_file(name: str) -> str:
    """ОПАСНО: безвозвратно удаляет файл из папки sandbox/. Требует подтверждения."""
    target = (SANDBOX / name).resolve()
    if not target.is_relative_to(SANDBOX.resolve()):
        return "Ошибка: удалять можно только файлы внутри sandbox/"
    if not target.is_file():
        return f"Ошибка: файла '{name}' нет в sandbox/"
    target.unlink()
    return f"Файл '{name}' удалён."


TOOLS = [calculate, current_time, web_search, fetch_url, get_weather, list_files, delete_file]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

# Инструменты, которые не выполняются без явного "да" от пользователя
DANGEROUS_TOOLS = {"delete_file"}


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


def _run_tool(tool_obj: Any, args: dict) -> str:
    try:
        return str(tool_obj.invoke(args))
    except Exception as exc:  # noqa: BLE001
        return f"Ошибка при вызове '{tool_obj.name}': {exc}"


def agent_node(state: State, llm: Any) -> dict:
    """Узел «модель»: смотрит на историю и решает, что делать дальше."""
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [response], "steps": state.get("steps", 0) + 1}


def tools_node(state: State) -> dict:
    """Узел «инструменты»: выполняет все tool_calls из последнего ответа.

    Опасные инструменты сначала спрашивают разрешения через interrupt();
    при возобновлении узел выполняется заново, поэтому опасные вызовы
    проверяются до любых побочных эффектов.
    """
    last: Any = state["messages"][-1]
    outputs = []
    for call in getattr(last, "tool_calls", None) or []:
        name, args = call["name"], call["args"]
        tool_obj = TOOLS_BY_NAME.get(name)
        call_id = call.get("id", name)

        if tool_obj is None:
            content = f"Ошибка: неизвестный инструмент '{name}'"
        elif name in DANGEROUS_TOOLS:
            approved = interrupt(
                {
                    "question": f"Агент просит выполнить опасное действие: {name}({args})",
                    "action": name,
                    "args": args,
                    "risk": "безвозвратное удаление файла из sandbox/",
                }
            )
            if not approved:
                content = (
                    "Пользователь отклонил действие. Не повторяй его без явного согласия, "
                    "предложи альтернативу."
                )
            else:
                content = _run_tool(tool_obj, args)
        else:
            content = _run_tool(tool_obj, args)

        outputs.append(ToolMessage(content=content, tool_call_id=call_id, name=name))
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
    """Одноразовый запуск агента (демо): вопрос -> сообщения с ответом."""
    try:
        from langgraph.checkpoint.memory import InMemorySaver
    except ImportError:  # старые версии
        from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

    graph = build_graph(checkpointer=InMemorySaver())
    state = graph.invoke(
        {"messages": [("user", question)], "steps": 0},
        {"configurable": {"thread_id": "demo"}},
    )
    return state["messages"]


if __name__ == "__main__":
    for msg in ask("Сколько будет (12 + 8) * 3? Ответь одним числом."):
        msg.pretty_print()
    print()
    for msg in ask("Какая погода в Сочи? Скажи кратко."):
        msg.pretty_print()
