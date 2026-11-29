# langgraph-agent

Простой ReAct-агент на LangGraph с локальной моделью через Ollama — без API-ключей.

## Структура

```
agent.py     — инструменты, состояние, сборка графа
chat.py      — интерактивный чат с памятью на одну сессию
requirements.txt
```

## Граф

```
START ──> agent (LLM) ──tool_calls──> tools ──┐
              ^                               │
              └──────── результат  ───────────┘
              │
              └── обычный текст ──> END
```

## Запуск

```bash
cd langgraph-agent
source .venv/bin/activate   # если окружение ещё не создано:
                           # python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Ollama должна быть запущена и модель скачана:
ollama serve &
ollama pull qwen2.5:7b

python agent.py    # разовый прогон (демо)
python chat.py     # интерактивный чат
```

Выбор модели:

```bash
export OLLAMA_MODEL=qwen3.5:4b   # по умолчанию qwen2.5:7b
export OLLAMA_BASE_URL=http://localhost:11434
```

## Провайдеры (ollama / deepseek / tokenlavka)

Всё настраивается в файле `.env` (он в `.gitignore`, права `600`):

```bash
# 1) локально и бесплатно
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:7b

# 2) официальный DeepSeek, нужен баланс на platform.deepseek.com
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=sk-...   # https://platform.deepseek.com
DEEPSEEK_MODEL=deepseek-flash   # или deepseek-v4-pro

# 3) шлюз tokenlavka.com — один ключ на 29 моделей (OpenAI-совместимый)
LLM_PROVIDER=tokenlavka
TOKENLAVKA_API_KEY=sk-...
TOKENLAVKA_BASE_URL=https://tokenlavka.com/v1
TOKENLAVKA_MODEL=deepseek-v4.1-flash   # или claude-sonnet-5, gpt-6-luna, ...
```

Переключение без правки файла:

```bash
LLM_PROVIDER=ollama .venv/bin/python chat.py
```

Для `deepseek` нужен пополненный баланс (списывается за токены, ~$0.15/$0.60 за 1M вход/выход вне пиковых часов), иначе API отвечает `402 Insufficient Balance`.

У `tokenlavka` баланс в «единицах»: короткий вопрос ≈ 90 тыс. единиц, шаг агента ≈ 645 тыс. Ставки DeepSeek V4.1 Flash: вход 148.8, кэш 2.976, выход 595.2 единиц за токен (чтение из кэша в 50 раз дешевле).

## Команды в чате

- `/reset` — очистить память сессии
- `/exit`, `Ctrl-D`, `Ctrl-C` — выход

## Что дальше

- веб-поиск вместо демо-погоды (`langchain_community` / свой эндпоинт)
- ветка «подтверждение опасного действия» (human-in-the-loop)
- состояние вне процесса: SQLite/Postgres-чекпойнтер
- подключение других облачных моделей: `ChatOpenAI` / `ChatAnthropic` по тому же шаблону в `make_llm()`
