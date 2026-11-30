# langgraph-agent

ReAct-агент на LangGraph: инструменты, веб-подключение, подтверждение опасных
действий и память между перезапусками. Модель — локальная Ollama или облачная
(DeepSeek / шлюз tokenlavka), переключается одной строкой в `.env`.

## Структура

```
agent.py        — инструменты, состояние, сборка графа
chat.py         — интерактивный чат (SQLite-память, подтверждения)
sandbox/        — папка, из которой агент может удалять файлы (с подтверждением)
checkpoints.db  — память сессии (создаётся сама, в .gitignore)
requirements.txt
```

## Граф

```
START ──> agent (LLM) ──tool_calls──> tools ──┐
              ^                             │
              └──────── результат ───────────┘
              │
              └── обычный текст ──> END
```

Опасный инструмент внутри `tools` зовёт `interrupt()` — граф замирает и ждёт
ответа пользователя (`Command(resume=...)`), после чего узел выполняется заново.

## Инструменты

| Инструмент | Источник данных |
|---|---|
| `calculate` | безопасный вычислитель выражений (AST, без `eval`) |
| `web_search` | Википедия, без ключа. Авто-выбор языка: латиница → `en`, кириллица → `ru` |
| `fetch_url` | любой http/https-адрес, текст вырезается из HTML |
| `get_weather` | **настоящая** погода через Open-Meteo (геокодер + прогноз), без ключа |
| `current_time` | локальное время |
| `list_files` | файлы проекта |
| `delete_file` | ⚠️ **опасный**: удаляет файл из `sandbox/`, требует подтверждения в чате |

`SEARCH_PROVIDER=ddgs` переключает поиск на DuckDuckGo (нужен доступ к
duckduckgo.com; при блокировке агент молча откатывается на Википедию).

## Запуск

```bash
cd langgraph-agent
source .venv/bin/activate   # если окружение ещё не создано:
                           # python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

python agent.py    # разовый прогон (демо)
python chat.py     # интерактивный чат
```

Для провайдера `ollama` нужна запущенная Ollama с моделью:

```bash
ollama serve &
ollama pull qwen2.5:7b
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

Для `deepseek` нужен пополненный баланс (списывается за токены, ~$0.15/$0.60 за
1M вход/выход вне пиковых часов), иначе API отвечает `402 Insufficient Balance`.

У `tokenlavka` баланс в «единицах»: короткий вопрос ≈ 90 тыс. единиц, шаг агента
≈ 645 тыс. Ставки DeepSeek V4.1 Flash: вход 148.8, кэш 2.976, выход 595.2 единиц
за токен (чтение из кэша в 50 раз дешевле).

## Команды в чате

- `/reset` — очистить память сессии (удаляет записи из `checkpoints.db`)
- `/stats` — сводка расхода за сессию: ходы, токены, время
- `/exit`, `Ctrl-D`, `Ctrl-C` — выход

После каждого ответа печатается строка расхода:

```
  ─ токены: 3 629 вход + 67 выход + 3 328 из кэша · первый токен: 15.46 с · всего: 15.6 с · шагов модели: 2 (13.0 + 2.6 с)
```

Токены берутся из `usage_metadata` ответа модели (с фолбэком на `response_metadata`
для провайдеров, который кладут usage только туда: `input_tokens`/`output_tokens`
или `prompt_tokens`/`completion_tokens`). «Из кэша» — прочитанное из промпт-кэша
(`input_token_details.cache_read`), у tokenlavka кэш в 50 раз дешевле. Если
провайдер вообще не сообщает usage — вместо цифр будет `(провайдер не сообщил)`.
«Первый токен» — задержка до появления первых символов ответа (замер по стриму).

Ответ модели печатается **по мере генерации** (стриминг): в `run_turn` граф
крутится с `stream_mode=["messages", "updates"]` — из `messages` берутся токены
(`AIMessageChunk.content`), из `updates` — завершённые узлы: вызовы инструментов,
их результаты и запросы на подтверждение. Если провайдер не стримит, текст
печатается целиком из `updates` (страховка).

При запросе на опасное действие агент печатает блок `ЗАПРОС ПОДТВЕРЖДЕНИЯ` и
ждёт `да` / `нет`. Отказ остаётся в истории — модель не повторяет действие
без нового согласия.

## Что дальше

- настоящий general-поиск (Tavily/Serper/Brave API — добавляется в `web_search` веткой)
- ветка «план → исполнение» с маршрутизацией по типу задачи
- Postgres-чекпойнер вместо SQLite для работы с несколькими процессами
