# langgraph-agent — полезные команды. Запуск: `make` или `make help`.
#
# Переопределяемое: PYTHON (интерпретатор), PROVIDER (LLM_PROVIDER), THREAD
# (thread_id для чата), MODEL (модель для текущего провайдера), Q (вопрос для ask).
#
# Примеры:
#   make run
#   make run PROVIDER=tokenlavka MODEL=deepseek-v4.1-flash
#   make ask Q="Какая погода в Сочи?"

PYTHON   ?= .venv/bin/python
PIP      ?= .venv/bin/pip
THREAD   ?= user-1
Q        ?=
DB       := checkpoints.db
ENVFILE  ?= .env

# Провайдер: из аргумента make, иначе из .env (LLM_PROVIDER), иначе ollama
ENV_PROVIDER = $(shell sed -n 's/^LLM_PROVIDER=//p' $(ENVFILE) 2>/dev/null | tail -n1)
PROVIDER ?= $(if $(strip $(ENV_PROVIDER)),$(ENV_PROVIDER),ollama)

# Модель для текущего провайдера (ключ из .env: OLLAMA_MODEL / DEEPSEEK_MODEL / TOKENLAVKA_MODEL)
MODEL_VAR = $(shell echo $(PROVIDER) | tr a-z A-Z)_MODEL
MODEL     ?= $(shell sed -n 's/^$(MODEL_VAR)=//p' $(ENVFILE) 2>/dev/null | tail -n1)

RUN_PROVIDER = LLM_PROVIDER=$(PROVIDER)

.DEFAULT_GOAL := help
.PHONY: help venv install reinstall run ask reset clean checkpoints graph \
        shell provider deps env-test push pull

help: ## Показать список команд
	@echo "langgraph-agent"
	@echo
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "} {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}' \
	  | sed "s|\$$(DB)|$(DB)|g"
	@echo
	@echo "Переменные: PROVIDER=$(PROVIDER) MODEL=$(MODEL) THREAD=$(THREAD)"

# ------------------------------------------------------------------ окружение

venv: ## Создать .venv, если её нет
	@test -x $(PYTHON) || python3 -m venv .venv && echo "venv готов: $(PYTHON)"

install: ## Установить зависимости в .venv
	@test -x $(PYTHON) || $(MAKE) venv
	$(PIP) install -r requirements.txt

reinstall: ## Пересоздать .venv с нуля и поставить зависимости
	rm -rf .venv
	$(MAKE) install

# ------------------------------------------------------------------- запуск

run: ## Интерактивный чат (PROVIDER=... MODEL=...)
	@echo "чат: провайдер=$(PROVIDER) модель=$(MODEL) тред=$(THREAD)"
	$(RUN_PROVIDER) $(PYTHON) chat.py

ask: ## Разовый прогон демо из agent.py (или свой вопрос: Q="...")
ifeq ($(strip $(Q)),)
	$(RUN_PROVIDER) $(PYTHON) agent.py
else
	$(RUN_PROVIDER) $(PYTHON) -c "from agent import ask; [m.pretty_print() for m in ask('''$(Q)''')]"
endif

# ------------------------------------------------------------------- утилиты

graph: ## Напечатать схему графа (ASCII)
	$(PYTHON) -c "from agent import build_graph; build_graph().get_graph().print_ascii()"

checkpoints: ## Сколько чекпоинтов в памяти и в каких тредах
	@test -f $(DB) || { echo "нет $(DB) (создаётся при первом запуске чата)"; exit 0; }
	@sqlite3 $(DB) "select count(*) as rows from checkpoints;" 2>/dev/null \
	  || python3 -c "import sqlite3; c=sqlite3.connect('$(DB)'); print('rows:', c.execute('select count(*) from checkpoints').fetchone()[0])"
	@echo "треды:"; ls -la --time-style=+%Y-%m-%d\ %H:%M $(DB)

reset: ## Очистить память сессии (удаляет $(DB))
	@rm -f $(DB) && echo "память очищена: $(DB) удалён"

shell: ## Python REPL с импортированным agent
	$(PYTHON) -i -c "import agent; print('agent загружен; есть build_graph/ask')"

provider: ## В каком провайдере и модели сейчас работаем
	@echo "LLM_PROVIDER=$(PROVIDER)"
	@echo "модель       =$(MODEL)"
	@echo "env-файл     =$(ENVFILE)"

env-test: ## Проверить, что .env читается и есть нужный ключ
	@test -f $(ENVFILE) && echo "$(ENVFILE) найден" || { echo "$(ENVFILE) отсутствует"; exit 1; }
	@grep -q '^LLM_PROVIDER=' $(ENVFILE) && echo "LLM_PROVIDER задан" || echo "LLM_PROVIDER не задан (будет ollama)"
	@case $(PROVIDER) in \
	  deepseek)   grep -q '^DEEPSEEK_API_KEY=..*' $(ENVFILE) && echo "DEEPSEEK_API_KEY ок" || echo "нет DEEPSEEK_API_KEY";; \
	  tokenlavka) grep -q '^TOKENLAVKA_API_KEY=..*' $(ENVFILE) && echo "TOKENLAVKA_API_KEY ок" || echo "нет TOKENLAVKA_API_KEY";; \
	  *)          echo "провайдер $(PROVIDER): ключ не нужен";; \
	esac

deps: ## Показать установленные версии ключевых пакетов
	$(PIP) list 2>/dev/null | grep -Ei 'langgraph|langchain|ddgs|grandalf|sqlite' || \
	  $(PYTHON) -m pip list | grep -Ei 'langgraph|langchain|ddgs|grandalf|sqlite'

# ------------------------------------------------------------------ очистка

clean: ## Удалить кэши Python и .idea
	rm -rf __pycache__ .idea
	find . -name '*.pyc' -delete -o -name '*.swp' -delete

# --------------------------------------------------------------------- git

push: ## git add -A, commit (m="...") и push
	@test -n "$(m)" || { echo 'нужно сообщение: make push m="..."'; exit 1; }
	git add -A && git commit -m "$(m)" && git push

pull: ## git pull --ff-only
	git pull --ff-only
