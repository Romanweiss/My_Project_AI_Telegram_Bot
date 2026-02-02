Окей, давай приведём README к текущей “боевой” версии: **Grafana + provisioning + intent/lang/ip поля + актуальная структура**. Ниже готовый `README.md` целиком, копипасть и коммить ✅

---

```md
# RWSS AI Lab 🤖

**Telegram-бот + LLM API (Ollama) + логирование в Postgres + аналитика в Grafana**

Локальная AI-платформа для друзей/теста идей:

- **FastAPI API** для общения с LLM (через Ollama)
- **Telegram-бот** с режимами ответов (**short / default / full** + спец режимы)
- **PostgreSQL** как единый журнал (запрос/ответ/латентность/ошибки/метаданные)
- **Grafana** для метрик/дашбордов (top users, top words, modes, avg prompt length и т.д.)
- Далее можно нарастить: alerts, geo, intent, продуктовые метрики, ClickHouse/Kafka и т.п.

---

## Архитектура (актуально)

```

ai-lab/
├── llm_api/
│   ├── main.py                 # FastAPI endpoint /chat, /health
│   ├── schemas.py              # Pydantic схемы
│   ├── system_prompt.txt
│   └── core/
│       ├── intent.py           # intent detection (регексы/правила)
│       ├── modes.py            # режимы ответов (short/default/full/…)
│       ├── ollama.py           # вызов Ollama
│       ├── pg_logger.py        # логирование в Postgres
│       └── settings.py         # env-настройки
│
├── bot/
│   ├── handlers.py             # обработчики Telegram
│   ├── state.py                # состояние пользователей (mode)
│   ├── ui.py                   # inline-клавиатуры и кнопки
│   ├── utils.py                # разбиение длинных сообщений и т.п.
│   ├── texts.py                # help/about тексты
│   └── config.py               # конфиг/константы
│
├── grafana/
│   └── provisioning/
│       └── datasources/
│           └── postgres.yaml   # datasource Postgres через provisioning
│
├── telegram_bot.py             # точка входа Telegram-бота
├── tools/
│   └── smoke_test.py           # smoke-тест API
│
├── docker-compose.yml          # postgres + pgadmin + grafana
├── requirements.txt
├── .env
└── README.md

````

---

## Требования

- **Python 3.10+**
- **Docker + Docker Compose**
- **Ollama** (локально запущенный)
- Telegram Bot Token

---

## 1) Клонирование проекта

```bash
git clone <repo_url>
cd ai-lab
````

---

## 2) Python окружение

### Создание venv

```bash
python -m venv .venv
```

### Активация

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### Установка зависимостей

```bash
pip install -r requirements.txt
```

---

## 3) Настройка `.env`

Создай `.env` в корне проекта:

```env
# Telegram
BOT_TOKEN=YOUR_TELEGRAM_BOT_TOKEN
API_URL=http://127.0.0.1:8000

# Ollama
OLLAMA_CHAT_URL=http://localhost:11434/api/chat
OLLAMA_URL=http://localhost:11434/api/generate
OLLAMA_MODEL=gemma3:latest
OLLAMA_TIMEOUT=180

# Postgres (локально снаружи докера)
PG_DSN=postgresql://ai_bot:ai_bot_password_change_me@localhost:5432/ai_bot

# (опционально) Grafana
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=admin_change_me
POSTGRES_DB=ai_bot
POSTGRES_USER=ai_bot
POSTGRES_PASSWORD=ai_bot_password_change_me
```

---

## 4) Запуск инфраструктуры (Docker)

Поднимаем Postgres + pgAdmin + Grafana:

```bash
docker compose up -d
```

Проверка:

```bash
docker ps
```

Ожидаемо контейнеры:

* `postgres`
* `pgadmin`
* `ai-grafana`

Grafana доступна по порту из compose (например `http://localhost:3001`).

---

## 5) База данных: таблица логов

Таблица: `public.llm_requests`

Основные поля:

* `ts` (время)
* `session_id`, `chat_id`, `user_id`, `username`
* `mode`, `model`, `options`
* `prompt`, `response`
* `prompt_len`, `response_len`, `latency_ms`, `ok`, `error`
* метаданные: `ip`, `user_agent`, `lang`, `intent`

Если таблица создаётся вручную, пример SQL (упрощённый):

```sql
CREATE TABLE IF NOT EXISTS public.llm_requests (
  id            BIGSERIAL PRIMARY KEY,
  ts            TIMESTAMPTZ NOT NULL DEFAULT now(),

  session_id    TEXT NOT NULL,
  chat_id       BIGINT,
  user_id       BIGINT,
  username      TEXT,

  mode          TEXT NOT NULL,
  model         TEXT NOT NULL,
  options       JSONB,

  prompt        TEXT,
  response      TEXT,

  prompt_len    INT,
  response_len  INT,
  latency_ms    INT,
  ok            BOOLEAN NOT NULL,
  error         TEXT,

  ip            VARCHAR(64),
  user_agent    TEXT,
  lang          VARCHAR(8),
  intent        VARCHAR(64)
);

CREATE INDEX IF NOT EXISTS idx_llm_requests_ts ON public.llm_requests (ts DESC);
CREATE INDEX IF NOT EXISTS idx_llm_requests_session ON public.llm_requests (session_id);
CREATE INDEX IF NOT EXISTS idx_llm_requests_chat ON public.llm_requests (chat_id);
```

---

## 6) Запуск LLM API (FastAPI)

Из корня проекта:

```bash
python -m uvicorn llm_api.main:app --host 127.0.0.1 --port 8000 --reload --env-file .env
```

Проверка:

```bash
curl http://127.0.0.1:8000/health
```

Ожидаемый ответ:

```json
{"status":"ok","pg_enabled":true}
```

---

## 7) Smoke-тест API

```bash
python tools/smoke_test.py
```

---

## 8) Запуск Telegram-бота

В отдельном терминале:

```bash
python telegram_bot.py
```

Поддерживается:

* inline-кнопки режимов
* команды `/short /default /full`
* корректная обработка длинных ответов (chunking)
* безопасная обработка не-текст контента (заглушки)

---

## 9) Grafana: подключение Postgres и дашборды

Datasource создаётся через provisioning:
`grafana/provisioning/datasources/postgres.yaml`

### Важно про “No data после перезапуска”

Если после выключения/включения бота или сервисов Grafana показывает “No data”, самый быстрый фикс:

**Connections → Data sources → Postgres (ai_bot) → Save & test**

После этого панели снова начинают тянуть данные.

> Если хочется сделать “вообще без ручных тычков”, можно довести provisioning/переменные так, чтобы datasource всегда корректно резолвился при старте Grafana. (Это отдельный шаг.)

---

## 10) Полезные SQL заготовки для Grafana

### Топ пользователей по количеству запросов (за всё время)

```sql
SELECT
  username,
  COUNT(*) AS requests_count
FROM public.llm_requests
WHERE username IS NOT NULL
GROUP BY username
ORDER BY requests_count DESC
LIMIT 10;
```

### Средняя длина запроса по дням

```sql
SELECT
  date_trunc('day', ts) AS time,
  AVG(prompt_len) AS avg_prompt_len
FROM public.llm_requests
WHERE $__timeFilter(ts)
  AND prompt_len IS NOT NULL
GROUP BY 1
ORDER BY 1;
```

### Какой режим использовался чаще всего (за всё время)

```sql
SELECT
  mode,
  COUNT(*) AS cnt
FROM public.llm_requests
WHERE mode IS NOT NULL
GROUP BY mode
ORDER BY cnt DESC;
```

---

## 11) Дальнейшие шаги (поэтапно)

* 🧱 финализировать схему БД (нормализация + справочники + агрегации)
* 🧠 улучшить intent detection (правила → модель/эмбеддинги)
* 🌍 GeoIP (если появится реальный IP, не Telegram)
* 🚨 alerts (ошибки, p95 latency, всплески запросов)
* 📊 превратить дашборд в продуктовый стандарт (KPI, retention, DAU/WAU, cohort)

---

````

---

## Как правильно закоммитить и запушить (коротко)

```bash
git status
git add README.md
git commit -m "docs: update README for Grafana + provisioning + current structure"
git push
````


