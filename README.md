# Universal AI Agent Engine

Мультитенантный AI-движок и веб-платформа (**AI Business Studio**) для автоматизации бизнес-процессов (CRM, поиск лидов, оценка сделок, поддержка с RAG, аналитика продаж) на **Python 3.11+**, **FastAPI**, **PostgreSQL + pgvector**, с приоритетом **Global Cloud API → Backup Cloud APIs → Local Ollama (`qwen3.5:4b`)** и ручным переключателем на локальную модель.

- **Веб-интерфейс для клиентов:** `http://localhost:8000/`
- **Swagger REST API:** `http://localhost:8000/docs`

---

## 📖 Руководство пользователя (как пользоваться системой)

### 1. Зачем нужен ключ компании (`X-API-Key`) и как начать
Система работает по принципу **мультитенантности** — на одном сервере могут работать десятки разных компаний, и их данные **полностью изолированы друг от друга** (отдельные клиенты, сделки, база знаний и история чатов).

- **Ключ доступа (`X-API-Key`)** — это личный ключ вашей компании. Он открывает доступ только к вашим данным.
- При первом открытии сайта по умолчанию выбрана демо-компания (`Acme Dental Equipment`), чтобы можно было сразу посмотреть интерфейс.
- **Чтобы начать работу со своим бизнесом:**
  1. Нажмите **`＋ Новая компания`** в левой панели.
  2. Введите название вашей компании и сферу деятельности (email и чужой ключ не требуются).
  3. Нажмите **`Создать`** — система создаст чистую изолированную базу и покажет ваш личный **ключ доступа**. **Обязательно сохраните его**, чтобы заходить в свою компанию с других устройств через кнопку **`🔑 Ключ`**.

### 2. Разделы веб-интерфейса
- **💬 AI-помощник** — чат в стиле ChatGPT (понимает армянский, русский и английский). Помогает разобраться в системе и отвечает на рабочие вопросы строго по загруженным документам вашей компании с указанием источников, токенов и времени ответа.
- **📚 База знаний** — загружайте прайс-листы, условия доставки, гарантию, инструкции и FAQ (текстом или файлами `.pdf` / `.txt` / `.md` / `.csv` / `.json`). После загрузки **AI-помощник** сразу начнёт отвечать с опорой на эти данные.
- **🚀 Поиск и задачи** — запуск автоматических AI-сценариев в один клик:
  - **Найти клиентов → Оценить:** находит реальные компании (с сайтами и контактами), сверяет с вашей базой, оценивает потенциал каждого лида под ваш товар и предлагает сделку.
  - **Аналитика продаж:** считает подтверждённую выручку (`won`), находит зависшие сделки и точки роста.
  - **Полный аудит и новые клиенты:** запускает аналитику и поиск клиентов параллельно на двух облачных моделях, затем формирует общий план продаж.
- **⏳ Ожидают решения** — контроль важных действий (Human-in-the-Loop): ИИ не добавляет массово клиентов и не создаёт сделки без вашего согласия. Подтвердить или отклонить действие можно в один клик.
- **📋 Клиенты и Сделки** — ваша CRM: список лидов (с кликабельными ссылками на сайты), сделки и ручное добавление клиентов.
- **⚙️ Настройки ИИ** — реальная статистика затрат (токены, время, стоимость облачных моделей и время локальной модели `qwen3.5:4b`) и переключение между облачными моделями и локальной моделью.

---

## Быстрый старт и перенос на локальный сервер (Docker Compose)

1. Скопируйте проект на ваш сервер и создайте `.env` из шаблона:

```bash
cp .env.example .env
# Впишите API-ключи в .env:
#   CLOUD_LLM_API_KEY    — главный облачный API (например OpenAI / Gemini / DeepSeek)
#   BACKUP_LLM_1_API_KEY — запасной API #1 (например Groq Free Tier)
#   BACKUP_LLM_2_API_KEY — запасной API #2 (например OpenRouter :free)
```

2. Запустите стек (в фоне `-d` для сервера):

```bash
docker compose up -d --build
```

Если Ollama установлена прямо на сервере (порт `11434`), контейнер подключится к ней автоматически через `host.docker.internal:11434`.  
Если нужно поднять Ollama внутри Docker:
```bash
docker compose --profile ollama up -d --build
```

3. При старте автоматически создаются все 17 таблиц БД (включая расширение `pgvector`) и загружаются сиды (`AUTO_SEED_ON_STARTUP=true`).  
Ручной запуск сидов (идемпотентный):

```bash
docker compose exec app python -m scripts.seed
```

4. Откройте:
   - **Веб-интерфейс:** **http://localhost:8000/**
   - **Swagger UI:** **http://localhost:8000/docs**

### Dev API-ключи из сидов (`X-API-Key`)

| Tenant | User | Role | `X-API-Key` |
|---|---|---|---|
| `acme-dental` | `admin@acme-dental.local` | `admin` | `acme-admin-key` |
| `acme-dental` | `manager@acme-dental.local` | `manager` | `acme-manager-key` |
| `acme-dental` | `viewer@acme-dental.local` | `viewer` | `acme-viewer-key` |
| `nordic-saas` | `admin@nordic-saas.local` | `admin` | `nordic-admin-key` |

---

## Локальный запуск и тесты (`pytest`)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Запуск всех тестов локально на SQLite (без Docker):
pytest -v

# Запуск тех же тестов на реальном PostgreSQL 16 + pgvector + RLS:
TEST_DATABASE_URL=postgresql+asyncpg://agent_engine:agent_engine@localhost:5432/agent_engine pytest -v
```

*(В GitHub Actions `.github/workflows/ci.yml` оба прогона — и SQLite, и реальный `pgvector/pgvector:pg16` с проверкой RLS — выполняются автоматически при каждом `git push`.)*

---

## Архитектура

Подробный сравнительный анализ моделей (Gemini, Groq, OpenRouter, Local Ollama), живые замеры скорости/токенов/Function Calling и расчёт себестоимости см. в [MODEL_BENCHMARK_REPORT.md](MODEL_BENCHMARK_REPORT.md).  
Отчёт по метрикам качества скоринга лидов (45 размеченных лидов, Precision/Recall/F1) и кросс-языкового RAG-поиска (Top-1 / MRR) см. в [EVALUATION_REPORT.md](EVALUATION_REPORT.md).

```mermaid
flowchart TB
    subgraph Entry["1. Вход клиентов (Client Entrypoints)"]
        WebUI["Web UI — AI Business Studio (/)<br/>ChatGPT-чат (Markdown) · Поиск · HITL · CRM · PDF"]
        Swagger["Swagger REST API (/docs)<br/>Authorize · Create Company · DAG Visualizer"]
        TenantsAPI["Self-Service Onboarding<br/>POST /tenants (без ключа, rate-limit 20/ч)"]
    end

    subgraph Security["2. FastAPI & Security Gate"]
        Auth["Auth + RBAC + PostgreSQL RLS<br/>X-API-Key -> role -> set_config(current_tenant_id)"]
        Guard["Security Guard & Idempotency<br/>Prompt-Injection (EN/RU/HY) · Cross-Tenant (403) · Audit Logs"]
    end

    subgraph Core["3. DAG Orchestrator, 4 Агента и RAG / PDF"]
        Orch["DAG Orchestrator (engine.py)<br/>Kahn Cycle Check · Parallel Waves (asyncio.gather)<br/>Background 202 · Retry/Timeout · Resume · Crash Recovery"]
        HITL["Human-in-the-Loop (HITL)<br/>waiting_confirmation -> pending_actions<br/>POST /actions/{id}/decision (approve / reject)"]

        Search["Customer Search Agent<br/>OSM Overpass -> Nominatim -> DDG<br/>Дедуп доменов · сверка CRM · Bulk HITL"]
        Sales["Sales Agent<br/>Relevance Scoring (0-100) · Fit Verdict<br/>Function Calling · Deal & Callback HITL"]
        Support["Support Agent<br/>Hybrid RAG + Citations · Memory<br/>Function Calling · Task HITL"]
        Analytics["Analytics Agent<br/>Deterministic won-only SQL/Python<br/>Точный MoM % · Partial Month · Insights"]

        RAG["RAG + PDF + Memory Service<br/>pypdf / md / csv · 384-dim HY/RU/EN<br/>Hybrid pgvector &lt;=&gt; + IDF · Platform Guide"]
    end

    subgraph LLM["4. Config-Driven LLM Router (Auto-Failover & Telemetry)"]
        Router["LLM Router (YAML + DB Config)<br/>Parallel Cloud Spread · llm_usage_logs · 503 Guard"]
        P1["1. Primary Cloud<br/>Gemini 3.5 Flash Lite"]
        P2["2. Backup #1<br/>Groq (gpt-oss-120b)"]
        P3["3. Backup #2<br/>OpenRouter (:free)"]
        P4["4. Local Fallback / Admin<br/>Ollama (qwen3.5:4b, $0)"]
    end

    subgraph Data["5. PostgreSQL 16 + pgvector + FORCE RLS (17 таблиц)"]
        DBCore[("Core, Tasks & Telemetry<br/>8 tables")]
        DBCRM[("CRM Entities (RLS)<br/>6 tables")]
        DBRAG[("pgvector & Memory (RLS)<br/>3 tables")]
    end

    WebUI --> Auth
    Swagger --> Auth
    WebUI --> TenantsAPI
    Swagger --> TenantsAPI
    TenantsAPI --> DBCore
    Auth --> Guard

    Guard -- "POST /tasks" --> Orch
    Guard -- "POST /rag/query & upload" --> RAG
    Guard -- "CRM CRUD" --> DBCRM

    Orch --> Search
    Orch --> Sales
    Orch --> Support
    Orch --> Analytics
    Orch <--> HITL

    Search -- "depends_on (leads)" --> Sales
    Analytics -. "parallel wave" .-> Sales
    Support <--> RAG

    Search --> Router
    Sales --> Router
    Support --> Router
    Analytics --> Router
    RAG --> Router

    Router --> P1
    P1 -. "429 / 402 / timeout" .-> P2
    P2 -. "failover" .-> P3
    P3 -. "emergency" .-> P4
    Router -. "admin force_local" .-> P4

    Router --> DBCore
    Orch --> DBCore
    Search --> DBCRM
    Sales --> DBCRM
    Analytics --> DBCRM
    RAG --> DBRAG
```

```text
app/
├── main.py                  # FastAPI entrypoint, CORS, / (Web UI), /docs (Dark Swagger), crash recovery
├── config.py                # Pydantic Settings + YAML defaults loader
├── frontend/
│   └── index.html           # Встроенный клиентский Web UI (ChatGPT-чат с Markdown, Поиск, HITL, CRM, PDF, Настройки ИИ)
├── db/
│   ├── session.py           # Async SQLAlchemy 2.0 pool, safe RLS reset (rollback/invalidate), migrations
│   ├── types.py             # EmbeddingVector: native pgvector VECTOR(384) + <=> comparator on PG, JSON on SQLite
│   └── models.py            # 17 таблиц с tenant_id изоляцией и FORCE ROW LEVEL SECURITY
├── llm/
│   ├── providers.py         # OpenAICompatibleProvider (Gemini/Groq/OpenRouter), OllamaProvider (qwen3.5:4b), Mock
│   └── router.py            # Config-driven LLMRouter (DB -> YAML -> env), parallel spread, failover, llm_usage_logs
├── orchestrator/
│   ├── dag.py               # Kahn's topological sort, cycle detection, max_steps, preset DAGs
│   └── engine.py            # Parallel waves (asyncio.gather), 202 background, retry/timeout, resume, HITL
├── agents/
│   ├── base.py              # BaseAgent contract & AgentExecutionContext
│   ├── tools.py             # Bounded Function Calling ToolLoopRunner (RBAC + multi-turn tools)
│   ├── customer_search.py   # OSM Overpass -> Nominatim -> DuckDuckGo + domain dedup + CRM cross-check + bulk HITL
│   ├── sales.py             # Relevance-aware lead scoring (HY/RU/EN) + Function Calling + HITL Deal/Callback creation
│   ├── support.py           # Hybrid RAG (pgvector + IDF) + Function Calling + citations + memory + HITL task
│   └── analytics.py         # Deterministic won-only SQL KPI aggregation + partial month + LLM insights
├── rag/
│   ├── embeddings.py        # Multi-language n-gram embeddings (HY/RU/EN) + Ollama/OpenAI adapters
│   └── service.py           # Chunking, pgvector cosine distance + IDF rerank, memory, built-in platform guide
├── security/
│   ├── auth.py              # X-API-Key / Bearer multi-tenant AuthContext + OpenAPI Authorize
│   ├── rbac.py              # User roles (admin/manager/agent/viewer) + AGENT_PERMISSIONS matrix
│   ├── guard.py             # Prompt injection detector (EN/RU/HY) + cross-tenant blocker + web sanitizer
│   └── audit.py             # Audit log recorder
└── api/
    ├── tenants.py           # Self-service POST /tenants (без ключа), /tenants/me, /tenants/me/users
    ├── tasks.py             # /tasks, /tasks/{id}/dag, /tasks/{id}/resume, /tasks/{id}/stats, /actions/{id}/decision
    ├── routing.py           # /routing-configs, /mode, /providers, /usage-summary
    ├── rag.py               # /rag/documents, /rag/documents/upload (.pdf via pypdf, .md, .csv), /rag/query
    ├── crm.py               # /crm/{customers,leads,deals,tasks,messages,sales-history}, /audit-logs
    ├── dag_widget.py        # Встроенный SVG DAG Visualizer для Swagger UI
    └── tenant_widget.py     # Кнопка Create Company рядом с Authorize в Swagger UI
```

### Ключевые механизмы

1. **Config-driven LLM Router (`app/llm/router.py`) — Cloud-First + Запасные API + Админ-переключатель**
   - **Порядок работы по умолчанию**:
     1. Главный облачный API (`openai_compatible`: OpenAI / Gemini / DeepSeek).
     2. Запасной облачный API #1 (`cloud_backup_1`, например Groq Free Tier) — подключается автоматически при ошибке, таймауте, `429` или `402`.
     3. Запасной облачный API #2 (`cloud_backup_2`, например OpenRouter `:free`) — подключается автоматически, если запасной #1 тоже недоступен.
     4. Локальная Ollama (`qwen3.5:4b`) — **только в крайнем случае** (когда все облачные API недоступны/кончились токены) **либо по явному запросу админа**.
     5. Если недоступны абсолютно все модели (и `ALLOW_MOCK_FALLBACK=false`), система **не выдумывает фейковый ответ**, а честно возвращает `"AI models are currently overloaded. Your request will be processed later."` (статус задачи `deferred` для последующего `/tasks/{id}/resume`, или HTTP `503` для `/rag/query`).
   - **Команды админа для запуска на локальной модели (`admin` only)**:
     - На одну задачу: `"force_local_model": true` в `POST /tasks` или `POST /rag/query`.
     - Глобально для тенанта (кнопка в Swagger): `POST /routing-configs/mode` с `{"mode": "force_local"}` или `{"mode": "cloud_first"}`.
     - Проверить статус всех провайдеров (без раскрытия ключей): `GET /routing-configs/providers`.
   - Каждый вызов (успешный, fallback и ошибочный) пишется в `llm_usage_logs` (включая локальные метрики Ollama `tokens_per_second`, `load_time_ms`, `eval_time_ms`); агрегация по задаче доступна в `GET /tasks/{task_id}/stats` (алиас `/tasks/{task_id}/usage`).

2. **DAG Orchestrator (`app/orchestrator/engine.py`)**
   - Валидация графа через топологическую сортировку Кана: защита от циклов (`Cycle detected`), отсутствующих зависимостей и превышения `max_steps`.
   - Независимые шаги одной волны выполняются параллельно через `asyncio.gather`, причём каждый шаг получает собственную `AsyncSession` для безопасности при конкурентной работе с `asyncpg`.
   - `POST /tasks/{id}/resume` перезапускает только `failed`-шаги и их потомков, **не повторяя** уже завершённые (`completed`) шаги.
   - **Human-in-the-loop (HITL)**: чувствительные действия (`create_deal`, `bulk_create_leads`, либо шаг с `requires_confirmation=true`) переводят шаг и задачу в `waiting_confirmation` и создают `pending_actions`. После `POST /actions/{action_id}/decision` (`approve` / `reject`) действие либо коммитится в CRM с продолжением DAG, либо отклоняется с отменой задачи.

3. **RAG + Memory (`app/rag/service.py`)**
   - На PostgreSQL используется нативный `pgvector` (`VECTOR(384)` + оператор косинусного расстояния `<=>`) с обязательным `WHERE tenant_id = :tenant_id`.
   - Ответы возвращают структурированные `citations` (`document_id`, `title`, `source`, `chunk_index`, `score`, `snippet`), а диалоги сохраняются в `conversation_messages`.

4. **Security & Multi-tenancy (Defense-in-Depth)**
   - Двойная изоляция всех 15 тенантных таблиц: фильтрация `tenant_id` в приложении **+ fail-closed PostgreSQL Row-Level Security (`RLS`)** через `app.current_tenant_id` (с не-суперпользовательской ролью `agent_app` `NOBYPASSRLS` в `docker/init-db.sql`).
   - RBAC для пользователей (`admin`, `manager`, `agent`, `viewer`) + матрица прав агентов `AGENT_PERMISSIONS`.
   - Защита от prompt injection (EN/RU/HY) и явных кросс-тенантных запросов (`HTTP 403`) с логированием в `audit_logs`.
   - Поддержка заголовка `Idempotency-Key` для `POST /tasks`, `POST /crm/leads`, `POST /crm/deals` и `crm_tasks`.

---

## Примеры запросов (curl)

### 1. Поиск стоматологий в Ереване + пайплайн лид → сделка (с HITL)
```bash
curl -X POST http://localhost:8000/tasks \
  -H "X-API-Key: acme-admin-key" \
  -H "Idempotency-Key: demo-yerevan-001" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Yerevan Dental Prospecting",
    "goal": "Найти стоматологии в Ереване и предложить сделку лучшему лиду",
    "task_type": "lead_to_deal_pipeline",
    "input_payload": {
      "query": "стоматологии в Ереване",
      "city": "Yerevan",
      "limit": 3,
      "save_to_crm": true,
      "propose_deal": true
    }
  }'
```

### 2. Подтверждение `pending_action` (HITL)
```bash
curl -X POST http://localhost:8000/actions/<ACTION_ID>/decision \
  -H "X-API-Key: acme-admin-key" \
  -H "Content-Type: application/json" \
  -d '{"decision": "approve", "comment": "Одобрено отделом продаж"}'
```

### 3. Динамическая смена модели для агента без правки кода
```bash
curl -X PUT http://localhost:8000/routing-configs \
  -H "X-API-Key: acme-admin-key" \
  -H "Content-Type: application/json" \
  -d '{
    "agent_name": "support",
    "primary_provider": "ollama",
    "primary_model": "qwen3.5:4b",
    "fallback_provider": "openai_compatible",
    "fallback_model": "gemini-3.5-flash-lite",
    "max_retries": 1
  }'
```

### 4. Статистика токенов, времени и стоимости задачи
```bash
curl http://localhost:8000/tasks/<TASK_ID>/stats \
  -H "X-API-Key: acme-admin-key"
```

### 5. Проверка прогресса задачи и продолжение с упавшего шага (`resume`)
```bash
curl http://localhost:8000/tasks/<TASK_ID> \
  -H "X-API-Key: acme-admin-key"

curl -X POST http://localhost:8000/tasks/<TASK_ID>/resume \
  -H "X-API-Key: acme-admin-key" \
  -H "Content-Type: application/json" \
  -d '{}'
```

---

## Осознанные компромиссы MVP (скорость vs. production)

1. **Фоновый и синхронный запуск DAG (`run_in_background`)**: `POST /tasks` поддерживает оба режима — синхронный (`run_in_background=false`, удобно для быстрых тестов в Swagger) и неблокирующий фоновый (`run_in_background=true`, мгновенный `HTTP 202 Accepted` + опрос `GET /tasks/{id}` и авто-восстановление прерванных при рестарте задач через `recover_interrupted_tasks` + `/resume`). Для горизонтального масштабирования на десятки воркеров поверх этой же модели состояний легко подключаются ARQ/Celery/Temporal.
2. **Автосоздание таблиц вместо Alembic**: для скорости старта схемы поднимаются через `Base.metadata.create_all` (+ `CREATE EXTENSION IF NOT EXISTS vector`). При переходе к production нужно добавить Alembic-миграции и HNSW/IVFFlat-индексы на `document_chunks.embedding`.
3. **Лёгкие локальные эмбеддинги по умолчанию**: `local_hash` (384-dim n-gram/token hashing) позволяет мгновенно запускать RU/EN RAG без скачивания гигабайтных моделей. Для семантического поиска высокого качества достаточно переключить `EMBEDDING_PROVIDER=ollama` (`OLLAMA_EMBEDDING_MODEL=nomic-embed-text`) или `openai_compatible` в `.env`.
4. **Аутентификация по API-ключу**: вместо полного OAuth2/JWT + bcrypt реализованы tenant-scoped API-ключи (`X-API-Key`) и RBAC-роли. Это даёт мгновенную проверяемость мультитенантности и прав без boilerplate-кода авторизации.
5. **Web-поиск `customer_search`**: использует реальный бесплатный **OpenStreetMap Overpass API** (до 20–30 реальных компаний в Ереване/Армении с телефонами, адресами и сайтами) + DuckDuckGo HTML-парсер + сверку с CRM тенанта + fallback-каталог при недоступности сети. В production легко подключаются Google Places / 2GIS / Spyur.am.
6. **Базовая защита от prompt injection**: реализована regex-эвристиками (EN/RU) + санитизацией HTML. В production её следует дополнить классификатором на лёгкой модели и строгим разделением data/instruction каналов.
