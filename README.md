# VeriAnalyst — Self-Correcting AI Data Analyst

Ask a question in plain English. VeriAnalyst retrieves the relevant schema and business rules, generates a single read-only SQLite query, validates and executes it inside a hardened sandbox, audits the result **against those business rules**, retries on errors (bounded loop), and returns an exact, traceable answer with per-step latency telemetry.

## Architecture

```mermaid
flowchart LR
    Q[User Question] --> C{LRU Cache?}
    C -- Hit --> R[Instant Answer < 1 ms]
    C -- Miss --> RET[Retrieve Schema & Business Rules]
    RET --> GEN[LLM: Generate 1 SQLite Query]
    GEN --> VAL[Static SQL Gate: SELECT / WITH only]
    VAL -- Reject --> GEN
    VAL --> EXEC[Read-Only SQLite + Authorizer + Timeout + Row Cap]
    EXEC -- Error --> GEN
    EXEC --> DET[Deterministic Sanity Checks: empty / all NULL]
    DET -- Suspicious --> GEN
    DET --> AUD[LLM Auditor: Verifies Against Business Rules]
    AUD -- Reject --> GEN
    AUD -- Accept --> FMT[Exact Deterministic Formatter or Optional LLM Summary]
    FMT --> R
```

## Real Latency Benchmark (Live Gemini API)

Measured on the same machine and question (`"What is the total revenue?"`):

| Metric | Before | After | Improvement |
| --- | ---: | ---: | ---: |
| Module import | `4.37 s` | `0.27 s` | **16x faster** |
| Agent build (`build_agent`) | `20.11 s` | `1.17 s` | **17x faster** |
| End-to-end live query | `319.7 s` (`gemini-3.5-flash`, 3 calls) | `1.81 s` (`gemini-3.1-flash-lite`, 2 calls) | **176x faster** |
| Repeat query (LRU cache hit) | `~319.7 s` | `0.19 ms` | **instant** |

### Why It Was Slow & What Was Fixed
1. **Default Gemini model (`gemini-3.5-flash`) queued/timed out** (15s generate + 44s verify + 261s answer) -> switched default to `gemini-3.1-flash-lite` (1.1s per call) with `temperature=0`, per-purpose `max_tokens`, and `timeout=30s`.
2. **Startup subprocess probe** (`chromadb` native import took ~15s and crashed with `0xC0000005` on Windows) -> `VECTOR_STORE=auto` now uses the exact, zero-crash numpy `SimpleStore` directly; `chromadb` moved to `requirements-optional.txt`.
3. **Unnecessary 3rd LLM call** just to phrase scalar/small rows -> deterministic formatter (`LLM_ANSWER=false` default) cuts 1 full round-trip and eliminates number hallucination.
4. **Verifier correctness bug** -> `verify_user()` previously lacked the retrieved business rules/schema context; it now receives `RELEVANT SCHEMA & BUSINESS RULES`.
5. **No caching or telemetry** -> added bounded LRU cache (verified results only), per-attempt `elapsed_ms`, `retrieval_ms`, `sql_ms`, `llm_ms`, `llm_calls`, and FastAPI `/metrics`.

## Security (Defense in Depth)

1. **Static gate** (`validate_sql`): strips leading SQL comments and accepts only `SELECT` / `WITH ... SELECT`.
2. **OS/DB read-only URI**: connects with SQLite `mode=ro`.
3. **SQLite authorizer**: allows only `SQLITE_SELECT`, `SQLITE_READ`, `SQLITE_FUNCTION`, and `SQLITE_RECURSIVE` — blocks `DELETE`, `UPDATE`, `INSERT`, `DROP`, `PRAGMA`, `ATTACH`, etc.
4. **Resource guards**: row cap (`max_rows=200`) and execution progress-handler timeout (`query_timeout_s=5.0`).
5. **LLM guardrails**: `max_retries=0` with fast-fail on auth/billing/400/404 errors, bounded retries (`MAX_ATTEMPTS=3`), and `.env` excluded from git and Docker build context.

## Quickstart (Windows / PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # set GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY, or LLM_PROVIDER=ollama
python check_setup.py --live  # verifies packages + live key
python -m unittest discover -v
python -m veriananalyst.cli --demo "What is the total revenue?"
python -m veriananalyst.cli --demo --eval
python -m veriananalyst.cli --provider gemini "What is the total revenue?"
python -m veriananalyst.cli --no-verify "What is the total revenue?"   # fastest single-LLM-call mode
streamlit run app_streamlit.py
uvicorn veriananalyst.api:app --reload
```

### API Endpoints
- `GET /health` — liveness + active provider/model/store readiness
- `GET /metrics` — `requests_total`, `cache_hits`, `cache_hit_rate`, `errors_total`, `avg_latency_ms`
- `POST /ask` — `{"question": "What is the total revenue?"}`
- `POST /cache/clear` — resets the LRU query cache

## Deploy with Docker Compose

```powershell
copy .env.example .env
docker compose up --build -d
```
- FastAPI: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`
- Optional local Ollama container: `docker compose --profile ollama up --build -d` (set `LLM_PROVIDER=ollama` and `OLLAMA_BASE_URL=http://ollama:11434/v1` in `.env`, then `docker exec -it veriananalyst-ollama ollama pull llama3.2`).

## Project Layout

| File | Responsibility |
| --- | --- |
| `veriananalyst/agent.py` | Self-correcting loop, LRU cache, deterministic formatter, latency telemetry |
| `veriananalyst/config.py` | Environment-driven `Settings` dataclass |
| `veriananalyst/database.py` | Deterministic shop DB, schema introspection, hardened read-only SQLite execution |
| `veriananalyst/prompts.py` | Central SQL generator, business-rule-aware auditor, and answer prompts |
| `veriananalyst/llm.py` | Multi-provider client (Anthropic, OpenAI, Gemini, Ollama) with fast-fail retries |
| `veriananalyst/vectorstore.py` | Numpy `SimpleStore` (default) + optional `ChromaStore` guard |
| `veriananalyst/embeddings.py` | Offline hash embedder + optional OpenAI embeddings |
| `veriananalyst/api.py` | FastAPI service with CORS, validation, `/health`, `/metrics`, `/cache/clear` |
| `veriananalyst/cli.py` | CLI runner with `--demo`, `--provider`, `--eval`, `--no-verify`, `--llm-answer` |
| `app_streamlit.py` | Streamlit UI with latency metric cards, correction trace, and cache controls |
| `tests/test_core.py` | Unit tests covering DB security, SQL extraction, retrieval, cache, verifier, and loop |
| `.github/workflows/ci.yml` | GitHub Actions CI running tests and evaluation smoke check on every push/PR |
