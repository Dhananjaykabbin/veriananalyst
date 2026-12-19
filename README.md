# VeriAnalyst - self-correcting AI data analyst

Ask a question in plain English -> it writes SQL, runs it safely, checks the result, fixes its own
mistakes (bounded retries), then answers.

## The loop (veriananalyst/agent.py)
1. **Retrieve** - embed the question, fetch the most relevant table descriptions + business rules (ChromaDB, or a numpy fallback).
2. **Generate** - LLM writes ONE SQLite statement.
3. **Validate** - static check: SELECT / WITH only.
4. **Execute** - read-only connection (`mode=ro`) + SQLite authorizer (only SELECT/READ/FUNCTION) + row cap + time limit.
5. **Verify** - automatic checks (error / no rows / all NULL) then an LLM auditor returns JSON `{ok, reason}`.
6. **Correct** - if anything fails, the previous SQL + the exact problem go back to step 2. Max `MAX_ATTEMPTS` (default 3).
7. **Answer** - final status is `verified`, `unverified` (shown with a warning) or `failed`.

## Run (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        (then put your Anthropic, OpenAI, Gemini, or Ollama settings in .env)
python check_setup.py --live  (confirms keys + packages)
python -m unittest discover -v
python -m veriananalyst.cli --demo            (offline, no key, watch the loop fix mistakes)
python -m veriananalyst.cli --provider gemini "What is the total revenue?"
python -m veriananalyst.cli --provider ollama "What is the total revenue?"
python -m veriananalyst.cli --eval            (execution accuracy on 8 golden questions)
streamlit run app_streamlit.py
uvicorn veriananalyst.api:app --reload        (POST /ask {"question": "..."})
```
Core needs only python-dotenv, numpy and one LLM SDK (`anthropic` or `openai`, which also powers Gemini and Ollama). ChromaDB, Streamlit and FastAPI are optional.

## Deploy with Docker
```
copy .env.example .env        (configure ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, or LLM_PROVIDER=ollama/demo)
docker compose up --build -d
```
- FastAPI API: `http://localhost:8000` (`GET /health`, `POST /ask`, `GET /docs`)
- Streamlit UI: `http://localhost:8501`
- Optional bundled Ollama service: `docker compose --profile ollama up --build -d` (set `LLM_PROVIDER=ollama` and `OLLAMA_BASE_URL=http://ollama:11434/v1` in `.env`, then pull a model with `docker exec -it veriananalyst-ollama ollama pull llama3.2`).

## Files
config.py settings | database.py sample DB + safe execution | embeddings.py | vectorstore.py (Chroma/numpy)
| llm.py (Anthropic/OpenAI/Gemini/Ollama) | prompts.py | agent.py (the loop) | golden.py + evaluate.py | demo.py (offline model)
| cli.py | api.py | app_streamlit.py | tests/test_core.py | Dockerfile | docker-compose.yml
