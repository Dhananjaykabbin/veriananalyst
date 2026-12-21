"""Run: python check_setup.py        (add --live to make one tiny real API call per key)"""
import importlib.util
import os
import sys

print(f"Python {sys.version.split()[0]} (3.10+ recommended)")

try:
    from dotenv import load_dotenv
except ImportError:
    sys.exit("python-dotenv is missing. Run: pip install -r requirements.txt")

found = load_dotenv()
print(".env file loaded." if found else "No .env file found in this folder - copy .env.example to .env.")

keys = {
    "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY"),
    "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
    "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
}
for name, value in keys.items():
    print(f"{name} found. Length: {len(value)}" if value else f"{name} NOT set.")
print(f"OLLAMA_BASE_URL: {os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434/v1 (default)')}")

print("\nPackages:")
for pkg, role in [("anthropic", "Claude API"), ("openai", "OpenAI / Gemini / Ollama API"),
                  ("chromadb", "vector store (optional, falls back to numpy)"),
                  ("streamlit", "web UI (optional)"), ("fastapi", "REST API (optional)")]:
    print(f"  {'OK     ' if importlib.util.find_spec(pkg) else 'MISSING'} {pkg:10s} {role}")

if "--live" in sys.argv:
    print("\nLive API checks:")
    if keys["ANTHROPIC_API_KEY"]:
        try:
            import anthropic
            model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
            r = anthropic.Anthropic(max_retries=0, timeout=15.0).messages.create(
                model=model, max_tokens=10, messages=[{"role": "user", "content": "Reply with OK"}])
            print(f"  Anthropic OK ({model})")
        except Exception as exc:
            print(f"  Anthropic FAILED: {exc}")
    if keys["OPENAI_API_KEY"]:
        try:
            from openai import OpenAI
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            OpenAI(max_retries=0, timeout=15.0).chat.completions.create(
                model=model, max_tokens=5, messages=[{"role": "user", "content": "Reply with OK"}])
            print(f"  OpenAI OK ({model})")
        except Exception as exc:
            print(f"  OpenAI FAILED: {exc}")
    if keys["GEMINI_API_KEY"]:
        try:
            from openai import OpenAI
            model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
            OpenAI(
                api_key=keys["GEMINI_API_KEY"],
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                max_retries=0,
                timeout=15.0,
            ).chat.completions.create(model=model, temperature=0, max_tokens=10,
                                      messages=[{"role": "user", "content": "Reply with OK"}])
            print(f"  Gemini OK ({model})")
        except Exception as exc:
            print(f"  Gemini FAILED: {exc}")
    if os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_MODEL") or os.getenv("LLM_PROVIDER", "").lower() == "ollama":
        try:
            from openai import OpenAI
            base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
            if not base.endswith("/v1"):
                base += "/v1"
            model = os.getenv("OLLAMA_MODEL", "llama3.2")
            OpenAI(api_key=os.getenv("OLLAMA_API_KEY", "ollama"), base_url=base, max_retries=0, timeout=10.0).chat.completions.create(
                model=model, max_tokens=5, messages=[{"role": "user", "content": "Reply with OK"}])
            print(f"  Ollama OK ({model} @ {base})")
        except Exception as exc:
            print(f"  Ollama FAILED: {exc}")
