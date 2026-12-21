"""LLM providers behind one method: complete(purpose, system, user) -> str."""
import logging
import os
import time
from typing import Callable, Optional

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Any problem talking to the model (missing key, auth, network...)."""


_NON_RETRYABLE = (
    "api key",
    "authentication",
    "401",
    "403",
    "400",
    "404",
    "invalid_api_key",
    "credit balance",
    "no credits remaining",
    "insufficient_quota",
    "not_found_error",
    "model_not_found",
)


def _retry(fn: Callable[[], str], tries: int = 3) -> str:
    last: Optional[Exception] = None
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:
            last = exc
            msg = str(exc).lower()
            if any(w in msg for w in _NON_RETRYABLE):
                break  # retrying will not fix auth, billing, or invalid model errors
            if i < tries - 1:
                time.sleep(1.5 * (i + 1))
    raise LLMError(f"LLM call failed: {last}") from last


_MAX_TOKENS_BY_PURPOSE = {
    "generate": 512,
    "verify": 160,
    "answer": 256,
}


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str, timeout_s: float = 30.0):
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise LLMError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
        try:
            import anthropic
        except ImportError as exc:
            raise LLMError("Install the SDK: pip install anthropic") from exc
        self.client = anthropic.Anthropic(max_retries=0, timeout=timeout_s)
        self.model = model

    def complete(self, purpose: str, system: str, user: str) -> str:
        max_tokens = _MAX_TOKENS_BY_PURPOSE.get(purpose, 512)

        def call() -> str:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=0,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return _retry(call)


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class OpenAILLM:
    """Chat-completions client supporting OpenAI and OpenAI-compatible endpoints (Gemini, Ollama)."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        name: str = "openai",
        env_var: str = "OPENAI_API_KEY",
        timeout_s: float = 30.0,
    ):
        key = api_key if api_key is not None else os.getenv(env_var)
        if not key:
            raise LLMError(f"{env_var} is not set. Add it to your .env file.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError("Install the SDK: pip install openai") from exc
        self.name = name
        self.client = OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=timeout_s)
        self.model = model

    def complete(self, purpose: str, system: str, user: str) -> str:
        max_tokens = _MAX_TOKENS_BY_PURPOSE.get(purpose, 512)

        def call() -> str:
            resp = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                max_tokens=max_tokens,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            return resp.choices[0].message.content or ""
        return _retry(call)


def _make_gemini(settings) -> OpenAILLM:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return OpenAILLM(
        settings.gemini_model,
        api_key=key,
        base_url=GEMINI_BASE_URL,
        name="gemini",
        env_var="GEMINI_API_KEY",
        timeout_s=settings.llm_timeout_s,
    )


def _make_ollama(settings) -> OpenAILLM:
    return OpenAILLM(
        settings.ollama_model,
        api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
        base_url=settings.ollama_base_url,
        name="ollama",
        env_var="OLLAMA_API_KEY",
        timeout_s=settings.llm_timeout_s,
    )


def get_llm(settings):
    provider = settings.provider
    if provider == "demo":
        from .demo import DemoLLM
        return DemoLLM()
    if provider == "anthropic":
        return AnthropicLLM(settings.anthropic_model, timeout_s=settings.llm_timeout_s)
    if provider == "openai":
        return OpenAILLM(settings.openai_model, timeout_s=settings.llm_timeout_s)
    if provider == "gemini":
        return _make_gemini(settings)
    if provider == "ollama":
        return _make_ollama(settings)
    if provider == "auto":
        if os.getenv("ANTHROPIC_API_KEY"):
            return AnthropicLLM(settings.anthropic_model, timeout_s=settings.llm_timeout_s)
        if os.getenv("OPENAI_API_KEY"):
            return OpenAILLM(settings.openai_model, timeout_s=settings.llm_timeout_s)
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            return _make_gemini(settings)
        if os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_MODEL"):
            return _make_ollama(settings)
        raise LLMError(
            "No API key found. Put ANTHROPIC_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY in .env, "
            "set LLM_PROVIDER=ollama, or run with --demo to try the loop offline."
        )
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use auto, anthropic, openai, gemini, ollama or demo.")
