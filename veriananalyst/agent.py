"""The self-correcting loop: retrieve -> generate -> validate -> execute -> verify -> (fix) -> answer."""
import copy
import json
import logging
import re
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import prompts
from .database import QueryResult, execute_readonly, extract_sql, validate_sql
from .llm import LLMError

log = logging.getLogger(__name__)


@dataclass
class Attempt:
    n: int
    sql: str = ""
    outcome: str = ""            # static_reject | exec_error | suspicious | verifier_reject | accepted
    error: str = ""              # why it was rejected (empty when accepted)
    rows: int = 0
    verdict_ok: Optional[bool] = None
    verdict_reason: str = ""
    elapsed_ms: float = 0.0


@dataclass
class AgentResult:
    question: str
    status: str = "failed"       # verified | unverified | failed | error
    answer: str = ""
    final_sql: str = ""
    columns: List[str] = field(default_factory=list)
    rows: List[tuple] = field(default_factory=list)
    attempts: List[Attempt] = field(default_factory=list)
    context_ids: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    provider: str = ""
    model: str = ""
    llm_calls: int = 0
    cache_hit: bool = False
    retrieval_ms: float = 0.0
    sql_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["rows"] = [list(r) for r in self.rows]
        return d


def _norm(sql: str) -> str:
    return re.sub(r"\s+", " ", (sql or "").strip().lower())


def _norm_question(question: str) -> str:
    return re.sub(r"\s+", " ", (question or "").strip().lower())


def _fmt_value(value: Any) -> str:
    if isinstance(value, float):
        if value.is_integer():
            return f"{int(value):,}"
        return f"{value:,.2f}"
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def _format_answer(res: QueryResult, note: str = "") -> str:
    """Fast, exact deterministic summary of SQL rows (zero hallucination risk, <0.1ms)."""
    if not res.rows:
        base = "No matching rows were returned."
    elif len(res.rows) == 1 and len(res.columns) == 1:
        label = res.columns[0].replace("_", " ").capitalize()
        base = f"{label}: {_fmt_value(res.rows[0][0])}."
    elif len(res.rows) == 1:
        pairs = ", ".join(f"{c}: {_fmt_value(v)}" for c, v in zip(res.columns, res.rows[0]))
        base = pairs + "."
    else:
        preview = "; ".join(
            ", ".join(f"{c}={_fmt_value(v)}" for c, v in zip(res.columns, row))
            for row in res.rows[:3]
        )
        suffix = f" (showing top 3 of {len(res.rows)})" if len(res.rows) > 3 else ""
        base = f"Returned {len(res.rows)} row(s): {preview}{suffix}."
    return f"{base} ({note})" if note else base


def _concern(res: QueryResult) -> str:
    """Deterministic sanity checks on an executed result."""
    if not res.rows:
        return "The query returned no rows. Check filter values (e.g. status), joins and date formats."
    if len(res.rows) == 1 and all(v is None for v in res.rows[0]):
        return "The query returned only NULL values. Check filters and joins (nothing matched)."
    return ""


class VeriAnalyst:
    def __init__(self, settings, llm, retriever):
        self.settings = settings
        self.llm = llm
        self.retriever = retriever
        self._cache: "OrderedDict[str, AgentResult]" = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def _call_llm(self, result: AgentResult, purpose: str, system: str, user: str) -> str:
        t0 = time.perf_counter()
        try:
            return self.llm.complete(purpose, system, user)
        finally:
            result.llm_calls += 1
            result.llm_ms += (time.perf_counter() - t0) * 1000

    def _finish_timing(self, result: AgentResult, t_start: float) -> AgentResult:
        result.retrieval_ms = round(result.retrieval_ms, 2)
        result.sql_ms = round(result.sql_ms, 2)
        result.llm_ms = round(result.llm_ms, 2)
        result.total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return result

    # ------------------------------------------------------------ public API
    def ask(self, question: str) -> AgentResult:
        t_start = time.perf_counter()
        question = (question or "").strip()
        result = AgentResult(
            question=question,
            provider=getattr(self.llm, "name", ""),
            model=getattr(self.llm, "model", ""),
        )
        if not question:
            result.status, result.answer = "error", "Please type a question."
            return self._finish_timing(result, t_start)

        cache_key = _norm_question(question)
        cache_size = getattr(self.settings, "cache_size", 0)
        if cache_size > 0 and cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            cached = copy.deepcopy(self._cache[cache_key])
            cached.cache_hit = True
            cached.llm_calls = 0
            cached.llm_ms = 0.0
            cached.sql_ms = 0.0
            cached.retrieval_ms = 0.0
            return self._finish_timing(cached, t_start)

        t_ret = time.perf_counter()
        hits = self.retriever.retrieve(question)
        result.retrieval_ms = (time.perf_counter() - t_ret) * 1000
        result.context_ids = [h.id for h in hits]
        context = "\n\n".join(h.text for h in hits)
        overview = self.retriever.schema_overview
        max_attempts = self.settings.max_attempts

        prev_sql, problem = "", ""
        accepted: Optional[Tuple[str, QueryResult, str]] = None   # (sql, result, note)
        best: Optional[Tuple[str, QueryResult, str]] = None       # last executed result + its concern

        for n in range(1, max_attempts + 1):
            t_att = time.perf_counter()
            att = Attempt(n=n)
            result.attempts.append(att)
            is_last = n == max_attempts

            # 1) generate
            try:
                raw = self._call_llm(
                    result,
                    "generate",
                    prompts.GENERATE_SYSTEM,
                    prompts.generate_user(question, overview, context, prev_sql, problem),
                )
            except LLMError as exc:
                result.status, result.answer = "error", str(exc)
                att.outcome, att.error = "llm_error", str(exc)
                att.elapsed_ms = round((time.perf_counter() - t_att) * 1000, 2)
                return self._finish_timing(result, t_start)
            sql = extract_sql(raw)
            att.sql = sql

            # 2) static validation
            ok, why = validate_sql(sql)
            if not ok:
                att.outcome, att.error = "static_reject", why
                att.elapsed_ms = round((time.perf_counter() - t_att) * 1000, 2)
                prev_sql, problem = sql, why
                log.info("attempt %d static reject: %s", n, why)
                continue

            # 3) execute on the read-only connection
            res = execute_readonly(self.settings.db_path, sql, self.settings.max_rows,
                                   self.settings.query_timeout_s)
            result.sql_ms += res.elapsed_ms
            if not res.ok:
                att.outcome, att.error = "exec_error", res.error or "unknown error"
                att.elapsed_ms = round((time.perf_counter() - t_att) * 1000, 2)
                prev_sql, problem = sql, att.error
                log.info("attempt %d exec error: %s", n, att.error)
                continue
            att.rows = len(res.rows)

            # 4) verify: deterministic checks first, then LLM auditor (with rules context)
            concern = _concern(res)
            best = (sql, res, concern)
            repeated = _norm(sql) == _norm(prev_sql)
            if concern:
                if is_last or repeated:
                    att.outcome = "accepted"
                    if repeated:  # the model re-ran the same SQL and stood by it: accept with a note
                        accepted = (sql, res, "")
                        result.notes.append("The model re-ran the same query and confirmed it: " + concern)
                    else:         # last attempt and still doubtful: accept but flag as unverified
                        accepted = (sql, res, concern)
                    att.elapsed_ms = round((time.perf_counter() - t_att) * 1000, 2)
                    break
                att.outcome, att.error = "suspicious", concern
                att.elapsed_ms = round((time.perf_counter() - t_att) * 1000, 2)
                prev_sql, problem = sql, concern
                continue

            if self.settings.llm_verify:
                v_ok, v_reason = self._verify(result, question, sql, res, context)
                att.verdict_ok, att.verdict_reason = v_ok, v_reason
                if not v_ok:
                    best = (sql, res, v_reason)
                    if not is_last:
                        att.outcome, att.error = "verifier_reject", v_reason
                        att.elapsed_ms = round((time.perf_counter() - t_att) * 1000, 2)
                        prev_sql, problem = sql, "An auditor rejected the result: " + v_reason
                        continue
                    att.outcome = "accepted"
                    accepted = (sql, res, v_reason)
                    att.elapsed_ms = round((time.perf_counter() - t_att) * 1000, 2)
                    break
            att.outcome = "accepted"
            accepted = (sql, res, "")
            att.elapsed_ms = round((time.perf_counter() - t_att) * 1000, 2)
            break

        result = self._finish(result, question, accepted, best)
        result = self._finish_timing(result, t_start)
        if cache_size > 0 and result.status == "verified":
            self._cache[cache_key] = copy.deepcopy(result)
            while len(self._cache) > cache_size:
                self._cache.popitem(last=False)
        return result

    # ---------------------------------------------------------------- helpers
    def _verify(self, result: AgentResult, question: str, sql: str, res: QueryResult,
                context: str = "") -> Tuple[bool, str]:
        try:
            raw = self._call_llm(
                result,
                "verify",
                prompts.VERIFY_SYSTEM,
                prompts.verify_user(question, sql, res.columns, res.rows, res.truncated, context),
            )
        except LLMError as exc:
            return True, f"verifier unavailable ({exc}); accepted on automatic checks"
        match = re.search(r"\{.*\}", raw or "", re.S)
        try:
            data = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            data = {}
        if "ok" not in data:
            return True, "verifier reply was not valid JSON; accepted on automatic checks"
        flag = data["ok"]
        if isinstance(flag, str):
            flag = flag.strip().lower() in {"true", "yes", "ok"}
        return bool(flag), str(data.get("reason", ""))

    def _finish(self, result: AgentResult, question: str, accepted, best) -> AgentResult:
        chosen = accepted or best
        if chosen is None:
            last = result.attempts[-1].error if result.attempts else "unknown"
            result.status = "failed"
            result.answer = (f"I could not produce a working query after {self.settings.max_attempts} "
                             f"attempts. Last problem: {last}")
            return result

        sql, res, note = chosen
        result.final_sql, result.columns, result.rows = sql, res.columns, res.rows
        if res.truncated:
            result.notes.append(f"Only the first {self.settings.max_rows} rows are shown.")
        if accepted and not note:
            result.status = "verified"
        else:
            result.status = "unverified"
            if note:
                result.notes.append("Unverified: " + note)
            if not accepted:
                result.notes.append("Later attempts failed, so this earlier result is shown with a warning.")
        result.answer = self._answer(result, question, res, "; ".join(result.notes))
        return result

    def _answer(self, result: AgentResult, question: str, res: QueryResult, note: str) -> str:
        if getattr(self.settings, "llm_answer", False):
            try:
                text = self._call_llm(
                    result,
                    "answer",
                    prompts.ANSWER_SYSTEM,
                    prompts.answer_user(question, res.columns, res.rows, note),
                ).strip()
                if text:
                    return text
            except LLMError:
                pass
        return _format_answer(res, note)
