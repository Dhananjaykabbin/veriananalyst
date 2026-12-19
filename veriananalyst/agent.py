"""The self-correcting loop: retrieve -> generate -> validate -> execute -> verify -> (fix) -> answer."""
import json
import logging
import re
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

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["rows"] = [list(r) for r in self.rows]
        return d


def _norm(sql: str) -> str:
    return re.sub(r"\s+", " ", (sql or "").strip().lower())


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

    # ------------------------------------------------------------ public API
    def ask(self, question: str) -> AgentResult:
        question = (question or "").strip()
        result = AgentResult(question=question)
        if not question:
            result.status, result.answer = "error", "Please type a question."
            return result

        hits = self.retriever.retrieve(question)
        result.context_ids = [h.id for h in hits]
        context = "\n\n".join(h.text for h in hits)
        overview = self.retriever.schema_overview
        max_attempts = self.settings.max_attempts

        prev_sql, problem = "", ""
        accepted: Optional[Tuple[str, QueryResult, str]] = None   # (sql, result, note)
        best: Optional[Tuple[str, QueryResult, str]] = None       # last executed result + its concern

        for n in range(1, max_attempts + 1):
            att = Attempt(n=n)
            result.attempts.append(att)
            is_last = n == max_attempts

            # 1) generate
            try:
                raw = self.llm.complete("generate", prompts.GENERATE_SYSTEM,
                                        prompts.generate_user(question, overview, context, prev_sql, problem))
            except LLMError as exc:
                result.status, result.answer = "error", str(exc)
                att.outcome, att.error = "llm_error", str(exc)
                return result
            sql = extract_sql(raw)
            att.sql = sql

            # 2) static validation
            ok, why = validate_sql(sql)
            if not ok:
                att.outcome, att.error = "static_reject", why
                prev_sql, problem = sql, why
                log.info("attempt %d static reject: %s", n, why)
                continue

            # 3) execute on the read-only connection
            res = execute_readonly(self.settings.db_path, sql, self.settings.max_rows,
                                   self.settings.query_timeout_s)
            if not res.ok:
                att.outcome, att.error = "exec_error", res.error or "unknown error"
                prev_sql, problem = sql, att.error
                log.info("attempt %d exec error: %s", n, att.error)
                continue
            att.rows = len(res.rows)

            # 4) verify: deterministic checks first, then LLM auditor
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
                    break
                att.outcome, att.error = "suspicious", concern
                prev_sql, problem = sql, concern
                continue

            if self.settings.llm_verify:
                v_ok, v_reason = self._verify(question, sql, res)
                att.verdict_ok, att.verdict_reason = v_ok, v_reason
                if not v_ok:
                    best = (sql, res, v_reason)
                    if not is_last:
                        att.outcome, att.error = "verifier_reject", v_reason
                        prev_sql, problem = sql, "An auditor rejected the result: " + v_reason
                        continue
                    att.outcome = "accepted"
                    accepted = (sql, res, v_reason)
                    break
            att.outcome = "accepted"
            accepted = (sql, res, "")
            break

        return self._finish(result, question, accepted, best)

    # ---------------------------------------------------------------- helpers
    def _verify(self, question: str, sql: str, res: QueryResult) -> Tuple[bool, str]:
        try:
            raw = self.llm.complete("verify", prompts.VERIFY_SYSTEM,
                                    prompts.verify_user(question, sql, res.columns, res.rows, res.truncated))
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
        result.answer = self._answer(question, res, "; ".join(result.notes))
        return result

    def _answer(self, question: str, res: QueryResult, note: str) -> str:
        try:
            text = self.llm.complete("answer", prompts.ANSWER_SYSTEM,
                                     prompts.answer_user(question, res.columns, res.rows, note)).strip()
            if text:
                return text
        except LLMError:
            pass
        if len(res.rows) == 1 and len(res.columns) == 1:
            return f"{res.columns[0]}: {res.rows[0][0]}"
        return f"{len(res.rows)} row(s) returned with columns: {', '.join(res.columns)}."
