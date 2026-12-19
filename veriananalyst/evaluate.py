"""Execution-accuracy evaluation: does the agent's result match the reference SQL's result?"""
import json
from pathlib import Path

from .database import execute_readonly
from .golden import GOLDEN


def _norm_rows(rows):
    fixed = [tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows]
    return sorted(fixed, key=repr)


def run_eval(agent, out_path=None):
    cases = []
    for g in GOLDEN:
        expected = execute_readonly(agent.settings.db_path, g["sql"])
        res = agent.ask(g["q"])
        match = bool(expected.ok) and _norm_rows(res.rows) == _norm_rows(expected.rows)
        cases.append({"question": g["q"], "status": res.status, "attempts": len(res.attempts),
                      "match": match, "sql": res.final_sql})
    total = len(cases)
    summary = {
        "total": total,
        "matched": sum(c["match"] for c in cases),
        "verified": sum(c["status"] == "verified" for c in cases),
        "needed_correction": sum(c["attempts"] > 1 for c in cases),
        "avg_attempts": round(sum(c["attempts"] for c in cases) / total, 2) if total else 0,
    }
    report = {"summary": summary, "cases": cases}
    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
