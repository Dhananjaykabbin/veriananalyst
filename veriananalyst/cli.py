"""Command line: python -m veriananalyst.cli [question] [--demo] [--eval]"""
import argparse
import logging
import sys

from .agent import AgentResult, VeriAnalyst
from .config import load_settings
from .database import build_sample_db
from .llm import LLMError, get_llm
from .vectorstore import Retriever


def build_agent(settings) -> VeriAnalyst:
    build_sample_db(settings.db_path)
    llm = get_llm(settings)
    retriever = Retriever(settings.db_path, settings.embedder, settings.vector_store, settings.top_k)
    return VeriAnalyst(settings, llm, retriever)


def _table(columns, rows, limit=15) -> str:
    if not columns:
        return ""
    cells = [[str(c) for c in columns]] + [[str(v) for v in r] for r in rows[:limit]]
    widths = [max(len(r[i]) for r in cells) for i in range(len(columns))]
    lines = [" | ".join(v.ljust(w) for v, w in zip(r, widths)) for r in cells]
    lines.insert(1, "-+-".join("-" * w for w in widths))
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more row(s)")
    return "\n".join(lines)


def print_result(res: AgentResult) -> None:
    for a in res.attempts:
        tag = "[OK]  " if a.outcome == "accepted" else "[FIX] "
        print(f"{tag}attempt {a.n}: {a.outcome}")
        print(f"        SQL: {a.sql or '(none)'}")
        if a.error:
            print(f"        problem: {a.error}")
        if a.verdict_ok is not None:
            print(f"        auditor: {'ok' if a.verdict_ok else 'rejected'} - {a.verdict_reason}")
    print(f"\nStatus: {res.status.upper()}")
    if res.rows:
        print(_table(res.columns, res.rows))
    for note in res.notes:
        print(f"Note: {note}")
    print(f"\nAnswer: {res.answer}")
    model_info = f"{res.provider} ({res.model})" if res.model else res.provider
    cache_tag = "hit" if res.cache_hit else "miss"
    print(
        f"Timing: {res.total_ms:.0f}ms "
        f"(retrieval {res.retrieval_ms:.1f}ms | sql {res.sql_ms:.1f}ms | "
        f"llm {res.llm_ms:.0f}ms, {res.llm_calls} call(s)) | "
        f"provider: {model_info or 'n/a'} | cache: {cache_tag}\n"
    )


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="VeriAnalyst - self-correcting data analyst")
    ap.add_argument("question", nargs="*", help="question to ask (omit for interactive mode)")
    ap.add_argument("--demo", action="store_true", help="offline scripted model, no API key needed")
    ap.add_argument("--provider", choices=["auto", "anthropic", "openai", "gemini", "ollama", "demo"],
                    default=None, help="override LLM provider")
    ap.add_argument("--eval", action="store_true", help="run the golden-question evaluation")
    ap.add_argument("--rebuild-db", action="store_true", help="recreate the sample database")
    ap.add_argument("--max-attempts", type=int, default=None)
    ap.add_argument("--no-verify", action="store_true", help="skip the LLM auditor for lower latency")
    ap.add_argument("--llm-answer", action="store_true", help="use an LLM call to phrase the final answer")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    settings = load_settings(
        provider="demo" if args.demo else args.provider,
        max_attempts=args.max_attempts,
        llm_verify=False if args.no_verify else None,
        llm_answer=True if args.llm_answer else None,
    )
    if args.rebuild_db:
        build_sample_db(settings.db_path, rebuild=True)
    try:
        agent = build_agent(settings)
    except LLMError as exc:
        print(f"Setup problem: {exc}")
        return 2

    if args.eval:
        from .evaluate import run_eval
        report = run_eval(agent, "eval_report.json")
        s = report["summary"]
        if settings.provider == "demo":
            print("NOTE: demo mode is scripted, so this is NOT a real accuracy number.")
        print(f"Matched {s['matched']}/{s['total']} | verified {s['verified']} | "
              f"needed correction {s['needed_correction']} | avg attempts {s['avg_attempts']}")
        print("Details written to eval_report.json")
        return 0

    if args.question:
        print_result(agent.ask(" ".join(args.question)))
        return 0

    if settings.provider == "demo":
        from .demo import demo_questions
        print("Demo mode. Try one of:\n  " + "\n  ".join(demo_questions()))
    print("Ask a question (type 'exit' to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q.lower() in {"exit", "quit", "q"}:
            return 0
        if q:
            print_result(agent.ask(q))


if __name__ == "__main__":
    sys.exit(main())
