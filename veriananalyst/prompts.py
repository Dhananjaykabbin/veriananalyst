"""All prompts in one place so they are easy to explain and tweak."""

GENERATE_SYSTEM = (
    "You are a careful SQLite data analyst. Write exactly ONE read-only SQL statement "
    "(SELECT or WITH ... SELECT) that answers the user's question.\n"
    "Rules: use only the tables and columns listed; follow every business rule given; "
    "SQLite dialect only (no YEAR(), DATE_TRUNC, ILIKE); alias computed columns clearly; "
    "add a deterministic ORDER BY when ranking. "
    "Return ONLY the SQL, optionally inside a ```sql fence. No explanation."
)

VERIFY_SYSTEM = (
    "You audit SQL results. Decide whether the SQL and its result plausibly and correctly answer "
    "the question and respect the business rules (e.g. revenue counts completed orders only). "
    'Reply with ONLY JSON: {"ok": true or false, "reason": "short reason"}. '
    "Do not demand perfection; reject only real problems (wrong filter, wrong join, wrong metric)."
)

ANSWER_SYSTEM = (
    "You write the final answer for a business user. Use ONLY the numbers in the result rows. "
    "Be concise (max 3 sentences) and mention any caveat given."
)


def generate_user(question: str, overview: str, context: str, prev_sql: str = "", problem: str = "") -> str:
    parts = [f"QUESTION: {question}", "", "ALL TABLES:", overview, "", "RELEVANT CONTEXT:", context]
    if prev_sql:
        parts += ["", "PREVIOUS ATTEMPT SQL:", prev_sql, "PROBLEM WITH IT:", problem,
                  "Write a corrected statement."]
    return "\n".join(parts)


def verify_user(question: str, sql: str, columns, rows, truncated: bool, context: str = "") -> str:
    preview = "\n".join(repr(r) for r in rows[:10])
    parts = [
        f"QUESTION: {question}",
        f"SQL: {sql}",
        f"COLUMNS: {list(columns)}",
        f"ROW COUNT: {len(rows)}{' (truncated)' if truncated else ''}",
        f"FIRST ROWS:\n{preview}",
    ]
    if context:
        parts.append(f"RELEVANT SCHEMA & BUSINESS RULES:\n{context}")
    return "\n".join(parts)


def answer_user(question: str, columns, rows, note: str) -> str:
    preview = "\n".join(repr(r) for r in rows[:20])
    return f"QUESTION: {question}\nCOLUMNS: {list(columns)}\nROWS:\n{preview}\nCAVEAT: {note or 'none'}"
