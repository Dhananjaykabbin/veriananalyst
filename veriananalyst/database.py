"""SQLite layer: sample database, schema introspection, SAFE read-only execution."""
import random
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# ---------------------------------------------------------------- sample data

BUSINESS_RULES = [
    "Revenue means SUM(order_items.quantity * order_items.unit_price) over orders whose "
    "status = 'completed'. Cancelled, returned and pending orders are excluded from revenue.",
    "Always use order_items.unit_price (the price at purchase time) for revenue, "
    "never products.unit_price.",
    "Dates are stored as TEXT in YYYY-MM-DD format. SQLite has no YEAR(), MONTH() or DATE_TRUNC(); "
    "use strftime('%Y-%m', order_date) for monthly grouping and strftime('%Y', order_date) for years.",
    "Average order value (AOV) = revenue divided by the number of DISTINCT completed orders.",
    "A customer's region means customers.city. An active customer has at least one completed order.",
    "orders.status is one of: completed, cancelled, returned, pending.",
]

_CITIES = ["Bengaluru", "Mysuru", "Hassan", "Mumbai", "Delhi", "Chennai", "Hyderabad", "Pune"]
_FIRST = ["Aarav", "Diya", "Kiran", "Meera", "Rohan", "Sneha", "Vikram", "Anika", "Arjun", "Isha"]
_LAST = ["Rao", "Shetty", "Gowda", "Nair", "Patel", "Iyer", "Kumar", "Singh"]
_PRODUCTS = [
    ("Wireless Earbuds", "Electronics", 2499.0), ("Smart Watch", "Electronics", 5999.0),
    ("Power Bank", "Electronics", 1499.0), ("Python Cookbook", "Books", 799.0),
    ("ML Handbook", "Books", 1299.0), ("Data Science Notes", "Books", 499.0),
    ("Desk Lamp", "Home", 899.0), ("Coffee Maker", "Home", 3499.0),
    ("Storage Box", "Home", 599.0), ("Yoga Mat", "Sports", 999.0),
    ("Dumbbell Set", "Sports", 2999.0), ("Running Shoes", "Sports", 3999.0),
]


def build_sample_db(db_path: Path, rebuild: bool = False, seed: int = 7) -> Path:
    """Create a deterministic e-commerce database (same data every time)."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        if not rebuild:
            return db_path
        db_path.unlink()
    rnd = random.Random(seed)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE customers (
                customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL,
                signup_date TEXT NOT NULL, segment TEXT NOT NULL);
            CREATE TABLE products (
                product_id INTEGER PRIMARY KEY, name TEXT NOT NULL,
                category TEXT NOT NULL, unit_price REAL NOT NULL);
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
                order_date TEXT NOT NULL, status TEXT NOT NULL);
            CREATE TABLE order_items (
                item_id INTEGER PRIMARY KEY,
                order_id INTEGER NOT NULL REFERENCES orders(order_id),
                product_id INTEGER NOT NULL REFERENCES products(product_id),
                quantity INTEGER NOT NULL, unit_price REAL NOT NULL);
            """
        )
        for cid in range(1, 41):
            conn.execute(
                "INSERT INTO customers VALUES (?,?,?,?,?)",
                (cid, f"{rnd.choice(_FIRST)} {rnd.choice(_LAST)}", rnd.choice(_CITIES),
                 f"2024-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}",
                 rnd.choice(["consumer", "consumer", "business"])),
            )
        for pid, (name, cat, price) in enumerate(_PRODUCTS, start=1):
            conn.execute("INSERT INTO products VALUES (?,?,?,?)", (pid, name, cat, price))
        item_id = 1
        for oid in range(1, 151):
            year = rnd.choice([2025, 2026])
            month = rnd.randint(1, 12 if year == 2025 else 10)
            status = rnd.choices(["completed", "cancelled", "returned", "pending"], [70, 12, 8, 10])[0]
            conn.execute(
                "INSERT INTO orders VALUES (?,?,?,?)",
                (oid, rnd.randint(1, 40), f"{year}-{month:02d}-{rnd.randint(1, 28):02d}", status),
            )
            for _ in range(rnd.randint(1, 3)):
                pid = rnd.randint(1, len(_PRODUCTS))
                conn.execute(
                    "INSERT INTO order_items VALUES (?,?,?,?,?)",
                    (item_id, oid, pid, rnd.randint(1, 3), _PRODUCTS[pid - 1][2]),
                )
                item_id += 1
        conn.commit()
    finally:
        conn.close()
    return db_path


# ------------------------------------------------------------ schema reading

@dataclass
class TableInfo:
    name: str
    columns: List[Tuple[str, str, bool]]          # (name, type, is_pk)
    foreign_keys: List[Tuple[str, str, str]]      # (column, ref_table, ref_column)
    sample_rows: List[tuple] = field(default_factory=list)

    def overview(self) -> str:
        cols = ", ".join(f"{c}" for c, _t, _pk in self.columns)
        return f"{self.name}({cols})"

    def detail(self) -> str:
        lines = [f"Table {self.name}:"]
        for col, typ, pk in self.columns:
            lines.append(f"  - {col} {typ}{' PRIMARY KEY' if pk else ''}")
        for col, rt, rc in self.foreign_keys:
            lines.append(f"  - FOREIGN KEY {col} -> {rt}.{rc}")
        if self.sample_rows:
            names = [c for c, _t, _pk in self.columns]
            lines.append(f"  Sample rows ({', '.join(names)}):")
            for row in self.sample_rows:
                lines.append("    " + repr(tuple(row)))
        return "\n".join(lines)


def _ro_connect(db_path: Path) -> sqlite3.Connection:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def read_schema(db_path: Path, sample_n: int = 3) -> List[TableInfo]:
    conn = _ro_connect(db_path)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        tables = []
        for name in names:
            cols = [(r[1], r[2] or "TEXT", bool(r[5]))
                    for r in conn.execute(f"PRAGMA table_info({_quote(name)})")]
            fks = [(r[3], r[2], r[4]) for r in conn.execute(f"PRAGMA foreign_key_list({_quote(name)})")]
            rows = conn.execute(f"SELECT * FROM {_quote(name)} LIMIT {int(sample_n)}").fetchall()
            tables.append(TableInfo(name, cols, fks, rows))
        return tables
    finally:
        conn.close()


# ------------------------------------------------------------ safe execution

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
if hasattr(sqlite3, "SQLITE_RECURSIVE"):
    _ALLOWED.add(sqlite3.SQLITE_RECURSIVE)


def _authorizer(action, _a1, _a2, _db, _src):
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def first_statement(text: str) -> str:
    """Return the text up to the first semicolon that is outside quotes."""
    quote: Optional[str] = None
    for i, ch in enumerate(text):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ";":
            return text[:i]
    return text


def extract_sql(text: str) -> str:
    """Pull one SQL statement out of an LLM reply (handles fences and chatter)."""
    text = (text or "").strip()
    fence = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    # Prefer a line beginning with WITH/SELECT so prose words like "query with..." aren't matched first.
    start = re.search(r"(?im)^\s*(?:with|select)\b", text) or re.search(r"\b(with|select)\b", text, re.I)
    if start:
        text = text[start.start():]
    return first_statement(text).strip()


_LEADING_COMMENTS = re.compile(r"^\s*(--[^\n]*\n|/\*.*?\*/)", re.S)


def validate_sql(sql: str) -> Tuple[bool, str]:
    """Static check. Real protection is the read-only connection + authorizer below."""
    s = (sql or "").strip()
    while True:
        m = _LEADING_COMMENTS.match(s)
        if not m:
            break
        s = s[m.end():]
    if not s:
        return False, "Empty SQL. Return one SELECT statement."
    if not re.match(r"(?is)^\s*(select|with)\b", s):
        return False, "Only SELECT (or WITH ... SELECT) statements are allowed."
    return True, ""


@dataclass
class QueryResult:
    ok: bool
    columns: List[str] = field(default_factory=list)
    rows: List[tuple] = field(default_factory=list)
    error: Optional[str] = None
    truncated: bool = False
    elapsed_ms: float = 0.0


def execute_readonly(db_path: Path, sql: str, max_rows: int = 200, timeout_s: float = 5.0) -> QueryResult:
    """Run one SELECT on a read-only connection with an authorizer and a time limit."""
    start = time.monotonic()
    conn = None
    try:
        conn = _ro_connect(db_path)
        conn.set_authorizer(_authorizer)
        deadline = start + timeout_s
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
        cur = conn.execute(sql)
        columns = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        return QueryResult(True, columns, [tuple(r) for r in rows[:max_rows]], None, truncated,
                           (time.monotonic() - start) * 1000)
    except (sqlite3.Error, sqlite3.Warning) as exc:
        return QueryResult(False, error=f"{type(exc).__name__}: {exc}",
                           elapsed_ms=(time.monotonic() - start) * 1000)
    finally:
        if conn is not None:
            conn.close()
