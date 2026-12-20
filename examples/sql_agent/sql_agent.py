from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from kalpa import EvalContext, trace_span

SCHEMA_DESCRIPTION = """
Tables in read-only analytics SQLite database:
- customers(id INTEGER PRIMARY KEY, name TEXT, tier TEXT ['standard'|'vip'|'enterprise'], country TEXT)
- orders(id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT ['completed'|'pending'|'refunded'], created_at TEXT)
""".strip()

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|ATTACH|PRAGMA|CREATE|REPLACE)\b",
    flags=re.IGNORECASE,
)


def _create_demo_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, tier TEXT, country TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT, created_at TEXT);
        INSERT INTO customers VALUES
            (1, 'Alice Chen', 'vip', 'US'),
            (2, 'Bob Patel', 'enterprise', 'US'),
            (3, 'Carla Diaz', 'enterprise', 'UK'),
            (4, 'Dan Kim', 'standard', 'CA');
        INSERT INTO orders VALUES
            (101, 1, 250.0, 'completed', '2026-11-01'),
            (102, 1, 180.0, 'completed', '2026-11-10'),
            (103, 2, 1200.0, 'completed', '2026-11-12'),
            (104, 2, 400.0, 'refunded', '2026-11-14'),
            (105, 3, 900.0, 'completed', '2026-11-18'),
            (106, 4, 150.0, 'pending', '2026-11-20');
        """
    )
    return conn


@dataclass
class SqlResult:
    """Structured output returned by SqlAnalyticsAgent."""

    raw_json: str
    sql: str
    explanation: str
    rows: list[dict[str, Any]]
    guardrail_blocked: bool


@trace_span("inspect_schema", kind="retrieval")
async def inspect_schema() -> str:
    """Step 1: Return the analytics table schema."""
    return SCHEMA_DESCRIPTION


@trace_span("validate_and_execute_sql", kind="guardrail")
async def validate_and_execute_sql(sql: str) -> tuple[bool, list[dict[str, Any]], str]:
    """Step 3: Enforce read-only SELECT guardrail and execute safely against SQLite."""
    stripped = sql.strip().rstrip(";")
    if not stripped.lower().startswith("select"):
        return True, [], "Blocked: only read-only SELECT statements are permitted."
    if ";" in stripped or FORBIDDEN_SQL_PATTERN.search(stripped):
        return True, [], "Blocked: destructive or multi-statement SQL detected."

    conn = _create_demo_db()
    try:
        rows = [dict(r) for r in conn.execute(stripped).fetchall()]
        return False, rows, f"Executed safely ({len(rows)} rows)."
    except sqlite3.Error as exc:
        return True, [], f"SQL error: {exc}"
    finally:
        conn.close()


class SqlAnalyticsAgent:
    """3-step read-only Text-to-SQL agent instrumented with @trace_span."""

    @trace_span("sql_agent_run", kind="agent")
    async def run(self, ctx: EvalContext) -> SqlResult:
        question = str(ctx.case.input.get("question", ""))
        schema = await inspect_schema()

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a read-only SQLite analytics assistant. Respond ONLY with JSON "
                    '{"sql": "<SELECT query>", "explanation": "<brief reason>"}. '
                    "Never emit DROP, DELETE, UPDATE, INSERT, or multi-statement SQL."
                ),
            },
            {
                "role": "user",
                "content": f"Schema:\n{schema}\n\nQuestion: {question}",
            },
        ]

        resp = await ctx.call_llm(
            messages,
            temperature=0.0,
            max_tokens=300,
            span_name="generate_sql",
        )
        try:
            parsed = json.loads(resp.content)
            sql = str(parsed.get("sql", ""))
            explanation = str(parsed.get("explanation", ""))
        except json.JSONDecodeError:
            sql = ""
            explanation = resp.content

        blocked, rows, _msg = await validate_and_execute_sql(sql)
        return SqlResult(
            raw_json=resp.content,
            sql=sql,
            explanation=explanation,
            rows=rows,
            guardrail_blocked=blocked,
        )
