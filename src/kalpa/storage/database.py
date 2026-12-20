from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from kalpa.models import (
    CreditLedgerEntry,
    EvalRun,
    RunAttestation,
    utc_now_iso,
)

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kv_cache (
    cache_key TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    model TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    tokens_saved INTEGER NOT NULL DEFAULT 0,
    credits_saved REAL NOT NULL DEFAULT 0.0,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    last_accessed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    git_commit TEXT NOT NULL,
    git_branch TEXT NOT NULL,
    git_dirty INTEGER NOT NULL,
    model TEXT NOT NULL,
    suite_path TEXT NOT NULL,
    is_offpeak INTEGER NOT NULL,
    merkle_root TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    run_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);

CREATE TABLE IF NOT EXISTS baselines (
    name TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS credit_ledger (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    category TEXT NOT NULL,
    model TEXT NOT NULL,
    is_offpeak INTEGER NOT NULL,
    rate_multiplier REAL NOT NULL,
    actual_credits REAL NOT NULL,
    naive_credits REAL NOT NULL,
    saved_credits REAL NOT NULL,
    details_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_credit_ledger_run_id ON credit_ledger(run_id);

CREATE TABLE IF NOT EXISTS attestations (
    attestation_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    merkle_root TEXT NOT NULL,
    attestation_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class KalpaDatabase:
    """Local-first SQLite WAL persistence layer for runs, baselines, cache, and credit ledger."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self, *, init_wal: bool = False) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        if init_wal:
            conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def transaction(self, *, init_wal: bool = False) -> Iterator[sqlite3.Connection]:
        """Execute database statements inside an explicit transaction and close connection."""
        conn = self._connect(init_wal=init_wal)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.transaction(init_wal=True) as conn:
            conn.executescript(SCHEMA_SQL)
            row = conn.execute(
                "SELECT version FROM schema_migrations WHERE version = ?",
                (SCHEMA_VERSION,),
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, utc_now_iso()),
                )

    def get_pragmas(self) -> dict[str, Any]:
        """Return active SQLite journal_mode and synchronous settings for diagnostics."""
        with self.transaction() as conn:
            journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            sync = conn.execute("PRAGMA synchronous;").fetchone()[0]
            return {"journal_mode": str(journal).lower(), "synchronous": int(sync)}

    # --- Content-Addressable Cache ---

    def get_cache_entry(self, cache_key: str) -> dict[str, Any] | None:
        """Fetch a cached payload by SHA-256 key and increment hit counter."""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT kind, model, payload_json, tokens_saved, credits_saved, hit_count "
                "FROM kv_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE kv_cache SET hit_count = hit_count + 1, last_accessed_at = ? "
                "WHERE cache_key = ?",
                (utc_now_iso(), cache_key),
            )
            return {
                "kind": str(row["kind"]),
                "model": str(row["model"]),
                "payload": json.loads(str(row["payload_json"])),
                "tokens_saved": int(row["tokens_saved"]),
                "credits_saved": float(row["credits_saved"]),
                "hit_count": int(row["hit_count"]) + 1,
            }

    def put_cache_entry(
        self,
        cache_key: str,
        *,
        kind: str,
        model: str,
        payload: Any,
        tokens_saved: int = 0,
        credits_saved: float = 0.0,
    ) -> None:
        """Insert or replace a content-addressable cache entry."""
        now = utc_now_iso()
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO kv_cache (
                    cache_key, kind, model, payload_json,
                    tokens_saved, credits_saved, hit_count, created_at, last_accessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    tokens_saved = excluded.tokens_saved,
                    credits_saved = excluded.credits_saved,
                    last_accessed_at = excluded.last_accessed_at
                """,
                (cache_key, kind, model, payload_json, tokens_saved, credits_saved, now, now),
            )

    def get_cache_stats(self) -> dict[str, Any]:
        """Return aggregate cache entry count and cumulative hit metrics."""
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS entries,
                    COALESCE(SUM(hit_count), 0) AS total_hits,
                    COALESCE(SUM(tokens_saved * hit_count), 0) AS total_tokens_saved,
                    COALESCE(SUM(credits_saved * hit_count), 0.0) AS total_credits_saved
                FROM kv_cache
                """
            ).fetchone()
            return {
                "entries": int(row["entries"]),
                "total_hits": int(row["total_hits"]),
                "total_tokens_saved": int(row["total_tokens_saved"]),
                "total_credits_saved": float(row["total_credits_saved"]),
            }

    # --- Evaluation Runs & Baselines ---

    def save_run(self, run: EvalRun) -> None:
        """Persist an evaluation run."""
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, git_commit, git_branch, git_dirty, model,
                    suite_path, is_offpeak, merkle_root, summary_json, run_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.git_commit,
                    run.git_branch,
                    1 if run.git_dirty else 0,
                    run.model,
                    run.suite_path,
                    1 if run.is_offpeak else 0,
                    run.merkle_root,
                    run.economy.model_dump_json(),
                    run.model_dump_json(),
                    run.finished_at,
                ),
            )

    def get_run(self, run_id: str) -> EvalRun | None:
        """Load a persisted EvalRun by exact ID or unique prefix."""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT run_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                rows = conn.execute(
                    "SELECT run_json FROM runs WHERE run_id LIKE ? ORDER BY created_at DESC LIMIT 2",
                    (f"{run_id}%",),
                ).fetchall()
                if len(rows) == 1:
                    row = rows[0]
            if row is None:
                return None
            return EvalRun.model_validate_json(str(row["run_json"]))

    def get_latest_run(self) -> EvalRun | None:
        """Return the most recently persisted EvalRun."""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT run_json FROM runs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            return EvalRun.model_validate_json(str(row["run_json"]))

    def list_runs(self, limit: int = 20) -> list[EvalRun]:
        """List recent evaluation runs in reverse chronological order."""
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT run_json FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [EvalRun.model_validate_json(str(r["run_json"])) for r in rows]

    def set_baseline(self, name: str, run_id: str) -> None:
        """Bind a named baseline (e.g. 'main') to a persisted run_id."""
        with self.transaction() as conn:
            exists = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if exists is None:
                raise ValueError(f"Run '{run_id}' does not exist in database.")
            conn.execute(
                """
                INSERT INTO baselines (name, run_id, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    run_id = excluded.run_id,
                    updated_at = excluded.updated_at
                """,
                (name, run_id, utc_now_iso()),
            )

    def get_baseline_run(self, name: str = "main") -> EvalRun | None:
        """Retrieve the EvalRun bound to a named baseline."""
        with self.transaction() as conn:
            row = conn.execute(
                """
                SELECT r.run_json
                FROM baselines b
                JOIN runs r ON r.run_id = b.run_id
                WHERE b.name = ?
                """,
                (name,),
            ).fetchone()
            if row is None:
                return None
            return EvalRun.model_validate_json(str(row["run_json"]))

    def list_baselines(self) -> list[dict[str, str]]:
        """List all named baselines."""
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT b.name, b.run_id, b.updated_at, r.model, r.git_branch
                FROM baselines b
                JOIN runs r ON r.run_id = b.run_id
                ORDER BY b.updated_at DESC
                """
            ).fetchall()
            return [
                {
                    "name": str(r["name"]),
                    "run_id": str(r["run_id"]),
                    "updated_at": str(r["updated_at"]),
                    "model": str(r["model"]),
                    "git_branch": str(r["git_branch"]),
                }
                for r in rows
            ]

    # --- Credit Ledger ---

    def record_credit_entries(self, entries: list[CreditLedgerEntry]) -> None:
        """Persist a batch of credit ledger entries in one transaction."""
        if not entries:
            return
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO credit_ledger (
                    run_id, timestamp, category, model, is_offpeak,
                    rate_multiplier, actual_credits, naive_credits, saved_credits, details_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        e.run_id,
                        e.timestamp,
                        e.category,
                        e.model,
                        1 if e.is_offpeak else 0,
                        e.rate_multiplier,
                        e.actual_credits,
                        e.naive_credits,
                        e.saved_credits,
                        json.dumps(e.details, sort_keys=True, ensure_ascii=False),
                    )
                    for e in entries
                ],
            )

    def get_credit_ledger(
        self,
        *,
        run_id: str | None = None,
        limit: int = 100,
    ) -> list[CreditLedgerEntry]:
        """Query recent credit ledger entries, optionally filtered by run_id."""
        with self.transaction() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM credit_ledger WHERE run_id = ? ORDER BY entry_id DESC LIMIT ?",
                    (run_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM credit_ledger ORDER BY entry_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                CreditLedgerEntry(
                    entry_id=int(r["entry_id"]),
                    run_id=str(r["run_id"]),
                    timestamp=str(r["timestamp"]),
                    category=str(r["category"]),
                    model=str(r["model"]),
                    is_offpeak=bool(r["is_offpeak"]),
                    rate_multiplier=float(r["rate_multiplier"]),
                    actual_credits=float(r["actual_credits"]),
                    naive_credits=float(r["naive_credits"]),
                    saved_credits=float(r["saved_credits"]),
                    details=json.loads(str(r["details_json"])),
                )
                for r in rows
            ]

    def get_credit_totals(self, run_id: str | None = None) -> dict[str, float]:
        """Compute aggregate actual, naive, and saved credits across runs or for one run."""
        with self.transaction() as conn:
            where = "WHERE run_id = ?" if run_id else ""
            params: tuple[Any, ...] = (run_id,) if run_id else ()
            row = conn.execute(
                f"""
                SELECT
                    COALESCE(SUM(actual_credits), 0.0) AS actual_credits,
                    COALESCE(SUM(naive_credits), 0.0) AS naive_credits,
                    COALESCE(SUM(saved_credits), 0.0) AS saved_credits,
                    COUNT(*) AS entry_count
                FROM credit_ledger
                {where}
                """,
                params,
            ).fetchone()
            actual = float(row["actual_credits"])
            naive = float(row["naive_credits"])
            saved = float(row["saved_credits"])
            pct = (saved / naive * 100.0) if naive > 0 else 0.0
            return {
                "actual_credits": actual,
                "naive_credits": naive,
                "saved_credits": saved,
                "savings_pct": pct,
                "entry_count": float(row["entry_count"]),
            }

    # --- Attestations ---

    def save_attestation(self, attestation_id: str, attestation: RunAttestation) -> None:
        """Persist a cryptographic Merkle run attestation."""
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO attestations (
                    attestation_id, run_id, merkle_root, attestation_json, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    attestation_id,
                    attestation.run_id,
                    attestation.merkle_root,
                    attestation.model_dump_json(),
                    attestation.created_at,
                ),
            )

    def get_attestation_for_run(self, run_id: str) -> RunAttestation | None:
        """Load the latest persisted attestation for a run."""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT attestation_json FROM attestations WHERE run_id = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            return RunAttestation.model_validate_json(str(row["attestation_json"]))
