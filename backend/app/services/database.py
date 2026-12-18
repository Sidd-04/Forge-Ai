from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from backend.app.config import get_settings
from backend.app.models.schemas import utc_now_iso


class Database:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or get_settings().db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    agent_name TEXT NOT NULL,
                    mission_brief TEXT NOT NULL,
                    category TEXT DEFAULT 'General',
                    status TEXT NOT NULL DEFAULT 'created',
                    initial_score REAL DEFAULT 0.0,
                    final_score REAL DEFAULT 0.0,
                    iterations INTEGER DEFAULT 0,
                    artifact_dir TEXT NOT NULL,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pipeline_stages (
                    run_id TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    stage_name TEXT NOT NULL,
                    stage_order INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    description TEXT DEFAULT '',
                    logs_json TEXT DEFAULT '[]',
                    started_at TEXT,
                    completed_at TEXT,
                    error TEXT,
                    details_json TEXT DEFAULT '{}',
                    PRIMARY KEY (run_id, stage_id),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    char_count INTEGER DEFAULT 0,
                    chunk_count INTEGER DEFAULT 0,
                    summary TEXT DEFAULT '',
                    path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS agents (
                    agent_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    category TEXT DEFAULT 'General',
                    description TEXT DEFAULT '',
                    evaluation_score REAL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'ready',
                    knowledge_sources_json TEXT DEFAULT '[]',
                    definition_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT DEFAULT '[]',
                    tool_calls_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                """
            )

    def create_run(
        self,
        run_id: str,
        agent_name: str,
        mission_brief: str,
        category: str,
        artifact_dir: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (run_id, agent_name, mission_brief, category, status, artifact_dir, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'created', ?, ?, ?)
                """,
                (run_id, agent_name, mission_brief, category, artifact_dir, now, now),
            )
        return self.get_run(run_id)  # type: ignore[return-value]

    def update_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = utc_now_iso()
        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values()) + [run_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE runs SET {cols} WHERE run_id = ?", vals)

    def get_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def init_pipeline_stages(self, run_id: str, stages: list[dict[str, Any]]) -> None:
        with self.connect() as conn:
            for st in stages:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO pipeline_stages
                    (run_id, stage_id, stage_name, stage_order, status, description, logs_json, details_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        st["stage_id"],
                        st["stage_name"],
                        st["order"],
                        st.get("status", "pending"),
                        st.get("description", ""),
                        json.dumps(st.get("logs", [])),
                        json.dumps(st.get("details", {})),
                    ),
                )

    def update_stage(
        self,
        run_id: str,
        stage_id: str,
        status: Optional[str] = None,
        log_line: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
        error: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM pipeline_stages WHERE run_id = ? AND stage_id = ?",
                (run_id, stage_id),
            ).fetchone()
            if not row:
                return
            logs = json.loads(row["logs_json"] or "[]")
            if log_line:
                logs.append(f"[{utc_now_iso().split('T')[1][:8]}] {log_line}")
            cur_details = json.loads(row["details_json"] or "{}")
            if details:
                cur_details.update(details)
            conn.execute(
                """
                UPDATE pipeline_stages
                SET status = ?, logs_json = ?, started_at = ?, completed_at = ?, error = ?, details_json = ?
                WHERE run_id = ? AND stage_id = ?
                """,
                (
                    status or row["status"],
                    json.dumps(logs),
                    started_at if started_at is not None else row["started_at"],
                    completed_at if completed_at is not None else row["completed_at"],
                    error if error is not None else row["error"],
                    json.dumps(cur_details),
                    run_id,
                    stage_id,
                ),
            )

    def get_stages(self, run_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pipeline_stages WHERE run_id = ? ORDER BY stage_order ASC",
                (run_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["logs"] = json.loads(d.pop("logs_json", "[]"))
                d["details"] = json.loads(d.pop("details_json", "{}"))
                d["order"] = d.pop("stage_order")
                out.append(d)
            return out

    def add_document(self, doc: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (doc_id, run_id, filename, file_type, size_bytes, char_count, chunk_count, summary, path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["doc_id"],
                    doc["run_id"],
                    doc["filename"],
                    doc["file_type"],
                    doc["size_bytes"],
                    doc.get("char_count", 0),
                    doc.get("chunk_count", 0),
                    doc.get("summary", ""),
                    doc["path"],
                    utc_now_iso(),
                ),
            )

    def list_documents(self, run_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, run_id: str, doc_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE run_id = ? AND doc_id = ?",
                (run_id, doc_id),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "DELETE FROM documents WHERE run_id = ? AND doc_id = ?",
                (run_id, doc_id),
            )
            return dict(row)

    def upsert_agent(self, agent: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agents
                (agent_id, run_id, agent_name, category, description, evaluation_score, status, knowledge_sources_json, definition_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent["agent_id"],
                    agent["run_id"],
                    agent["agent_name"],
                    agent.get("category", "General"),
                    agent.get("description", ""),
                    agent.get("evaluation_score", 0.0),
                    agent.get("status", "ready"),
                    json.dumps(agent.get("knowledge_sources", [])),
                    agent["definition_path"],
                    agent.get("created_at", utc_now_iso()),
                ),
            )

    def list_agents(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM agents ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["knowledge_sources"] = json.loads(d.pop("knowledge_sources_json", "[]"))
                out.append(d)
            return out

    def get_agent(self, agent_id: str) -> Optional[dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["knowledge_sources"] = json.loads(d.pop("knowledge_sources_json", "[]"))
            return d

    def add_chat_message(
        self,
        agent_id: str,
        role: str,
        content: str,
        citations: Optional[list[Any]] = None,
        tool_calls: Optional[list[Any]] = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (agent_id, role, content, citations_json, tool_calls_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    json.dumps(tool_calls or []),
                    utc_now_iso(),
                ),
            )

    def get_chat_history(self, agent_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE agent_id = ? ORDER BY id ASC LIMIT ?",
                (agent_id, limit),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["citations"] = json.loads(d.pop("citations_json", "[]"))
                d["tool_calls"] = json.loads(d.pop("tool_calls_json", "[]"))
                out.append(d)
            return out

    def get_dashboard_metrics(self) -> dict[str, Any]:
        with self.connect() as conn:
            agents_count = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
            runs_count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            completed_runs = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE status = 'completed'"
            ).fetchone()[0]
            avg_score_row = conn.execute(
                "SELECT AVG(final_score) FROM runs WHERE status = 'completed' AND final_score > 0"
            ).fetchone()[0]
            avg_score = round(float(avg_score_row), 4) if avg_score_row is not None else 0.0
            return {
                "agents_generated": agents_count,
                "evaluation_runs": runs_count,
                "average_evaluation_score": avg_score,
                "successful_builds": completed_runs,
            }


_db: Optional[Database] = None


def get_db() -> Database:
    global _db
    if _db is None:
        _db = Database()
    return _db
