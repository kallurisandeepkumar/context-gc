"""SQLite-backed Cold Store and Page-Fault Recall tool definitions."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .types import HeapObject


CONTEXT_RECALL_OPENAI_TOOL: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "context_recall",
        "description": (
            "Fault an offloaded context object back from cold storage using its "
            "mem:// reference ID shown in a [GC: offloaded ...] tombstone."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "ref_id": {
                    "type": "string",
                    "description": "The reference ID (e.g. 'mem://gc_0001_a1b2') to retrieve.",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Optional character cap for large objects.",
                },
            },
            "required": ["ref_id"],
        },
    },
}

CONTEXT_RECALL_ANTHROPIC_TOOL: Dict[str, Any] = {
    "name": "context_recall",
    "description": (
        "Fault an offloaded context object back from cold storage using its "
        "mem:// reference ID shown in a [GC: offloaded ...] tombstone."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "ref_id": {
                "type": "string",
                "description": "The reference ID (e.g. 'mem://gc_0001_a1b2') to retrieve.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Optional character cap for large objects.",
            },
        },
        "required": ["ref_id"],
    },
}


@dataclass
class ColdRecord:
    """An evicted heap object durably stored in the Cold Store."""

    ref_id: str
    session_id: str
    obj_id: str
    turn_index: int
    role: str
    tool_name: Optional[str]
    resource_key: Optional[str]
    reason: str
    token_count: int
    preview: str
    content: str
    created_at: float
    recall_count: int = 0

    def to_dict(self, include_content: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "ref_id": self.ref_id,
            "session_id": self.session_id,
            "obj_id": self.obj_id,
            "turn_index": self.turn_index,
            "role": self.role,
            "tool_name": self.tool_name,
            "resource_key": self.resource_key,
            "reason": self.reason,
            "token_count": self.token_count,
            "preview": self.preview,
            "created_at": self.created_at,
            "recall_count": self.recall_count,
        }
        if include_content:
            data["content"] = self.content
        return data


class ColdStore:
    """Thread-safe SQLite cold store for reversible context eviction (swap space)."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._seq = 0
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cold_objects (
                    ref_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    obj_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    tool_name TEXT,
                    resource_key TEXT,
                    reason TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    preview TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    recall_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_cold_session
                ON cold_objects (session_id, turn_index)
                """
            )
            self._conn.commit()

    def offload(self, session_id: str, obj: HeapObject, reason: str) -> str:
        """Persist an object's payload to SQLite and return its mem:// handle."""
        with self._lock:
            self._seq += 1
            digest = hashlib.sha256(
                f"{session_id}:{obj.obj_id}:{obj.content}".encode("utf-8")
            ).hexdigest()[:6]
            ref_id = f"mem://gc_{self._seq:04d}_{digest}"
            preview = obj.content.replace("\n", " ").strip()[:160]
            now = time.time()
            self._conn.execute(
                """
                INSERT OR REPLACE INTO cold_objects (
                    ref_id, session_id, obj_id, turn_index, role, tool_name,
                    resource_key, reason, token_count, preview, content,
                    created_at, recall_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    ref_id,
                    session_id,
                    obj.obj_id,
                    obj.turn_index,
                    obj.role,
                    obj.tool_name,
                    obj.resource_key,
                    reason,
                    obj.token_count,
                    preview,
                    obj.content,
                    now,
                ),
            )
            self._conn.commit()
            return ref_id

    def recall(self, ref_id: str, max_chars: Optional[int] = None) -> Optional[ColdRecord]:
        """Fault an offloaded object back into memory and increment its recall counter."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cold_objects WHERE ref_id = ?", (ref_id,)
            ).fetchone()
            if row is None:
                return None
            new_count = int(row["recall_count"]) + 1
            self._conn.execute(
                "UPDATE cold_objects SET recall_count = ? WHERE ref_id = ?",
                (new_count, ref_id),
            )
            self._conn.commit()
            content = str(row["content"])
            if max_chars is not None and max_chars > 0 and len(content) > max_chars:
                content = content[:max_chars] + f"\n... [truncated at {max_chars} chars]"
            return ColdRecord(
                ref_id=str(row["ref_id"]),
                session_id=str(row["session_id"]),
                obj_id=str(row["obj_id"]),
                turn_index=int(row["turn_index"]),
                role=str(row["role"]),
                tool_name=row["tool_name"],
                resource_key=row["resource_key"],
                reason=str(row["reason"]),
                token_count=int(row["token_count"]),
                preview=str(row["preview"]),
                content=content,
                created_at=float(row["created_at"]),
                recall_count=new_count,
            )

    def search(self, session_id: str, query: str, limit: int = 10) -> List[ColdRecord]:
        """Search offloaded objects within a session by resource key or content substring."""
        like = f"%{query}%"
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM cold_objects
                WHERE session_id = ?
                  AND (resource_key LIKE ? OR content LIKE ? OR tool_name LIKE ?)
                ORDER BY turn_index DESC
                LIMIT ?
                """,
                (session_id, like, like, like, limit),
            ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def list_session(self, session_id: Optional[str] = None) -> List[ColdRecord]:
        with self._lock:
            if session_id is None:
                rows = self._conn.execute(
                    "SELECT * FROM cold_objects ORDER BY created_at DESC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM cold_objects WHERE session_id = ? ORDER BY turn_index ASC",
                    (session_id,),
                ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def stats(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if session_id is None:
                row = self._conn.execute(
                    """
                    SELECT COUNT(*) AS cnt,
                           COALESCE(SUM(token_count), 0) AS total_tokens,
                           COALESCE(SUM(recall_count), 0) AS total_recalls
                    FROM cold_objects
                    """
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT COUNT(*) AS cnt,
                           COALESCE(SUM(token_count), 0) AS total_tokens,
                           COALESCE(SUM(recall_count), 0) AS total_recalls
                    FROM cold_objects
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()
            return {
                "stored_objects": int(row["cnt"]),
                "stored_tokens": int(row["total_tokens"]),
                "total_page_faults": int(row["total_recalls"]),
            }

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ColdRecord:
        return ColdRecord(
            ref_id=str(row["ref_id"]),
            session_id=str(row["session_id"]),
            obj_id=str(row["obj_id"]),
            turn_index=int(row["turn_index"]),
            role=str(row["role"]),
            tool_name=row["tool_name"],
            resource_key=row["resource_key"],
            reason=str(row["reason"]),
            token_count=int(row["token_count"]),
            preview=str(row["preview"]),
            content=str(row["content"]),
            created_at=float(row["created_at"]),
            recall_count=int(row["recall_count"]),
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
