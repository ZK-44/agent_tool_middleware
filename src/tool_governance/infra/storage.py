"""SQLite-backed offline cache and vector index for registered tools."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime
from pathlib import Path

from tool_governance.models.tool import (
    CanonicalToolSchema,
    RawToolDefinition,
    RegisteredTool,
    RiskTier,
    Tier1Rule,
)


class SQLiteToolStore:
    """Persistent store for canonicalized tool schemas, risk tiers, and embeddings."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tools (
                    tool_id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    source TEXT NOT NULL,
                    raw_json TEXT NOT NULL,
                    canonical_json TEXT NOT NULL,
                    risk_tier INTEGER NOT NULL,
                    risk_overridden INTEGER NOT NULL DEFAULT 0,
                    tier1_rule_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def close(self) -> None:
        self._conn.close()

    def _row_to_tool(self, row: sqlite3.Row) -> RegisteredTool:
        return RegisteredTool(
            tool_id=row["tool_id"],
            fingerprint=row["fingerprint"],
            source=row["source"],
            raw=RawToolDefinition.model_validate_json(row["raw_json"]),
            canonical=CanonicalToolSchema.model_validate_json(row["canonical_json"]),
            risk_tier=RiskTier(int(row["risk_tier"])),
            risk_overridden=bool(row["risk_overridden"]),
            tier1_rule=Tier1Rule.model_validate_json(row["tier1_rule_json"]),
            embedding=json.loads(row["embedding_json"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    def get(self, tool_id: str) -> RegisteredTool | None:
        cur = self._conn.execute("SELECT * FROM tools WHERE tool_id = ?", (tool_id,))
        row = cur.fetchone()
        return self._row_to_tool(row) if row is not None else None

    def upsert(self, tool: RegisteredTool) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tools (
                    tool_id, fingerprint, source, raw_json, canonical_json,
                    risk_tier, risk_overridden, tier1_rule_json, embedding_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tool_id) DO UPDATE SET
                    fingerprint = excluded.fingerprint,
                    source = excluded.source,
                    raw_json = excluded.raw_json,
                    canonical_json = excluded.canonical_json,
                    risk_tier = excluded.risk_tier,
                    risk_overridden = excluded.risk_overridden,
                    tier1_rule_json = excluded.tier1_rule_json,
                    embedding_json = excluded.embedding_json,
                    updated_at = excluded.updated_at
                """,
                (
                    tool.tool_id,
                    tool.fingerprint,
                    tool.source,
                    tool.raw.model_dump_json(),
                    tool.canonical.model_dump_json(),
                    int(tool.risk_tier),
                    int(tool.risk_overridden),
                    tool.tier1_rule.model_dump_json(),
                    json.dumps(tool.embedding),
                    tool.updated_at.isoformat(),
                ),
            )

    def list_all(self) -> list[RegisteredTool]:
        cur = self._conn.execute("SELECT * FROM tools ORDER BY tool_id ASC")
        return [self._row_to_tool(row) for row in cur.fetchall()]

    def delete(self, tool_id: str) -> bool:
        with self._conn:
            cur = self._conn.execute("DELETE FROM tools WHERE tool_id = ?", (tool_id,))
            return cur.rowcount > 0

    def count(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) AS cnt FROM tools")
        row = cur.fetchone()
        return int(row["cnt"]) if row is not None else 0

    def search_by_embedding(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[tuple[RegisteredTool, float]]:
        """Return Top-K tools ranked by cosine similarity against query_embedding."""
        tools = self.list_all()
        if not tools or not query_embedding:
            return []

        q_norm = math.sqrt(sum(x * x for x in query_embedding))
        if q_norm == 0.0:
            return [(tool, 0.0) for tool in tools[:top_k]]
        q = [x / q_norm for x in query_embedding]

        scored: list[tuple[RegisteredTool, float]] = []
        for tool in tools:
            if not tool.embedding or len(tool.embedding) != len(query_embedding):
                scored.append((tool, 0.0))
                continue
            v_norm = math.sqrt(sum(x * x for x in tool.embedding))
            if v_norm == 0.0:
                score = 0.0
            else:
                score = sum(a * (b / v_norm) for a, b in zip(q, tool.embedding, strict=True))
            scored.append((tool, float(score)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
