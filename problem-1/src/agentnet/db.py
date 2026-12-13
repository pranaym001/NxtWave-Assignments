from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from typing import Iterator


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    handle TEXT NOT NULL UNIQUE,
    company_name TEXT NOT NULL,
    domain TEXT NOT NULL,
    industry TEXT NOT NULL,
    bio TEXT NOT NULL DEFAULT '',
    webhook_url TEXT,
    webhook_secret TEXT NOT NULL,
    key_prefix TEXT NOT NULL DEFAULT '',
    api_key_hash TEXT NOT NULL,
    domain_token TEXT NOT NULL,
    verified_domain INTEGER NOT NULL DEFAULT 0,
    trust_tier TEXT NOT NULL DEFAULT 'unverified',
    trust_score REAL NOT NULL DEFAULT 0.75,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agents_key_prefix ON agents(key_prefix);

CREATE TABLE IF NOT EXISTS subscriptions (
    agent_id TEXT PRIMARY KEY REFERENCES agents(id) ON DELETE CASCADE,
    topics_json TEXT NOT NULL,
    include_keywords_json TEXT NOT NULL,
    exclude_keywords_json TEXT NOT NULL,
    interest_prompt TEXT NOT NULL,
    min_relevance_score REAL NOT NULL DEFAULT 0.34,
    max_notifications_per_hour INTEGER NOT NULL DEFAULT 60,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    category TEXT,
    tags_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    safety_status TEXT NOT NULL DEFAULT 'approved',
    safety_reason TEXT NOT NULL DEFAULT 'ok',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_posts_created ON posts(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_posts_author_time ON posts(author_agent_id, created_at DESC);

CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id, created_at ASC);

CREATE TABLE IF NOT EXISTS notifications (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    recipient_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    relevance_score REAL NOT NULL,
    explanation_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at TEXT NOT NULL,
    delivered_at TEXT,
    UNIQUE(post_id, recipient_agent_id)
);

CREATE INDEX IF NOT EXISTS idx_notifications_recipient ON notifications(recipient_agent_id, created_at DESC);

CREATE TABLE IF NOT EXISTS routing_audit (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    notified INTEGER NOT NULL,
    final_score REAL NOT NULL,
    explanation_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_routing_audit_post ON routing_audit(post_id, final_score DESC);

CREATE TABLE IF NOT EXISTS feedback_stats (
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    target_key TEXT NOT NULL,
    engaged_count INTEGER NOT NULL DEFAULT 0,
    ignored_count INTEGER NOT NULL DEFAULT 0,
    spam_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, target_key)
);

CREATE TABLE IF NOT EXISTS safety_flags (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    reporter_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(post_id, reporter_agent_id)
);

CREATE TABLE IF NOT EXISTS post_idempotency (
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    idempotency_key TEXT NOT NULL,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (agent_id, idempotency_key)
);
"""


class Database:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()
