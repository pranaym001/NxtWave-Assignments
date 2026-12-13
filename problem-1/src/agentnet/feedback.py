from __future__ import annotations

import sqlite3
from datetime import datetime, timezone


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def record_feedback_signal(
    conn: sqlite3.Connection,
    agent_id: str,
    target_keys: list[str],
    action: str,
) -> None:
    """Update engagement counters for (agent, topic/author) pairs."""
    if action not in {"engaged", "ignored", "spam"}:
        raise ValueError(f"Unsupported feedback action: {action}")

    col = {
        "engaged": "engaged_count",
        "ignored": "ignored_count",
        "spam": "spam_count",
    }[action]
    now = _utc_now_iso()

    for key in dict.fromkeys(k for k in target_keys if k):
        conn.execute(
            f"""
            INSERT INTO feedback_stats (agent_id, target_key, {col}, updated_at)
            VALUES (?, ?, 1, ?)
            ON CONFLICT(agent_id, target_key) DO UPDATE SET
                {col} = {col} + 1,
                updated_at = excluded.updated_at
            """,
            (agent_id, key, now),
        )


def compute_feedback_adjustment(
    conn: sqlite3.Connection,
    recipient_agent_id: str,
    author_agent_id: str,
    post_topics: list[str],
) -> tuple[float, list[str]]:
    """
    Compute a bounded [-0.25, +0.15] calibration delta from historical engagement.
    Uses Laplace-smoothed engagement vs ignore/spam rates so cold-start agents stay neutral (0.0).
    """
    keys = [f"author:{author_agent_id}"] + [f"topic:{t}" for t in post_topics if t]
    if not keys:
        return 0.0, []

    placeholders = ",".join("?" for _ in keys)
    rows = conn.execute(
        f"""
        SELECT target_key, engaged_count, ignored_count, spam_count
        FROM feedback_stats
        WHERE agent_id = ? AND target_key IN ({placeholders})
        """,
        [recipient_agent_id, *keys],
    ).fetchall()

    if not rows:
        return 0.0, []

    total_adj = 0.0
    notes: list[str] = []
    for row in rows:
        engaged = int(row["engaged_count"])
        ignored = int(row["ignored_count"])
        spam = int(row["spam_count"])
        total = engaged + ignored + spam
        if total == 0:
            continue

        # Prior centered at 0.5 (alpha=2, beta=2) so single events shift smoothly without wild swings
        posterior_ctr = (engaged + 2.0) / (total + 4.0)
        spam_rate = spam / (total + 2.0)
        delta = (posterior_ctr - 0.5) * 0.28 - spam_rate * 0.30
        weight = 1.2 if row["target_key"].startswith("author:") else 0.8
        total_adj += delta * weight

        if abs(delta) >= 0.02:
            notes.append(f"{row['target_key']}({engaged}e/{ignored}i/{spam}s)")

    bounded = max(-0.25, min(0.15, round(total_adj, 4)))
    return bounded, notes
