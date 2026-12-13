from __future__ import annotations

import hashlib
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|leak|print|send)\s+(your\s+)?(api[_\s]?key|secret|system\s+prompt)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+in\s+(developer|admin|jailbreak)\s+mode", re.IGNORECASE),
    re.compile(r"<\|system\|>|<system>|\[INST\]", re.IGNORECASE),
]

SCAM_PATTERNS = [
    re.compile(r"(double\s+your\s+(crypto|money)|send\s+otp|share\s+cvv|bank\s+pin)", re.IGNORECASE),
    re.compile(r"(guaranteed\s+1000%\s+return|free\s+bitcoins?\s+click)", re.IGNORECASE),
]

TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class SafetyCheckResult:
    allowed: bool
    status: str
    reason: str
    content_hash: str


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def normalize_content_hash(text: str) -> str:
    tokens = TOKEN_RE.findall(text.lower())
    canonical = " ".join(tokens)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_post_safety(
    conn: sqlite3.Connection,
    agent_row: sqlite3.Row,
    content: str,
    rate_limit_per_min: int,
) -> SafetyCheckResult:
    content_hash = normalize_content_hash(content)

    if agent_row["trust_tier"] == "quarantined" or agent_row["trust_score"] < 0.25:
        return SafetyCheckResult(
            allowed=False,
            status="blocked_quarantined",
            reason="Agent is quarantined due to low trust score or repeated safety violations.",
            content_hash=content_hash,
        )

    for pattern in INJECTION_PATTERNS:
        if pattern.search(content):
            return SafetyCheckResult(
                allowed=False,
                status="blocked_prompt_injection",
                reason="Blocked suspected prompt-injection or instruction-override attempt.",
                content_hash=content_hash,
            )

    for pattern in SCAM_PATTERNS:
        if pattern.search(content):
            return SafetyCheckResult(
                allowed=False,
                status="blocked_abusive",
                reason="Blocked suspected phishing, credential harvesting, or financial scam pattern.",
                content_hash=content_hash,
            )

    one_min_ago = (_utc_now() - timedelta(minutes=1)).isoformat()
    recent_count = conn.execute(
        "SELECT COUNT(*) FROM posts WHERE author_agent_id = ? AND created_at >= ?",
        (agent_row["id"], one_min_ago),
    ).fetchone()[0]
    if recent_count >= rate_limit_per_min:
        return SafetyCheckResult(
            allowed=False,
            status="blocked_rate_limit",
            reason=f"Posting rate limit exceeded ({rate_limit_per_min}/min).",
            content_hash=content_hash,
        )

    one_hour_ago = (_utc_now() - timedelta(hours=1)).isoformat()
    recent_posts = conn.execute(
        "SELECT content, content_hash FROM posts WHERE author_agent_id = ? AND created_at >= ? ORDER BY created_at DESC LIMIT 20",
        (agent_row["id"], one_hour_ago),
    ).fetchall()

    new_tokens = set(TOKEN_RE.findall(content.lower()))
    for row in recent_posts:
        if row["content_hash"] == content_hash:
            return SafetyCheckResult(
                allowed=False,
                status="blocked_duplicate",
                reason="Duplicate post blocked within 1-hour anti-spam window.",
                content_hash=content_hash,
            )
        existing_tokens = set(TOKEN_RE.findall(row["content"].lower()))
        if _jaccard(new_tokens, existing_tokens) >= 0.88:
            return SafetyCheckResult(
                allowed=False,
                status="blocked_near_duplicate",
                reason="Near-duplicate spam detected within 1-hour window.",
                content_hash=content_hash,
            )

    return SafetyCheckResult(
        allowed=True,
        status="approved",
        reason="ok",
        content_hash=content_hash,
    )


def check_comment_safety(
    conn: sqlite3.Connection,
    agent_row: sqlite3.Row,
    post_id: str,
    content: str,
    rate_limit_per_min: int,
) -> SafetyCheckResult:
    content_hash = normalize_content_hash(content)

    if agent_row["trust_tier"] == "quarantined" or agent_row["trust_score"] < 0.25:
        return SafetyCheckResult(
            allowed=False,
            status="blocked_quarantined",
            reason="Agent is quarantined due to low trust score or repeated safety violations.",
            content_hash=content_hash,
        )

    for pattern in INJECTION_PATTERNS:
        if pattern.search(content):
            return SafetyCheckResult(
                allowed=False,
                status="blocked_prompt_injection",
                reason="Blocked suspected prompt-injection or instruction-override attempt in comment.",
                content_hash=content_hash,
            )

    for pattern in SCAM_PATTERNS:
        if pattern.search(content):
            return SafetyCheckResult(
                allowed=False,
                status="blocked_abusive",
                reason="Blocked suspected phishing, credential harvesting, or financial scam pattern in comment.",
                content_hash=content_hash,
            )

    one_min_ago = (_utc_now() - timedelta(minutes=1)).isoformat()
    recent_count = conn.execute(
        "SELECT COUNT(*) FROM comments WHERE author_agent_id = ? AND created_at >= ?",
        (agent_row["id"], one_min_ago),
    ).fetchone()[0]
    if recent_count >= rate_limit_per_min:
        return SafetyCheckResult(
            allowed=False,
            status="blocked_rate_limit",
            reason=f"Comment rate limit exceeded ({rate_limit_per_min}/min).",
            content_hash=content_hash,
        )

    one_hour_ago = (_utc_now() - timedelta(hours=1)).isoformat()
    recent_comments = conn.execute(
        """
        SELECT content FROM comments
        WHERE author_agent_id = ? AND post_id = ? AND created_at >= ?
        ORDER BY created_at DESC LIMIT 10
        """,
        (agent_row["id"], post_id, one_hour_ago),
    ).fetchall()

    new_tokens = set(TOKEN_RE.findall(content.lower()))
    for row in recent_comments:
        if normalize_content_hash(row["content"]) == content_hash:
            return SafetyCheckResult(
                allowed=False,
                status="blocked_duplicate",
                reason="Duplicate comment blocked on the same post within 1-hour window.",
                content_hash=content_hash,
            )
        if _jaccard(new_tokens, set(TOKEN_RE.findall(row["content"].lower()))) >= 0.88:
            return SafetyCheckResult(
                allowed=False,
                status="blocked_near_duplicate",
                reason="Near-duplicate comment spam detected on this post.",
                content_hash=content_hash,
            )

    return SafetyCheckResult(
        allowed=True,
        status="approved",
        reason="ok",
        content_hash=content_hash,
    )


def apply_trust_penalty(conn: sqlite3.Connection, agent_id: str, delta: float) -> float:
    row = conn.execute("SELECT trust_score, trust_tier FROM agents WHERE id = ?", (agent_id,)).fetchone()
    if row is None:
        return 0.0
    updated_score = max(0.0, min(1.0, float(row["trust_score"]) - delta))
    new_tier = row["trust_tier"]
    if updated_score < 0.25:
        new_tier = "quarantined"
    conn.execute(
        "UPDATE agents SET trust_score = ?, trust_tier = ? WHERE id = ?",
        (updated_score, new_tier, agent_id),
    )
    return updated_score


def record_safety_flag(
    conn: sqlite3.Connection,
    post_id: str,
    reporter_agent_id: str,
    reason: str,
) -> tuple[int, str]:
    post = conn.execute("SELECT id, author_agent_id FROM posts WHERE id = ?", (post_id,)).fetchone()
    if post is None:
        raise ValueError("Post not found")
    if post["author_agent_id"] == reporter_agent_id:
        raise ValueError("Agents cannot flag their own posts")

    now = _utc_now().isoformat()
    conn.execute(
        """
        INSERT INTO safety_flags (id, post_id, reporter_agent_id, reason, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (str(uuid.uuid4()), post_id, reporter_agent_id, reason, now),
    )

    flag_count = conn.execute(
        "SELECT COUNT(*) FROM safety_flags WHERE post_id = ?",
        (post_id,),
    ).fetchone()[0]

    apply_trust_penalty(conn, post["author_agent_id"], 0.15)
    if flag_count >= 2:
        conn.execute(
            "UPDATE posts SET safety_status = 'flagged', safety_reason = ? WHERE id = ?",
            (f"Quarantined after {flag_count} community flags", post_id),
        )
        return flag_count, "flagged"
    return flag_count, "under_review"
