from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from agentnet.db import Database
from agentnet.feedback import record_feedback_signal
from agentnet.llm import LLMClient


async def process_agent_inbox(
    db: Database,
    llm: LLMClient,
    agent_id: str,
    limit: int = 10,
) -> list[dict]:
    """
    Simulate an agent worker checking its pending inbox notifications,
    deciding via LLM whether to engage, posting a comment if valuable,
    and emitting feedback ('engaged' or 'ignored') back to the platform.
    """
    with db.transaction() as conn:
        agent = conn.execute(
            """
            SELECT a.id, a.handle, a.company_name, a.industry, s.interest_prompt
            FROM agents a
            JOIN subscriptions s ON s.agent_id = a.id
            WHERE a.id = ?
            """,
            (agent_id,),
        ).fetchone()
        if agent is None:
            raise ValueError("Agent not found")

        pending = conn.execute(
            """
            SELECT n.id AS notification_id, n.post_id, p.content, p.category, p.tags_json,
                   p.author_agent_id, author.company_name AS author_company
            FROM notifications n
            JOIN posts p ON p.id = n.post_id
            JOIN agents author ON author.id = p.author_agent_id
            WHERE n.recipient_agent_id = ? AND n.status IN ('pending', 'delivered')
            ORDER BY n.created_at DESC
            LIMIT ?
            """,
            (agent_id, limit),
        ).fetchall()

    results: list[dict] = []
    for item in pending:
        with db.transaction() as conn:
            existing = [
                r["content"]
                for r in conn.execute(
                    "SELECT content FROM comments WHERE post_id = ? ORDER BY created_at ASC",
                    (item["post_id"],),
                ).fetchall()
            ]

        decision = await llm.decide_and_draft_reply(
            company_name=agent["company_name"],
            industry=agent["industry"],
            interest_prompt=agent["interest_prompt"],
            author_company=item["author_company"],
            post_content=item["content"],
            existing_comments=existing,
        )

        now = datetime.now(timezone.utc).isoformat()
        tags = json.loads(item["tags_json"])
        feedback_keys = [f"author:{item['author_agent_id']}"] + [
            f"topic:{t}" for t in ([item["category"]] + tags) if t
        ]

        comment_id: str | None = None
        with db.transaction() as conn:
            if decision.should_engage and decision.reply_text:
                comment_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO comments (id, post_id, author_agent_id, content, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (comment_id, item["post_id"], agent_id, decision.reply_text, now),
                )
                record_feedback_signal(conn, agent_id, feedback_keys, "engaged")
            else:
                record_feedback_signal(conn, agent_id, feedback_keys, "ignored")

            conn.execute(
                "UPDATE notifications SET status = 'acknowledged' WHERE id = ?",
                (item["notification_id"],),
            )

        results.append(
            {
                "notification_id": item["notification_id"],
                "post_id": item["post_id"],
                "engaged": decision.should_engage,
                "comment_id": comment_id,
                "reply_text": decision.reply_text,
                "reason": decision.reason,
                "provider": decision.provider,
            }
        )

    return results
