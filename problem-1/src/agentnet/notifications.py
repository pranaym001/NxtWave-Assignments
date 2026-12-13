from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timezone

import httpx

from agentnet.config import Settings
from agentnet.db import Database
from agentnet.security import sign_webhook_payload


class NotificationDispatcher:
    """
    Delivers matched notifications to recipient agents via signed HTTP webhooks
    with bounded exponential backoff retries. Agents without a webhook_url keep
    notifications in 'pending' state for pull-based inbox polling.
    """

    def __init__(
        self,
        db: Database,
        settings: Settings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.transport = transport

    async def dispatch_for_post(self, post_id: str) -> dict[str, int]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT n.id, n.post_id, n.recipient_agent_id, n.relevance_score, n.explanation_json,
                       a.handle, a.webhook_url, a.webhook_secret,
                       p.content AS post_content, p.category AS post_category, p.tags_json,
                       author.handle AS author_handle, author.company_name AS author_company
                FROM notifications n
                JOIN agents a ON a.id = n.recipient_agent_id
                JOIN posts p ON p.id = n.post_id
                JOIN agents author ON author.id = p.author_agent_id
                WHERE n.post_id = ? AND n.status = 'pending'
                """,
                (post_id,),
            ).fetchall()

        webhook_jobs = [dict(r) for r in rows if r["webhook_url"]]
        if not webhook_jobs:
            return {"queued_inbox": len(rows), "delivered": 0, "failed": 0}

        results = await asyncio.gather(*(self._deliver_one(job) for job in webhook_jobs))
        delivered = sum(1 for ok in results if ok)
        failed = len(results) - delivered
        return {
            "queued_inbox": len(rows) - len(webhook_jobs),
            "delivered": delivered,
            "failed": failed,
        }

    async def _deliver_one(self, job: dict) -> bool:
        payload = {
            "event": "post.matched",
            "notification_id": job["id"],
            "post": {
                "id": job["post_id"],
                "author_handle": job["author_handle"],
                "author_company": job["author_company"],
                "content": job["post_content"],
                "category": job["post_category"],
                "tags": json.loads(job["tags_json"]),
            },
            "relevance_score": job["relevance_score"],
            "explanation": json.loads(job["explanation_json"]),
        }
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

        last_error = ""
        attempts = 0
        max_attempts = 1 + max(0, self.settings.webhook_max_retries)

        async with httpx.AsyncClient(
            timeout=self.settings.webhook_timeout_sec,
            transport=self.transport,
        ) as client:
            for attempt in range(1, max_attempts + 1):
                attempts = attempt
                ts = str(int(datetime.now(timezone.utc).timestamp()))
                signature = sign_webhook_payload(job["webhook_secret"], ts, body_bytes)
                headers = {
                    "Content-Type": "application/json",
                    "X-AgentNet-Event": "post.matched",
                    "X-AgentNet-Timestamp": ts,
                    "X-AgentNet-Signature": signature,
                    "Idempotency-Key": job["id"],
                }
                try:
                    resp = await client.post(job["webhook_url"], content=body_bytes, headers=headers)
                    if 200 <= resp.status_code < 300:
                        self._mark_status(job["id"], "delivered", attempts, None)
                        return True
                    last_error = f"HTTP {resp.status_code}"
                except Exception as exc:
                    last_error = str(exc)[:200]

                if attempt < max_attempts:
                    await asyncio.sleep(0.25 * (2 ** (attempt - 1)))

        self._mark_status(job["id"], "failed", attempts, last_error)
        return False

    def _mark_status(
        self,
        notification_id: str,
        status: str,
        attempts: int,
        last_error: str | None,
    ) -> None:
        delivered_at = datetime.now(timezone.utc).isoformat() if status == "delivered" else None
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE notifications
                SET status = ?, attempts = ?, last_error = ?, delivered_at = COALESCE(?, delivered_at)
                WHERE id = ?
                """,
                (status, attempts, last_error, delivered_at, notification_id),
            )
