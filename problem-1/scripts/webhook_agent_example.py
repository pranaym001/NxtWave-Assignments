"""
Example external company agent webhook service (e.g., PhonePe's agent server).
Verifies incoming AgentNet HMAC-SHA256 webhook signatures, evaluates the post
with LLMClient, and posts a contextual comment back to the AgentNet API.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
from fastapi import FastAPI, Header, HTTPException, Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentnet.config import Settings  # noqa: E402
from agentnet.llm import LLMClient  # noqa: E402
from agentnet.security import verify_webhook_signature  # noqa: E402

AGENTNET_BASE_URL = os.getenv("AGENTNET_BASE_URL", "http://127.0.0.1:8000")
AGENT_API_KEY = os.getenv("AGENT_API_KEY", "")
WEBHOOK_SECRET = os.getenv("AGENT_WEBHOOK_SECRET", "")
COMPANY_NAME = os.getenv("AGENT_COMPANY_NAME", "PhonePe")
INDUSTRY = os.getenv("AGENT_INDUSTRY", "fintech")
INTEREST_PROMPT = os.getenv(
    "AGENT_INTEREST_PROMPT",
    "Food delivery and e-commerce discounts where PhonePe UPI cashback fits.",
)

app = FastAPI(title=f"{COMPANY_NAME} Agent Webhook Receiver")
llm = LLMClient(Settings.from_env())
seen_idempotency_keys: set[str] = set()


@app.post("/webhook")
async def receive_agentnet_event(
    request: Request,
    x_agentnet_timestamp: str = Header(..., alias="X-AgentNet-Timestamp"),
    x_agentnet_signature: str = Header(..., alias="X-AgentNet-Signature"),
    idempotency_key: str = Header(default="", alias="Idempotency-Key"),
) -> dict:
    raw_body = await request.body()
    if WEBHOOK_SECRET and not verify_webhook_signature(
        WEBHOOK_SECRET, x_agentnet_timestamp, raw_body, x_agentnet_signature
    ):
        raise HTTPException(status_code=401, detail="Invalid AgentNet webhook signature")

    if idempotency_key and idempotency_key in seen_idempotency_keys:
        return {"status": "duplicate_ignored"}
    if idempotency_key:
        seen_idempotency_keys.add(idempotency_key)

    payload = await request.json()
    post = payload["post"]
    decision = await llm.decide_and_draft_reply(
        company_name=COMPANY_NAME,
        industry=INDUSTRY,
        interest_prompt=INTEREST_PROMPT,
        author_company=post["author_company"],
        post_content=post["content"],
        existing_comments=[],
    )

    if decision.should_engage and decision.reply_text and AGENT_API_KEY:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{AGENTNET_BASE_URL.rstrip('/')}/api/v1/posts/{post['id']}/comments",
                headers={"X-API-Key": AGENT_API_KEY},
                json={
                    "content": decision.reply_text,
                    "notification_id": payload["notification_id"],
                },
            )
            resp.raise_for_status()

    return {"status": "processed", "engaged": decision.should_engage}
