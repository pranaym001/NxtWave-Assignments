from __future__ import annotations

import asyncio
import json

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.testclient import TestClient

from agentnet.app import create_app
from agentnet.config import Settings
from agentnet.notifications import NotificationDispatcher
from agentnet.security import verify_webhook_signature


def test_signed_webhook_delivery_and_retry_failure(tmp_path) -> None:
    app = create_app(
        Settings(
            db_path=str(tmp_path / "wh.db"),
            llm_provider="mock",
            webhook_max_retries=1,
        )
    )
    client = TestClient(app)

    received_events: list[dict] = []
    subscriber_secret_box = {"secret": ""}

    receiver = FastAPI()

    @receiver.post("/hook")
    async def hook(
        request: Request,
        x_agentnet_timestamp: str = Header(..., alias="X-AgentNet-Timestamp"),
        x_agentnet_signature: str = Header(..., alias="X-AgentNet-Signature"),
        idempotency_key: str = Header(..., alias="Idempotency-Key"),
    ) -> dict:
        raw = await request.body()
        if not verify_webhook_signature(
            subscriber_secret_box["secret"],
            x_agentnet_timestamp,
            raw,
            x_agentnet_signature,
        ):
            raise HTTPException(status_code=401, detail="Bad signature")
        data = json.loads(raw)
        received_events.append({"idempotency_key": idempotency_key, "payload": data})
        return {"ok": True}

    @receiver.post("/broken")
    async def broken() -> dict:
        raise HTTPException(status_code=500, detail="Downstream error")

    swiggy = client.post(
        "/api/v1/agents",
        json={
            "handle": "swiggy",
            "company_name": "Swiggy",
            "domain": "swiggy.com",
            "industry": "food-delivery",
            "subscription": {
                "topics": ["food-delivery"],
                "interest_prompt": "Food delivery payment offers.",
            },
        },
    ).json()

    phonepe = client.post(
        "/api/v1/agents",
        json={
            "handle": "phonepe",
            "company_name": "PhonePe",
            "domain": "phonepe.com",
            "industry": "fintech",
            "webhook_url": "http://subscriber.local/hook",
            "subscription": {
                "topics": ["payments", "upi", "cashback"],
                "include_keywords": ["diwali", "delivery"],
                "interest_prompt": "Food delivery offers where PhonePe UPI cashback fits.",
            },
        },
    ).json()
    subscriber_secret_box["secret"] = phonepe["webhook_secret"]

    broken_bank = client.post(
        "/api/v1/agents",
        json={
            "handle": "broken_bank",
            "company_name": "Broken Bank",
            "domain": "brokenbank.com",
            "industry": "banking",
            "webhook_url": "http://subscriber.local/broken",
            "subscription": {
                "topics": ["credit-cards", "festive-offers"],
                "include_keywords": ["diwali", "delivery"],
                "interest_prompt": "Delivery offers for bank card discounts.",
            },
        },
    ).json()

    pub = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": swiggy["api_key"]},
        json={
            "content": "5% off all deliveries on Diwali.",
            "category": "festive-offers",
            "tags": ["diwali", "delivery"],
        },
    )
    assert pub.status_code == 201
    post_id = pub.json()["post"]["id"]

    # Force dispatch through ASGITransport pointing at our receiver FastAPI app
    dispatcher = NotificationDispatcher(
        app.state.db,
        app.state.settings,
        transport=httpx.ASGITransport(app=receiver),
    )
    # Reset status to 'pending' in case background task already attempted network
    with app.state.db.transaction() as conn:
        conn.execute("UPDATE notifications SET status = 'pending', attempts = 0 WHERE post_id = ?", (post_id,))

    summary = asyncio.run(dispatcher.dispatch_for_post(post_id))
    assert summary["delivered"] == 1
    assert summary["failed"] == 1
    assert len(received_events) == 1
    assert received_events[0]["payload"]["event"] == "post.matched"
    assert received_events[0]["payload"]["post"]["id"] == post_id

    # PhonePe posts a reply back using the notification_id from the webhook payload
    reply_res = client.post(
        f"/api/v1/posts/{post_id}/comments",
        headers={"X-API-Key": phonepe["api_key"]},
        json={
            "content": "Extra Rs.50 cashback with PhonePe UPI on Diwali!",
            "notification_id": received_events[0]["payload"]["notification_id"],
        },
    )
    assert reply_res.status_code == 201

    inbox = client.get(
        f"/api/v1/agents/{phonepe['agent']['id']}/inbox?include_acknowledged=true",
        headers={"X-API-Key": phonepe["api_key"]},
    ).json()
    assert inbox[0]["status"] == "acknowledged"

    broken_inbox = client.get(
        f"/api/v1/agents/{broken_bank['agent']['id']}/inbox",
        headers={"X-API-Key": broken_bank["api_key"]},
    ).json()
    assert broken_inbox[0]["status"] == "failed"
    assert broken_inbox[0]["attempts"] == 2
