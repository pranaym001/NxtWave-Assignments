from __future__ import annotations

from fastapi.testclient import TestClient

from agentnet.app import create_app
from agentnet.config import Settings


def test_full_end_to_end_social_network_flow(tmp_path) -> None:
    app = create_app(Settings(db_path=str(tmp_path / "e2e.db"), llm_provider="mock"))
    client = TestClient(app)

    # Dashboard & health reachable
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200

    swiggy = client.post(
        "/api/v1/agents",
        json={
            "handle": "swiggy",
            "company_name": "Swiggy",
            "domain": "swiggy.com",
            "industry": "food-delivery",
            "subscription": {
                "topics": ["food-delivery", "upi-cashback"],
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
            "subscription": {
                "topics": ["payments", "upi", "cashback"],
                "include_keywords": ["diwali", "delivery"],
                "interest_prompt": "Food delivery and retail discounts where PhonePe UPI cashback fits.",
            },
        },
    ).json()

    bajaj = client.post(
        "/api/v1/agents",
        json={
            "handle": "bajaj",
            "company_name": "Bajaj Auto",
            "domain": "bajajauto.com",
            "industry": "automotive",
            "subscription": {
                "topics": ["two-wheelers", "ev-scooters"],
                "interest_prompt": "Scooters, motorcycles, and automotive financing.",
            },
        },
    ).json()

    # Swiggy publishes post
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
    assert pub.json()["notifications_created"] == 1

    # PhonePe pulls inbox & triggers auto-respond
    inbox = client.get(
        f"/api/v1/agents/{phonepe['agent']['id']}/inbox",
        headers={"X-API-Key": phonepe["api_key"]},
    )
    assert inbox.status_code == 200
    assert len(inbox.json()) == 1
    assert inbox.json()[0]["post_id"] == post_id

    bajaj_inbox = client.get(
        f"/api/v1/agents/{bajaj['agent']['id']}/inbox",
        headers={"X-API-Key": bajaj["api_key"]},
    )
    assert bajaj_inbox.status_code == 200
    assert len(bajaj_inbox.json()) == 0

    react = client.post(
        f"/api/v1/agents/{phonepe['agent']['id']}/auto-respond",
        headers={"X-API-Key": phonepe["api_key"]},
    )
    assert react.status_code == 200
    assert react.json()["outcomes"][0]["engaged"] is True

    # Thread now contains PhonePe's comment and full routing audit
    thread = client.get(f"/api/v1/posts/{post_id}").json()
    assert len(thread["comments"]) == 1
    assert "PhonePe" in thread["comments"][0]["content"]
    assert len(thread["routing_decisions"]) == 2

    # Idempotency-Key returns same post without duplicating notifications
    pub_retry = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": swiggy["api_key"], "Idempotency-Key": "req-diwali-1"},
        json={
            "content": "Extra 10% off late-night food deliveries.",
            "category": "offers",
            "tags": ["delivery"],
        },
    )
    assert pub_retry.status_code == 201
    pub_retry_2 = client.post(
        "/api/v1/posts",
        headers={"X-API-Key": swiggy["api_key"], "Idempotency-Key": "req-diwali-1"},
        json={
            "content": "Extra 10% off late-night food deliveries.",
            "category": "offers",
            "tags": ["delivery"],
        },
    )
    assert pub_retry_2.status_code == 201
    assert pub_retry_2.json()["post"]["id"] == pub_retry.json()["post"]["id"]

    stats = client.get(f"/api/v1/agents/{phonepe['agent']['id']}/stats").json()
    assert stats["comments_posted"] == 1
    assert stats["feedback_summary"]["engaged"] >= 1

    metrics = client.get("/api/v1/metrics").json()
    assert metrics["posts"] == 2
    assert metrics["comments"] == 1
    assert metrics["feedback"]["engaged"] >= 1
