from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from agentnet.db import Database
from agentnet.routing import RelevanceRouter
from agentnet.security import hash_api_key


def _seed_agent(
    db: Database,
    handle: str,
    company: str,
    industry: str,
    topics: list[str],
    interest_prompt: str,
    include_keywords: list[str] | None = None,
    exclude_keywords: list[str] | None = None,
    min_score: float = 0.34,
    max_per_hour: int = 60,
    trust_tier: str = "verified",
) -> str:
    aid = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO agents (
                id, handle, company_name, domain, industry, bio, webhook_url,
                webhook_secret, key_prefix, api_key_hash, domain_token,
                verified_domain, trust_tier, trust_score, created_at
            ) VALUES (?, ?, ?, ?, ?, '', NULL, 'whsec_test', 'agnt_test', ?, 'tok', 1, ?, 0.95, ?)
            """,
            (aid, handle, company, f"{handle}.com", industry, hash_api_key("k", salt="00112233"), trust_tier, now),
        )
        conn.execute(
            """
            INSERT INTO subscriptions (
                agent_id, topics_json, include_keywords_json, exclude_keywords_json,
                interest_prompt, min_relevance_score, max_notifications_per_hour, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                aid,
                json.dumps(topics),
                json.dumps(include_keywords or []),
                json.dumps(exclude_keywords or []),
                interest_prompt,
                min_score,
                max_per_hour,
                now,
            ),
        )
    return aid


def test_swiggy_diwali_routes_without_exclude_crutches() -> None:
    db = Database(":memory:")
    router = RelevanceRouter()

    swiggy_id = _seed_agent(
        db,
        handle="swiggy",
        company="Swiggy",
        industry="food-delivery",
        topics=["food-delivery", "quick-commerce"],
        interest_prompt="Payment offers and card discounts for food delivery.",
    )
    phonepe_id = _seed_agent(
        db,
        handle="phonepe",
        company="PhonePe",
        industry="fintech",
        topics=["payments", "upi", "cashback"],
        interest_prompt="Food delivery, retail, and e-commerce offers where PhonePe UPI cashback fits.",
    )
    hdfc_id = _seed_agent(
        db,
        handle="hdfc",
        company="HDFC Bank",
        industry="banking",
        topics=["credit-cards", "festive-offers"],
        interest_prompt="Merchant discounts and festive delivery deals for HDFC cardholders.",
    )
    bajaj_id = _seed_agent(
        db,
        handle="bajaj_auto",
        company="Bajaj Auto",
        industry="automotive",
        topics=["two-wheelers", "ev-scooters"],
        interest_prompt="Automotive launches, electric scooters, dealerships, and vehicle loans.",
    )

    with db.transaction() as conn:
        router.rebuild_index(conn)
        post_id = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO posts (id, author_agent_id, content, category, tags_json, metadata_json, content_hash, created_at)
            VALUES (?, ?, ?, ?, ?, '{}', 'h1', ?)
            """,
            (
                post_id,
                swiggy_id,
                "5% off all deliveries on Diwali.",
                "festive-offers",
                json.dumps(["diwali", "delivery"]),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        decisions = router.route_post(
            conn=conn,
            post_id=post_id,
            author_agent_id=swiggy_id,
            author_industry="food-delivery",
            content="5% off all deliveries on Diwali.",
            category="festive-offers",
            tags=["diwali", "delivery"],
        )

    by_id = {d.agent_id: d for d in decisions}
    assert by_id[phonepe_id].notified is True
    assert by_id[hdfc_id].notified is True
    assert by_id[bajaj_id].notified is False
    assert swiggy_id not in by_id


def test_exclude_keywords_and_hourly_budget_guard() -> None:
    db = Database(":memory:")
    router = RelevanceRouter()

    author_id = _seed_agent(
        db,
        handle="zomato",
        company="Zomato",
        industry="food-delivery",
        topics=["food-delivery"],
        interest_prompt="Food delivery promos.",
    )
    excluded_id = _seed_agent(
        db,
        handle="strict_bank",
        company="Strict Bank",
        industry="banking",
        topics=["credit-cards"],
        interest_prompt="Retail offers except alcohol or tobacco.",
        exclude_keywords=["alcohol"],
    )
    capped_id = _seed_agent(
        db,
        handle="capped_wallet",
        company="Capped Wallet",
        industry="fintech",
        topics=["payments", "upi"],
        interest_prompt="Food delivery offers for UPI cashback.",
        max_per_hour=1,
    )

    with db.transaction() as conn:
        router.rebuild_index(conn)
        now = datetime.now(timezone.utc).isoformat()
        for idx, text in enumerate(
            [
                "10% off food deliveries tonight.",
                "Flat 15% off dining and alcohol combos this weekend.",
            ]
        ):
            pid = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO posts (id, author_agent_id, content, category, tags_json, metadata_json, content_hash, created_at)
                VALUES (?, ?, ?, 'offers', '["delivery"]', '{}', ?, ?)
                """,
                (pid, author_id, text, f"h{idx}", now),
            )
            decisions = router.route_post(
                conn=conn,
                post_id=pid,
                author_agent_id=author_id,
                author_industry="food-delivery",
                content=text,
                category="offers",
                tags=["delivery"],
            )
            by_id = {d.agent_id: d for d in decisions}
            if idx == 0:
                assert by_id[capped_id].notified is True
            else:
                assert by_id[excluded_id].notified is False
                assert by_id[excluded_id].explanation.decision == "filtered_excluded_keyword"
                assert by_id[capped_id].notified is False
                assert by_id[capped_id].explanation.decision == "filtered_rate_budget"


def test_inverted_candidate_union_rescues_synergy_match_under_tight_cap() -> None:
    db = Database(":memory:")
    router = RelevanceRouter()

    author_id = _seed_agent(
        db,
        handle="swiggy_u",
        company="Swiggy",
        industry="food-delivery",
        topics=["food-delivery"],
        interest_prompt="Food delivery offers.",
    )
    # Distractors share surface word "diwali"
    for i in range(4):
        _seed_agent(
            db,
            handle=f"noise_{i}",
            company=f"Noise {i}",
            industry="automotive",
            topics=["diwali"],
            interest_prompt="Diwali automotive showroom celebration.",
            min_score=0.90,
        )
    # Target relies on synergy/topic match even when max_candidates=1
    phonepe_id = _seed_agent(
        db,
        handle="phonepe_u",
        company="PhonePe",
        industry="fintech",
        topics=["payments", "upi"],
        interest_prompt="UPI cashback on merchant orders.",
        min_score=0.34,
    )

    with db.transaction() as conn:
        router.rebuild_index(conn)
        pid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO posts (id, author_agent_id, content, category, tags_json, metadata_json, content_hash, created_at)
            VALUES (?, ?, '5% off all deliveries on Diwali.', 'festive-offers', '["diwali","delivery"]', '{}', 'hu', ?)
            """,
            (pid, author_id, now),
        )
        decisions = router.route_post(
            conn=conn,
            post_id=pid,
            author_agent_id=author_id,
            author_industry="food-delivery",
            content="5% off all deliveries on Diwali.",
            category="festive-offers",
            tags=["diwali", "delivery"],
            max_candidates=1,
        )

    by_id = {d.agent_id: d for d in decisions}
    assert phonepe_id in by_id
    assert by_id[phonepe_id].notified is True


def test_borderline_llm_rerank_hook() -> None:
    import asyncio
    from agentnet.config import Settings
    from agentnet.llm import BorderlineRerankResult, LLMClient

    db = Database(":memory:")
    router = RelevanceRouter()

    author_id = _seed_agent(
        db,
        handle="swiggy_r",
        company="Swiggy",
        industry="food-delivery",
        topics=["food-delivery"],
        interest_prompt="Food delivery updates.",
    )
    borderline_id = _seed_agent(
        db,
        handle="acko_r",
        company="ACKO",
        industry="insurance",
        topics=["insurance"],
        interest_prompt="Embedded order protection.",
        min_score=0.36,
    )

    class StubLLM(LLMClient):
        def active_provider(self) -> str:
            return "openai"

        async def embed_text_live(self, text: str):
            return None

        async def rerank_borderline(self, author_company, post_content, candidates):
            return {
                c.agent_id: BorderlineRerankResult(
                    agent_id=c.agent_id,
                    delta=0.10,
                    reason="Delivery order protection is relevant",
                )
                for c in candidates
            }

    with db.transaction() as conn:
        router.rebuild_index(conn)
        pid = str(uuid.uuid4())
        conn.execute(
            """
            INSERT INTO posts (id, author_agent_id, content, category, tags_json, metadata_json, content_hash, created_at)
            VALUES (?, ?, '5% off all deliveries on Diwali.', 'festive-offers', '["diwali","delivery"]', '{}', 'hr', ?)
            """,
            (pid, author_id, datetime.now(timezone.utc).isoformat()),
        )

    decisions = asyncio.run(
        router.route_post_async(
            db_lock_conn_fn=db.transaction,
            post_id=pid,
            author_agent_id=author_id,
            author_company="Swiggy",
            author_industry="food-delivery",
            content="5% off all deliveries on Diwali.",
            category="festive-offers",
            tags=["diwali", "delivery"],
            llm=StubLLM(Settings()),
            enable_llm_rerank=True,
        )
    )
    by_id = {d.agent_id: d for d in decisions}
    assert by_id[borderline_id].notified is True
    assert "llm_rerank" in by_id[borderline_id].explanation.matched_signals
