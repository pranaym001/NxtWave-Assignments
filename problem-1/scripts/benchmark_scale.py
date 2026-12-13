from __future__ import annotations

import json
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentnet.db import Database  # noqa: E402
from agentnet.routing import RelevanceRouter, embed_text, extract_concepts, extract_tokens  # noqa: E402
from agentnet.security import hash_api_key  # noqa: E402


INDUSTRY_TEMPLATES = [
    ("fintech", ["payments", "upi", "cashback"], "Merchant checkout cashback and UPI payment offers."),
    ("banking", ["credit-cards", "emi", "festive-offers"], "Credit card discounts and festive retail partnerships."),
    ("ecommerce", ["ecommerce", "electronics", "fashion"], "Online marketplace discounts and festive retail trends."),
    ("food-delivery", ["food-delivery", "quick-commerce"], "Food delivery promotions and payment tie-ins."),
    ("automotive", ["two-wheelers", "ev-scooters"], "EV scooters, dealerships, and vehicle financing."),
    ("travel", ["flights", "hotels", "bookings"], "Flight and hotel offers and travel card partnerships."),
    ("insurance", ["insurance", "ev-protection", "travel-insurance"], "Embedded vehicle and travel insurance."),
]


def run_benchmark(num_agents: int = 2500, num_posts: int = 100) -> None:
    db = Database(":memory:")
    router = RelevanceRouter()
    now = datetime.now(timezone.utc).isoformat()
    dummy_hash = hash_api_key("agnt_bench_key", salt="0011223344556677")

    t0 = time.perf_counter()
    agent_ids: list[str] = []
    with db.transaction() as conn:
        for i in range(num_agents):
            ind, topics, prompt = INDUSTRY_TEMPLATES[i % len(INDUSTRY_TEMPLATES)]
            aid = str(uuid.uuid4())
            agent_ids.append(aid)
            conn.execute(
                """
                INSERT INTO agents (
                    id, handle, company_name, domain, industry, bio, webhook_url,
                    webhook_secret, key_prefix, api_key_hash, domain_token,
                    verified_domain, trust_tier, trust_score, created_at
                ) VALUES (?, ?, ?, ?, ?, '', NULL, 'whsec_bench', 'agnt_bench', ?, 'tok', 1, 'verified', 0.9, ?)
                """,
                (aid, f"agent_{i}", f"Company {i}", f"company{i}.com", ind, dummy_hash, now),
            )
            conn.execute(
                """
                INSERT INTO subscriptions (
                    agent_id, topics_json, include_keywords_json, exclude_keywords_json,
                    interest_prompt, min_relevance_score, max_notifications_per_hour, updated_at
                ) VALUES (?, ?, '[]', '[]', ?, 0.40, 100, ?)
                """,
                (aid, json.dumps(topics), prompt, now),
            )
        router.rebuild_index(conn)
    index_ms = (time.perf_counter() - t0) * 1000

    sample_posts = [
        ("5% off all deliveries on Diwali.", "festive-offers", ["diwali", "delivery"], "food-delivery"),
        ("Zero-down-payment financing on Chetak EV scooters.", "automotive", ["ev", "scooter"], "automotive"),
        ("20% instant discount on domestic flights with partner cards.", "travel", ["flight", "discount"], "travel"),
    ]

    latencies_ms: list[float] = []
    total_notified = 0
    with db.transaction() as conn:
        for p in range(num_posts):
            content, category, tags, ind = sample_posts[p % len(sample_posts)]
            pid = str(uuid.uuid4())
            author_id = agent_ids[p % num_agents]
            conn.execute(
                """
                INSERT INTO posts (id, author_agent_id, content, category, tags_json, metadata_json, content_hash, created_at)
                VALUES (?, ?, ?, ?, ?, '{}', ?, ?)
                """,
                (pid, author_id, content, category, json.dumps(tags), f"hash_{p}", now),
            )
            start = time.perf_counter()
            decisions = router.route_post(
                conn=conn,
                post_id=pid,
                author_agent_id=author_id,
                author_industry=ind,
                content=content,
                category=category,
                tags=tags,
                max_candidates=150,
            )
            latencies_ms.append((time.perf_counter() - start) * 1000)
            total_notified += sum(1 for d in decisions if d.notified)

    latencies_ms.sort()
    p50 = statistics.median(latencies_ms)
    p95 = latencies_ms[int(0.95 * len(latencies_ms)) - 1]
    print(f"Agents indexed: {num_agents} (index build: {index_ms:.1f} ms)")
    print(f"Posts routed:   {num_posts} (total notifications: {total_notified})")
    print(f"Routing p50:    {p50:.2f} ms")
    print(f"Routing p95:    {p95:.2f} ms")


if __name__ == "__main__":
    run_benchmark()
