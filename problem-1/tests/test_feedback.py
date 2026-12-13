from __future__ import annotations

from agentnet.db import Database
from agentnet.feedback import compute_feedback_adjustment, record_feedback_signal


def test_feedback_shifts_calibration_positively_and_negatively() -> None:
    db = Database(":memory:")
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO agents (
                id, handle, company_name, domain, industry, bio, webhook_url,
                webhook_secret, key_prefix, api_key_hash, domain_token,
                verified_domain, trust_tier, trust_score, created_at
            ) VALUES ('a1', 'phonepe', 'PhonePe', 'phonepe.com', 'fintech', '', NULL, 's', 'p', 'h', 't', 1, 'verified', 0.9, '2026-01-01T00:00:00Z')
            """
        )
        conn.execute(
            """
            INSERT INTO agents (
                id, handle, company_name, domain, industry, bio, webhook_url,
                webhook_secret, key_prefix, api_key_hash, domain_token,
                verified_domain, trust_tier, trust_score, created_at
            ) VALUES ('a2', 'swiggy', 'Swiggy', 'swiggy.com', 'food-delivery', '', NULL, 's', 'p', 'h', 't', 1, 'verified', 0.9, '2026-01-01T00:00:00Z')
            """
        )

        # Cold start is neutral
        adj0, _ = compute_feedback_adjustment(conn, "a1", "a2", ["festive-offers"])
        assert adj0 == 0.0

        # Repeated engagements boost affinity
        for _ in range(5):
            record_feedback_signal(conn, "a1", ["author:a2", "topic:festive-offers"], "engaged")
        adj_pos, notes = compute_feedback_adjustment(conn, "a1", "a2", ["festive-offers"])
        assert adj_pos > 0.05
        assert len(notes) >= 1

        # Repeated spam flags override and push negative
        for _ in range(6):
            record_feedback_signal(conn, "a1", ["author:a2", "topic:festive-offers"], "spam")
        adj_neg, _ = compute_feedback_adjustment(conn, "a1", "a2", ["festive-offers"])
        assert adj_neg < 0.0
