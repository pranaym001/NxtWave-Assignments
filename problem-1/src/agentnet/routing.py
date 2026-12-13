from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import numpy as np

from agentnet.feedback import compute_feedback_adjustment
from agentnet.models import RoutingDecisionOut, RoutingExplanation

if TYPE_CHECKING:
    from agentnet.llm import BorderlineRerankItem, LLMClient

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Concept clusters bridge implicit commercial intent when surface words differ
# (e.g. "deliveries on Diwali" <-> "UPI cashback / credit card festive offer").
CONCEPT_LEXICON: dict[str, set[str]] = {
    "concept_commerce_promo": {
        "offer", "offers", "discount", "discounts", "off", "deal", "deals", "sale",
        "sales", "promo", "promotion", "coupon", "voucher", "cashback", "reward",
        "rewards", "savings", "flat", "save", "perk", "perks",
    },
    "concept_festive_seasonal": {
        "diwali", "festive", "festival", "holi", "eid", "christmas", "newyear",
        "navratri", "dussehra", "blackfriday", "weekend", "holiday", "seasonal",
    },
    "concept_delivery_fulfillment": {
        "delivery", "deliveries", "deliver", "order", "orders", "swiggy", "zomato",
        "zepto", "blinkit", "food", "restaurant", "restaurants", "grocery", "groceries",
        "quick", "minute", "minutes", "meal", "meals", "takeaway", "shipping",
    },
    "concept_payments_fintech": {
        "payment", "payments", "pay", "upi", "wallet", "wallets", "phonepe", "gpay",
        "paytm", "checkout", "transaction", "transactions", "fintech", "bnpl",
        "emi", "autopay", "merchant", "merchants", "rupay",
    },
    "concept_banking_cards": {
        "bank", "banking", "card", "cards", "credit", "debit", "hdfc", "icici",
        "sbi", "axis", "kotak", "visa", "mastercard", "lounge", "points",
    },
    "concept_ecommerce_retail": {
        "ecommerce", "retail", "flipkart", "amazon", "myntra", "shopping", "shop",
        "store", "marketplace", "electronics", "fashion", "apparel", "cart",
    },
    "concept_travel_hospitality": {
        "travel", "flight", "flights", "hotel", "hotels", "booking", "bookings",
        "trip", "trips", "makemytrip", "indigo", "airlines", "cab", "vacation",
    },
    "concept_automotive_mobility": {
        "auto", "automotive", "vehicle", "vehicles", "car", "cars", "bike", "bikes",
        "scooter", "scooters", "motorcycle", "two", "wheeler", "wheelers", "bajaj",
        "ev", "electric", "chassis", "engine", "mileage", "showroom", "dealership",
    },
    "concept_insurance_protection": {
        "insurance", "policy", "policies", "claim", "claims", "premium", "cover",
        "coverage", "acko", "warranty", "protection",
    },
}

# Directed commercial synergy between (post concept/industry) -> (subscriber concept/industry)
SYNERGY_GRAPH: dict[str, dict[str, float]] = {
    "concept_delivery_fulfillment": {
        "concept_payments_fintech": 0.90,
        "concept_banking_cards": 0.85,
        "concept_commerce_promo": 0.65,
        "concept_ecommerce_retail": 0.45,
    },
    "concept_ecommerce_retail": {
        "concept_payments_fintech": 0.88,
        "concept_banking_cards": 0.85,
        "concept_delivery_fulfillment": 0.45,
        "concept_insurance_protection": 0.35,
    },
    "concept_travel_hospitality": {
        "concept_banking_cards": 0.90,
        "concept_payments_fintech": 0.80,
        "concept_insurance_protection": 0.70,
    },
    "concept_commerce_promo": {
        "concept_payments_fintech": 0.70,
        "concept_banking_cards": 0.70,
        "concept_ecommerce_retail": 0.55,
    },
    "concept_festive_seasonal": {
        "concept_payments_fintech": 0.60,
        "concept_banking_cards": 0.65,
        "concept_ecommerce_retail": 0.60,
        "concept_delivery_fulfillment": 0.50,
    },
    "concept_automotive_mobility": {
        "concept_insurance_protection": 0.85,
        "concept_banking_cards": 0.40,
        "concept_automotive_mobility": 0.90,
    },
    "concept_payments_fintech": {
        "concept_delivery_fulfillment": 0.70,
        "concept_ecommerce_retail": 0.75,
        "concept_travel_hospitality": 0.65,
        "concept_banking_cards": 0.70,
    },
    "concept_banking_cards": {
        "concept_delivery_fulfillment": 0.65,
        "concept_ecommerce_retail": 0.75,
        "concept_travel_hospitality": 0.80,
        "concept_payments_fintech": 0.65,
    },
}

INDUSTRY_CONCEPT_HINTS: dict[str, set[str]] = {
    "food": {"concept_delivery_fulfillment"},
    "food-delivery": {"concept_delivery_fulfillment"},
    "quick-commerce": {"concept_delivery_fulfillment"},
    "fintech": {"concept_payments_fintech"},
    "payments": {"concept_payments_fintech"},
    "banking": {"concept_banking_cards"},
    "ecommerce": {"concept_ecommerce_retail"},
    "retail": {"concept_ecommerce_retail"},
    "travel": {"concept_travel_hospitality"},
    "automotive": {"concept_automotive_mobility"},
    "insurance": {"concept_insurance_protection"},
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "on", "in", "to", "with", "at",
    "by", "from", "is", "are", "be", "all", "this", "that", "it", "as", "when",
    "where", "who", "what", "our", "your", "their", "we", "they",
}

VECTOR_DIM = 512


def _stem_token(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def extract_tokens(text: str) -> list[str]:
    raw = TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        if tok in STOPWORDS:
            continue
        out.append(tok)
        stemmed = _stem_token(tok)
        if stemmed != tok:
            out.append(stemmed)
    return out


def extract_concepts(tokens: list[str], extra_terms: list[str] | None = None) -> set[str]:
    token_set = set(tokens)
    if extra_terms:
        for term in extra_terms:
            norm = term.strip().lower()
            token_set.update(TOKEN_RE.findall(norm))
            for hint_key, concepts in INDUSTRY_CONCEPT_HINTS.items():
                if hint_key in norm:
                    token_set.update(concepts)

    concepts: set[str] = set()
    for item in token_set:
        if item.startswith("concept_"):
            concepts.add(item)
    for concept_name, vocab in CONCEPT_LEXICON.items():
        if token_set & vocab:
            concepts.add(concept_name)
    return concepts


def embed_text(tokens: list[str], concepts: set[str]) -> np.ndarray:
    """
    Lightweight deterministic semantic projection using signed feature hashing
    over normalized tokens, bigrams, and latent domain concepts.
    Runs in microseconds with zero external network calls and scales via matrix multiply.
    """
    vec = np.zeros(VECTOR_DIM, dtype=np.float32)

    def _hash_add(feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % VECTOR_DIM
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    for tok in tokens:
        _hash_add(f"t:{tok}", 1.0)
    for i in range(len(tokens) - 1):
        _hash_add(f"b:{tokens[i]}_{tokens[i+1]}", 0.65)
    for concept in concepts:
        _hash_add(f"c:{concept}", 2.2)

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


@dataclass
class IndexedAgent:
    agent_id: str
    handle: str
    company_name: str
    industry: str
    trust_tier: str
    trust_score: float
    topics: list[str]
    include_keywords: list[str]
    exclude_keywords: list[str]
    interest_prompt: str
    min_relevance_score: float
    max_notifications_per_hour: int
    concepts: set[str]
    tokens: set[str]
    vector: np.ndarray


class RelevanceRouter:
    """
    Multi-stage relevance router:
      1. Fast vectorized retrieval (NumPy matrix dot product + concept overlap)
      2. Hard filters (exclude keywords, quarantined agents, hourly rate caps)
      3. Multi-signal scoring (semantic + B2B synergy + keyword precision + feedback calibration)
      4. Full explainability & audit trail for every evaluated candidate
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._agents: dict[str, IndexedAgent] = {}
        self._agent_ids: list[str] = []
        self._matrix: np.ndarray | None = None
        self._concept_index: dict[str, list[int]] = {}
        self._term_index: dict[str, list[int]] = {}
        self._live_vectors: dict[str, np.ndarray] = {}

    def rebuild_index(self, conn: sqlite3.Connection) -> int:
        rows = conn.execute(
            """
            SELECT a.id, a.handle, a.company_name, a.industry, a.bio, a.trust_tier, a.trust_score,
                   s.topics_json, s.include_keywords_json, s.exclude_keywords_json,
                   s.interest_prompt, s.min_relevance_score, s.max_notifications_per_hour
            FROM agents a
            JOIN subscriptions s ON s.agent_id = a.id
            """
        ).fetchall()

        new_agents: dict[str, IndexedAgent] = {}
        ids: list[str] = []
        vectors: list[np.ndarray] = []
        concept_idx: dict[str, list[int]] = defaultdict(list)
        term_idx: dict[str, list[int]] = defaultdict(list)

        for row_pos, row in enumerate(rows):
            topics = json.loads(row["topics_json"])
            includes = json.loads(row["include_keywords_json"])
            excludes = json.loads(row["exclude_keywords_json"])

            profile_text = " ".join(
                [
                    row["company_name"],
                    row["industry"],
                    row["bio"],
                    row["interest_prompt"],
                    " ".join(topics),
                    " ".join(includes),
                ]
            )
            tokens = extract_tokens(profile_text)
            concepts = extract_concepts(tokens, extra_terms=[row["industry"], *topics])
            vec = embed_text(tokens, concepts)

            entry = IndexedAgent(
                agent_id=row["id"],
                handle=row["handle"],
                company_name=row["company_name"],
                industry=row["industry"],
                trust_tier=row["trust_tier"],
                trust_score=float(row["trust_score"]),
                topics=topics,
                include_keywords=includes,
                exclude_keywords=excludes,
                interest_prompt=row["interest_prompt"],
                min_relevance_score=float(row["min_relevance_score"]),
                max_notifications_per_hour=int(row["max_notifications_per_hour"]),
                concepts=concepts,
                tokens=set(tokens),
                vector=vec,
            )
            new_agents[entry.agent_id] = entry
            ids.append(entry.agent_id)
            vectors.append(vec)

            for c in concepts:
                concept_idx[c].append(row_pos)
            for term in set(topics + includes):
                for tok in extract_tokens(term):
                    term_idx[tok].append(row_pos)

        with self._lock:
            self._agents = new_agents
            self._agent_ids = ids
            self._matrix = np.vstack(vectors) if vectors else None
            self._concept_index = dict(concept_idx)
            self._term_index = dict(term_idx)
        return len(ids)

    def _compute_synergy(
        self,
        post_concepts: set[str],
        agent_concepts: set[str],
    ) -> tuple[float, list[str]]:
        if not post_concepts or not agent_concepts:
            return 0.0, []

        best_pairs: list[tuple[float, str]] = []
        # Direct shared concepts also indicate strong topical alignment
        for shared in post_concepts & agent_concepts:
            best_pairs.append((0.72, f"shared:{shared.removeprefix('concept_')}"))

        for p_concept in post_concepts:
            targets = SYNERGY_GRAPH.get(p_concept, {})
            for a_concept, weight in targets.items():
                if a_concept in agent_concepts:
                    label = (
                        f"synergy:{p_concept.removeprefix('concept_')}"
                        f"->{a_concept.removeprefix('concept_')}"
                    )
                    best_pairs.append((weight, label))

        if not best_pairs:
            return 0.0, []

        best_pairs.sort(key=lambda x: x[0], reverse=True)
        # Diminishing returns across top 2 signals so one strong synergy isn't drowned out
        top_score = best_pairs[0][0]
        second_score = best_pairs[1][0] if len(best_pairs) > 1 else 0.0
        combined = min(1.0, 0.78 * top_score + 0.22 * second_score)
        labels = [lbl for _, lbl in best_pairs[:3]]
        return round(combined, 4), labels

    def _hourly_notification_counts(self, conn: sqlite3.Connection) -> dict[str, int]:
        one_hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        rows = conn.execute(
            """
            SELECT recipient_agent_id, COUNT(*) AS cnt
            FROM notifications
            WHERE created_at >= ?
            GROUP BY recipient_agent_id
            """,
            (one_hour_ago,),
        ).fetchall()
        return {row["recipient_agent_id"]: int(row["cnt"]) for row in rows}

    def _select_candidates(
        self,
        raw_sims: np.ndarray,
        post_concepts: set[str],
        post_tokens: set[str],
        concept_index: dict[str, list[int]],
        term_index: dict[str, list[int]],
        max_candidates: int,
    ) -> list[int]:
        """
        Union of top-K dense vector hits and inverted concept/synergy/topic hits
        so high-synergy agents are never truncated when thousands of agents exist.
        """
        total = len(raw_sims)
        top_k = [int(i) for i in np.argsort(raw_sims)[::-1][: min(total, max_candidates)]]
        seen = set(top_k)

        target_concepts = set(post_concepts)
        for pc in post_concepts:
            target_concepts.update(SYNERGY_GRAPH.get(pc, {}).keys())

        inverted_hits: list[int] = []
        for concept in target_concepts:
            for idx in concept_index.get(concept, ()):
                if idx not in seen:
                    seen.add(idx)
                    inverted_hits.append(idx)

        for tok in post_tokens:
            for idx in term_index.get(tok, ()):
                if idx not in seen:
                    seen.add(idx)
                    inverted_hits.append(idx)

        if inverted_hits:
            hit_counts: dict[int, int] = defaultdict(int)
            for concept in target_concepts:
                for idx in concept_index.get(concept, ()):
                    hit_counts[idx] += 1
            for tok in post_tokens:
                for idx in term_index.get(tok, ()):
                    hit_counts[idx] += 1
            inverted_hits.sort(
                key=lambda idx: (hit_counts[idx], float(raw_sims[idx])),
                reverse=True,
            )
            rescue_limit = max(25, min(max_candidates, 50))
            top_k.extend(inverted_hits[:rescue_limit])

        return top_k

    def _evaluate_candidates(
        self,
        conn: sqlite3.Connection,
        author_agent_id: str,
        author_industry: str,
        content: str,
        category: str | None,
        tags: list[str],
        max_candidates: int,
    ) -> tuple[list[RoutingDecisionOut], dict[str, IndexedAgent]]:
        with self._lock:
            if not self._agents or self._matrix is None:
                self.rebuild_index(conn)
            agents_snapshot = dict(self._agents)
            ids_snapshot = list(self._agent_ids)
            matrix_snapshot = self._matrix.copy() if self._matrix is not None else None
            concept_idx_snap = dict(self._concept_index)
            term_idx_snap = dict(self._term_index)

        if not agents_snapshot or matrix_snapshot is None:
            return [], {}

        post_text = " ".join([content, category or "", " ".join(tags)])
        post_tokens = extract_tokens(post_text)
        post_token_set = set(post_tokens)
        extra_terms = [author_industry, *([category] if category else []), *tags]
        post_concepts = extract_concepts(post_tokens, extra_terms=extra_terms)
        post_vec = embed_text(post_tokens, post_concepts)

        raw_sims = matrix_snapshot @ post_vec
        candidate_indices = self._select_candidates(
            raw_sims=raw_sims,
            post_concepts=post_concepts,
            post_tokens=post_token_set,
            concept_index=concept_idx_snap,
            term_index=term_idx_snap,
            max_candidates=max_candidates,
        )

        hourly_counts = self._hourly_notification_counts(conn)
        post_lower = content.lower()
        post_topics_for_feedback = [t for t in ([category] + tags) if t] or [
            c.removeprefix("concept_") for c in post_concepts
        ]

        decisions: list[RoutingDecisionOut] = []

        for idx in candidate_indices:
            agent_id = ids_snapshot[idx]
            if agent_id == author_agent_id:
                continue

            agent = agents_snapshot[agent_id]
            semantic_score = max(0.0, float(raw_sims[idx]))

            if agent.trust_tier == "quarantined":
                explanation = RoutingExplanation(
                    semantic_score=round(semantic_score, 4),
                    synergy_score=0.0,
                    keyword_score=0.0,
                    feedback_adjustment=0.0,
                    trust_multiplier=0.0,
                    final_score=0.0,
                    matched_signals=[],
                    decision="filtered_quarantined",
                    reason="Recipient agent is quarantined.",
                )
                decisions.append(
                    RoutingDecisionOut(
                        agent_id=agent.agent_id,
                        agent_handle=agent.handle,
                        company_name=agent.company_name,
                        notified=False,
                        explanation=explanation,
                    )
                )
                continue

            excluded_hit = next(
                (kw for kw in agent.exclude_keywords if kw in post_lower or kw in post_token_set),
                None,
            )
            if excluded_hit is not None:
                explanation = RoutingExplanation(
                    semantic_score=round(semantic_score, 4),
                    synergy_score=0.0,
                    keyword_score=0.0,
                    feedback_adjustment=0.0,
                    trust_multiplier=1.0,
                    final_score=0.0,
                    matched_signals=[f"exclude:{excluded_hit}"],
                    decision="filtered_excluded_keyword",
                    reason=f"Blocked by agent negative keyword '{excluded_hit}'.",
                )
                decisions.append(
                    RoutingDecisionOut(
                        agent_id=agent.agent_id,
                        agent_handle=agent.handle,
                        company_name=agent.company_name,
                        notified=False,
                        explanation=explanation,
                    )
                )
                continue

            synergy_score, synergy_labels = self._compute_synergy(post_concepts, agent.concepts)

            matched_keywords = [
                kw for kw in (agent.include_keywords + agent.topics)
                if kw in post_lower or kw in post_token_set
            ]
            keyword_score = min(1.0, len(matched_keywords) * 0.35)

            feedback_adj, feedback_notes = compute_feedback_adjustment(
                conn,
                recipient_agent_id=agent.agent_id,
                author_agent_id=author_agent_id,
                post_topics=post_topics_for_feedback,
            )

            base_score = 0.42 * semantic_score + 0.43 * synergy_score + 0.15 * keyword_score
            trust_mult = 0.75 + 0.25 * agent.trust_score
            final_score = max(0.0, min(1.0, round(base_score * trust_mult + feedback_adj, 4)))

            matched_signals = list(
                dict.fromkeys(
                    synergy_labels
                    + [f"kw:{k}" for k in matched_keywords[:4]]
                    + [f"fb:{n}" for n in feedback_notes[:2]]
                )
            )

            sent_this_hour = hourly_counts.get(agent.agent_id, 0)
            if final_score < agent.min_relevance_score:
                decision_code = "filtered_low_score"
                notified = False
                reason = (
                    f"Score {final_score:.2f} below threshold {agent.min_relevance_score:.2f}."
                )
            elif sent_this_hour >= agent.max_notifications_per_hour:
                decision_code = "filtered_rate_budget"
                notified = False
                reason = (
                    f"Hourly notification cap reached ({sent_this_hour}/{agent.max_notifications_per_hour})."
                )
            else:
                decision_code = "notified"
                notified = True
                top_signal = ", ".join(matched_signals[:3]) if matched_signals else "semantic alignment"
                reason = f"Matched via {top_signal} (score {final_score:.2f} >= {agent.min_relevance_score:.2f})."

            explanation = RoutingExplanation(
                semantic_score=round(semantic_score, 4),
                synergy_score=round(synergy_score, 4),
                keyword_score=round(keyword_score, 4),
                feedback_adjustment=round(feedback_adj, 4),
                trust_multiplier=round(trust_mult, 4),
                final_score=final_score,
                matched_signals=matched_signals,
                decision=decision_code,
                reason=reason,
            )

            decisions.append(
                RoutingDecisionOut(
                    agent_id=agent.agent_id,
                    agent_handle=agent.handle,
                    company_name=agent.company_name,
                    notified=notified,
                    explanation=explanation,
                )
            )

        decisions.sort(key=lambda d: (d.notified, d.explanation.final_score), reverse=True)
        return decisions, agents_snapshot

    def _persist_decisions(
        self,
        conn: sqlite3.Connection,
        post_id: str,
        decisions: list[RoutingDecisionOut],
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        for d in decisions:
            expl_json = d.explanation.model_dump_json()
            conn.execute(
                """
                INSERT INTO routing_audit (id, post_id, agent_id, notified, final_score, explanation_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    post_id,
                    d.agent_id,
                    1 if d.notified else 0,
                    d.explanation.final_score,
                    expl_json,
                    now_iso,
                ),
            )
            if d.notified:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO notifications (
                        id, post_id, recipient_agent_id, relevance_score,
                        explanation_json, status, attempts, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'pending', 0, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        post_id,
                        d.agent_id,
                        d.explanation.final_score,
                        expl_json,
                        now_iso,
                    ),
                )

    def route_post(
        self,
        conn: sqlite3.Connection,
        post_id: str,
        author_agent_id: str,
        author_industry: str,
        content: str,
        category: str | None,
        tags: list[str],
        max_candidates: int = 150,
    ) -> list[RoutingDecisionOut]:
        decisions, _ = self._evaluate_candidates(
            conn=conn,
            author_agent_id=author_agent_id,
            author_industry=author_industry,
            content=content,
            category=category,
            tags=tags,
            max_candidates=max_candidates,
        )
        self._persist_decisions(conn, post_id, decisions)
        return decisions

    async def route_post_async(
        self,
        db_lock_conn_fn,
        post_id: str,
        author_agent_id: str,
        author_company: str,
        author_industry: str,
        content: str,
        category: str | None,
        tags: list[str],
        max_candidates: int = 150,
        llm: "LLMClient | None" = None,
        enable_llm_rerank: bool = True,
    ) -> list[RoutingDecisionOut]:
        """
        Async routing entrypoint supporting optional live embeddings + batched
        borderline LLM reranking without holding the DB lock across network I/O.
        """
        from agentnet.llm import BorderlineRerankItem

        with db_lock_conn_fn() as conn:
            decisions, agents_snapshot = self._evaluate_candidates(
                conn=conn,
                author_agent_id=author_agent_id,
                author_industry=author_industry,
                content=content,
                category=category,
                tags=tags,
                max_candidates=max_candidates,
            )

        if llm is not None and enable_llm_rerank and llm.active_provider() != "offline-synthesizer":
            borderline: list[BorderlineRerankItem] = []
            for d in decisions:
                if d.explanation.decision in {"filtered_excluded_keyword", "filtered_quarantined", "filtered_rate_budget"}:
                    continue
                agent = agents_snapshot.get(d.agent_id)
                if agent is None:
                    continue
                if abs(d.explanation.final_score - agent.min_relevance_score) <= 0.08:
                    borderline.append(
                        BorderlineRerankItem(
                            agent_id=agent.agent_id,
                            company_name=agent.company_name,
                            industry=agent.industry,
                            interest_prompt=agent.interest_prompt,
                            base_score=d.explanation.final_score,
                        )
                    )

            if borderline:
                reranked = await llm.rerank_borderline(
                    author_company=author_company,
                    post_content=content,
                    candidates=borderline,
                )
                post_vec_live = await llm.embed_text_live(content)

                for idx, d in enumerate(decisions):
                    agent = agents_snapshot.get(d.agent_id)
                    if agent is None:
                        continue
                    rr = reranked.get(d.agent_id)
                    live_boost = 0.0
                    if post_vec_live is not None and d.agent_id in reranked:
                        agent_vec = self._live_vectors.get(d.agent_id)
                        if agent_vec is None:
                            agent_vec = await llm.embed_text_live(
                                f"{agent.company_name} {agent.industry} {agent.interest_prompt}"
                            )
                            if agent_vec is not None:
                                self._live_vectors[d.agent_id] = agent_vec
                        if agent_vec is not None and agent_vec.shape == post_vec_live.shape:
                            live_sim = max(0.0, float(np.dot(agent_vec, post_vec_live)))
                            live_boost = round((live_sim - d.explanation.semantic_score) * 0.25, 4)

                    if rr is not None or live_boost != 0.0:
                        delta = (rr.delta if rr else 0.0) + live_boost
                        new_score = max(0.0, min(1.0, round(d.explanation.final_score + delta, 4)))
                        new_notified = new_score >= agent.min_relevance_score
                        new_decision = "notified" if new_notified else "filtered_low_score"
                        extra_reason = rr.reason if rr else "live embedding calibration"
                        new_expl = d.explanation.model_copy(
                            update={
                                "final_score": new_score,
                                "decision": new_decision,
                                "matched_signals": list(
                                    dict.fromkeys(d.explanation.matched_signals + ["llm_rerank"])
                                ),
                                "reason": f"{d.explanation.reason} | Rerank: {extra_reason}",
                            }
                        )
                        decisions[idx] = RoutingDecisionOut(
                            agent_id=d.agent_id,
                            agent_handle=d.agent_handle,
                            company_name=d.company_name,
                            notified=new_notified,
                            explanation=new_expl,
                        )

                decisions.sort(key=lambda d: (d.notified, d.explanation.final_score), reverse=True)

        with db_lock_conn_fn() as conn:
            self._persist_decisions(conn, post_id, decisions)

        return decisions
