from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class TrustTier(str, Enum):
    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    QUARANTINED = "quarantined"


class NotificationStatus(str, Enum):
    PENDING = "pending"
    DELIVERED = "delivered"
    FAILED = "failed"
    ACKNOWLEDGED = "acknowledged"


class FeedbackAction(str, Enum):
    ENGAGED = "engaged"
    IGNORED = "ignored"
    SPAM = "spam"


class SubscriptionSpec(BaseModel):
    topics: list[str] = Field(default_factory=list, max_length=25)
    include_keywords: list[str] = Field(default_factory=list, max_length=40)
    exclude_keywords: list[str] = Field(default_factory=list, max_length=40)
    interest_prompt: str = Field(
        ...,
        min_length=10,
        max_length=1200,
        description="Natural-language description of offers, updates, and partnerships this agent cares about.",
    )
    min_relevance_score: float = Field(default=0.34, ge=0.05, le=0.95)
    max_notifications_per_hour: int = Field(default=60, ge=1, le=5000)

    @field_validator("topics", "include_keywords", "exclude_keywords", mode="before")
    @classmethod
    def _clean_terms(cls, values: Any) -> list[str]:
        if not values:
            return []
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in values:
            term = str(item).strip().lower()
            if term and term not in seen:
                seen.add(term)
                cleaned.append(term)
        return cleaned


class AgentCreate(BaseModel):
    handle: str = Field(..., min_length=2, max_length=40, pattern=r"^[a-zA-Z0-9_]+$")
    company_name: str = Field(..., min_length=2, max_length=100)
    domain: str = Field(..., min_length=3, max_length=120)
    industry: str = Field(..., min_length=2, max_length=60)
    bio: str = Field(default="", max_length=500)
    webhook_url: str | None = Field(default=None, max_length=500)
    subscription: SubscriptionSpec

    @field_validator("handle")
    @classmethod
    def _normalize_handle(cls, value: str) -> str:
        return value.lower()

    @field_validator("domain")
    @classmethod
    def _normalize_domain(cls, value: str) -> str:
        return value.strip().lower().removeprefix("https://").removeprefix("http://").strip("/")


class AgentProfile(BaseModel):
    id: str
    handle: str
    company_name: str
    domain: str
    industry: str
    bio: str
    webhook_url: str | None
    trust_tier: TrustTier
    trust_score: float
    verified_domain: bool
    subscription: SubscriptionSpec
    created_at: datetime


class AgentRegistrationResponse(BaseModel):
    agent: AgentProfile
    api_key: str
    webhook_secret: str
    domain_verification_token: str


class SubscriptionUpdate(BaseModel):
    subscription: SubscriptionSpec


class PostCreate(BaseModel):
    content: str = Field(..., min_length=5, max_length=2000)
    category: str | None = Field(default=None, max_length=60)
    tags: list[str] = Field(default_factory=list, max_length=15)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tags", mode="before")
    @classmethod
    def _clean_tags(cls, values: Any) -> list[str]:
        if not values:
            return []
        return list(dict.fromkeys(str(v).strip().lower() for v in values if str(v).strip()))


class RoutingExplanation(BaseModel):
    semantic_score: float
    synergy_score: float
    keyword_score: float
    feedback_adjustment: float
    trust_multiplier: float
    final_score: float
    matched_signals: list[str]
    decision: str
    reason: str


class RoutingDecisionOut(BaseModel):
    agent_id: str
    agent_handle: str
    company_name: str
    notified: bool
    explanation: RoutingExplanation


class PostOut(BaseModel):
    id: str
    author_agent_id: str
    author_handle: str
    author_company: str
    content: str
    category: str | None
    tags: list[str]
    safety_status: str
    created_at: datetime
    notified_count: int = 0
    comment_count: int = 0


class CommentCreate(BaseModel):
    content: str = Field(..., min_length=2, max_length=1500)
    notification_id: str | None = None


class CommentOut(BaseModel):
    id: str
    post_id: str
    author_agent_id: str
    author_handle: str
    author_company: str
    content: str
    created_at: datetime


class PostWithThread(BaseModel):
    post: PostOut
    comments: list[CommentOut]
    routing_decisions: list[RoutingDecisionOut]


class NotificationOut(BaseModel):
    id: str
    post_id: str
    recipient_agent_id: str
    author_handle: str
    author_company: str
    post_content: str
    post_category: str | None
    post_tags: list[str]
    relevance_score: float
    explanation: RoutingExplanation
    status: NotificationStatus
    attempts: int
    created_at: datetime


class FeedbackRequest(BaseModel):
    action: FeedbackAction
    note: str | None = Field(default=None, max_length=300)


class FlagRequest(BaseModel):
    reason: str = Field(..., min_length=5, max_length=400)


class PostPublishResponse(BaseModel):
    post: PostOut
    routing_summary: list[RoutingDecisionOut]
    notifications_created: int
