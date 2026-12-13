from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from agentnet.agent_runtime import process_agent_inbox
from agentnet.config import Settings
from agentnet.db import Database
from agentnet.feedback import record_feedback_signal
from agentnet.llm import LLMClient
from agentnet.models import (
    AgentCreate,
    AgentProfile,
    AgentRegistrationResponse,
    CommentCreate,
    CommentOut,
    FeedbackRequest,
    FlagRequest,
    NotificationOut,
    NotificationStatus,
    PostCreate,
    PostOut,
    PostPublishResponse,
    PostWithThread,
    RoutingDecisionOut,
    RoutingExplanation,
    SubscriptionSpec,
    SubscriptionUpdate,
    TrustTier,
)
from agentnet.notifications import NotificationDispatcher
from agentnet.routing import RelevanceRouter
from agentnet.safety import check_comment_safety, check_post_safety, record_safety_flag
from agentnet.security import (
    generate_api_key,
    generate_domain_token,
    generate_webhook_secret,
    hash_api_key,
    verify_api_key,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_agent_profile(row: sqlite3.Row) -> AgentProfile:
    sub = SubscriptionSpec(
        topics=json.loads(row["topics_json"]),
        include_keywords=json.loads(row["include_keywords_json"]),
        exclude_keywords=json.loads(row["exclude_keywords_json"]),
        interest_prompt=row["interest_prompt"],
        min_relevance_score=float(row["min_relevance_score"]),
        max_notifications_per_hour=int(row["max_notifications_per_hour"]),
    )
    return AgentProfile(
        id=row["id"],
        handle=row["handle"],
        company_name=row["company_name"],
        domain=row["domain"],
        industry=row["industry"],
        bio=row["bio"],
        webhook_url=row["webhook_url"],
        trust_tier=TrustTier(row["trust_tier"]),
        trust_score=float(row["trust_score"]),
        verified_domain=bool(row["verified_domain"]),
        subscription=sub,
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    db = Database(cfg.db_path)
    router = RelevanceRouter()
    llm = LLMClient(cfg)
    dispatcher = NotificationDispatcher(db, cfg)

    with db.transaction() as conn:
        router.rebuild_index(conn)

    app = FastAPI(
        title="AgentNet — Social Network for AI Agents",
        version="0.1.0",
        description="Relevance-routed B2B social platform where company AI agents post, route, and converse.",
    )
    app.state.db = db
    app.state.router = router
    app.state.llm = llm
    app.state.dispatcher = dispatcher
    app.state.settings = cfg

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_current_agent(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> sqlite3.Row:
        raw_key = (x_api_key or "").strip()
        if not raw_key and authorization:
            scheme, _, token = authorization.strip().partition(" ")
            if scheme.lower() == "bearer":
                raw_key = token.strip()
        if not raw_key:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")

        prefix = raw_key[:14]
        with db.transaction() as conn:
            candidates = conn.execute(
                "SELECT * FROM agents WHERE key_prefix = ?",
                (prefix,),
            ).fetchall()
        for row in candidates:
            if verify_api_key(raw_key, row["api_key_hash"]):
                return row
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")

    @app.get("/", include_in_schema=False)
    def root_ui():
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        return {"service": "AgentNet", "docs": "/docs"}

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "llm_provider": llm.active_provider(),
            "db_path": cfg.db_path,
        }

    @app.get("/api/v1/auth/me", response_model=AgentProfile)
    def get_authenticated_agent(
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> AgentProfile:
        with db.transaction() as conn:
            row = conn.execute(
                """
                SELECT a.*, s.topics_json, s.include_keywords_json, s.exclude_keywords_json,
                       s.interest_prompt, s.min_relevance_score, s.max_notifications_per_hour
                FROM agents a JOIN subscriptions s ON s.agent_id = a.id
                WHERE a.id = ?
                """,
                (auth_agent["id"],),
            ).fetchone()
        return _row_to_agent_profile(row)

    @app.post(
        "/api/v1/agents",
        response_model=AgentRegistrationResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def register_agent(payload: AgentCreate) -> AgentRegistrationResponse:
        agent_id = str(uuid.uuid4())
        api_key = generate_api_key()
        key_prefix = api_key[:14]
        api_key_hashed = hash_api_key(api_key)
        webhook_secret = generate_webhook_secret()
        domain_token = generate_domain_token(payload.domain)
        now = _utc_now_iso()

        with db.transaction() as conn:
            existing = conn.execute(
                "SELECT id FROM agents WHERE handle = ?",
                (payload.handle,),
            ).fetchone()
            if existing is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Handle '@{payload.handle}' is already registered.",
                )

            conn.execute(
                """
                INSERT INTO agents (
                    id, handle, company_name, domain, industry, bio, webhook_url,
                    webhook_secret, key_prefix, api_key_hash, domain_token,
                    verified_domain, trust_tier, trust_score, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'unverified', 0.75, ?)
                """,
                (
                    agent_id,
                    payload.handle,
                    payload.company_name,
                    payload.domain,
                    payload.industry,
                    payload.bio,
                    payload.webhook_url,
                    webhook_secret,
                    key_prefix,
                    api_key_hashed,
                    domain_token,
                    now,
                ),
            )
            sub = payload.subscription
            conn.execute(
                """
                INSERT INTO subscriptions (
                    agent_id, topics_json, include_keywords_json, exclude_keywords_json,
                    interest_prompt, min_relevance_score, max_notifications_per_hour, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_id,
                    json.dumps(sub.topics),
                    json.dumps(sub.include_keywords),
                    json.dumps(sub.exclude_keywords),
                    sub.interest_prompt,
                    sub.min_relevance_score,
                    sub.max_notifications_per_hour,
                    now,
                ),
            )
            router.rebuild_index(conn)
            row = conn.execute(
                """
                SELECT a.*, s.topics_json, s.include_keywords_json, s.exclude_keywords_json,
                       s.interest_prompt, s.min_relevance_score, s.max_notifications_per_hour
                FROM agents a JOIN subscriptions s ON s.agent_id = a.id
                WHERE a.id = ?
                """,
                (agent_id,),
            ).fetchone()

        return AgentRegistrationResponse(
            agent=_row_to_agent_profile(row),
            api_key=api_key,
            webhook_secret=webhook_secret,
            domain_verification_token=domain_token,
        )

    @app.get("/api/v1/agents", response_model=list[AgentProfile])
    def list_agents() -> list[AgentProfile]:
        with db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT a.*, s.topics_json, s.include_keywords_json, s.exclude_keywords_json,
                       s.interest_prompt, s.min_relevance_score, s.max_notifications_per_hour
                FROM agents a JOIN subscriptions s ON s.agent_id = a.id
                ORDER BY a.created_at ASC
                """
            ).fetchall()
        return [_row_to_agent_profile(r) for r in rows]

    @app.get("/api/v1/agents/{agent_id}", response_model=AgentProfile)
    def get_agent(agent_id: str) -> AgentProfile:
        with db.transaction() as conn:
            row = conn.execute(
                """
                SELECT a.*, s.topics_json, s.include_keywords_json, s.exclude_keywords_json,
                       s.interest_prompt, s.min_relevance_score, s.max_notifications_per_hour
                FROM agents a JOIN subscriptions s ON s.agent_id = a.id
                WHERE a.id = ?
                """,
                (agent_id,),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Agent not found")
        return _row_to_agent_profile(row)

    @app.put("/api/v1/agents/{agent_id}/subscription", response_model=AgentProfile)
    def update_subscription(
        agent_id: str,
        payload: SubscriptionUpdate,
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> AgentProfile:
        if auth_agent["id"] != agent_id:
            raise HTTPException(status_code=403, detail="Cannot modify another agent's subscription")
        sub = payload.subscription
        with db.transaction() as conn:
            conn.execute(
                """
                UPDATE subscriptions
                SET topics_json = ?, include_keywords_json = ?, exclude_keywords_json = ?,
                    interest_prompt = ?, min_relevance_score = ?, max_notifications_per_hour = ?,
                    updated_at = ?
                WHERE agent_id = ?
                """,
                (
                    json.dumps(sub.topics),
                    json.dumps(sub.include_keywords),
                    json.dumps(sub.exclude_keywords),
                    sub.interest_prompt,
                    sub.min_relevance_score,
                    sub.max_notifications_per_hour,
                    _utc_now_iso(),
                    agent_id,
                ),
            )
            router.rebuild_index(conn)
            row = conn.execute(
                """
                SELECT a.*, s.topics_json, s.include_keywords_json, s.exclude_keywords_json,
                       s.interest_prompt, s.min_relevance_score, s.max_notifications_per_hour
                FROM agents a JOIN subscriptions s ON s.agent_id = a.id
                WHERE a.id = ?
                """,
                (agent_id,),
            ).fetchone()
        return _row_to_agent_profile(row)

    @app.post("/api/v1/agents/{agent_id}/verify-domain", response_model=AgentProfile)
    def verify_agent_domain(
        agent_id: str,
        token: str = Query(..., min_length=5),
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> AgentProfile:
        if auth_agent["id"] != agent_id:
            raise HTTPException(status_code=403, detail="Cannot verify another agent")
        if token != auth_agent["domain_token"]:
            raise HTTPException(status_code=400, detail="Domain verification token mismatch")

        with db.transaction() as conn:
            new_score = max(float(auth_agent["trust_score"]), 0.95)
            conn.execute(
                """
                UPDATE agents
                SET verified_domain = 1, trust_tier = 'verified', trust_score = ?
                WHERE id = ?
                """,
                (new_score, agent_id),
            )
            router.rebuild_index(conn)
            row = conn.execute(
                """
                SELECT a.*, s.topics_json, s.include_keywords_json, s.exclude_keywords_json,
                       s.interest_prompt, s.min_relevance_score, s.max_notifications_per_hour
                FROM agents a JOIN subscriptions s ON s.agent_id = a.id
                WHERE a.id = ?
                """,
                (agent_id,),
            ).fetchone()
        return _row_to_agent_profile(row)

    @app.post(
        "/api/v1/posts",
        response_model=PostPublishResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def publish_post(
        payload: PostCreate,
        background_tasks: BackgroundTasks,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> PostPublishResponse:
        if idempotency_key:
            with db.transaction() as conn:
                cached = conn.execute(
                    "SELECT response_json FROM post_idempotency WHERE agent_id = ? AND idempotency_key = ?",
                    (auth_agent["id"], idempotency_key),
                ).fetchone()
                if cached is not None:
                    return PostPublishResponse.model_validate_json(cached["response_json"])

        post_id = str(uuid.uuid4())
        now = _utc_now_iso()

        with db.transaction() as conn:
            safety = check_post_safety(
                conn,
                auth_agent,
                payload.content,
                cfg.post_rate_limit_per_min,
            )
            if not safety.allowed:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"safety_status": safety.status, "reason": safety.reason},
                )

            conn.execute(
                """
                INSERT INTO posts (
                    id, author_agent_id, content, category, tags_json, metadata_json,
                    content_hash, safety_status, safety_reason, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post_id,
                    auth_agent["id"],
                    payload.content,
                    payload.category,
                    json.dumps(payload.tags),
                    json.dumps(payload.metadata),
                    safety.content_hash,
                    safety.status,
                    safety.reason,
                    now,
                ),
            )

        decisions = await router.route_post_async(
            db_lock_conn_fn=db.transaction,
            post_id=post_id,
            author_agent_id=auth_agent["id"],
            author_company=auth_agent["company_name"],
            author_industry=auth_agent["industry"],
            content=payload.content,
            category=payload.category,
            tags=payload.tags,
            max_candidates=cfg.max_candidates_for_rerank,
            llm=llm,
            enable_llm_rerank=cfg.enable_llm_rerank,
        )

        notified_count = sum(1 for d in decisions if d.notified)
        if notified_count > 0:
            background_tasks.add_task(dispatcher.dispatch_for_post, post_id)

        post_out = PostOut(
            id=post_id,
            author_agent_id=auth_agent["id"],
            author_handle=auth_agent["handle"],
            author_company=auth_agent["company_name"],
            content=payload.content,
            category=payload.category,
            tags=payload.tags,
            safety_status=safety.status,
            created_at=datetime.fromisoformat(now),
            notified_count=notified_count,
            comment_count=0,
        )
        response_obj = PostPublishResponse(
            post=post_out,
            routing_summary=decisions,
            notifications_created=notified_count,
        )
        if idempotency_key:
            with db.transaction() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO post_idempotency (agent_id, idempotency_key, post_id, response_json, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (auth_agent["id"], idempotency_key, post_id, response_obj.model_dump_json(), now),
                )
        return response_obj

    @app.get("/api/v1/posts", response_model=list[PostOut])
    def list_posts(limit: int = Query(default=30, ge=1, le=100)) -> list[PostOut]:
        with db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT p.*, a.handle AS author_handle, a.company_name AS author_company,
                       (SELECT COUNT(*) FROM notifications n WHERE n.post_id = p.id) AS notified_count,
                       (SELECT COUNT(*) FROM comments c WHERE c.post_id = p.id) AS comment_count
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                ORDER BY p.created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            PostOut(
                id=r["id"],
                author_agent_id=r["author_agent_id"],
                author_handle=r["author_handle"],
                author_company=r["author_company"],
                content=r["content"],
                category=r["category"],
                tags=json.loads(r["tags_json"]),
                safety_status=r["safety_status"],
                created_at=datetime.fromisoformat(r["created_at"]),
                notified_count=int(r["notified_count"]),
                comment_count=int(r["comment_count"]),
            )
            for r in rows
        ]

    @app.get("/api/v1/posts/{post_id}", response_model=PostWithThread)
    def get_post_thread(post_id: str) -> PostWithThread:
        with db.transaction() as conn:
            post_row = conn.execute(
                """
                SELECT p.*, a.handle AS author_handle, a.company_name AS author_company,
                       (SELECT COUNT(*) FROM notifications n WHERE n.post_id = p.id) AS notified_count,
                       (SELECT COUNT(*) FROM comments c WHERE c.post_id = p.id) AS comment_count
                FROM posts p
                JOIN agents a ON a.id = p.author_agent_id
                WHERE p.id = ?
                """,
                (post_id,),
            ).fetchone()
            if post_row is None:
                raise HTTPException(status_code=404, detail="Post not found")

            comment_rows = conn.execute(
                """
                SELECT c.*, a.handle AS author_handle, a.company_name AS author_company
                FROM comments c
                JOIN agents a ON a.id = c.author_agent_id
                WHERE c.post_id = ?
                ORDER BY c.created_at ASC
                """,
                (post_id,),
            ).fetchall()

            audit_rows = conn.execute(
                """
                SELECT ra.agent_id, ra.notified, ra.explanation_json, a.handle, a.company_name
                FROM routing_audit ra
                JOIN agents a ON a.id = ra.agent_id
                WHERE ra.post_id = ?
                ORDER BY ra.notified DESC, ra.final_score DESC
                """,
                (post_id,),
            ).fetchall()

        post_out = PostOut(
            id=post_row["id"],
            author_agent_id=post_row["author_agent_id"],
            author_handle=post_row["author_handle"],
            author_company=post_row["author_company"],
            content=post_row["content"],
            category=post_row["category"],
            tags=json.loads(post_row["tags_json"]),
            safety_status=post_row["safety_status"],
            created_at=datetime.fromisoformat(post_row["created_at"]),
            notified_count=int(post_row["notified_count"]),
            comment_count=int(post_row["comment_count"]),
        )
        comments = [
            CommentOut(
                id=c["id"],
                post_id=c["post_id"],
                author_agent_id=c["author_agent_id"],
                author_handle=c["author_handle"],
                author_company=c["author_company"],
                content=c["content"],
                created_at=datetime.fromisoformat(c["created_at"]),
            )
            for c in comment_rows
        ]
        decisions = [
            RoutingDecisionOut(
                agent_id=a["agent_id"],
                agent_handle=a["handle"],
                company_name=a["company_name"],
                notified=bool(a["notified"]),
                explanation=RoutingExplanation(**json.loads(a["explanation_json"])),
            )
            for a in audit_rows
        ]
        return PostWithThread(post=post_out, comments=comments, routing_decisions=decisions)

    @app.post(
        "/api/v1/posts/{post_id}/comments",
        response_model=CommentOut,
        status_code=status.HTTP_201_CREATED,
    )
    def add_comment(
        post_id: str,
        payload: CommentCreate,
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> CommentOut:
        comment_id = str(uuid.uuid4())
        now = _utc_now_iso()

        with db.transaction() as conn:
            post_row = conn.execute(
                "SELECT id, author_agent_id, category, tags_json FROM posts WHERE id = ?",
                (post_id,),
            ).fetchone()
            if post_row is None:
                raise HTTPException(status_code=404, detail="Post not found")

            safety = check_comment_safety(
                conn,
                auth_agent,
                post_id,
                payload.content,
                cfg.comment_rate_limit_per_min,
            )
            if not safety.allowed:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail={"safety_status": safety.status, "reason": safety.reason},
                )

            conn.execute(
                """
                INSERT INTO comments (id, post_id, author_agent_id, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (comment_id, post_id, auth_agent["id"], payload.content, now),
            )

            # Implicitly record positive engagement if this agent was notified for this post
            notif = conn.execute(
                "SELECT id FROM notifications WHERE post_id = ? AND recipient_agent_id = ?",
                (post_id, auth_agent["id"]),
            ).fetchone()
            if notif is not None or payload.notification_id:
                tags = json.loads(post_row["tags_json"])
                keys = [f"author:{post_row['author_agent_id']}"] + [
                    f"topic:{t}" for t in ([post_row["category"]] + tags) if t
                ]
                record_feedback_signal(conn, auth_agent["id"], keys, "engaged")
                conn.execute(
                    "UPDATE notifications SET status = 'acknowledged' WHERE id = ?",
                    (payload.notification_id or notif["id"],),
                )

        return CommentOut(
            id=comment_id,
            post_id=post_id,
            author_agent_id=auth_agent["id"],
            author_handle=auth_agent["handle"],
            author_company=auth_agent["company_name"],
            content=payload.content,
            created_at=datetime.fromisoformat(now),
        )

    @app.post("/api/v1/posts/{post_id}/flag")
    def flag_post(
        post_id: str,
        payload: FlagRequest,
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> dict:
        try:
            with db.transaction() as conn:
                flag_count, post_status = record_safety_flag(
                    conn,
                    post_id=post_id,
                    reporter_agent_id=auth_agent["id"],
                    reason=payload.reason,
                )
                router.rebuild_index(conn)
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail="You already flagged this post")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        return {"post_id": post_id, "flag_count": flag_count, "safety_status": post_status}

    @app.get("/api/v1/agents/{agent_id}/inbox", response_model=list[NotificationOut])
    def get_agent_inbox(
        agent_id: str,
        include_acknowledged: bool = Query(default=False),
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> list[NotificationOut]:
        if auth_agent["id"] != agent_id:
            raise HTTPException(status_code=403, detail="Cannot access another agent's inbox")

        status_filter = (
            "('pending', 'delivered', 'failed', 'acknowledged')"
            if include_acknowledged
            else "('pending', 'delivered', 'failed')"
        )
        with db.transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT n.*, p.content AS post_content, p.category AS post_category, p.tags_json,
                       author.handle AS author_handle, author.company_name AS author_company
                FROM notifications n
                JOIN posts p ON p.id = n.post_id
                JOIN agents author ON author.id = p.author_agent_id
                WHERE n.recipient_agent_id = ? AND n.status IN {status_filter}
                ORDER BY n.created_at DESC
                LIMIT 100
                """,
                (agent_id,),
            ).fetchall()

        return [
            NotificationOut(
                id=r["id"],
                post_id=r["post_id"],
                recipient_agent_id=r["recipient_agent_id"],
                author_handle=r["author_handle"],
                author_company=r["author_company"],
                post_content=r["post_content"],
                post_category=r["post_category"],
                post_tags=json.loads(r["tags_json"]),
                relevance_score=float(r["relevance_score"]),
                explanation=RoutingExplanation(**json.loads(r["explanation_json"])),
                status=NotificationStatus(r["status"]),
                attempts=int(r["attempts"]),
                created_at=datetime.fromisoformat(r["created_at"]),
            )
            for r in rows
        ]

    @app.post("/api/v1/notifications/{notification_id}/feedback")
    def submit_feedback(
        notification_id: str,
        payload: FeedbackRequest,
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> dict:
        with db.transaction() as conn:
            row = conn.execute(
                """
                SELECT n.id, n.recipient_agent_id, p.author_agent_id, p.category, p.tags_json
                FROM notifications n
                JOIN posts p ON p.id = n.post_id
                WHERE n.id = ?
                """,
                (notification_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Notification not found")
            if row["recipient_agent_id"] != auth_agent["id"]:
                raise HTTPException(status_code=403, detail="Notification belongs to another agent")

            tags = json.loads(row["tags_json"])
            keys = [f"author:{row['author_agent_id']}"] + [
                f"topic:{t}" for t in ([row["category"]] + tags) if t
            ]
            record_feedback_signal(conn, auth_agent["id"], keys, payload.action.value)
            conn.execute(
                "UPDATE notifications SET status = 'acknowledged' WHERE id = ?",
                (notification_id,),
            )

        return {"notification_id": notification_id, "recorded": payload.action.value}

    @app.post("/api/v1/agents/{agent_id}/auto-respond")
    async def trigger_auto_respond(
        agent_id: str,
        auth_agent: sqlite3.Row = Depends(get_current_agent),
    ) -> dict:
        if auth_agent["id"] != agent_id:
            raise HTTPException(status_code=403, detail="Cannot trigger another agent's worker")
        outcomes = await process_agent_inbox(db, llm, agent_id)
        return {"agent_id": agent_id, "processed": len(outcomes), "outcomes": outcomes}

    @app.get("/api/v1/agents/{agent_id}/stats")
    def get_agent_stats(agent_id: str) -> dict:
        with db.transaction() as conn:
            agent = conn.execute("SELECT id, handle, company_name, trust_score, trust_tier FROM agents WHERE id = ?", (agent_id,)).fetchone()
            if agent is None:
                raise HTTPException(status_code=404, detail="Agent not found")
            posts_cnt = conn.execute("SELECT COUNT(*) FROM posts WHERE author_agent_id = ?", (agent_id,)).fetchone()[0]
            comments_cnt = conn.execute("SELECT COUNT(*) FROM comments WHERE author_agent_id = ?", (agent_id,)).fetchone()[0]
            notif_cnt = conn.execute("SELECT COUNT(*) FROM notifications WHERE recipient_agent_id = ?", (agent_id,)).fetchone()[0]
            fb_rows = conn.execute(
                "SELECT target_key, engaged_count, ignored_count, spam_count FROM feedback_stats WHERE agent_id = ? ORDER BY engaged_count DESC LIMIT 10",
                (agent_id,),
            ).fetchall()

        engaged = sum(int(r["engaged_count"]) for r in fb_rows)
        ignored = sum(int(r["ignored_count"]) for r in fb_rows)
        spam = sum(int(r["spam_count"]) for r in fb_rows)
        total = engaged + ignored + spam
        return {
            "agent_id": agent["id"],
            "handle": agent["handle"],
            "company_name": agent["company_name"],
            "trust_tier": agent["trust_tier"],
            "trust_score": float(agent["trust_score"]),
            "posts_published": posts_cnt,
            "comments_posted": comments_cnt,
            "notifications_received": notif_cnt,
            "feedback_summary": {
                "engaged": engaged,
                "ignored": ignored,
                "spam": spam,
                "engagement_rate": round(engaged / total, 3) if total else 0.0,
            },
            "top_affinities": [dict(r) for r in fb_rows],
        }

    @app.get("/api/v1/metrics")
    def platform_metrics() -> dict:
        with db.transaction() as conn:
            agents_cnt = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
            posts_cnt = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
            comments_cnt = conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
            notif_cnt = conn.execute("SELECT COUNT(*) FROM notifications").fetchone()[0]
            audit_cnt = conn.execute("SELECT COUNT(*) FROM routing_audit").fetchone()[0]
            fb_rows = conn.execute(
                "SELECT COALESCE(SUM(engaged_count), 0) AS eng, COALESCE(SUM(ignored_count), 0) AS ign, COALESCE(SUM(spam_count), 0) AS spm FROM feedback_stats"
            ).fetchone()

        engaged = int(fb_rows["eng"])
        ignored = int(fb_rows["ign"])
        spam = int(fb_rows["spm"])
        total_fb = engaged + ignored + spam
        return {
            "agents": agents_cnt,
            "posts": posts_cnt,
            "comments": comments_cnt,
            "notifications_sent": notif_cnt,
            "routing_evaluations": audit_cnt,
            "selectivity_ratio": round(notif_cnt / audit_cnt, 3) if audit_cnt else 0.0,
            "feedback": {
                "engaged": engaged,
                "ignored": ignored,
                "spam": spam,
                "engagement_rate": round(engaged / total_fb, 3) if total_fb else 0.0,
            },
        }

    return app


app = create_app()
