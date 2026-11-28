"""
Brain Graph — FastAPI application.

Endpoints:
    POST /analyze-capture
    GET  /captures/{id}
    GET  /search?q=...
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import time
import weakref
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache, wraps

import anthropic
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from uuid import uuid4

from src import queries as Q
from src.auth import create_token, get_current_user, hash_password, verify_password
from src.config import settings
from src.link_engine import DOMAIN_TOPICS, findSimilarCaptures, persistLinks, replaceLinks
from src.models import (
    AnalyzeCaptureRequest,
    AnalyzeCaptureResponse,
    AnalyzeNoteRequest,
    AnalyzeUrlRequest,
    AskResponse,
    AskSource,
    AddLinkRequest,
    AuthResponse,
    NeighborhoodEdge,
    NeighborhoodNode,
    NeighborhoodResponse,
    BackupFile,
    BackupItem,
    ImportRequest,
    ImportResponse,
    RestoreAccountRequest,
    BugReportRequest,
    BugReportResponse,
    LoginRequest,
    RegisterRequest,
    ReanalyzeRequest,
    UpdateCaptureRequest,
    LocationInfo,
    CaptureDetailResponse,
    CaptureLink,
    CaptureNode,
    CaptureType,
    ErrorResponse,
    ExtractedAttributes,
    LinkType,
    EntityCapture,
    EntityDetailResponse,
    EntityListResponse,
    EntityRef,
    JournalCapture,
    JournalDay,
    JournalDayList,
    JournalEntry,
    LocationListResponse,
    LocationSummary,
    SearchResponse,
    SearchResult,
    SubjectInfo,
    SubjectSibling,
    Theme,
    ThemeListResponse,
    TopicDocList,
    TopicDocResponse,
    TopicDocSource,
    TopicDocSummary,
)
from src.neo4j_driver import close_driver, get_session
from src.schema_setup import run_schema_setup
from src.vision_extractor import (
    _lang_instruction,
    extractAttributes,
    extractAttributesFromNote,
    extractAttributesFromScreenshotText,
    extractAttributesFromText,
    extractTopicsOnly,
    getEmbedding,
)

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, settings.app_log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("brain_graph")


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting Brain Graph API (env=%s)", settings.app_env)
    # Fail fast on an insecure/misconfigured production deploy — better to refuse
    # to boot than to serve auth with the dev JWT secret. Non-prod stays lenient.
    fatal, warnings = settings.safety_problems()
    for w in warnings:
        logger.warning("CONFIG: %s", w)
    if fatal:
        for f in fatal:
            logger.error("CONFIG: %s", f)
        raise RuntimeError("Insecure production configuration: " + " ".join(fatal))
    # Schema setup is idempotent and only needs to run once per database. On
    # serverless (Vercel) it runs on every cold start and MUST NOT crash the app
    # if the DB is briefly unreachable or misconfigured — otherwise the whole
    # deployment fails to boot and can't even serve /health. Best-effort only.
    if settings.run_schema_setup:
        try:
            await run_schema_setup()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Schema setup skipped (non-fatal): %s", exc)
    else:
        # Even with setup off (fast cold starts), a brand-new database — e.g. a
        # replaced Aura instance — must not run schemaless: search then dies on
        # "no such fulltext schema index". One cheap probe; full setup if missing.
        try:
            async with get_session() as session:
                found = await (await session.run(
                    "SHOW INDEXES YIELD name WHERE name = 'capture_fulltext' RETURN count(*) AS n"
                )).single()
            if not found or found["n"] == 0:
                logger.warning("Schema missing (fresh database?) — running schema setup")
                await run_schema_setup()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Schema probe skipped (non-fatal): %s", exc)
    yield
    await close_driver()
    logger.info("Brain Graph API shut down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Brain Graph API",
    description="Knowledge Linking Backend — captures, embeddings, graph links",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Error handlers ────────────────────────────────────────────────────────────

@app.exception_handler(anthropic.APIError)
async def anthropic_error_handler(request, exc: anthropic.APIError):
    logger.error("Anthropic API error: %s", exc)
    return JSONResponse(
        status_code=502,
        content=ErrorResponse(
            error="Claude API error",
            detail=str(exc),
            code=502,
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def generic_error_handler(request, exc: Exception):
    logger.exception("Unhandled error")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            code=500,
        ).model_dump(),
    )


# ── Helper: persist a full capture to Neo4j ───────────────────────────────────

async def _persist_capture(capture: CaptureNode, user_id: str) -> None:
    """Store a capture with its topics, people and places — one statement, so one
    round trip, and never half a capture."""
    attrs = capture.attributes
    # If the embedding came back empty (Voyage rate limit), flag the capture so
    # the background drain re-embeds and relinks it — no permanently unlinkable,
    # unsearchable record.
    zero = not any(v != 0.0 for v in (capture.embedding or [])[:16])
    async with get_session() as session:
        await session.run(
            Q.UPSERT_CAPTURE,
            id=capture.id,
            user_id=user_id,
            title=attrs.title,
            summary=attrs.summary,
            raw_text=attrs.raw_text,
            image_hash=capture.image_hash,
            language=attrs.language,
            sentiment=attrs.sentiment,
            confidence=attrs.confidence,
            capture_type=attrs.capture_type.value,
            kind=attrs.kind,
            author=attrs.author,
            created_at=capture.created_at.isoformat(),
            embedding=capture.embedding,
            needs_embedding=zero,
            topics=attrs.topics,
            people=attrs.people,
            places=attrs.places,
        )


# ── Ingest timing ─────────────────────────────────────────────────────────────

class _Stages:
    """Wall time per ingest stage, logged as one line so slow uploads can be
    explained from the server log."""

    def __init__(self) -> None:
        self.start = self.last = time.perf_counter()
        self.parts: list[str] = []

    def mark(self, name: str) -> None:
        now = time.perf_counter()
        self.parts.append(f"{name}={(now - self.last) * 1000:.0f}")
        self.last = now

    def log(self, kind: str, capture_id: str) -> None:
        total = (time.perf_counter() - self.start) * 1000
        logger.info("ingest %s %s total=%.0fms %s",
                    kind, capture_id[:8], total, " ".join(self.parts))


# ── Ingest: one request at a time per identical content ───────────────────────
# Model calls run off the event loop, so a client retry can arrive while the first
# attempt is still extracting — and would pass the dedup check and store a second
# copy. Identical content from one user therefore queues; everything else runs
# concurrently. Per process only: it can't serialise across serverless instances.

_ingest_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()


def _one_at_a_time(content_hash):
    def decorate(endpoint):
        @wraps(endpoint)  # FastAPI reads the wrapped endpoint's signature
        async def wrapper(req, background, user_id):
            key = f"{user_id}:{content_hash(req)}"
            lock = _ingest_locks.get(key)
            if lock is None:
                lock = _ingest_locks[key] = asyncio.Lock()
            async with lock:
                return await endpoint(req=req, background=background, user_id=user_id)
        return wrapper
    return decorate


def _capture_hash(req: AnalyzeCaptureRequest) -> str:
    # The OCR path carries the device-computed hash of the same base64 image, so a
    # screenshot dedups identically whichever way it was sent.
    if req.image_base64:
        return hashlib.sha256(req.image_base64.encode()).hexdigest()
    return req.image_hash or hashlib.sha256(
        ("ocr:" + (req.ocr_text or "")).encode()).hexdigest()


def _canonical_url(raw: str) -> str:
    url = raw.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    return _strip_tracking(url)  # same product regardless of ad params


def _url_hash(req: AnalyzeUrlRequest) -> str:
    return hashlib.sha256(("url:" + _canonical_url(req.url)).encode()).hexdigest()


def _note_hash(req: AnalyzeNoteRequest) -> str:
    # Normalised, so re-sending the same thought is a no-op.
    norm = _re.sub(r"\s+", " ", req.text.strip()).lower()
    return hashlib.sha256(("note:" + norm).encode()).hexdigest()


# ── Auth ──────────────────────────────────────────────────────────────────────

@app.post("/auth/register", response_model=AuthResponse, summary="Create an account")
async def register(req: RegisterRequest) -> AuthResponse:
    # Every account can spend the server's Claude/Voyage credits, so sign-up is
    # closed unless ALLOW_REGISTRATION=true.
    if not settings.allow_registration:
        raise HTTPException(status_code=403, detail="Registrace je vypnutá.")
    email = req.email.strip().lower()
    if "@" not in email or "." not in email:
        raise HTTPException(status_code=400, detail="Neplatný e-mail.")
    async with get_session() as session:
        existing = await (await session.run(Q.GET_USER_BY_EMAIL, email=email)).single()
        if existing is not None:
            raise HTTPException(status_code=409, detail="Uživatel s tímto e-mailem už existuje.")
        user_id = str(uuid4())
        await session.run(
            Q.CREATE_USER, id=user_id, email=email,
            password_hash=hash_password(req.password),
        )
    return AuthResponse(token=create_token(user_id), user_id=user_id, email=email)


@app.post("/auth/login", response_model=AuthResponse, summary="Log in")
async def login(req: LoginRequest) -> AuthResponse:
    email = req.email.strip().lower()
    async with get_session() as session:
        rec = await (await session.run(Q.GET_USER_BY_EMAIL, email=email)).single()
    if rec is None or not verify_password(req.password, rec["password_hash"] or ""):
        raise HTTPException(status_code=401, detail="Špatný e-mail nebo heslo.")
    return AuthResponse(token=create_token(rec["id"]), user_id=rec["id"], email=email)


@app.get("/auth/me", summary="Who am I (validates the token)")
async def whoami(user_id: str = Depends(get_current_user)):
    # `account`: does this token's user still exist in the database? False after
    # a database loss — the session is valid, but logging in again would fail
    # until /auth/restore-account recreates the row. None if the DB is down.
    account: bool | None = None
    try:
        async with get_session() as session:
            account = (await (await session.run(Q.GET_USER_BY_ID, id=user_id)).single()) is not None
    except Exception as exc:  # noqa: BLE001
        logger.warning("whoami: account lookup failed: %s", exc)
    return {"user_id": user_id, "account": account}


@app.post("/auth/restore-account", response_model=AuthResponse,
          summary="Recreate the account for a still-valid session after a database loss")
async def restore_account(
    req: RestoreAccountRequest, user_id: str = Depends(get_current_user),
) -> AuthResponse:
    """The token was signed by us for `user_id`, but that user's row is gone
    (e.g. the database was lost). Recreate it under the SAME id with a new
    password, so restored captures stay this account's and login works again."""
    email = req.email.strip().lower()
    if "@" not in email or "." not in email:
        raise HTTPException(status_code=400, detail="Neplatný e-mail.")
    async with get_session() as session:
        if (await (await session.run(Q.GET_USER_BY_ID, id=user_id)).single()) is not None:
            raise HTTPException(status_code=409, detail="Účet už existuje.")
        if (await (await session.run(Q.GET_USER_BY_EMAIL, email=email)).single()) is not None:
            raise HTTPException(status_code=409, detail="Tento e-mail už používá jiný účet.")
        await session.run(Q.CREATE_USER, id=user_id, email=email,
                          password_hash=hash_password(req.password))
    return AuthResponse(token=create_token(user_id), user_id=user_id, email=email)


# ── Bug reporting → GitHub Issues ─────────────────────────────────────────────

@app.post("/bug-report", response_model=BugReportResponse,
          summary="File an in-app bug report as a GitHub issue")
async def bug_report(
    req: BugReportRequest,
    request: Request,
    user_id: str = Depends(get_current_user),
) -> BugReportResponse:
    """
    Turn an in-app report (text + optional screenshot) into a GitHub issue. The
    GitHub token lives only on the server, so it's never shipped in the app.
    """
    if not settings.github_token or not settings.github_repo:
        raise HTTPException(status_code=503,
                            detail="Hlášení chyb není nakonfigurováno (GITHUB_TOKEN/GITHUB_REPO).")

    import httpx
    # Sanitize: take just "owner/repo" even if the env value picked up trailing
    # spaces or an accidental comment, and drop any surrounding whitespace/token.
    repo = settings.github_repo.strip().split()[0].strip("/")
    token = settings.github_token.strip()
    api = f"https://api.github.com/repos/{repo}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    body = [req.description.strip() or "_(bez popisu)_"]

    # Optional screenshot: store it in the DB (NOT committed into the repo) and
    # embed a link the GitHub issue can fetch — no repo-history bloat.
    if req.image_base64:
        img_id = uuid4().hex
        try:
            async with get_session() as session:
                await session.run(Q.CREATE_BUG_IMAGE, id=img_id, data=req.image_base64)
            base = (settings.public_base_url or str(request.base_url)).rstrip("/")
            base = base.replace("http://", "https://")   # GitHub only proxies https
            body.append(f"\n\n![screenshot]({base}/bug-image/{img_id})")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Bug screenshot store failed (non-fatal): %s", exc)

    async with httpx.AsyncClient(timeout=20) as client:
        meta = []
        if req.app_version: meta.append(f"app: `{req.app_version}`")
        if req.device: meta.append(f"device: `{req.device}`")
        meta.append(f"user: `{user_id}`")
        body.append("\n\n---\n" + " · ".join(meta) + "\n_Reported from the app._")

        title = (req.title.strip() or (req.description.strip()[:60] or "Bug report")).splitlines()[0]
        try:
            issue = await client.post(
                f"{api}/issues", headers=headers,
                json={"title": f"[app] {title}", "body": "".join(body)},
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=502, detail=f"GitHub nedostupný: {exc}") from exc

    if issue.status_code not in (200, 201):
        raise HTTPException(status_code=502,
                            detail=f"GitHub API {issue.status_code}: {issue.text[:200]}")
    data = issue.json()
    return BugReportResponse(url=data["html_url"], number=data["number"])


@app.get("/stats/extraction", summary="How image captures were extracted: on-device OCR vs vision")
async def extraction_stats(user_id: str = Depends(get_current_user)) -> dict:
    """Share of image captures that took the cheap path (device OCR → fast text
    model) instead of a vision call. Only captures made since the OCR path
    shipped carry the marker."""
    async with get_session() as session:
        rows = [r async for r in await session.run(Q.EXTRACTION_PATH_STATS, uid=user_id)]
    counts = {r["path"]: r["n"] for r in rows}
    ocr, vision = counts.get("ocr", 0), counts.get("vision", 0)
    total = ocr + vision
    return {"ocr": ocr, "vision": vision, "total": total,
            "ocr_share": round(ocr / total, 3) if total else 0.0}


@app.get("/bug-image/{img_id}", summary="Serve a stored bug screenshot (public, unguessable id)")
async def bug_image(img_id: str) -> Response:
    """Public so GitHub can render the screenshot in the issue. The id is an
    unguessable uuid; there is nothing sensitive to enumerate."""
    if not img_id.isalnum():
        raise HTTPException(status_code=400, detail="Bad id.")
    async with get_session() as session:
        rec = await (await session.run(Q.GET_BUG_IMAGE, id=img_id)).single()
    if rec is None or not rec["data"]:
        raise HTTPException(status_code=404, detail="Not found.")
    try:
        raw = base64.b64decode(rec["data"])
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="Corrupt image.") from exc
    return Response(content=raw, media_type="image/jpeg",
                    headers={"Cache-Control": "public, max-age=31536000"})


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post(
    "/analyze-capture",
    response_model=AnalyzeCaptureResponse,
    summary="Upload image, extract attributes, find links",
)
@_one_at_a_time(_capture_hash)
async def analyze_capture(
    req: AnalyzeCaptureRequest,
    background: BackgroundTasks,
    user_id: str = Depends(get_current_user),
) -> AnalyzeCaptureResponse:
    """
    1. Extract attributes via Claude Vision.
    2. Generate embedding via Voyage AI.
    3. Persist the new Capture + its entities to Neo4j.
    4. Find similar existing captures via 4 Cypher queries.
    5. Persist LINKED_TO relationships.
    6. Return capture_id, attributes and linked captures.
    """
    t0 = time.perf_counter()
    stages = _Stages()

    if not req.image_base64 and not (req.ocr_text or "").strip():
        raise HTTPException(status_code=422, detail="Chybí obrázek i přečtený text.")
    # Text path: the device read the image itself, so send only what it read.
    use_ocr = not req.image_base64 and bool((req.ocr_text or "").strip())

    # ── Deduplication — check if this exact image was already uploaded ────────
    image_hash = _capture_hash(req)
    async with get_session() as session:
        dup_result = await session.run(Q.GET_CAPTURE_BY_HASH, image_hash=image_hash, uid=user_id)
        dup_record = await dup_result.single()
        if dup_record is not None:
            node = dup_record["c"]
            logger.info("Duplicate image detected (hash=%s), returning existing capture", image_hash[:12])
            attrs = ExtractedAttributes(
                title=node.get("title", ""),
                summary=node.get("summary", ""),
                raw_text=node.get("raw_text", ""),
                language=node.get("language", "en"),
                sentiment=node.get("sentiment", "neutral"),
                confidence=node.get("confidence", 1.0),
            )
            # Return existing capture — no Claude call, no Neo4j write
            return AnalyzeCaptureResponse(
                capture_id=node["id"],
                attributes=attrs,
                embedding_dim=len(node.get("embedding") or []),
                linked_to=[],
                processing_ms=int((time.perf_counter() - t0) * 1000),
            )
    stages.mark("dedup")

    # ── Extract ───────────────────────────────────────────────────────────────
    try:
        if use_ocr:
            attributes: ExtractedAttributes = await asyncio.to_thread(
                extractAttributesFromScreenshotText, req.ocr_text or "", lang=req.lang
            )
        else:
            attributes = await asyncio.to_thread(
                extractAttributes, req.image_base64, req.image_mime, lang=req.lang
            )
    except anthropic.AuthenticationError as exc:
        raise HTTPException(status_code=401, detail="Invalid Anthropic API key") from exc
    except anthropic.RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Claude API rate limit exceeded") from exc
    except anthropic.APIError as exc:
        raise HTTPException(status_code=502, detail=f"Claude API error: {exc}") from exc
    stages.mark("extract")

    # ── Embed ─────────────────────────────────────────────────────────────────
    embed_text = f"{attributes.title} {attributes.summary} {' '.join(attributes.topics)}"
    embedding = await asyncio.to_thread(getEmbedding, embed_text)
    stages.mark("embed")

    # ── Build Capture node ────────────────────────────────────────────────────
    capture = CaptureNode(
        image_hash=image_hash,
        attributes=attributes,
        embedding=embedding,
    )

    # ── Persist to Neo4j ──────────────────────────────────────────────────────
    try:
        await _persist_capture(capture, user_id)
        # Which extractor produced this record — lets us measure how much of the
        # image traffic the cheap on-device-OCR path absorbs.
        async with get_session() as session:
            await session.run(Q.SET_EXTRACTION_PATH, id=capture.id,
                              path="ocr" if use_ocr else "vision")
            if req.camera:
                await session.run(Q.SET_CAPTURE_CAMERA, id=capture.id, camera=req.camera[:120])
    except Exception as exc:
        logger.error("Neo4j persist error: %s", exc)
        raise HTTPException(status_code=503, detail=f"Database error: {exc}") from exc
    logger.info("analyze-capture via %s path (%s)", "OCR" if use_ocr else "vision",
                capture.id[:8])

    # ── Capture location (place-anchored memory) ──────────────────────────────
    if req.lat is not None and req.lon is not None:
        try:
            async with get_session() as session:
                await session.run(
                    Q.SET_CAPTURE_LOCATION, id=capture.id,
                    lat=req.lat, lon=req.lon,
                    place=req.place or "", locality=req.locality or "",
                    captured_at=req.captured_at,
                )
                if req.place:
                    await session.run(
                        Q.UPSERT_LOCATION, id=capture.id, name=req.place,
                        locality=req.locality or "", lat=req.lat, lon=req.lon,
                    )
        except Exception as exc:
            logger.warning("Location persist failed (non-fatal): %s", exc)
    stages.mark("persist")

    # ── Find similar captures ─────────────────────────────────────────────────
    try:
        linked = await findSimilarCaptures(
            capture.id, attributes, embedding
        )
        await persistLinks(capture.id, linked)
    except Exception as exc:
        logger.warning("Link engine error (non-fatal): %s", exc)
        linked = []
    stages.mark("link")

    # ── Auto-maintenance: record source + group into a Subject branch ─────────
    subject_name = None
    try:
        subject_name = await _auto_group_on_upload(
            capture.id, attributes.title, attributes.summary,
            attributes.raw_text, embedding, user_id,
        )
    except Exception as exc:
        logger.warning("Auto-group on upload failed (non-fatal): %s", exc)
    stages.mark("group")
    stages.log("image", capture.id)

    # Personalised summary in the context of the user's own brain — written
    # after the response; it appears in the capture's detail.
    background.add_task(
        _attach_context,
        capture.id, attributes.kind or "photo", attributes.title, attributes.summary,
        attributes.raw_text, linked, user_id,
    )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    # Rewrite the documents this capture just made out of date, after the
    # response — so opening the topic later is instant, not a 10s model wait.
    background.add_task(_precompute_topic_docs, user_id, attributes.topics, req.lang)
    background.add_task(_drain_pending_embeddings, user_id)

    return AnalyzeCaptureResponse(
        capture_id=capture.id,
        attributes=attributes,
        embedding_dim=len(embedding),
        linked_to=linked,
        processing_ms=elapsed_ms,
        subject_name=subject_name,
    )


# ── Analyze a URL (link upload) ───────────────────────────────────────────────

# Site "chrome" that pollutes a scrape: navigation, menus, headers, footers,
# sidebars, forms, scripts. Dropped whole (with contents) before flattening so
# the model — and the stored text — see the article, not the menu.
_CHROME_TAGS = (
    "script", "style", "noscript", "nav", "header", "footer", "aside",
    "form", "svg", "button", "select", "template", "dialog", "iframe",
)


def _jsonld_content(html: str) -> str:
    """Clean recipe/article text from schema.org JSON-LD, when the page ships it.

    Recipe JSON-LD carries `recipeIngredient` (already "500 g potatoes") and
    `recipeInstructions` — far cleaner than scraping the rendered page, and it
    gives us ingredient amounts for free. Returns "" when there's no usable
    structured data."""
    import json as _json

    def walk(obj):
        """Yield every dict in a nested JSON-LD structure (@graph, arrays)."""
        if isinstance(obj, dict):
            yield obj
            for v in obj.values():
                yield from walk(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from walk(v)

    def types(node) -> set[str]:
        t = node.get("@type", "")
        return {t.lower()} if isinstance(t, str) else {str(x).lower() for x in t}

    def as_text(step) -> str:
        if isinstance(step, str):
            return step.strip()
        if isinstance(step, dict):
            return (step.get("text") or step.get("name") or "").strip()
        return ""

    for block in _re.findall(
        r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html, _re.I | _re.S,
    ):
        try:
            data = _json.loads(block.strip())
        except (_json.JSONDecodeError, ValueError):
            continue
        for node in walk(data):
            if not isinstance(node, dict):
                continue
            if "recipe" in types(node):
                parts = []
                if node.get("name"):
                    parts.append(str(node["name"]).strip())
                if node.get("description"):
                    parts.append(str(node["description"]).strip())
                ings = [str(i).strip() for i in node.get("recipeIngredient", []) if str(i).strip()]
                if ings:
                    parts.append("Ingredients:\n" + "\n".join(f"- {i}" for i in ings))
                steps = [as_text(s) for s in node.get("recipeInstructions", [])]
                steps = [s for s in steps if s]
                if steps:
                    parts.append("Steps:\n" + "\n".join(f"{n}. {s}" for n, s in enumerate(steps, 1)))
                if ings or steps:
                    return "\n\n".join(parts).strip()
    return ""


def _parse_html(html: str) -> tuple[dict, str]:
    """Extract title/OG/meta signals and a cleaned text dump from raw HTML.

    Prefers structured data (JSON-LD recipe/article) and the main content
    region, and strips site chrome (nav/menu/header/footer) so the result is the
    article — not the surrounding navigation."""
    def meta(prop: str, attr: str = "property") -> str:
        m = _re.search(
            rf'<meta[^>]+{attr}=["\']{_re.escape(prop)}["\'][^>]+content=["\']([^"\']+)',
            html, _re.I,
        ) or _re.search(
            rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+{attr}=["\']{_re.escape(prop)}["\']',
            html, _re.I,
        )
        return m.group(1).strip() if m else ""

    title_m = _re.search(r"<title[^>]*>(.*?)</title>", html, _re.I | _re.S)
    signals = {
        "page title": title_m.group(1).strip() if title_m else "",
        "og:title": meta("og:title"),
        "og:description": meta("og:description"),
        "og:site_name": meta("og:site_name"),
        "description": meta("description", attr="name"),
        # For the source page's preview card, not the model — analyze_url pops it
        # out before prompting (an image URL in the prompt is wasted tokens).
        "og:image": meta("og:image") or meta("twitter:image", attr="name"),
    }

    # 1) Best case: clean structured data (recipe ingredients+steps, etc.).
    structured = _jsonld_content(html)

    # 2) Otherwise flatten the page, but first drop chrome and prefer the main
    #    content region so menus/sidebars don't drown the article.
    body = html
    for tag in _CHROME_TAGS:
        body = _re.sub(rf"<{tag}\b[^>]*>.*?</{tag}>", " ", body, flags=_re.I | _re.S)
    main_m = (
        _re.search(r"<main\b[^>]*>(.*?)</main>", body, _re.I | _re.S)
        or _re.search(r"<article\b[^>]*>(.*?)</article>", body, _re.I | _re.S)
    )
    if main_m and len(main_m.group(1)) > 400:
        body = main_m.group(1)

    text = _re.sub(r"<[^>]+>", " ", body)
    text = _re.sub(r"&(nbsp|amp|quot|#39|lt|gt);", " ", text)
    text = _re.sub(r"\s+", " ", text).strip()

    # Lead with the structured content when we have it — it's the cleanest signal.
    if structured:
        text = (structured + "\n\n" + text)[:8000]
    return signals, text


_TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_adgroup", "utm_term",
    "utm_content", "gclid", "gbraid", "wbraid", "gad_source", "gad_campaignid",
    "tracking", "fbclid", "msclkid", "_ga", "mc_cid", "mc_eid",
}


def _abs_url(candidate: str, page_url: str) -> str:
    """og:image is often relative ("/img/hero.jpg") or protocol-relative — the
    app needs an absolute URL it can load directly."""
    from urllib.parse import urljoin
    candidate = (candidate or "").strip()
    if not candidate:
        return ""
    if candidate.startswith("//"):
        return "https:" + candidate
    return urljoin(page_url, candidate)


def _strip_tracking(url: str) -> str:
    """Drop ad/tracking query params so the same product = the same capture."""
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    p = urlsplit(url)
    kept = [(k, v) for k, v in parse_qsl(p.query) if k.lower() not in _TRACKING_PARAMS]
    return urlunsplit((p.scheme, p.netloc, p.path, urlencode(kept), ""))


def _url_slug_text(url: str) -> str:
    """Readable text from the URL path — fallback when the page can't be fetched.
    'Apple-MacBook-Pro-14-M5-16GB-512GB-…' → 'Apple MacBook Pro 14 M5 16GB 512GB …'"""
    from urllib.parse import urlsplit, unquote
    segs = [s for s in unquote(urlsplit(url).path).split("/") if s]
    slug = " ".join(segs[-2:]) if segs else ""
    return _re.sub(r"\s+", " ", _re.sub(r"[-_+]+", " ", slug)).strip()


def _youtube_content(html: str) -> str:
    """Pull the video title + full description out of a YouTube watch page.
    The description lives in `ytInitialPlayerResponse` (JSON), not the visible
    HTML, so the generic text scrape misses it."""
    import json as _json
    out = []
    tm = _re.search(r'"title":\s*"((?:\\.|[^"\\])*)"', html)
    dm = _re.search(r'"shortDescription":\s*"((?:\\.|[^"\\])*)"', html)
    for m in (tm, dm):
        if not m:
            continue
        try:
            out.append(_json.loads('"' + m.group(1) + '"'))
        except Exception:  # noqa: BLE001
            out.append(m.group(1).encode().decode("unicode_escape", "ignore"))
    return "\n\n".join(t for t in out if t).strip()


async def _fetch_page(url: str) -> tuple[dict, str]:
    """Fetch a page with realistic browser headers (avoids most bot-blocking 403s)."""
    import httpx
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "cs-CZ,cs;q=0.9,en;q=0.8",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Upgrade-Insecure-Requests": "1",
    }
    async with httpx.AsyncClient(follow_redirects=True, timeout=15.0, headers=headers) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        signals, text = _parse_html(resp.text)
        # YouTube renders content client-side; lift the real title + description
        # from the embedded JSON so the model has something substantial to work on.
        if _re.search(r"(?:^|\.)(youtube\.com|youtu\.be)", url, _re.I):
            yt = _youtube_content(resp.text)
            if yt:
                text = (yt + "\n\n" + text)[:8000]
        return signals, text


@app.post("/analyze-url", response_model=AnalyzeCaptureResponse,
          summary="Save a web link: fetch, extract, embed, link")
@_one_at_a_time(_url_hash)
async def analyze_url(
    req: AnalyzeUrlRequest,
    background: BackgroundTasks,
    user_id: str = Depends(get_current_user),
) -> AnalyzeCaptureResponse:
    """
    Second upload option (besides images): the user shares a URL.
    Fetches the page, extracts content via Claude (text), then runs the SAME
    pipeline as an image capture — embedding, linking, auto-grouping into a
    Subject branch. The capture's `source` is the site domain and the original
    URL is stored for one-tap reopening.
    """
    t0 = time.perf_counter()
    stages = _Stages()
    url = _canonical_url(req.url)
    m = _re.search(r"https?://(?:www\.)?([^/]+)", url)
    domain = (m.group(1) if m else "").lower()

    # ── Dedup: same URL already saved? ────────────────────────────────────────
    url_hash = _url_hash(req)
    async with get_session() as session:
        dup = await (await session.run(Q.GET_CAPTURE_BY_HASH, image_hash=url_hash, uid=user_id)).single()
        if dup is not None:
            node = dup["c"]
            logger.info("Duplicate URL (%s) — returning existing capture", url[:60])
            attrs = ExtractedAttributes(
                title=node.get("title", ""), summary=node.get("summary", ""),
                language=node.get("language", "en"),
            )
            return AnalyzeCaptureResponse(
                capture_id=node["id"], attributes=attrs,
                embedding_dim=len(node.get("embedding") or []),
                processing_ms=int((time.perf_counter() - t0) * 1000),
            )
    stages.mark("dedup")

    # ── Fetch the page — with graceful fallback to the URL slug ───────────────
    signals: dict = {}
    text = ""
    try:
        signals, text = await _fetch_page(url)
    except Exception as exc:
        # Bot-blocking (403), timeouts, JS-only pages → derive from the URL slug.
        # A product slug like "Apple-MacBook-Pro-14-M5-16GB-512GB" is informative.
        logger.warning("Page fetch failed (%s) — falling back to URL slug", exc)

    if not text and not any(signals.values()):
        slug = _url_slug_text(url)
        if not slug:
            raise HTTPException(
                status_code=400,
                detail="Stránku se nepodařilo načíst a z adresy nelze nic odvodit.",
            )
        signals = {"url path": slug, "site": domain}
        text = slug

    # Preview metadata for the source page — kept out of the model prompt.
    og_image = _abs_url(signals.pop("og:image", "") or "", url)
    site_name = signals.get("og:site_name") or domain
    page_desc = signals.get("og:description") or signals.get("description") or ""
    stages.mark("fetch")

    # ── Extract attributes via Claude (text), then run the standard pipeline ──
    try:
        attributes = await asyncio.to_thread(
            extractAttributesFromText, text, url, signals, lang=req.lang
        )
    except anthropic.APIError as exc:
        raise HTTPException(status_code=502, detail=f"Claude API error: {exc}") from exc
    stages.mark("extract")

    embed_text = f"{attributes.title} {attributes.summary} {' '.join(attributes.topics)}"
    embedding = await asyncio.to_thread(getEmbedding, embed_text)
    stages.mark("embed")

    capture = CaptureNode(image_hash=url_hash, attributes=attributes, embedding=embedding)
    try:
        await _persist_capture(capture, user_id)
        async with get_session() as session:
            await session.run(Q.SET_CAPTURE_URL, id=capture.id, url=url)
            await session.run(Q.SET_CAPTURE_PREVIEW, id=capture.id, og_image=og_image,
                              site_name=site_name, page_description=page_desc[:400])
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}") from exc
    stages.mark("persist")

    try:
        linked = await findSimilarCaptures(capture.id, attributes, embedding)
        await persistLinks(capture.id, linked)
    except Exception as exc:
        logger.warning("Link engine error (non-fatal): %s", exc)
        linked = []
    stages.mark("link")

    subject_name = None
    try:
        subject_name = await _auto_group_on_upload(
            capture.id, attributes.title, attributes.summary,
            attributes.raw_text, embedding, user_id, source_hint=domain or None,
        )
    except Exception as exc:
        logger.warning("Auto-group on upload failed (non-fatal): %s", exc)
    stages.mark("group")
    stages.log("url", capture.id)

    # Personalised summary in the context of the user's own brain — written
    # after the response; it appears in the capture's detail.
    background.add_task(
        _attach_context,
        capture.id, "link", attributes.title, attributes.summary,
        attributes.summary, linked, user_id,
    )

    # Rewrite the documents this capture just made out of date, after the
    # response — so opening the topic later is instant, not a 10s model wait.
    background.add_task(_precompute_topic_docs, user_id, attributes.topics, req.lang)
    background.add_task(_drain_pending_embeddings, user_id)

    return AnalyzeCaptureResponse(
        capture_id=capture.id,
        attributes=attributes,
        embedding_dim=len(embedding),
        linked_to=linked,
        processing_ms=int((time.perf_counter() - t0) * 1000),
        subject_name=subject_name,
    )


def _contextual_summary_blocking(kind: str, title: str, summary: str, content: str,
                                 neighbours: list[tuple[str, str]]) -> str:
    """A short 'in context of your brain' summary that weaves in how this capture
    connects to the user's related saved items. Markdown (bold + '-' bullets)."""
    if not neighbours:
        return ""
    listing = "\n".join(f"- {t}: {s}"[:220] for t, s in neighbours[:5])
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    resp = client.messages.create(
        model=settings.claude_model,
        max_tokens=500,
        system=(
            "You write a short 'in context' summary for something a person just "
            "saved to their second brain. You get the item plus the related items "
            "already in their brain. Write 1-2 short paragraphs, in the item's "
            "language, that: (1) give the gist of the item concisely; (2) WEAVE IN "
            "how it connects to their related saved items, naming them naturally "
            "(e.g. 'your dream X you saved', 'the Y you noted via a screenshot'); "
            "(3) may add 2-4 genuinely useful extra tips as '- ' bullet lines when "
            "it helps. Use **bold** for the few most important phrases. Concrete, "
            "warm, skimmable. No preamble like 'this shows'."
        ),
        messages=[{"role": "user", "content":
                   f"New {kind or 'item'}: {title}\nGist: {summary}\n"
                   f"{('Content: ' + content[:1200]) if content else ''}\n\n"
                   f"Related items already in their brain:\n{listing}"}],
    )
    return next((b.text for b in resp.content if b.type == "text"), "").strip()


async def _attach_context(capture_id: str, kind: str, title: str, summary: str,
                          content: str, linked: list, user_id: str) -> None:
    """Generate + store the personalised contextual summary for a capture that
    linked to related notes. Runs AFTER the upload response (it was half of the
    wait); the detail view reads it from the database. Non-fatal."""
    if not linked:
        return
    t0 = time.perf_counter()
    try:
        loop = asyncio.get_running_loop()
        pairs = [(l.title, l.summary) for l in linked[:5]]
        ctx = await loop.run_in_executor(
            None, _contextual_summary_blocking, kind, title, summary, content, pairs)
        if ctx:
            async with get_session() as s:
                await s.run(Q.SET_CAPTURE_CONTEXT, id=capture_id, context=ctx)
            logger.info("context %s stored after %.0fms",
                        capture_id[:8], (time.perf_counter() - t0) * 1000)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Context summary failed (non-fatal): %s", exc)


@app.post("/analyze-note", response_model=AnalyzeCaptureResponse,
          summary="Save a typed/dictated note: extract, embed, link")
@_one_at_a_time(_note_hash)
async def analyze_note(
    req: AnalyzeNoteRequest,
    background: BackgroundTasks,
    user_id: str = Depends(get_current_user),
) -> AnalyzeCaptureResponse:
    """Third capture type (besides images and URLs): the user's own note. Runs the
    same pipeline — faithful extraction, embedding, linking, auto-grouping."""
    t0 = time.perf_counter()
    stages = _Stages()
    note = req.text.strip()
    if not note:
        raise HTTPException(status_code=400, detail="Prázdná poznámka.")

    # Dedup identical notes.
    note_hash = _note_hash(req)
    async with get_session() as session:
        dup = await (await session.run(Q.GET_CAPTURE_BY_HASH, image_hash=note_hash, uid=user_id)).single()
        if dup is not None:
            node = dup["c"]
            attrs = ExtractedAttributes(title=node.get("title", ""), summary=node.get("summary", ""))
            return AnalyzeCaptureResponse(
                capture_id=node["id"], attributes=attrs,
                embedding_dim=len(node.get("embedding") or []),
                processing_ms=int((time.perf_counter() - t0) * 1000),
            )
    stages.mark("dedup")

    try:
        attributes = await asyncio.to_thread(extractAttributesFromNote, note, lang=req.lang)
    except anthropic.APIError as exc:
        raise HTTPException(status_code=502, detail=f"Claude API error: {exc}") from exc
    stages.mark("extract")

    embed_text = f"{attributes.title} {attributes.summary} {' '.join(attributes.topics)}"
    embedding = await asyncio.to_thread(getEmbedding, embed_text)
    stages.mark("embed")

    capture = CaptureNode(image_hash=note_hash, attributes=attributes, embedding=embedding)
    try:
        await _persist_capture(capture, user_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}") from exc
    stages.mark("persist")

    try:
        linked = await findSimilarCaptures(capture.id, attributes, embedding)
        await persistLinks(capture.id, linked)
    except Exception as exc:
        logger.warning("Link engine error (non-fatal): %s", exc)
        linked = []
    stages.mark("link")

    subject_name = None
    try:
        subject_name = await _auto_group_on_upload(
            capture.id, attributes.title, attributes.summary,
            attributes.raw_text, embedding, user_id, source_hint="note",
        )
    except Exception as exc:
        logger.warning("Auto-group on upload failed (non-fatal): %s", exc)
    stages.mark("group")
    stages.log("note", capture.id)

    # Personalised summary in the context of the user's own brain — written
    # after the response; it appears in the capture's detail.
    background.add_task(
        _attach_context,
        capture.id, attributes.kind, attributes.title, attributes.summary,
        attributes.raw_text, linked, user_id,
    )

    # Rewrite the documents this capture just made out of date, after the
    # response — so opening the topic later is instant, not a 10s model wait.
    background.add_task(_precompute_topic_docs, user_id, attributes.topics, req.lang)
    background.add_task(_drain_pending_embeddings, user_id)

    return AnalyzeCaptureResponse(
        capture_id=capture.id, attributes=attributes, embedding_dim=len(embedding),
        linked_to=linked, processing_ms=int((time.perf_counter() - t0) * 1000),
        subject_name=subject_name,
    )


@app.get("/captures/recent", response_model=SearchResponse,
         summary="Most-recently-added captures (browse list)")
async def recent_captures(
    limit: int = 12,
    user_id: str = Depends(get_current_user),
) -> SearchResponse:
    """The 'Recent logs' list shown in search before the user types anything.
    Declared before /captures/{capture_id} so 'recent' isn't taken as an id."""
    limit = max(1, min(limit, 50))
    async with get_session() as session:
        rec = await session.run(Q.RECENT_CAPTURES, uid=user_id, limit=limit)
        rows = [r async for r in rec]
    results = [
        SearchResult(
            capture_id=r["id"],
            title=r["title"] or "",
            summary=r["summary"] or "",
            score=1.0,
            created_at=_to_native(r["created_at"]),
            category=next((t for t in (r["topics"] or []) if t in DOMAIN_TOPICS), ""),
            capture_type=r["capture_type"] or "",
        )
        for r in rows
    ]
    return SearchResponse(query="", results=results, total=len(results), facets={})


def _attrs_from_node(node, record) -> ExtractedAttributes:
    """A stored Capture node (+ its topics/people/places from the record) back
    into ExtractedAttributes — shared by the detail and the export."""
    return ExtractedAttributes(
        title=node.get("title", "") or "",
        summary=node.get("summary", "") or "",
        raw_text=node.get("raw_text", "") or "",
        capture_type=node.get("capture_type") or CaptureType.unknown,
        language=node.get("language", "en") or "en",
        sentiment=node.get("sentiment", "neutral") or "neutral",
        confidence=node.get("confidence", 1.0) if node.get("confidence") is not None else 1.0,
        topics=[t for t in (record.get("topics") or []) if t],
        people=[p for p in (record.get("people") or []) if p],
        places=[pl for pl in (record.get("places") or []) if pl],
        kind=node.get("kind", "") or "",
        author=node.get("author", "") or "",
        extra={
            k: v for k, v in (
                ("url", node.get("url")),
                ("og_image", node.get("og_image")),
                ("site_name", node.get("site_name")),
                ("page_description", node.get("page_description")),
            ) if v
        },
    )


@app.get(
    "/captures/{capture_id}",
    response_model=CaptureDetailResponse,
    summary="Get a capture and all its connections",
)
async def get_capture(
    capture_id: str,
    user_id: str = Depends(get_current_user),
) -> CaptureDetailResponse:
    """Retrieve a single Capture node + all LINKED_TO relationships."""
    async with get_session() as session:
        # Fetch capture
        result = await session.run(Q.GET_CAPTURE_BY_ID, id=capture_id, uid=user_id)
        record = await result.single()
        if record is None:
            raise HTTPException(status_code=404, detail=f"Capture '{capture_id}' not found")

        node = record["c"]

        # Parse attributes — topics/people/places come from related nodes in graph
        attrs = _attrs_from_node(node, record)
        capture = CaptureNode(
            id=node["id"],
            # Read the stored creation time — without this, CaptureNode's
            # default_factory stamps *now*, so every detail showed today's date.
            created_at=_to_native(node.get("created_at")) or datetime.utcnow(),
            image_hash=node.get("image_hash", ""),
            attributes=attrs,
            embedding=list(node.get("embedding") or []),
        )

        # Fetch connections with shared topics and other capture info
        conn_result = await session.run(Q.GET_CAPTURE_CONNECTIONS, id=capture_id)
        raw_connections: list[CaptureLink] = []
        async for row in conn_result:
            try:
                lt = LinkType(row.get("link_type") or "TOPIC_OVERLAP")
            except ValueError:
                lt = LinkType.topic_overlap

            shared = [t for t in (row.get("shared_topics") or []) if t]

            raw_connections.append(
                CaptureLink(
                    source_id=capture_id,
                    target_id=row.get("other_id") or "",
                    link_type=lt,
                    strength=float(row.get("strength") or 0.0),
                    other_title=row.get("other_title") or "",
                    other_summary=row.get("other_summary") or "",
                    shared_topics=shared,
                    reasons=[r for r in (row.get("reasons") or []) if r],
                    rel_kind=row.get("rel_kind") or "",
                    rel_why=row.get("rel_why") or "",
                )
            )

        # No post-filtering needed: the evidence-accumulation engine already
        # produces honest, comparable strengths. The UI tiers links into
        # "silné / slabší" by strength, so weak links are simply ranked lower.
        connections = sorted(raw_connections, key=lambda c: c.strength, reverse=True)

        # Subject branch: is this capture one source of a grouped real-world thing?
        subject = None
        try:
            subj_result = await session.run(Q.GET_CAPTURE_SUBJECT, id=capture_id)
            subj_rec = await subj_result.single()
            if subj_rec is not None:
                siblings = [
                    SubjectSibling(
                        id=s["id"],
                        title=s.get("title") or "",
                        source=s.get("source") or "",
                    )
                    for s in (subj_rec.get("siblings") or [])
                    if s and s.get("id") != capture_id  # exclude self
                ]
                subject = SubjectInfo(
                    subject_id=subj_rec["subject_id"],
                    name=subj_rec.get("subject_name") or "",
                    kind=subj_rec.get("subject_kind") or "",
                    siblings=siblings,
                )
        except Exception as exc:
            logger.debug("Subject lookup failed for %s: %s", capture_id[:8], exc)

        # Capture location (place-anchored memory), if present.
        location = None
        if node.get("lat") is not None and node.get("lon") is not None:
            location = LocationInfo(
                lat=float(node["lat"]), lon=float(node["lon"]),
                place=node.get("place") or "", locality=node.get("locality") or "",
                captured_at=node.get("captured_at"),
            )

    return CaptureDetailResponse(capture=capture, connections=connections,
                                 subject=subject, location=location,
                                 context=node.get("context", "") or "",
                                 camera=node.get("camera", "") or "",
                                 note=node.get("note", "") or "")


@app.delete("/captures/{capture_id}", summary="Delete a capture")
async def delete_capture(capture_id: str, user_id: str = Depends(get_current_user)):
    """Remove a capture and all its relationships (scoped to the owner)."""
    async with get_session() as session:
        result = await session.run(Q.DELETE_CAPTURE, id=capture_id, uid=user_id)
        deleted = (await result.consume()).counters.nodes_deleted
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Záznam nenalezen.")
    return {"deleted": capture_id}


@app.patch("/captures/{capture_id}", response_model=CaptureDetailResponse,
           summary="Edit a capture's title / summary")
async def update_capture(
    capture_id: str,
    req: UpdateCaptureRequest,
    user_id: str = Depends(get_current_user),
) -> CaptureDetailResponse:
    """Manual edit of the user-facing text. The embedding is refreshed so search
    and linking reflect the change."""
    async with get_session() as session:
        rec = await (await session.run(Q.GET_CAPTURE_BY_ID, id=capture_id, uid=user_id)).single()
        if rec is None:
            raise HTTPException(status_code=404, detail="Záznam nenalezen.")
        node = rec["c"]
        topics = [t for t in (rec.get("topics") or []) if t]

    old_title, old_summary = node.get("title", "") or "", node.get("summary", "") or ""
    title = old_title if req.title is None else (req.title.strip() or old_title)
    summary = old_summary if req.summary is None else req.summary.strip()
    async with get_session() as session:
        if title != old_title or summary != old_summary:
            embedding = await asyncio.to_thread(
                getEmbedding, f"{title} {summary} {' '.join(topics)}")
            await session.run(Q.UPDATE_CAPTURE_TEXT, id=capture_id, uid=user_id,
                              title=title, summary=summary, embedding=embedding)
        if req.note is not None:
            await session.run(Q.SET_CAPTURE_NOTE, id=capture_id, uid=user_id,
                              note=req.note.strip()[:4000])
        if req.url is not None:
            await session.run(Q.SET_CAPTURE_URL, id=capture_id, url=req.url.strip())
        if req.clear_location:
            await session.run(Q.CLEAR_CAPTURE_LOCATION, id=capture_id, uid=user_id)
    return await get_capture(capture_id, user_id)


@app.post("/captures/{capture_id}/reanalyze", response_model=CaptureDetailResponse,
          summary="Re-extract a capture from its source (URL or note text)")
async def reanalyze_capture(
    capture_id: str,
    req: ReanalyzeRequest,
    user_id: str = Depends(get_current_user),
) -> CaptureDetailResponse:
    """Re-run extraction against whatever source the capture has — a photo (the
    client re-sends the on-device image), the web page (re-fetched), or the note
    text. Handy when an early extraction was poor, or to refresh old captures
    with an improved extractor."""
    async with get_session() as session:
        rec = await (await session.run(Q.GET_CAPTURE_BY_ID, id=capture_id, uid=user_id)).single()
        if rec is None:
            raise HTTPException(status_code=404, detail="Záznam nenalezen.")
        node = rec["c"]

    url = node.get("url") or ""
    raw_text = node.get("raw_text") or ""

    if req.image_base64:
        # Photo: re-run vision extraction on the image the device sent back.
        try:
            attrs = await asyncio.to_thread(
                extractAttributes, req.image_base64, req.image_mime, lang=req.lang
            )
        except anthropic.APIError as exc:
            raise HTTPException(status_code=502, detail=f"Claude API error: {exc}") from exc
    elif url:
        signals: dict = {}
        text = ""
        try:
            signals, text = await _fetch_page(url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reanalyze fetch failed (%s) — using URL slug", exc)
        if not text and not any(signals.values()):
            slug = _url_slug_text(url)
            if not slug:
                raise HTTPException(status_code=400, detail="Stránku se nepodařilo načíst.")
            signals, text = {"url path": slug, "site": ""}, slug
        try:
            attrs = await asyncio.to_thread(
                extractAttributesFromText, text, url, signals, lang=req.lang
            )
        except anthropic.APIError as exc:
            raise HTTPException(status_code=502, detail=f"Claude API error: {exc}") from exc
    elif raw_text:
        try:
            attrs = await asyncio.to_thread(extractAttributesFromNote, raw_text, lang=req.lang)
        except anthropic.APIError as exc:
            raise HTTPException(status_code=502, detail=f"Claude API error: {exc}") from exc
    else:
        raise HTTPException(
            status_code=422,
            detail="Tento záznam nelze znovu analyzovat (fotku ani zdroj nemáme).",
        )

    embedding = await asyncio.to_thread(
        getEmbedding, f"{attrs.title} {attrs.summary} {' '.join(attrs.topics)}"
    )
    async with get_session() as session:
        await session.run(
            Q.UPDATE_CAPTURE_EXTRACTION, id=capture_id, uid=user_id,
            title=attrs.title, summary=attrs.summary, raw_text=attrs.raw_text,
            language=attrs.language, kind=attrs.kind, author=attrs.author,
            embedding=embedding,
        )
        # Re-wire topics / people / places to match the fresh extraction.
        await session.run(
            "MATCH (c:Capture {id: $id})-[r:HAS_TOPIC|MENTIONS]->() DELETE r", id=capture_id,
        )
        for t in attrs.topics:
            await session.run(Q.UPSERT_TOPIC, name=t, capture_id=capture_id)
        for p in attrs.people:
            await session.run(Q.UPSERT_PERSON, name=p, capture_id=capture_id)
        for pl in attrs.places:
            await session.run(Q.UPSERT_PLACE, name=pl, capture_id=capture_id)
        # Topics + embedding changed, so the old links are stale — rebuild them.
        await session.run("MATCH (c:Capture {id: $id})-[r:LINKED_TO]-() "
                          "WHERE NOT coalesce(r.manual, false) DELETE r", id=capture_id)

    if any(v != 0.0 for v in (embedding or [])[:10]):
        linked = await findSimilarCaptures(capture_id, attrs, embedding)
        if linked:
            await persistLinks(capture_id, linked)

    return await get_capture(capture_id, user_id)


# ── Connections: manual edits + neighbourhood ─────────────────────────────────

@app.post("/captures/{capture_id}/links", response_model=CaptureDetailResponse,
          summary="Connect two records by hand")
async def add_link(
    capture_id: str, req: AddLinkRequest, user_id: str = Depends(get_current_user),
) -> CaptureDetailResponse:
    """A manual link: full strength, marked `manual`, so relinks and re-analysis
    never remove it. Re-adding a link the user had removed lifts that block."""
    async with get_session() as session:
        rec = await (await session.run(Q.ADD_MANUAL_LINK, source_id=capture_id,
                                       target_id=req.target_id, uid=user_id)).single()
    if not rec or rec["n"] == 0:
        raise HTTPException(status_code=404, detail="Záznam nenalezen.")
    return await get_capture(capture_id, user_id)


@app.delete("/captures/{capture_id}/links/{target_id}", summary="Remove a connection")
async def remove_link(capture_id: str, target_id: str,
                      user_id: str = Depends(get_current_user)):
    """Delete the link both ways and remember it (UNLINKED), so the automatic
    linker never draws it again."""
    async with get_session() as session:
        await session.run(Q.REMOVE_LINK, source_id=capture_id, target_id=target_id, uid=user_id)
    return {"ok": True}


@app.get("/captures/{capture_id}/neighborhood", response_model=NeighborhoodResponse,
         summary="The record's connections two hops out")
async def neighborhood(
    capture_id: str,
    max_direct: int = Query(8, ge=1, le=20),
    per_node: int = Query(4, ge=0, le=10),
    user_id: str = Depends(get_current_user),
) -> NeighborhoodResponse:
    nodes: dict[str, NeighborhoodNode] = {}
    edges: list[NeighborhoodEdge] = []
    async with get_session() as session:
        result = await session.run(Q.NEIGHBORHOOD, id=capture_id, uid=user_id,
                                   max_direct=max_direct, per_node=per_node)
        rows = [r async for r in result]
    for r in rows:                                   # direct neighbours first
        nodes[r["id"]] = NeighborhoodNode(id=r["id"], title=r["title"] or "", depth=1)
        edges.append(NeighborhoodEdge(source=capture_id, target=r["id"],
                                      strength=float(r["strength"] or 0.5)))
    for r in rows:                                   # then their neighbours
        for k in r["kids"] or []:
            if k["id"] not in nodes:
                nodes[k["id"]] = NeighborhoodNode(id=k["id"], title=k["title"] or "", depth=2)
            edges.append(NeighborhoodEdge(source=r["id"], target=k["id"],
                                          strength=float(k["s"] or 0.5)))
    # One edge per pair (a cluster reaches the same pair from both ends).
    seen: set[frozenset[str]] = set()
    unique = []
    for e in edges:
        key = frozenset((e.source, e.target))
        if key not in seen:
            seen.add(key)
            unique.append(e)
    return NeighborhoodResponse(center=capture_id, nodes=list(nodes.values()), edges=unique)


# ── Entity navigation (browsable hubs) ───────────────────────────────────────

# Whitelisted label/relationship per entity kind (safe for string injection)
_ENTITY_KIND = {
    "topic":    ("Topic",    "HAS_TOPIC"),
    "person":   ("Person",   "MENTIONS"),
    "place":    ("Place",    "MENTIONS"),
    "location": ("Location", "AT_LOCATION"),   # place-anchored memories
}
_LABEL_TO_KIND = {"Topic": "topic", "Person": "person", "Place": "place", "Location": "location"}


@app.get("/entities", response_model=EntityListResponse,
         summary="Browsable landmarks: most-referenced topics / people / places / subjects")
async def list_entities(
    limit: int = Query(default=30, ge=1, le=200),
    user_id: str = Depends(get_current_user),
) -> EntityListResponse:
    """The 'spine' of navigation — top entities of each type, by capture count."""
    async with get_session() as s:
        async def _collect(query: str, kind: str) -> list[EntityRef]:
            rec = await s.run(query, limit=limit, uid=user_id)
            return [EntityRef(name=r["name"], kind=kind, count=r["cnt"]) async for r in rec]

        topics   = await _collect(Q.LIST_TOPICS, "topic")
        people   = await _collect(Q.LIST_PEOPLE, "person")
        places   = await _collect(Q.LIST_PLACES, "place")
        subjects = await _collect(Q.LIST_SUBJECTS, "subject")

    return EntityListResponse(topics=topics, people=people, places=places, subjects=subjects)


# ── Themes: a few high-level labels that capture the whole brain ──────────────

_THEMES_CACHE: dict[str, tuple[int, list[Theme]]] = {}   # user_id → (capture_count, themes)


def _distill_themes_blocking(topics: list[tuple[str, int]]) -> list[dict]:
    """Group fine-grained topics into 5-7 overarching themes via Claude.
    Returns [{"name": str, "topics": [str, ...]}, …]. Blocking; run in executor."""
    import json as _json
    listing = "\n".join(f"- {name} ({cnt})" for name, cnt in topics)
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    resp = client.messages.create(
        model=settings.claude_model_fast,
        max_tokens=700,
        system=(
            "You organise a personal knowledge base. Given its topics with "
            "frequencies, produce 5-7 high-level themes that together capture the "
            "WHOLE collection — broad, human, non-overlapping. Return ONLY JSON: "
            '[{"name": "<short theme>", "topics": ["<member topic>", ...]}]. '
            "Every input topic belongs to exactly one theme; names are 1-3 words, "
            "in the language most topics use."
        ),
        messages=[{"role": "user", "content": f"Topics:\n{listing}"}],
    )
    raw = next((b.text for b in resp.content if b.type == "text"), "[]").strip()
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        data = _json.loads(raw)
        return [t for t in data if isinstance(t, dict) and t.get("name")]
    except Exception:
        return []


@app.get("/themes", response_model=ThemeListResponse,
         summary="A few high-level themes that capture the whole brain")
async def list_themes(user_id: str = Depends(get_current_user)) -> ThemeListResponse:
    async with get_session() as s:
        cnt_rec = await (await s.run(
            "MATCH (c:Capture) WHERE c.user_id = $uid RETURN count(c) AS n", uid=user_id
        )).single()
        total = cnt_rec["n"] if cnt_rec else 0
        rec = await s.run(Q.LIST_TOPICS, limit=60, uid=user_id)
        topic_counts = [(r["name"], r["cnt"]) async for r in rec]

    # Cache: recompute only when the capture count changes (cheap invalidation).
    cached = _THEMES_CACHE.get(user_id)
    if cached and cached[0] == total:
        return ThemeListResponse(themes=cached[1])

    if not topic_counts:
        return ThemeListResponse(themes=[])

    # Few topics → no distillation needed; they're already a short list.
    if len(topic_counts) <= 8:
        themes = [Theme(name=n.capitalize(), count=c, topics=[n]) for n, c in topic_counts]
        _THEMES_CACHE[user_id] = (total, themes)
        return ThemeListResponse(themes=themes)

    loop = asyncio.get_running_loop()
    try:
        grouped = await loop.run_in_executor(None, _distill_themes_blocking, topic_counts)
    except Exception as exc:
        logger.warning("Theme distillation failed: %s", exc)
        grouped = []

    if not grouped:  # fallback: top topics as-is
        themes = [Theme(name=n.capitalize(), count=c, topics=[n]) for n, c in topic_counts[:8]]
        _THEMES_CACHE[user_id] = (total, themes)
        return ThemeListResponse(themes=themes)

    # Accurate per-theme size: distinct captures across the theme's member topics.
    async with get_session() as s:
        rec = await s.run(
            "UNWIND $themes AS th "
            "OPTIONAL MATCH (c:Capture)-[:HAS_TOPIC]->(t:Topic) "
            "WHERE c.user_id = $uid AND toLower(t.name) IN [x IN th.topics | toLower(x)] "
            "RETURN th.name AS name, count(DISTINCT c) AS cnt",
            themes=[{"name": g["name"], "topics": g.get("topics", [])} for g in grouped],
            uid=user_id,
        )
        counts = {r["name"]: r["cnt"] async for r in rec}

    themes = [
        Theme(name=g["name"], count=counts.get(g["name"], 0), topics=g.get("topics", []))
        for g in grouped
    ]
    themes = [t for t in themes if t.count > 0] or themes
    themes.sort(key=lambda t: t.count, reverse=True)
    _THEMES_CACHE[user_id] = (total, themes)
    return ThemeListResponse(themes=themes)


@app.get("/locations", response_model=LocationListResponse,
         summary="Places where captures were made — memory hubs (with coordinates)")
async def list_locations(
    limit: int = Query(default=100, ge=1, le=500),
    user_id: str = Depends(get_current_user),
) -> LocationListResponse:
    async with get_session() as s:
        rec = await s.run(Q.LIST_LOCATIONS, limit=limit, uid=user_id)
        locs = [
            LocationSummary(
                name=r["name"], locality=r["locality"] or "",
                lat=r["lat"], lon=r["lon"], count=r["cnt"],
            )
            async for r in rec
        ]
    return LocationListResponse(locations=locs)


# ── Journal (captures grouped by day, with an AI-written daily entry) ─────────

_JOURNAL_CACHE: dict[tuple[str, str], tuple[int, str]] = {}   # (uid,date) → (count, entry)


_TOPIC_DOC_MIN_CAPTURES = 3      # below this there's nothing to compile


def _topic_doc_blocking(topic: str, items: list[tuple[str, str, str, str]], lang: str) -> str:
    """Compile a topic's captures into ONE living document.

    The point of the feature: stop making the user re-read 14 logs about coffee.
    This states what they know and where they've landed, so the topic page is
    knowledge — not a list of links. Items are (date, kind, title, summary),
    oldest first, so the model can see how their thinking moved."""
    if not items:
        return ""
    lines = "\n".join(
        f"- [{date}{('/' + kind) if kind else ''}] {title}: {summary}"[:400]
        for date, kind, title, summary in items
    )
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    resp = client.messages.create(
        model=settings.claude_model,      # synthesis quality matters here
        max_tokens=1200,
        system=(
            "You compile a person's own captures on ONE topic into a single living "
            "document — their compiled knowledge, not a list of what they saved.\n\n"
            "Write it as if THEY wrote up everything they know on this topic:\n"
            "- Lead with 1-2 sentences of where they actually stand today.\n"
            "- Then '## ' sections that fit the material. Good ones are usually: "
            "what they've settled on / what they own or chose, what they're still "
            "deciding, and useful specifics worth keeping (numbers, names, prices).\n"
            "- Prefer conclusions over inventory. 'You brew with a V60 and grind on "
            "a Comandante' beats 'You saved 3 links about grinders'.\n"
            "- Where entries conflict or their view changed over time, say so — that "
            "is the most valuable thing you can surface.\n"
            "- Never invent anything not in the captures. No preamble, no '#' title "
            "(the app shows the topic name). Markdown: '## ' headings, '- ' bullets, "
            "**bold** sparingly. Keep it tight — this is a reference, not an essay."
            + (_lang_instruction(lang) if lang else "")
        ),
        messages=[{"role": "user", "content":
                   f"Topic: {topic}\n\nTheir captures, oldest first:\n{lines}"}],
    )
    return next((b.text for b in resp.content if b.type == "text"), "").strip()


def _journal_entry_blocking(date: str, items: list[tuple[str, str, str, str]]) -> str:
    """Write a short, warm journal entry organising a day's captures. Each item
    is (capture_type, kind, title, summary). Markdown; the user's language."""
    if not items:
        return ""
    lines = "\n".join(
        f"- [{ct or 'note'}{('/' + kind) if kind else ''}] {title}: {summary}"[:240]
        for ct, kind, title, summary in items
    )
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    resp = client.messages.create(
        model=settings.claude_model_fast,
        max_tokens=600,
        system=(
            "You are the user's journal writer. Given everything they captured on "
            "a day (photos, notes, saved links), write a short, warm journal entry "
            "for that day IN THEIR LANGUAGE. Organise it naturally under what fits: "
            "what they did / experienced, what they seem proud of or enjoyed, and "
            "anything they're planning next. Use light Markdown — a few **bold** "
            "phrases and short '- ' bullets. Be personal and concrete, never generic; "
            "don't invent things that aren't in the captures. 3-6 sentences or a few "
            "bullets is plenty. Do NOT start with the date or a '#' heading — the app "
            "already shows the date."
        ),
        messages=[{"role": "user", "content": f"Date: {date}\nCaptures that day:\n{lines}"}],
    )
    return next((b.text for b in resp.content if b.type == "text"), "").strip()


@app.get("/journal", response_model=JournalDayList,
         summary="Days that have captures — the journal's table of contents")
async def list_journal(
    limit: int = Query(default=120, ge=1, le=400),
    user_id: str = Depends(get_current_user),
) -> JournalDayList:
    async with get_session() as s:
        rec = await s.run(Q.LIST_JOURNAL_DAYS, uid=user_id, limit=limit)
        days = [
            JournalDay(date=r["date"], count=r["count"], preview=r["preview"] or "")
            async for r in rec
        ]
    return JournalDayList(days=days)


@app.get("/journal/{date}", response_model=JournalEntry,
         summary="A single day: its captures + an AI-written journal entry")
async def journal_day(
    date: str,
    user_id: str = Depends(get_current_user),
) -> JournalEntry:
    if not _re.match(r"^\d{4}-\d{2}-\d{2}$", date):
        raise HTTPException(status_code=400, detail="Datum musí být ve tvaru YYYY-MM-DD.")

    async with get_session() as s:
        rec = await s.run(Q.GET_DAY_CAPTURES, uid=user_id, d=date)
        rows = [r async for r in rec]

    captures = [
        JournalCapture(
            capture_id=r["id"], title=r["title"] or "", summary=r["summary"] or "",
            capture_type=r["capture_type"] or "", kind=r["kind"] or "",
            created_at=_to_native(r["created_at"]),
        )
        for r in rows
    ]
    if not captures:
        return JournalEntry(date=date, entry="", captures=[])

    # Cache the AI entry per day; recompute when that day gains captures.
    cached = _JOURNAL_CACHE.get((user_id, date))
    if cached and cached[0] == len(captures):
        return JournalEntry(date=date, entry=cached[1], captures=captures)

    items = [(c.capture_type, c.kind, c.title, c.summary) for c in captures]
    try:
        loop = asyncio.get_running_loop()
        entry = await loop.run_in_executor(None, _journal_entry_blocking, date, items)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Journal entry generation failed (non-fatal): %s", exc)
        entry = ""
    if entry:
        _JOURNAL_CACHE[(user_id, date)] = (len(captures), entry)
    return JournalEntry(date=date, entry=entry, captures=captures)


@app.get("/topics", response_model=TopicDocList,
         summary="Topics with enough captures to have a living document")
async def list_topic_docs(user_id: str = Depends(get_current_user)) -> TopicDocList:
    async with get_session() as s:
        rec = await s.run(Q.USER_TOPICS, uid=user_id,
                          min_captures=_TOPIC_DOC_MIN_CAPTURES, limit=40)
        rows = [r async for r in rec]
        docs = set()
        for r in rows:
            d = await (await s.run(Q.GET_TOPIC_DOC, uid=user_id, topic=r["name"])).single()
            if d and d["text"]:
                docs.add(r["name"])
    return TopicDocList(topics=[
        TopicDocSummary(topic=r["name"], capture_count=r["cnt"], has_doc=r["name"] in docs)
        for r in rows
    ])


async def _compile_topic_doc(user_id: str, topic: str, lang: str) -> str:
    """Compile and persist a topic's document. Safe to call in the background:
    it never raises, so a failed recompile just leaves the previous text."""
    try:
        async with get_session() as s:
            rec = await s.run(Q.TOPIC_CAPTURES, uid=user_id, topic=topic, limit=60)
            rows = [r async for r in rec]
        if len(rows) < _TOPIC_DOC_MIN_CAPTURES:
            return ""
        items = [
            (str(_to_native(r["created_at"]))[:10], r["kind"] or "",
             r["title"] or "", r["summary"] or "")
            for r in rows
        ]
        loop = asyncio.get_running_loop()
        text = await loop.run_in_executor(None, _topic_doc_blocking, topic, items, lang)
        if text:
            async with get_session() as s:
                await s.run(Q.UPSERT_TOPIC_DOC, uid=user_id, topic=topic,
                            text=text, capture_count=len(rows))
        return text
    except Exception as exc:  # noqa: BLE001
        logger.warning("Topic doc compile failed for %r (non-fatal): %s", topic, exc)
        return ""


async def _precompute_topic_docs(user_id: str, topics: list[str], lang: str) -> None:
    """After a capture lands, refresh the documents it just made out of date, so
    the user never opens a topic and waits for the model."""
    for topic in {t.strip().lower() for t in topics if t.strip()}:
        await _compile_topic_doc(user_id, topic, lang)


async def _drain_pending_embeddings(user_id: str, limit: int = 12) -> None:
    """Heal captures whose embedding failed under a Voyage rate-limit spike:
    re-embed them in ONE batched request (durable client, backs off), then relink.
    Runs in the background after each capture, so a burst self-heals over the next
    few captures instead of leaving dead, unlinkable records."""
    try:
        async with get_session() as s:
            rows = [r async for r in await s.run(
                Q.LIST_PENDING_EMBEDDINGS, uid=user_id, limit=limit)]
        if not rows:
            return
        from src.vision_extractor import getEmbeddingsBatch
        texts = [f"{(r['title'] or '')} {(r['summary'] or '')}".strip() or " " for r in rows]
        loop = asyncio.get_running_loop()
        embeddings = await loop.run_in_executor(None, getEmbeddingsBatch, texts)

        healed = 0
        for r, emb in zip(rows, embeddings):
            if not any(v != 0.0 for v in emb[:10]):
                continue  # still rate-limited — stays flagged for the next drain
            async with get_session() as s:
                await s.run(Q.UPDATE_EMBEDDING, id=r["id"], embedding=emb)  # clears the flag
            attrs = ExtractedAttributes(title=r["title"] or "", summary=r["summary"] or "")
            linked = await findSimilarCaptures(r["id"], attrs, emb)
            if linked:
                await persistLinks(r["id"], linked)
            healed += 1
        if healed:
            logger.info("Drained %d pending embeddings for %s", healed, user_id[:8])
    except Exception as exc:  # noqa: BLE001 — background heal must never surface
        logger.warning("Pending-embedding drain failed (non-fatal): %s", exc)


@app.get("/topics/{name}/doc", response_model=TopicDocResponse,
         summary="A topic's living document — compiled from your captures, rewritten as they grow")
async def topic_doc(
    name: str,
    background: BackgroundTasks,
    lang: str = "",
    refresh: bool = False,
    user_id: str = Depends(get_current_user),
) -> TopicDocResponse:
    """Compiled knowledge for one topic.

    A read must never wait on the model. If we have any text — even text that
    predates the newest captures — it comes back at once, flagged `stale`, and
    the rewrite happens after the response. Only a topic that has never been
    compiled has to block, and the write path normally gets there first.
    """
    topic = name.strip().lower()
    async with get_session() as s:
        rec = await s.run(Q.TOPIC_CAPTURES, uid=user_id, topic=topic, limit=60)
        rows = [r async for r in rec]
        cached = await (await s.run(Q.GET_TOPIC_DOC, uid=user_id, topic=topic)).single()

    sources = [
        TopicDocSource(capture_id=r["id"], title=r["title"] or "",
                       created_at=_to_native(r["created_at"]))
        for r in rows
    ]
    if len(rows) < _TOPIC_DOC_MIN_CAPTURES:
        # Too thin to compile: the captures themselves are still the better read.
        return TopicDocResponse(topic=topic, text="", capture_count=len(rows), sources=sources)

    has_text = bool(cached and cached["text"])
    fresh = has_text and cached["capture_count"] == len(rows)

    if has_text and not refresh:
        if not fresh:
            background.add_task(_compile_topic_doc, user_id, topic, lang)
        return TopicDocResponse(
            topic=topic, text=cached["text"], capture_count=len(rows),
            updated_at=_to_native(cached["updated_at"]), sources=sources,
            stale=not fresh,
        )

    # Never compiled (or an explicit refresh) — this is the one blocking path.
    text = await _compile_topic_doc(user_id, topic, lang)
    if not text and has_text:
        return TopicDocResponse(
            topic=topic, text=cached["text"], capture_count=cached["capture_count"],
            updated_at=_to_native(cached["updated_at"]), sources=sources, stale=True,
        )
    return TopicDocResponse(topic=topic, text=text, capture_count=len(rows),
                            updated_at=datetime.utcnow(), sources=sources)


@app.get("/entities/{kind}/{name}", response_model=EntityDetailResponse,
         summary="A single entity's page: its captures + related entities to hop to")
async def entity_detail(
    kind: str, name: str,
    limit: int = Query(default=50, ge=1, le=200),
    user_id: str = Depends(get_current_user),
) -> EntityDetailResponse:
    """Everything about one topic / person / place, plus co-occurring entities."""
    kind = kind.lower()
    if kind not in _ENTITY_KIND:
        raise HTTPException(status_code=400, detail=f"Unknown entity kind '{kind}'")
    label, rel = _ENTITY_KIND[kind]

    captures_q = Q.ENTITY_CAPTURES_TMPL.format(label=label, rel=rel)
    related_q  = Q.ENTITY_RELATED_TMPL.format(label=label, rel=rel)

    async with get_session() as s:
        rec = await s.run(captures_q, name=name, limit=limit, uid=user_id)
        captures = [
            EntityCapture(capture_id=r["id"], title=r["title"] or "", summary=r["summary"] or "")
            async for r in rec
        ]
        if not captures:
            raise HTTPException(status_code=404, detail=f"{kind} '{name}' not found")

        rec = await s.run(related_q, name=name, uid=user_id)
        related = [
            EntityRef(name=r["name"], kind=_LABEL_TO_KIND.get(r["lbl"], "topic"), count=r["cnt"])
            async for r in rec
        ]

    entity = EntityRef(name=name, kind=kind, count=len(captures))
    return EntityDetailResponse(entity=entity, captures=captures, related=related)


def _expand_query_with_claude(q: str) -> str:
    """
    Use Claude to translate and expand a short search query.
    'hra' → 'hra game gaming video game play entertainment'
    Falls back to original query on any error.
    """
    if len(q.split()) >= 4:
        # Long queries don't need expansion
        return q
    try:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        response = client.messages.create(
            model=settings.claude_model_fast,
            max_tokens=80,
            system=(
                "You expand short search queries for a knowledge graph. "
                "Return 4-6 English keywords/phrases separated by commas. "
                "No explanations, no sentences — only keywords."
            ),
            messages=[{"role": "user", "content": f"Expand: {q}"}],
        )
        expanded_text = next(
            (b.text.strip() for b in response.content if b.type == "text"), ""
        )
        combined = f"{q} {expanded_text.replace(',', ' ')}"
        logger.info("Query expanded: %r → %r", q, combined[:100])
        return combined
    except Exception as exc:
        logger.warning("Query expansion failed (using original): %s", exc)
        return q


# ── Cached query helpers (the two slow network calls) ────────────────────────
# Both are memoized: repeated/refined searches for the same text return instantly
# instead of paying for another Claude / Voyage round-trip.

@lru_cache(maxsize=512)
def _expand_query_cached(q: str) -> str:
    return _expand_query_with_claude(q)


@lru_cache(maxsize=512)
def _embed_query_cached(q: str) -> tuple[float, ...]:
    """voyage-3 is multilingual — a Czech query embeds into the same space as
    the English documents, so no translation is needed for semantic search."""
    from src.vision_extractor import _voyage
    vc = _voyage()
    result = vc.embed(texts=[q], model="voyage-3", input_type="query")
    return tuple(result.embeddings[0])


def _to_native(dt):
    return dt.to_native() if hasattr(dt, "to_native") else dt


def _rerank_blocking(query: str, documents: list[str]) -> list[tuple[int, float]]:
    """
    Reorder `documents` against `query` with Voyage's cross-encoder reranker.
    Returns [(original_index, relevance_score), …] in descending relevance.
    Blocking network call — run it in an executor. Caller handles failures.
    """
    from src.vision_extractor import _voyage
    vc = _voyage()
    res = vc.rerank(query, documents, model=settings.rerank_model)
    return [(r.index, float(r.relevance_score)) for r in res.results]


# Reciprocal Rank Fusion — combines several ranked lists into one robust ranking
# without needing comparable score scales. score(d) = Σ w / (k + rank(d)).
_RRF_K = 60
_RRF_WEIGHTS = {"semantic": 1.0, "fulltext": 0.7, "topic": 1.3}
_SEMANTIC_MIN = 0.45     # voyage query↔doc floor; below this is noise, not a match
_MIN_RESULT_SCORE = 0.40  # drop results scoring below 40% of the top match
_FALLBACK_MIN_SCORE = 0.65  # stricter band used when the reranker couldn't vet


@app.get(
    "/search",
    response_model=SearchResponse,
    summary="Hybrid search (semantic + fulltext + topic) with rank fusion",
)
async def search_captures(
    q: str = Query(..., min_length=1, description="Search query (any language)"),
    limit: int = Query(default=20, ge=1, le=100),
    mode: str = Query(default="hybrid", description="'hybrid' | 'semantic' | 'fulltext'"),
    expand: bool = Query(default=True, description="Use Claude to expand/translate query"),
    category: str | None = Query(default=None, description="Filter by domain, e.g. 'automotive'"),
    source: str | None = Query(default=None, description="Filter by source, e.g. 'alza.cz'"),
    lang: str | None = Query(default=None, description="Filter by language, e.g. 'cs'"),
    ctype: str | None = Query(default=None, alias="type", description="Filter by capture_type"),
    from_date: str | None = Query(default=None, alias="from", description="From date YYYY-MM-DD"),
    to_date: str | None = Query(default=None, alias="to", description="To date YYYY-MM-DD"),
    user_id: str = Depends(get_current_user),
) -> SearchResponse:
    """
    Fast multilingual hybrid search:
      1. Query embedding (Voyage, multilingual) and Claude expansion run in
         PARALLEL, and both are cached — repeat searches are instant.
      2. Semantic, fulltext and topic queries run CONCURRENTLY against Neo4j.
      3. Results are merged with Reciprocal Rank Fusion (rank-based, robust to
         incompatible score scales) for stable, precise ordering.
    """
    loop = asyncio.get_running_loop()
    want_semantic = mode in ("semantic", "hybrid")
    want_fulltext = mode in ("fulltext", "hybrid")

    # Kick off the query embedding immediately (cached; multilingual)
    embed_fut = loop.run_in_executor(None, _embed_query_cached, q) if want_semantic else None

    meta: dict[str, dict] = {}          # cid → {title, summary, created_at}
    ranked: dict[str, list[str]] = {}   # source → ordered capture_ids

    def _keywords(text: str) -> list[str]:
        return list({w.strip() for w in text.replace(",", " ").split() if len(w.strip()) >= 3})

    async def _topic(keywords: list[str]) -> list[str]:
        if not keywords:
            return []
        ids: list[str] = []
        async with get_session() as s:
            rec = await s.run(Q.TOPIC_BOOST_SEARCH, keywords=keywords, limit=limit * 2, uid=user_id)
            async for row in rec:
                cid = row["capture_id"]
                meta.setdefault(cid, {"title": row["title"] or "", "summary": row["summary"] or "",
                                      "created_at": _to_native(row["created_at"])})
                ids.append(cid)
        return ids

    # ── Conditional Claude expansion (only when actually needed) ──────────────
    # English / topic-matching queries hit a Topic directly, so we skip Claude
    # entirely (fast). Only a short query that matches NO topic — typically a
    # cross-lingual miss like "programování" — pays for expansion+translation.
    if want_fulltext:
        topic_ids = await _topic(_keywords(q))
        if expand and not topic_ids and len(q.split()) < 4:
            expanded = await loop.run_in_executor(None, _expand_query_cached, q)
            if expanded != q:
                topic_ids = await _topic(_keywords(expanded))
        ranked["topic"] = topic_ids

    query_embedding: list[float] = []
    if embed_fut is not None:
        try:
            query_embedding = list(await embed_fut)
        except Exception as exc:
            # e.g. Voyage rate limit — degrade gracefully to fulltext + topic
            logger.warning("Query embedding unavailable, semantic skipped: %s", exc)

    # ── Concurrent Neo4j queries (semantic + fulltext) ────────────────────────
    async def _semantic() -> list[str]:
        ids: list[str] = []
        async with get_session() as s:
            rec = await s.run(Q.SEMANTIC_SEARCH, embedding=query_embedding,
                              k=limit * 3, limit=limit * 2, uid=user_id)
            async for row in rec:
                if float(row["score"]) < _SEMANTIC_MIN:
                    continue  # results are sorted desc → rest are noise too
                cid = row["capture_id"]
                meta.setdefault(cid, {"title": row["title"] or "", "summary": row["summary"] or "",
                                      "created_at": _to_native(row["created_at"])})
                ids.append(cid)
        return ids

    async def _fulltext() -> list[str]:
        ids: list[str] = []
        async with get_session() as s:
            rec = await s.run(Q.FULLTEXT_SEARCH, search_text=q, limit=limit * 2, uid=user_id)
            async for row in rec:
                cid = row["capture_id"]
                meta.setdefault(cid, {"title": row["title"] or "", "summary": row["summary"] or "",
                                      "created_at": _to_native(row["created_at"])})
                ids.append(cid)
        return ids

    tasks = {}
    if want_semantic and query_embedding:
        tasks["semantic"] = _semantic()
    if want_fulltext:
        tasks["fulltext"] = _fulltext()

    if tasks:
        done = await asyncio.gather(*tasks.values(), return_exceptions=True)
        for src_name, result in zip(tasks.keys(), done):
            if isinstance(result, Exception):
                logger.warning("Search source %s failed: %s", src_name, result)
                ranked[src_name] = []
            else:
                ranked[src_name] = result

    # ── Reciprocal Rank Fusion ────────────────────────────────────────────────
    fused: dict[str, float] = defaultdict(float)
    for src_name, ids in ranked.items():
        w = _RRF_WEIGHTS.get(src_name, 1.0)
        for rank, cid in enumerate(ids):
            fused[cid] += w / (_RRF_K + rank)

    ordered_all = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)

    # Drop the low-relevance tail FIRST (independent of any active facet). For a
    # short query the vector index returns *something* for every doc; RRF ranks
    # them correctly but the bottom is noise (e.g. 100/99/75% matches, then 26-32%
    # junk). Keep only items within 40% of the top — that's the "relevant set".
    top_all = ordered_all[0][1] if ordered_all else 1.0
    relevant = [(cid, sc) for cid, sc in ordered_all if (sc / top_all) >= _MIN_RESULT_SCORE]

    # ── Rerank + relevance cutoff: a Voyage cross-encoder scores each candidate
    # for true query↔document relevance. We reorder by it AND drop anything below
    # an absolute floor, so a search only returns what genuinely matches (instead
    # of every loosely-fused hit). The top match is always kept. Non-fatal: any
    # error keeps the RRF order. Only the top window is reranked; the tail (beyond
    # the window) is dropped for precision.
    reranked_ok = False
    if settings.rerank_enabled and len(relevant) > 1:
        window = relevant[: settings.rerank_candidates]
        docs = [
            f"{meta[cid]['title']} — {meta[cid]['summary']}".strip(" —")[:1600]
            for cid, _ in window
        ]
        try:
            order = await loop.run_in_executor(None, _rerank_blocking, q, docs)
            reranked = [(window[i][0], score) for i, score in order]
            floor = settings.rerank_min_score
            kept = [(cid, sc) for cid, sc in reranked if sc >= floor]
            relevant = kept or reranked[:1]   # never return nothing when we had a match
            reranked_ok = True
        except Exception as exc:
            logger.warning("Rerank failed (using RRF order): %s", exc)

    # Fallback precision: when the cross-encoder couldn't vet the results — reranker
    # disabled, rate-limited (Voyage free tier is 3 RPM), or a single candidate —
    # the loose 40%-of-top band is the only filter, and for a short query it lets a
    # coincidental lexical match through. Tighten to the items genuinely close to
    # the top so an unrelated log stops surfacing. The top match is always kept.
    if not reranked_ok and len(relevant) > 1:
        top = relevant[0][1] or 1.0
        relevant = [(cid, sc) for cid, sc in relevant if sc / top >= _FALLBACK_MIN_SCORE]

    # ── Fetch structured fields for the relevant matches (one batched lookup) ──
    facet_map: dict[str, dict] = {}
    if relevant:
        async with get_session() as s:
            rec = await s.run(Q.GET_CAPTURE_FACETS, ids=[cid for cid, _ in relevant], uid=user_id)
            async for row in rec:
                facet_map[row["id"]] = {
                    "language": (row["language"] or "").lower(),
                    "source": (row["source"] or "").lower(),
                    "capture_type": (row["capture_type"] or "").lower(),
                    "created_at": _to_native(row["created_at"]),
                    "topics": row["topics"] or [],  # already lowercased in Cypher
                }

    # ── Auto-derived refinement chips over the relevant set ───────────────────
    cat_c, src_c, lang_c = Counter(), Counter(), Counter()
    for cid, _ in relevant:
        f = facet_map.get(cid)
        if not f:
            continue
        cat = next((t for t in f["topics"] if t in DOMAIN_TOPICS), None)
        if cat:
            cat_c[cat] += 1
        if f["source"] and f["source"] != "neznámý zdroj":
            src_c[f["source"]] += 1
        if f["language"]:
            lang_c[f["language"]] += 1
    facets: dict[str, dict] = {}
    if len(cat_c) > 1:
        facets["category"] = dict(cat_c.most_common())
    if len(src_c) > 1:
        facets["source"] = dict(src_c.most_common())
    if len(lang_c) > 1:
        facets["lang"] = dict(lang_c.most_common())

    # ── Apply the user's active facet filter (if any) ─────────────────────────
    def _passes(cid: str) -> bool:
        f = facet_map.get(cid)
        if f is None:
            return False
        if category and category.lower() not in f["topics"]:
            return False
        if source and source.lower() not in f["source"]:
            return False
        if lang and f["language"] != lang.lower():
            return False
        if ctype and f["capture_type"] != ctype.lower():
            return False
        if (from_date or to_date) and f["created_at"] is not None:
            day = f["created_at"].date().isoformat()
            if from_date and day < from_date:
                return False
            if to_date and day > to_date:
                return False
        return True

    facets_active = any([category, source, lang, ctype, from_date, to_date])
    final = [(cid, sc) for cid, sc in relevant if (not facets_active or _passes(cid))]

    top = final[0][1] if final else 1.0
    results = [
        SearchResult(
            capture_id=cid,
            title=meta[cid]["title"],
            summary=meta[cid]["summary"],
            score=round(score / top, 4),
            created_at=meta[cid]["created_at"],
            category=next((t for t in (facet_map.get(cid, {}).get("topics") or []) if t in DOMAIN_TOPICS), ""),
            capture_type=(facet_map.get(cid, {}).get("capture_type") or ""),
        )
        for cid, score in final
    ][:limit]
    return SearchResponse(query=q, results=results, total=len(results), facets=facets)


# ── Ask your brain (RAG, strictly grounded in your own captures) ─────────────

def _ask_claude(question: str, context: str) -> str:
    """Synthesize an answer ONLY from the provided captures, with [n] citations."""
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    system = (
        "Jsi 'druhý mozek' uživatele — jeho osobní poznámky. Odpovídej VÝHRADNĚ "
        "na základě poskytnutých zdrojů níže; nepřidávej žádné vnější znalosti. "
        "Cituj zdroje značkou [n] přímo v textu tam, kde tvrzení pochází. Piš "
        "stručně (2–5 vět), přirozeně, v jazyce otázky. Pokud zdroje odpověď "
        "neobsahují, jasně to řekni a nic si nevymýšlej."
    )
    resp = client.messages.create(
        model=settings.claude_model,
        max_tokens=600,
        system=system,
        messages=[{"role": "user", "content": f"Otázka: {question}\n\nZdroje z mozku:\n{context}"}],
    )
    return next((b.text for b in resp.content if b.type == "text"), "").strip()


@app.get("/ask", response_model=AskResponse,
         summary="Answer a question strictly from your own captures, with citations")
async def ask(
    q: str = Query(..., min_length=1, description="Question for your second brain"),
    limit: int = Query(default=6, ge=1, le=12),
    user_id: str = Depends(get_current_user),
) -> AskResponse:
    loop = asyncio.get_running_loop()

    # ── Retrieve relevant captures (semantic + fulltext, RRF) ─────────────────
    try:
        embedding = list(await loop.run_in_executor(None, _embed_query_cached, q))
    except Exception as exc:
        logger.warning("Ask: query embedding failed: %s", exc)
        embedding = []

    ranked: dict[str, list[str]] = {}
    async with get_session() as s:
        if embedding:
            rec = await s.run(Q.SEMANTIC_SEARCH, embedding=embedding, k=limit * 4, limit=limit * 3, uid=user_id)
            ranked["semantic"] = [r["capture_id"] async for r in rec if float(r["score"]) >= _SEMANTIC_MIN]
        rec = await s.run(Q.FULLTEXT_SEARCH, search_text=q, limit=limit * 3, uid=user_id)
        ranked["fulltext"] = [r["capture_id"] async for r in rec]

    fused: dict[str, float] = defaultdict(float)
    for source, ids in ranked.items():
        w = _RRF_WEIGHTS.get(source, 1.0)
        for rank, cid in enumerate(ids):
            fused[cid] += w / (_RRF_K + rank)
    top_ids = [cid for cid, _ in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:limit]]

    if not top_ids:
        return AskResponse(question=q, answer="K tomuhle jsem v tvém mozku zatím nic nenašel.", sources=[])

    # ── Build numbered context ────────────────────────────────────────────────
    async with get_session() as s:
        rec = await s.run(Q.GET_CAPTURES_FOR_ASK, ids=top_ids, uid=user_id)
        rows = {r["id"]: r async for r in rec}
    ordered = [rows[cid] for cid in top_ids if cid in rows]

    all_sources: list[AskSource] = []
    context_lines: list[str] = []
    for i, r in enumerate(ordered, start=1):
        category = next((t for t in (r["topics"] or []) if t in DOMAIN_TOPICS), "")
        all_sources.append(AskSource(
            n=i, capture_id=r["id"], title=r["title"] or "",
            category=category, capture_type=r["capture_type"] or "",
            created_at=_to_native(r["created_at"]),
        ))
        body = (r["summary"] or "") or (r["raw_text"] or "")[:400]
        context_lines.append(f"[{i}] {r['title'] or 'Bez názvu'}: {body}")
    context = "\n".join(context_lines)

    # ── Synthesize (Claude, off the event loop) ───────────────────────────────
    try:
        answer = await loop.run_in_executor(None, _ask_claude, q, context)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Claude API error: {exc}") from exc

    # Show only the sources the answer actually cites (none → no source list,
    # e.g. when the brain had nothing relevant and Claude said so).
    cited = {int(n) for n in _re.findall(r"\[(\d+)\]", answer)}
    sources = [s for s in all_sources if s.n in cited]
    return AskResponse(question=q, answer=answer, sources=sources)


# ── Re-extract topics from stored text (for captures with empty topics) ──────

@app.post("/reanalyze-topics/{capture_id}", summary="Re-extract topics using Claude (text-only)")
async def reanalyze_topics(capture_id: str, user_id: str = Depends(get_current_user)):
    """
    Re-extracts topics, people, and places for a capture that has empty topics.
    Uses Claude text API on the stored summary + raw_text — no image needed.
    After updating topics, also rebuilds the embedding from the enriched text.
    """
    # Fetch existing capture
    async with get_session() as session:
        result = await session.run(Q.GET_CAPTURE_BY_ID, id=capture_id, uid=user_id)
        record = await result.single()
        if record is None:
            raise HTTPException(status_code=404, detail=f"Capture '{capture_id}' not found")
        node = record["c"]

    title   = node.get("title", "") or ""
    summary = node.get("summary", "") or ""
    raw_text = node.get("raw_text", "") or ""

    if not summary and not raw_text:
        raise HTTPException(status_code=422, detail="No text content to analyze")

    # Broad-topic re-derivation — shared with the whole-brain backfill.
    try:
        extracted = await asyncio.to_thread(
            extractTopicsOnly, title, summary, raw_text)
    except anthropic.APIError as exc:
        raise HTTPException(status_code=502, detail=f"Claude extraction failed: {exc}") from exc

    new_topics = extracted["topics"]
    new_people = extracted["people"]
    new_places = extracted["places"]
    category = extracted["category"]

    # Persist new topics/people/places to Neo4j
    async with get_session() as session:
        # Remove old HAS_TOPIC / MENTIONS relationships before re-adding
        await session.run(
            "MATCH (c:Capture {id: $id})-[r:HAS_TOPIC|MENTIONS]->() DELETE r",
            id=capture_id,
        )
        for t in new_topics:
            await session.run(Q.UPSERT_TOPIC,  name=t,  capture_id=capture_id)
        for p in new_people:
            await session.run(Q.UPSERT_PERSON, name=p,  capture_id=capture_id)
        for pl in new_places:
            await session.run(Q.UPSERT_PLACE,  name=pl, capture_id=capture_id)

    # NOTE: Embedding is intentionally NOT recomputed here.
    # The Voyage free tier allows only 3 requests/minute, so re-analyzing many
    # captures in a row would hit the rate limit. Instead, call POST /reembed
    # (which batches ALL texts into a single Voyage request) afterwards.
    logger.info(
        "Reanalyzed %s: category=%s, topics=%s, people=%s, places=%s",
        capture_id[:8], category, new_topics, new_people, new_places,
    )

    return {
        "capture_id": capture_id,
        "category": category,
        "topics":  new_topics,
        "people":  new_people,
        "places":  new_places,
        "note": "Run POST /reembed to refresh embeddings (batched, avoids rate limit)",
    }


@app.post("/retopic-all", summary="Backfill broad topics across the whole brain")
async def retopic_all(
    relink: bool = Query(default=True, description="Also re-embed + relink afterwards"),
    user_id: str = Depends(get_current_user),
):
    """One-shot migration: re-derive every capture's topics with the current
    BROAD-shelf rule, so data captured under the old narrow-topic behaviour stops
    fragmenting themes/folders/living-documents into single-member buckets.

    Rewrites HAS_TOPIC/MENTIONS per capture, then (by default) re-embeds and
    relinks so search, themes and the graph reflect the new shelves in one call.
    Topic re-derivation is text-only on the fast model — no images, no Voyage."""
    async with get_session() as session:
        rows = [r async for r in await session.run(Q.GET_ALL_CAPTURES_TEXT, uid=user_id)]

    changed = 0
    failed = 0
    for r in rows:
        title = r["title"] or ""
        summary = r["summary"] or ""
        raw_text = r["raw_text"] or ""
        if not (summary or raw_text or title):
            continue
        try:
            ex = await asyncio.to_thread(extractTopicsOnly, title, summary, raw_text)
        except Exception as exc:  # noqa: BLE001 — one bad capture shouldn't abort the batch
            logger.warning("retopic-all: %s failed: %s", r["id"][:8], exc)
            failed += 1
            continue
        if not ex["topics"]:
            continue
        async with get_session() as session:
            await session.run(
                "MATCH (c:Capture {id: $id})-[rel:HAS_TOPIC|MENTIONS]->() DELETE rel",
                id=r["id"],
            )
            for t in ex["topics"]:
                await session.run(Q.UPSERT_TOPIC, name=t, capture_id=r["id"])
            for p in ex["people"]:
                await session.run(Q.UPSERT_PERSON, name=p, capture_id=r["id"])
            for pl in ex["places"]:
                await session.run(Q.UPSERT_PLACE, name=pl, capture_id=r["id"])
        changed += 1

    result = {"status": "done", "captures": len(rows), "retopiced": changed, "failed": failed}
    if relink:
        # Embeddings are built from title+summary+topics, so refresh them, then
        # rebuild links from the new shelves — search/themes/graph stay coherent.
        result["reembed"] = await reembed_all(force=True, user_id=user_id)
        result["relink"] = await relink_all(offset=0, user_id=user_id)

        # Warm the living documents for every now-qualifying topic, so the first
        # open after the migration is instant instead of a ~10s compile. The old
        # docs were compiled from the old (narrow) shelves, so they're stale now.
        async with get_session() as session:
            topics = [r["name"] async for r in await session.run(
                Q.USER_TOPICS, uid=user_id, min_captures=_TOPIC_DOC_MIN_CAPTURES, limit=40)]
        warmed = 0
        for topic in topics:
            if await _compile_topic_doc(user_id, topic, lang=""):
                warmed += 1
        result["docs_warmed"] = warmed

    result["message"] = f"Přetopikováno {changed}/{len(rows)} záznamů (chyby: {failed})."
    return result


# ── Re-embed all captures (fixes zero embeddings from before Voyage AI key) ──

@app.post("/reembed", summary="Recompute embeddings for all captures")
async def reembed_all(
    force: bool = Query(default=False, description="Re-embed ALL, not just zero vectors"),
    user_id: str = Depends(get_current_user),
):
    """
    Recomputes Voyage AI embeddings for captures with zero/missing embeddings.

    Uses a SINGLE batched Voyage request to avoid the free-tier 3 RPM rate limit
    (embedding 12 captures one-by-one would otherwise fail after the first 3).

    Pass ?force=true to re-embed every capture (e.g. after changing embed text).
    """
    async with get_session() as session:
        result = await session.run(Q.GET_ALL_CAPTURES_FOR_REEMBED, uid=user_id)
        records = [r async for r in result]

    # Collect captures that need (re)embedding
    to_embed: list[tuple[str, str]] = []  # (capture_id, embed_text)
    skipped = 0
    for rec in records:
        existing_emb = rec["embedding"] or []
        has_valid = existing_emb and any(v != 0.0 for v in existing_emb[:10])
        if has_valid and not force:
            skipped += 1
            continue
        title   = rec["title"] or ""
        summary = rec["summary"] or ""
        to_embed.append((rec["id"], f"{title} {summary}"))

    if not to_embed:
        return {
            "status": "done", "updated": 0, "skipped": skipped, "failed": 0,
            "message": f"Nic k přepočtu (přeskočeno {skipped}).",
        }

    # ONE batched Voyage request for all texts
    from src.vision_extractor import getEmbeddingsBatch
    embeddings = await asyncio.to_thread(getEmbeddingsBatch, [t for _, t in to_embed])

    updated = 0
    failed = 0
    async with get_session() as session:
        for (cap_id, _), emb in zip(to_embed, embeddings):
            if any(v != 0.0 for v in emb[:10]):
                await session.run(Q.UPDATE_EMBEDDING, id=cap_id, embedding=emb)
                updated += 1
            else:
                failed += 1

    return {
        "status": "done",
        "updated": updated,
        "skipped": skipped,
        "failed": failed,
        "message": f"Přepočítáno: {updated}, přeskočeno (OK): {skipped}, chyby: {failed}",
    }


# ── Merge near-duplicate captures ────────────────────────────────────────────

import re as _re


def _norm_title(t: str) -> str:
    """Normalize a title for duplicate comparison: lowercase, alnum-only."""
    return _re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def _title_jaccard(a: str, b: str) -> float:
    """Token-level Jaccard similarity of two normalized titles."""
    ta, tb = set(_norm_title(a).split()), set(_norm_title(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _are_same_entity(title_a: str, title_b: str, sim: float) -> bool:
    """
    Decide whether two captures are the SAME real-world entity (mergeable).

    Embedding similarity alone is not enough — a YouTube video about a Tesla and
    a Tesla article can both score ~0.95 yet are different captures. We require
    title agreement as well:
        • identical normalized title                          → merge
        • OR very high embedding (≥0.97) AND title Jaccard ≥0.6 → merge
    """
    if _norm_title(title_a) and _norm_title(title_a) == _norm_title(title_b):
        return True
    return sim >= 0.97 and _title_jaccard(title_a, title_b) >= 0.6


async def _merge_capture_nodes(session, keep_id: str, drop_id: str) -> None:
    """Move every edge from `drop` onto `keep`, record provenance, delete `drop`."""
    await session.run(Q.MERGE_MOVE_TOPICS,    keep=keep_id, drop=drop_id)
    await session.run(Q.MERGE_MOVE_MENTIONS,  keep=keep_id, drop=drop_id)
    await session.run(Q.MERGE_MOVE_LINKS_OUT, keep=keep_id, drop=drop_id)
    await session.run(Q.MERGE_MOVE_LINKS_IN,  keep=keep_id, drop=drop_id)
    await session.run(Q.MERGE_FINALIZE,       keep=keep_id, drop=drop_id)


@app.post("/merge-duplicates", summary="Merge near-duplicate captures into one node")
async def merge_duplicates(
    threshold: float = Query(default=0.88, ge=0.80, le=1.0),
    user_id: str = Depends(get_current_user),
):
    """
    Finds captures that are the SAME real-world entity (e.g. two screenshots of
    the same product page) and merges each duplicate into the oldest canonical
    capture — transferring its topics, entities and links, then deleting it.

    `threshold` is the candidate gate: only pairs at least this similar are
    considered. The final merge decision additionally requires title agreement
    (identical normalized title, or ≥0.6 token overlap at ≥0.97 sim) so that
    merely-similar-but-distinct captures (e.g. a Tesla video vs a Tesla article,
    both ~0.95) are never merged. Self-links from the merge are cleaned up after.
    """
    async with get_session() as session:
        result = await session.run(Q.GET_ALL_CAPTURES_FULL, uid=user_id)
        records = [r async for r in result]

    # Build lookup; iterate oldest-first so the canonical is the earliest capture
    by_id = {r["id"]: {"title": r["title"] or "", "embedding": list(r["embedding"] or [])}
             for r in records}
    order = [r["id"] for r in records]
    removed: set[str] = set()
    merges: list[dict] = []

    async with get_session() as session:
        for cid in order:
            if cid in removed:
                continue
            emb = by_id[cid]["embedding"]
            if not emb or not any(v != 0.0 for v in emb[:10]):
                continue

            # Find vector neighbours of this capture
            try:
                rec = await session.run(
                    Q.SEMANTIC_SEARCH, embedding=emb, k=10, limit=10, uid=user_id
                )
                neighbours = [r async for r in rec]
            except Exception as exc:
                logger.warning("Duplicate scan failed for %s: %s", cid[:8], exc)
                continue

            for n in neighbours:
                nid = n["capture_id"]
                if nid == cid or nid in removed:
                    continue
                sim = float(n["score"])
                if sim < threshold:
                    continue  # results are sorted desc → no closer ones remain
                if _are_same_entity(by_id[cid]["title"], by_id.get(nid, {}).get("title", n["title"] or ""), sim):
                    await _merge_capture_nodes(session, keep_id=cid, drop_id=nid)
                    removed.add(nid)
                    merges.append({
                        "kept": cid, "kept_title": by_id[cid]["title"],
                        "merged": nid, "similarity": round(sim, 3),
                    })
                    logger.info("Merged duplicate %s → %s (sim=%.3f)", nid[:8], cid[:8], sim)

        # Remove any accidental self-links left behind
        await session.run("MATCH (c:Capture)-[r:LINKED_TO]->(c) DELETE r")

    return {
        "status": "done",
        "merged_pairs": len(merges),
        "remaining_captures": len(order) - len(removed),
        "details": merges,
        "message": f"Sloučeno {len(merges)} duplicit, zůstává {len(order) - len(removed)} záznamů.",
    }


# ── Subject branches: group same-entity captures across sources ──────────────

_DOMAIN_RE = _re.compile(
    r"\b([a-z0-9][a-z0-9\-]{1,}\.(?:cz|com|sk|net|org|io|eu|de|shop|store))\b", _re.I
)


def _extract_source(title: str, summary: str, raw_text: str) -> str:
    """Best-effort source label for a capture (website domain, else generic)."""
    for txt in (title, summary, raw_text):
        m = _DOMAIN_RE.search(txt or "")
        if m:
            return m.group(1).lower()
    return "neznámý zdroj"


def _distinctive_tokens(title: str) -> set[str]:
    """Model-number-like tokens (letters+digits) — strong same-product anchors."""
    return {
        t for t in _norm_title(title).split()
        if len(t) >= 5 and any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
    }


def _same_subject(title_a: str, title_b: str, sim: float) -> bool:
    """
    Looser than _are_same_entity (merge): grouping is non-destructive, so we can
    be more permissive. Two captures depict the same Subject if they are quite
    similar AND share strong title evidence (identical title, a shared model
    number, or solid token overlap).
    """
    if sim < 0.85:
        return False
    if _norm_title(title_a) and _norm_title(title_a) == _norm_title(title_b):
        return True
    if _distinctive_tokens(title_a) & _distinctive_tokens(title_b):
        return True
    return _title_jaccard(title_a, title_b) >= 0.5


def _clean_subject_title(title: str) -> str:
    """Strip source suffix / boilerplate to get a clean canonical Subject name."""
    s = title or ""
    # remove " on Alza.cz", " - mall.cz", " | shop.com" …
    # The separator MUST be whitespace-delimited, otherwise "on" matches inside
    # words like "iPh·on·e" and truncates the title to "iPh".
    s = _re.sub(
        r"\s+(?:on|@|via|[-|–—])\s+[A-Za-z0-9.\- ]*\.(?:cz|com|sk|net|org|io|eu|de|shop|store)\b.*$",
        "", s, flags=_re.I,
    )
    # remove trailing boilerplate words
    s = _re.sub(r"\s*[-|–—]?\s*\b(?:product page|product listing|listing|product|page)\b\s*$",
                "", s, flags=_re.I)
    return s.strip(" -|–—") or (title or "").strip()


@app.post("/group-subjects", summary="Group captures of the same thing into Subject branches")
async def group_subjects(
    threshold: float = Query(default=0.85, ge=0.70, le=1.0),
    user_id: str = Depends(get_current_user),
):
    """
    Builds :Subject branches. Captures depicting the same real-world thing — the
    same product seen on Alza / another e-shop / a personal photo — are grouped
    under one (Capture)-[:DEPICTS]->(Subject) hub, WITHOUT deleting any capture.
    Each capture keeps its `source`, so the branch shows where you saw the thing.

    Non-destructive: re-runnable. Rebuilds all Subjects from scratch each call.
    """
    import uuid

    async with get_session() as session:
        result = await session.run(Q.GET_ALL_CAPTURES_FULL, uid=user_id)
        records = [r async for r in result]

    caps = {
        r["id"]: {
            "title": r["title"] or "",
            "embedding": list(r["embedding"] or []),
            "source": _extract_source(r["title"] or "", r["summary"] or "", r["raw_text"] or ""),
        }
        for r in records
    }
    order = [r["id"] for r in records]

    # Union-find to cluster same-subject captures
    parent: dict[str, str] = {cid: cid for cid in order}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    async with get_session() as session:
        # Persist each capture's source label
        for cid, c in caps.items():
            await session.run(Q.SET_CAPTURE_SOURCE, id=cid, source=c["source"])

        # Discover same-subject pairs via the vector index
        for cid in order:
            emb = caps[cid]["embedding"]
            if not emb or not any(v != 0.0 for v in emb[:10]):
                continue
            try:
                rec = await session.run(Q.SEMANTIC_SEARCH, embedding=emb, k=10, limit=10, uid=user_id)
                neighbours = [r async for r in rec]
            except Exception as exc:
                logger.warning("Subject scan failed for %s: %s", cid[:8], exc)
                continue
            for n in neighbours:
                nid = n["capture_id"]
                if nid == cid or nid not in caps:
                    continue
                sim = float(n["score"])
                if sim < threshold:
                    continue
                if _same_subject(caps[cid]["title"], caps[nid]["title"], sim):
                    union(cid, nid)

        # Build clusters
        clusters: dict[str, list[str]] = {}
        for cid in order:
            clusters.setdefault(find(cid), []).append(cid)

        # Rebuild Subjects from scratch
        await session.run(Q.CLEAR_SUBJECTS, uid=user_id)
        subjects = []
        for members in clusters.values():
            if len(members) < 2:
                continue  # a lone capture needs no Subject branch
            titles = [caps[m]["title"] for m in members]
            # canonical name = most common cleaned title (tie → shortest)
            cleaned = [_clean_subject_title(t) for t in titles]
            name = min(
                sorted(set(cleaned), key=cleaned.count, reverse=True)[:1] or cleaned,
                key=len,
            )
            sources = sorted({caps[m]["source"] for m in members})
            kind = "produkt" if any("." in s for s in sources) else "věc"
            sid = str(uuid.uuid4())
            await session.run(
                Q.UPSERT_SUBJECT, id=sid, name=name, kind=kind, capture_ids=members
            )
            subjects.append({"name": name, "kind": kind, "sources": sources, "captures": len(members)})

    return {
        "status": "done",
        "subjects": len(subjects),
        "details": subjects,
        "message": (
            f"Vytvořeno {len(subjects)} větví (předmětů). "
            + "; ".join(f"{s['name']} ({s['captures']}× — {', '.join(s['sources'])})" for s in subjects)
            if subjects else "Žádné skupiny stejných předmětů nenalezeny."
        ),
    }


async def _auto_group_on_upload(
    capture_id: str, title: str, summary: str, raw_text: str,
    embedding: list[float], user_id: str, source_hint: str | None = None,
) -> str | None:
    """
    Maintenance run automatically after each upload:
      1. records the capture's `source` (website domain / generic),
      2. if it depicts the same thing as an existing capture, attaches it to that
         capture's Subject branch (or creates a new one) — non-destructively.
    Returns the Subject name if grouped, else None.
    """
    import uuid

    async with get_session() as session:
        source = source_hint or _extract_source(title, summary, raw_text)
        await session.run(Q.SET_CAPTURE_SOURCE, id=capture_id, source=source)

        if not embedding or not any(v != 0.0 for v in embedding[:10]):
            return None
        try:
            rec = await session.run(Q.SEMANTIC_SEARCH, embedding=embedding, k=10, limit=10, uid=user_id)
            neighbours = [r async for r in rec]
        except Exception as exc:
            logger.warning("Auto-group scan failed: %s", exc)
            return None

        matched: list[tuple[str, str]] = []
        for n in neighbours:
            nid = n["capture_id"]
            if nid == capture_id:
                continue
            sim = float(n["score"])
            if sim < 0.85:
                break  # neighbours are sorted by similarity desc
            if _same_subject(title, n["title"] or "", sim):
                matched.append((nid, n["title"] or ""))
        if not matched:
            return None

        matched_ids = [m[0] for m in matched]

        # Reuse an existing Subject if one of the matches already has one
        srec = await (await session.run(Q.GET_SUBJECT_FOR_CAPTURES, ids=matched_ids)).single()
        if srec is not None:
            sid, name, kind = srec["subject_id"], srec["subject_name"], srec["subject_kind"]
            members = [capture_id]  # MERGE adds this one; existing members stay
        else:
            sid = str(uuid.uuid4())
            cleaned = [_clean_subject_title(t) for t in [title, *(m[1] for m in matched)]]
            name = min(cleaned, key=len)
            kind = "produkt" if "." in source else "věc"
            members = [capture_id, *matched_ids]

        await session.run(Q.UPSERT_SUBJECT, id=sid, name=name, kind=kind, capture_ids=members)
        logger.info("Auto-grouped %s into subject %r (%d sources)", capture_id[:8], name, len(members))
        return name


# ── Relink all captures (recompute LINKED_TO with current engine settings) ───

# Stop starting new captures after this long, leaving headroom under the 60 s
# serverless limit (vercel.json maxDuration) for the one in flight.
_RELINK_BUDGET_S = 40.0


@app.post("/relink", summary="Recompute automatic links, resumable in time-boxed steps")
async def relink_all(
    offset: int = Query(default=0, ge=0, description="Resume from next_offset"),
    user_id: str = Depends(get_current_user),
):
    """
    Recomputes automatic LINKED_TO relationships with the current engine settings
    (thresholds, priority rules, etc.). Manual links are kept.

    Each capture's links are replaced in one transaction, so stopping at any point
    leaves a consistent graph; a capture whose recomputation fails keeps its old
    links. When the time budget runs out the response has status "partial" and a
    `next_offset` — call again with ?offset=<next_offset> until it is "done".

    Use this after:
    - Changing link strength thresholds
    - Uploading new captures (to backfill links to old captures)
    - Any change to link_engine.py logic
    """
    deadline = time.monotonic() + _RELINK_BUDGET_S
    async with get_session() as session:
        result = await session.run(Q.GET_ALL_CAPTURES_FOR_RELINK, uid=user_id)
        records = [r async for r in result]

    total = len(records)
    position = offset
    total_links = 0
    failed = 0

    while position < total:
        if position > offset and time.monotonic() >= deadline:
            break  # always handle at least one, so every call makes progress
        rec = records[position]
        position += 1
        cap_id = rec["id"]
        embedding = list(rec["embedding"] or [])

        # Without a valid embedding there is nothing better to offer — leave as is
        if not embedding or not any(v != 0.0 for v in embedding[:10]):
            logger.warning("Skipping capture %s — no valid embedding", cap_id[:8])
            continue

        try:
            # Title and summary are what the model judges each candidate against.
            # Topics and people come from Neo4j directly.
            linked = await findSimilarCaptures(
                cap_id,
                ExtractedAttributes(title=rec["title"] or "", summary=rec["summary"] or ""),
                embedding,
                strict=True,
            )
            await replaceLinks(cap_id, linked)
            total_links += len(linked)
            logger.info("Relinked %s → %d links", cap_id[:8], len(linked))
        except Exception as exc:
            logger.error("Relink failed for %s (old links kept): %s", cap_id[:8], exc)
            failed += 1

    next_offset = position if position < total else None
    processed = max(0, position - offset)
    return {
        "status": "done" if next_offset is None else "partial",
        "captures_processed": processed,
        "captures_total": total,
        "next_offset": next_offset,
        "links_created": total_links,
        "failed": failed,
        "message": (
            f"Zpracováno {processed} z {total} záznamů, "
            f"vytvořeno {total_links} vazeb, chyby: {failed}"
            + ("" if next_offset is None else f". Pokračuj s offset={next_offset}.")
        ),
    }


# ── Graph data (for web UI visualization) ────────────────────────────────────

@app.get("/graph-data", summary="All nodes + edges for graph visualization")
async def get_graph_data(user_id: str = Depends(get_current_user)):
    """Returns all Capture nodes and LINKED_TO edges in vis-network format."""
    nodes = []
    edges = []

    async with get_session() as session:
        # Most-recent captures (bounded so a large brain returns a light payload;
        # the client renders a ~60-node overview from these anyway).
        result = await session.run(
            "MATCH (c:Capture) WHERE c.user_id = $uid "
            "RETURN c.id AS id, c.title AS title, c.summary AS summary, "
            "       c.created_at AS created_at, coalesce(c.merged_count, 1) AS merged_count, "
            "       c.place AS place, c.captured_at AS captured_at "
            "ORDER BY c.created_at DESC LIMIT 500",
            uid=user_id,
        )
        async for rec in result:
            nodes.append({
                "id": rec["id"],
                "label": (rec["title"] or "")[:35],
                "title": (rec["summary"] or "")[:120],
                "created_at": str(rec["created_at"]),
                "captured_at": rec["captured_at"],   # real capture time (photos)
                "place": rec["place"],               # venue → timeline Y lane
                "merged_count": rec["merged_count"],
                "type": "capture",
            })

        # All links
        result = await session.run(
            "MATCH (a:Capture)-[r:LINKED_TO]->(b:Capture) WHERE a.user_id = $uid "
            "RETURN a.id AS from_id, b.id AS to_id, "
            "       r.strength AS strength, r.type AS link_type",
            uid=user_id,
        )
        async for rec in result:
            edges.append({
                "from": rec["from_id"],
                "to": rec["to_id"],
                "value": float(rec["strength"] or 0.5),
                "title": rec["link_type"] or "",
                "type": "link",
            })

        # Subject branches: a hub node per Subject + a DEPICTS branch per capture
        result = await session.run(Q.GET_SUBJECTS_GRAPH, uid=user_id)
        async for rec in result:
            sid = rec["subject_id"]
            nodes.append({
                "id": sid,
                "label": rec["subject_name"] or "Předmět",
                "title": f"{rec['subject_kind'] or 'předmět'} · {len(rec['capture_ids'])} zdrojů",
                "type": "subject",
            })
            for cid in rec["capture_ids"]:
                edges.append({
                    "from": sid,
                    "to": cid,
                    "value": 1.0,
                    "title": "DEPICTS",
                    "type": "depicts",
                })

    return {"nodes": nodes, "edges": edges}


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", include_in_schema=False)
async def health():
    """Liveness INCLUDING the database. A plain 200 here once hid a deleted Aura
    instance for weeks — now a dead DB answers 503."""
    async def ping() -> None:
        async with get_session() as session:
            await (await session.run("RETURN 1 AS ok")).single()
    try:
        await asyncio.wait_for(ping(), timeout=8)
    except Exception as exc:  # noqa: BLE001
        logger.error("Health: database unreachable: %s", exc)
        return JSONResponse(status_code=503, content={
            "status": "degraded", "env": settings.app_env, "db": type(exc).__name__,
        })
    return {"status": "ok", "env": settings.app_env, "db": "ok"}


@app.get("/cron/keepalive", include_in_schema=False)
async def cron_keepalive(authorization: str = Header(default="")):
    """Daily write (Vercel Cron) so an Aura Free instance never sits idle long
    enough to be paused — a long-paused free instance gets deleted."""
    if settings.cron_secret:
        if authorization != f"Bearer {settings.cron_secret}":
            raise HTTPException(status_code=401, detail="Bad cron secret.")
    elif settings.is_production:
        raise HTTPException(status_code=503, detail="CRON_SECRET is not configured.")
    async with get_session() as session:
        rec = await (await session.run(Q.HEARTBEAT)).single()
    return {"ok": True, "beats": rec["beats"] if rec else 0}


# ── Backup / restore ──────────────────────────────────────────────────────────

@app.get("/export", response_model=BackupFile,
         summary="Everything you've captured, as one restorable file")
async def export_brain(
    embeddings: bool = Query(False, description="Include the 1024-dim vectors"),
    user_id: str = Depends(get_current_user),
) -> BackupFile:
    items: list[BackupItem] = []
    async with get_session() as session:
        result = await session.run(Q.EXPORT_CAPTURES, uid=user_id, embeddings=embeddings)
        async for rec in result:
            node = rec["c"]
            capture = CaptureNode(
                id=node["id"],
                created_at=_to_native(node.get("created_at")) or datetime.utcnow(),
                image_hash=node.get("image_hash", "") or "",
                attributes=_attrs_from_node(node, rec),
                embedding=list(node.get("embedding") or []) if embeddings else [],
            )
            location = None
            if node.get("lat") is not None and node.get("lon") is not None:
                location = LocationInfo(
                    lat=float(node["lat"]), lon=float(node["lon"]),
                    place=node.get("place") or "", locality=node.get("locality") or "",
                    captured_at=node.get("captured_at"),
                )
            items.append(BackupItem(capture=capture, location=location,
                                    context=node.get("context", "") or "",
                                    camera=node.get("camera", "") or "",
                                    note=node.get("note", "") or ""))
    return BackupFile(count=len(items), items=items)


async def _link_imported(entries: list[tuple[str, ExtractedAttributes, list[float]]]) -> None:
    """Draw links for freshly imported captures (after the response). Each later
    batch links back to the earlier ones, so a batched restore ends up fully linked."""
    for cid, attrs, emb in entries:
        if not any(v != 0.0 for v in (emb or [])[:10]):
            continue
        try:
            linked = await findSimilarCaptures(cid, attrs, emb)
            if linked:
                await persistLinks(cid, linked)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Import relink failed for %s: %s", cid[:8], exc)


@app.post("/import", response_model=ImportResponse,
          summary="Restore captures from a backup (or a device's offline cache)")
async def import_brain(
    req: ImportRequest,
    background: BackgroundTasks,
    user_id: str = Depends(get_current_user),
) -> ImportResponse:
    """Recreate captures with their ORIGINAL ids and dates — so photos the device
    keeps by capture id still match. Idempotent: ids already present are
    skipped, so an interrupted restore can simply be run again."""
    fresh: list[CaptureNode] = []
    skipped = 0
    for item in req.items:
        cap = item.capture
        if not cap.id:
            continue
        async with get_session() as session:
            owner = await (await session.run(Q.CAPTURE_OWNER, id=cap.id)).single()
        if owner is not None:
            skipped += 1          # already restored (or someone else's id) — never overwrite
            continue
        if len(cap.embedding or []) != 1024:
            cap.embedding = [0.0] * 1024      # flagged needs_embedding by the persist
        await _persist_capture(cap, user_id)

        extra = cap.attributes.extra or {}
        async with get_session() as session:
            if extra.get("url"):
                await session.run(Q.SET_CAPTURE_URL, id=cap.id, url=extra["url"])
            if any(extra.get(k) for k in ("og_image", "site_name", "page_description")):
                await session.run(Q.SET_CAPTURE_PREVIEW, id=cap.id,
                                  og_image=extra.get("og_image") or "",
                                  site_name=extra.get("site_name") or "",
                                  page_description=extra.get("page_description") or "")
            loc = item.location
            if loc is not None:
                await session.run(Q.SET_CAPTURE_LOCATION, id=cap.id, lat=loc.lat, lon=loc.lon,
                                  place=loc.place, locality=loc.locality,
                                  captured_at=loc.captured_at)
                if loc.place:
                    await session.run(Q.UPSERT_LOCATION, id=cap.id, name=loc.place,
                                      locality=loc.locality, lat=loc.lat, lon=loc.lon)
            if item.context:
                await session.run(Q.SET_CAPTURE_CONTEXT, id=cap.id, context=item.context)
            if item.camera:
                await session.run(Q.SET_CAPTURE_CAMERA, id=cap.id, camera=item.camera[:120])
            if item.note:
                await session.run(Q.SET_CAPTURE_NOTE, id=cap.id, uid=user_id, note=item.note)
        fresh.append(cap)

    # Records without a vector (exports omit them) → one batched embedding call.
    embedded = 0
    missing = [c for c in fresh if not any(v != 0.0 for v in c.embedding[:16])]
    if missing:
        from src.vision_extractor import getEmbeddingsBatch
        texts = [(f"{c.attributes.title} {c.attributes.summary} "
                  f"{' '.join(c.attributes.topics)}").strip() or " " for c in missing]
        try:
            vectors = await asyncio.get_running_loop().run_in_executor(
                None, getEmbeddingsBatch, texts)
        except Exception as exc:  # noqa: BLE001 — stays flagged; the drain heals it
            logger.warning("Import embedding failed (left for the drain): %s", exc)
            vectors = []
        for c, vec in zip(missing, vectors):
            if any(v != 0.0 for v in vec[:10]):
                async with get_session() as session:
                    await session.run(Q.UPDATE_EMBEDDING, id=c.id, embedding=vec)
                c.embedding = vec
                embedded += 1

    background.add_task(_link_imported, [(c.id, c.attributes, c.embedding) for c in fresh])
    background.add_task(_drain_pending_embeddings, user_id)
    logger.info("Import: %d new, %d skipped, %d embedded", len(fresh), skipped, embedded)
    return ImportResponse(imported=len(fresh), skipped=skipped, embedded=embedded,
                          ids=[c.id for c in fresh])


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
        log_level=settings.app_log_level,
    )
