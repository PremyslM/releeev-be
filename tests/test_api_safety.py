"""
Sign-up gate and ingest concurrency. Neo4j, Claude and Voyage are all faked.
"""
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import BackgroundTasks, HTTPException

from src import main
from src.config import Settings
from src.models import AnalyzeNoteRequest, ExtractedAttributes, RegisterRequest

_MODEL_SECONDS = 0.3


class _FakeSession:
    """Remembers stored content hashes so the dedup lookup behaves like the DB."""

    def __init__(self, store: dict):
        self.store = store

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def run(self, query, **params):
        result = MagicMock()
        record = None
        if query is main.Q.GET_CAPTURE_BY_HASH:
            node = self.store.get(params["image_hash"])
            record = {"c": node} if node else None
        result.single = AsyncMock(return_value=record)
        return result


@pytest.fixture
def ingest(monkeypatch):
    """analyze_note with a slow, blocking model call and an in-memory store."""
    store: dict = {}
    persisted: list = []

    def slow_extract(note, lang=""):
        time.sleep(_MODEL_SECONDS)          # blocks its thread, like the real SDK
        return ExtractedAttributes(title=note)

    async def persist(capture, user_id):
        persisted.append(capture)
        store[capture.image_hash] = {"id": capture.id, "title": capture.attributes.title}

    monkeypatch.setattr(main, "get_session", lambda: _FakeSession(store))
    monkeypatch.setattr(main, "extractAttributesFromNote", slow_extract)
    monkeypatch.setattr(main, "getEmbedding", lambda text: [0.1] * 1024)
    monkeypatch.setattr(main, "_persist_capture", persist)
    monkeypatch.setattr(main, "findSimilarCaptures", AsyncMock(return_value=[]))
    monkeypatch.setattr(main, "persistLinks", AsyncMock())
    monkeypatch.setattr(main, "_auto_group_on_upload", AsyncMock(return_value=None))
    monkeypatch.setattr(main, "_attach_context", AsyncMock(return_value=""))

    def call(text: str, user: str = "u1"):
        return main.analyze_note(
            req=AnalyzeNoteRequest(text=text), background=BackgroundTasks(), user_id=user)

    return call, persisted


async def test_event_loop_stays_free_during_extraction(ingest):
    call, _ = ingest
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    task = asyncio.create_task(ticker())
    await call("a note")
    task.cancel()
    assert ticks >= 5


async def test_identical_concurrent_requests_store_one_capture(ingest):
    call, persisted = ingest
    first, second = await asyncio.gather(call("same thought"), call("Same   thought"))
    assert len(persisted) == 1
    assert first.capture_id == second.capture_id


async def test_different_content_runs_concurrently(ingest):
    call, persisted = ingest
    t0 = time.perf_counter()
    await asyncio.gather(call("one"), call("two"))
    assert len(persisted) == 2
    assert time.perf_counter() - t0 < _MODEL_SECONDS * 1.8


def test_registration_is_closed_by_default(monkeypatch):
    monkeypatch.delenv("ALLOW_REGISTRATION", raising=False)
    assert Settings(_env_file=None).allow_registration is False


async def test_closed_registration_never_touches_the_database(monkeypatch):
    monkeypatch.setattr(main.settings, "allow_registration", False)
    session = MagicMock(side_effect=AssertionError("database touched"))
    monkeypatch.setattr(main, "get_session", session)
    with pytest.raises(HTTPException) as err:
        await main.register(RegisterRequest(email="a@example.com", password="test-pass-1"))
    assert err.value.status_code == 403


async def test_open_registration_creates_an_account(monkeypatch):
    monkeypatch.setattr(main.settings, "allow_registration", True)
    monkeypatch.setattr(main, "get_session", lambda: _FakeSession({}))
    monkeypatch.setattr(main, "hash_password", lambda pw: "hashed")
    monkeypatch.setattr(main, "create_token", lambda uid: "token")
    resp = await main.register(
        RegisterRequest(email="a@example.com", password="test-pass-1"))
    assert resp.email == "a@example.com"


def test_ingest_routes_keep_their_request_schema():
    """The locking wrapper must not hide the body model from FastAPI."""
    paths = main.app.openapi()["paths"]
    for path in ("/analyze-capture", "/analyze-url", "/analyze-note"):
        assert "requestBody" in paths[path]["post"], path
        assert not paths[path]["post"].get("parameters") or all(
            p["name"] == "authorization" for p in paths[path]["post"]["parameters"])
    assert "/auth/claim-orphans" not in paths


async def test_context_summary_is_written_after_the_response(ingest, monkeypatch):
    call, persisted = ingest
    attach = AsyncMock()
    monkeypatch.setattr(main, "_attach_context", attach)
    background = BackgroundTasks()
    resp = await main.analyze_note(
        req=AnalyzeNoteRequest(text="later"), background=background, user_id="u1")

    attach.assert_not_awaited()              # the response didn't wait for it
    assert resp.context == ""
    assert background.tasks[0].func is attach  # first in line after the response
    await background()
    attach.assert_awaited_once()
    assert attach.await_args.args[0] == persisted[0].id
