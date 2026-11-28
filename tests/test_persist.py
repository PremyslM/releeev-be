"""
A capture and its entities are written by one statement.
"""
import re
from unittest.mock import AsyncMock, MagicMock

from src import main
from src.models import CaptureNode, ExtractedAttributes


async def test_persist_is_one_statement_that_uses_everything_it_is_given(monkeypatch):
    session = MagicMock()
    session.run = AsyncMock()
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=session)
    ctx.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(main, "get_session", lambda: ctx)

    attrs = ExtractedAttributes(title="t", topics=["a", "b"], people=["p"], places=["x"])
    await main._persist_capture(CaptureNode(attributes=attrs, embedding=[0.0] * 1024), "u1")

    session.run.assert_awaited_once()
    query, params = session.run.await_args.args[0], session.run.await_args.kwargs
    assert set(re.findall(r"\$(\w+)", query)) == set(params)
    assert params["topics"] == ["a", "b"]
    assert params["needs_embedding"] is True
