"""
/relink: time-boxed, resumable, and never destroys links it can't replace.
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from src import link_engine, main
from src.models import LinkedCapture, LinkType


def _records(n):
    return [{"id": f"c{i}", "title": f"title {i}", "summary": f"summary {i}",
             "embedding": [0.1] * 1024} for i in range(n)]


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def __aiter__(self):
        async def gen():
            for row in self.rows:
                yield row
        return gen()


@pytest.fixture
def relink(monkeypatch):
    def setup(records, find=None):
        session = MagicMock()
        session.run = AsyncMock(return_value=_Rows(records))
        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(return_value=session)
        ctx.__aexit__ = AsyncMock(return_value=False)
        monkeypatch.setattr(main, "get_session", lambda: ctx)
        find = find or AsyncMock(return_value=[])
        replace = AsyncMock()
        monkeypatch.setattr(main, "findSimilarCaptures", find)
        monkeypatch.setattr(main, "replaceLinks", replace)
        return find, replace, session
    return setup


async def test_model_sees_the_capture_title_and_summary(relink):
    find, _, _ = relink(_records(1))
    await main.relink_all(offset=0, user_id="u1")
    attrs = find.await_args.args[1]
    assert (attrs.title, attrs.summary) == ("title 0", "summary 0")
    assert find.await_args.kwargs["strict"] is True


async def test_stops_at_the_budget_and_resumes(relink, monkeypatch):
    _, replace, _ = relink(_records(3))
    monkeypatch.setattr(main, "_RELINK_BUDGET_S", 0.0)
    seen, offset = [], 0
    while offset is not None:
        result = await main.relink_all(offset=offset, user_id="u1")
        offset = result["next_offset"]
        seen.append((result["status"], offset))
    assert seen == [("partial", 1), ("partial", 2), ("done", None)]
    assert [c.args[0] for c in replace.await_args_list] == ["c0", "c1", "c2"]


async def test_no_bulk_delete_and_failures_keep_old_links(relink):
    find = AsyncMock(side_effect=[RuntimeError("model down"), []])
    _, replace, session = relink(_records(2), find)
    result = await main.relink_all(offset=0, user_id="u1")
    assert result["failed"] == 1
    assert [c.args[0] for c in replace.await_args_list] == ["c1"]
    assert not any("DELETE" in call.args[0] for call in session.run.await_args_list)


async def test_strict_enrichment_raises_instead_of_degrading(monkeypatch):
    link = LinkedCapture(capture_id="x", link_type=LinkType.topic_overlap, strength=0.5)
    monkeypatch.setattr(link_engine, "_enrich_blocking", lambda *a: None)
    assert await link_engine._enrich_links("t", "s", [link]) == [link]
    with pytest.raises(RuntimeError):
        await link_engine._enrich_links("t", "s", [link], strict=True)
