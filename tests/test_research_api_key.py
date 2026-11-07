"""The shared web-search contract: x-api-key goes out only when EXECUTE_API_KEY is set.

lazy-agent-service /execute requires the key once it is configured server-side; sending an
empty header instead of none would make every search fail there, so both branches are pinned.
"""

from __future__ import annotations

import asyncio

import pytest

from app import research_tools
from app.config import Settings
from app.research_tools import ResearchTools, shared_web_search


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    """Stands in for httpx.AsyncClient and records the headers each POST carried."""

    captured: list[dict] = []

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, headers=None):
        _FakeClient.captured.append({"url": url, "json": json, "headers": headers})
        return _FakeResponse({"status": "ok", "results": [
            {"title": "t", "url": "https://example.com/a", "snippet": "s"},
        ]})


@pytest.fixture
def fake_http(monkeypatch):
    _FakeClient.captured = []
    monkeypatch.setattr(research_tools.httpx, "AsyncClient", _FakeClient)
    return _FakeClient


def test_settings_read_execute_api_key_from_env(monkeypatch):
    """Settings reads the key at import time like every other env field; reload proves it."""
    import importlib

    import app.config as config_mod

    monkeypatch.setenv("EXECUTE_API_KEY", "from-env")
    reloaded = importlib.reload(config_mod)
    try:
        assert reloaded.Settings().execute_api_key == "from-env"
        assert reloaded.settings.execute_api_key == "from-env"
    finally:
        monkeypatch.delenv("EXECUTE_API_KEY", raising=False)
        importlib.reload(config_mod)  # restore the import-time defaults for the rest of the suite
    assert config_mod.Settings().execute_api_key == ""


def test_search_sends_the_key_when_configured(fake_http):
    settings = Settings(execute_api_key="k3y")
    res = asyncio.run(ResearchTools(settings)._web_search({"query": "bittle", "limit": 3}))
    assert res["ok"] is True and res["count"] == 1
    assert fake_http.captured[0]["headers"] == {"x-api-key": "k3y"}


def test_search_sends_no_header_when_the_key_is_empty(fake_http):
    settings = Settings(execute_api_key="")
    res = asyncio.run(ResearchTools(settings)._web_search({"query": "bittle", "limit": 3}))
    assert res["ok"] is True
    assert fake_http.captured[0]["headers"] is None


def test_shared_search_falls_back_to_the_env_when_no_key_is_passed(fake_http, monkeypatch):
    monkeypatch.setenv("EXECUTE_API_KEY", "env-key")
    asyncio.run(shared_web_search("q", 2, base_url="http://search.test"))
    assert fake_http.captured[0]["headers"] == {"x-api-key": "env-key"}

    _FakeClient.captured = []
    monkeypatch.setenv("EXECUTE_API_KEY", "")
    asyncio.run(shared_web_search("q", 2, base_url="http://search.test"))
    assert _FakeClient.captured[0]["headers"] is None


def test_shared_search_posts_the_shared_execute_contract(fake_http):
    asyncio.run(shared_web_search("q", 2, base_url="http://search.test/", api_key="x"))
    call = fake_http.captured[0]
    assert call["url"] == "http://search.test/execute/web_search"
    assert call["json"] == {"query": "q", "limit": 2}
