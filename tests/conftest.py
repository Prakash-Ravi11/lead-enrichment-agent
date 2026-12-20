"""Keep offline tests from using a real HTTPX transport."""

import httpx
import pytest

import main


@pytest.fixture(autouse=True)
def block_live_httpx(monkeypatch, tmp_path_factory):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Offline tests cannot use a real HTTP transport")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbidden)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    monkeypatch.setattr(
        main, "ROOT_ENV", tmp_path_factory.getbasetemp() / "offline.env"
    )
    for name in ("GROQ_API_KEY", "OPENAI_API_KEY", "GROQ_FREE_PLAN_CONFIRMED"):
        monkeypatch.delenv(name, raising=False)
