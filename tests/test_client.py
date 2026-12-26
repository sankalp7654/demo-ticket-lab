import httpx
import pytest

from ticketlab import LLMClient, LLMRequestError, LLMUnavailableError


def api_reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={
        "model": "claude-haiku-5-5", "stop_reason": "end_turn",
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}],
        "usage": {"input_tokens": 20, "output_tokens": 10},
    })


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    async def instant(attempt, retry_after=None): ...
    monkeypatch.setattr(LLMClient, "_backoff", staticmethod(instant))   # tests shouldn't really sleep


def client_with(handler, **kw) -> LLMClient:
    return LLMClient("sk-test", transport=httpx.MockTransport(handler), **kw)


async def test_happy_path():
    async with client_with(lambda request: api_reply("billing")) as c:
        r = await c.complete("hi")
    assert r.text == "billing"
    assert r.input_tokens == 20


async def test_retries_on_overload_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(529, json={}) if len(calls) < 3 else api_reply("ok")

    async with client_with(handler) as c:
        assert (await c.complete("x")).text == "ok"
    assert len(calls) == 3


async def test_gives_up_after_max_retries():
    async with client_with(lambda request: httpx.Response(429, json={}), max_retries=2) as c:
        with pytest.raises(LLMUnavailableError):
            await c.complete("x")


async def test_bad_request_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "bad field"}})

    async with client_with(handler) as c:
        with pytest.raises(LLMRequestError, match="bad field"):
            await c.complete("x")
    assert len(calls) == 1
