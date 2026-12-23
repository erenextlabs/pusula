"""Billed usage is recorded per request (OpenRouter reports the cost), failed attempts included."""
import asyncio
import json
from types import SimpleNamespace

from pusula.llm import chat_json


class _Usage:
    def __init__(self, cost):
        self.cost = cost

    def model_dump(self):
        return {"cost": self.cost, "completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 7}}


class _Client:
    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kw):
        self.calls = getattr(self, "calls", []) + [kw]
        content, finish = self.replies.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))],
                               usage=_Usage(0.001))


def test_usage_includes_failed_attempts(monkeypatch):
    monkeypatch.setattr("pusula.llm.asyncio.sleep", _no_wait)  # the retry back-off
    client = _Client([("{", "length"), (json.dumps({"a": "A"}), "stop")])
    usage = []
    out = asyncio.run(chat_json(client, "m", [], {"type": "object"}, usage=usage))
    assert out == {"a": "A"}
    assert len(usage) == 2 and sum(u["cost"] for u in usage) == 0.002
    assert [u["finish_reason"] for u in usage] == ["length", "stop"]  # runaway outputs can be counted


def test_usage_is_optional():
    client = _Client([(json.dumps({"a": "B"}), "stop")])
    assert asyncio.run(chat_json(client, "m", [], {"type": "object"})) == {"a": "B"}


def test_retry_sampling_after_a_failed_attempt(monkeypatch):
    monkeypatch.setattr("pusula.llm.asyncio.sleep", _no_wait)
    client = _Client([("{", "length"), (json.dumps({"a": "A"}), "stop")])
    body = {"chat_template_kwargs": {"enable_thinking": True}}
    out = asyncio.run(chat_json(client, "m", [], {"type": "object"}, temperature=0.0, top_p=1.0, extra_body=body,
                                retry_sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 20}))
    assert out == {"a": "A"}
    first, second = client.calls
    assert (first["temperature"], first["top_p"], first["extra_body"]) == (0.0, 1.0, body)  # first try unchanged
    assert (second["temperature"], second["top_p"]) == (1.0, 0.95)  # a greedy loop is not repeated
    assert second["extra_body"] == {**body, "top_k": 20}


async def _no_wait(*_):
    return None


class _Hung:
    """A server that answers /models but never finishes a completion: every request times out."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kw):
        import httpx
        from openai import APITimeoutError

        self.calls += 1
        raise APITimeoutError(request=httpx.Request("POST", "http://x/v1/chat/completions"))


def test_timeout_uses_up_a_retry():
    client = _Hung()
    assert asyncio.run(chat_json(client, "m", [], {"type": "object"}, retries=3)) is None
    assert client.calls == 3  # before: resent forever (a timeout is an APIConnectionError)


class _Drops:
    """A live server that closes the connection without a reply, `n` times, then answers."""

    base_url = "http://x/v1"

    def __init__(self, n):
        self.n = n
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kw):
        import httpx
        from openai import APIConnectionError

        self.calls += 1
        if self.calls <= self.n:
            raise APIConnectionError(request=httpx.Request("POST", "http://x/v1/chat/completions"))
        choice = SimpleNamespace(message=SimpleNamespace(content='{"a": "B"}'), finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)


def test_dropped_connections_are_bounded(monkeypatch):
    from pusula.llm import MAX_DROPS

    monkeypatch.setattr("pusula.llm.asyncio.sleep", _no_wait)
    monkeypatch.setattr("pusula.llm.wait_for_server", _no_wait)
    client = _Drops(MAX_DROPS)  # a restarting server: no retry is used up
    assert asyncio.run(chat_json(client, "m", [], {"type": "object"}, retries=1)) == {"a": "B"}
    client = _Drops(10**6)
    assert asyncio.run(chat_json(client, "m", [], {"type": "object"})) is None
    assert client.calls == MAX_DROPS + 1  # before: resent forever while /models answered


def test_dead_server_stops_the_pool():
    import pytest

    from pusula.llm import ServerUnavailable, run_pool

    seen, results = [], []

    async def worker(i):
        seen.append(i)
        if i == 2:
            raise ServerUnavailable("gone")
        return i

    with pytest.raises(ServerUnavailable):
        asyncio.run(run_pool(range(100), worker, 1, lambda item, r: results.append(r)))
    assert results == [0, 1] and seen == [0, 1, 2]  # the rest is drained without work; a rerun resumes by id


def test_server_wait_is_bounded(monkeypatch):
    import pytest

    from pusula.llm import ServerUnavailable, wait_for_server

    monkeypatch.setattr("pusula.llm.asyncio.sleep", _no_wait)
    with pytest.raises(ServerUnavailable):
        asyncio.run(wait_for_server("http://127.0.0.1:9/v1", timeout_s=0.0))


def test_server_start_wait_reads_env(monkeypatch):
    """The start-up wait (judge, factory) uses LLM_SERVER_WAIT too, not a fixed hour."""
    import pytest

    from pusula.llm import ServerUnavailable, wait_for_server

    monkeypatch.setattr("pusula.llm.asyncio.sleep", _no_wait)
    monkeypatch.setenv("LLM_SERVER_WAIT", "0")
    with pytest.raises(ServerUnavailable, match=r"in 0s"):
        asyncio.run(wait_for_server("http://127.0.0.1:9/v1"))


def test_server_wait_sends_api_key(monkeypatch):
    """Hosted endpoints (e.g. AMD Token Lab) answer /models with 401 without the key; a local vLLM needs none."""
    import urllib.request

    from pusula.llm import wait_for_server

    seen = []

    class _Ok:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen.append(req.get_header("Authorization"))
        return _Ok()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("LLM_API_KEY", "k-test")
    asyncio.run(wait_for_server("http://127.0.0.1:9/v1", timeout_s=0.0))
    monkeypatch.delenv("LLM_API_KEY")
    asyncio.run(wait_for_server("http://127.0.0.1:9/v1", timeout_s=0.0))
    assert seen == ["Bearer k-test", None]
