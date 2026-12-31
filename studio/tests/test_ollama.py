import io
import json
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

import pytest
from fastapi.testclient import TestClient

from small_llm import ollama, server


def reply(data, status=200):
    response = io.BytesIO(
        data if isinstance(data, bytes) else json.dumps(data).encode()
    )
    response.status = status
    return response


def test_status():
    opener = Mock()
    model = {"name": "demo:latest", "size": 123, "modified_at": "2026-01-01"}
    opener.open.return_value = reply(
        {
            "models": [
                model,
                None,
                {},
                {"name": 1},
                {"name": " "},
                {"name": "bad\n"},
                {"name": "other", "size": True, "modified_at": []},
            ]
        }
    )
    assert ollama.get_status(opener) == {
        "available": True,
        "base_url": "http://127.0.0.1:11434",
        "error": None,
        "models": [model, {"name": "other", "size": None, "modified_at": None}],
    }
    request = opener.open.call_args.args[0]
    assert request.full_url == "http://127.0.0.1:11434/api/tags"
    assert request.get_method() == "GET"
    assert opener.open.call_args.kwargs == {"timeout": 5}


@pytest.mark.parametrize(
    "failure",
    [
        ConnectionRefusedError(),
        TimeoutError(),
        b"{",
        b"[]",
        b"x" * (ollama.MAX_BYTES + 1),
    ],
)
def test_offline(failure):
    opener = Mock()
    if isinstance(failure, bytes):
        opener.open.return_value = reply(failure)
    else:
        opener.open.side_effect = failure
    result = ollama.get_status(opener)
    assert result["available"] is False and result["models"] == [] and result["error"]


def test_generate():
    opener = Mock()
    opener.open.return_value = reply(
        {"response": "はい", "eval_count": 3, "total_duration": 1250000}
    )
    assert ollama.generate(" demo ", "こんにちは", opener=opener) == {
        "model": "demo",
        "response": "はい",
        "eval_count": 3,
        "total_duration_ms": 1.25,
    }
    request = opener.open.call_args.args[0]
    assert request.full_url == "http://127.0.0.1:11434/api/generate"
    assert request.get_method() == "POST"
    assert opener.open.call_args.kwargs == {"timeout": 30}
    assert json.loads(request.data) == {
        "model": "demo",
        "prompt": "こんにちは",
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 128},
    }


def test_local_only(monkeypatch):
    for key in ("HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(key, "http://proxy.invalid")

    def check(*handlers):
        assert any(isinstance(h, ProxyHandler) and h.proxies == {} for h in handlers)
        opener = build_opener(*handlers)
        assert not any(
            isinstance(h, ProxyHandler) and h.proxies for h in opener.handlers
        )
        redirect = next(h for h in opener.handlers if isinstance(h, ollama._NoRedirect))
        assert (
            redirect.redirect_request(None, None, 302, "", {}, "http://example.invalid")
            is None
        )
        opener.open = Mock(return_value=reply({"models": [], "response": "ok"}))
        return opener

    monkeypatch.setattr(ollama.urllib.request, "build_opener", check)
    assert ollama.get_status()["available"]
    assert ollama.generate("demo", "hi")["response"] == "ok"


@pytest.fixture
def upstream(monkeypatch):
    opener = Mock()
    monkeypatch.setattr(ollama.urllib.request, "build_opener", lambda *args: opener)
    return opener.open


client = TestClient(server.app)
body = {"model": "demo", "prompt": "hi"}
url = "/api/ollama/generate"


def test_api_offline(upstream):
    upstream.side_effect = ConnectionRefusedError()
    response = client.get("/api/ollama/status")
    assert response.status_code == 200 and not response.json()["available"]
    assert client.post(url, json=body).status_code == 503


def test_api_success(upstream):
    upstream.return_value = reply({"response": "ok"})
    response = client.post(url, json=body | {"temperature": 0, "num_predict": 512})
    assert response.status_code == 200 and response.json()["response"] == "ok"
    assert json.loads(upstream.call_args.args[0].data)["options"] == {
        "temperature": 0,
        "num_predict": 512,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"host": "example.invalid"},
        {"model": ""},
        {"model": " "},
        {"model": "demo\n"},
        {"model": "x" * 129},
        {"prompt": ""},
        {"prompt": " "},
        {"prompt": "x" * 4097},
        {"temperature": -1},
        {"temperature": 2.1},
        {"temperature": False},
        {"temperature": True},
        {"temperature": "0.5"},
        {"num_predict": 0},
        {"num_predict": 513},
        {"num_predict": True},
        {"num_predict": False},
        {"num_predict": 1.5},
    ],
)
def test_api_validation(upstream, change):
    assert client.post(url, json=body | change).status_code == 422
    upstream.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        b'{"model":"demo","prompt":"hi","temperature":1e400}',
        b'{"model":"demo","prompt":"hi","num_predict":1e400}',
    ],
    ids=["temperature", "num_predict"],
)
def test_api_numeric_overflow(upstream, payload):
    response = client.post(
        url, content=payload, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid numeric input"}
    upstream.assert_not_called()


@pytest.mark.parametrize(
    "data", [b"{", {}, {"response": 1}, b" " * ollama.MAX_BYTES + b'{"response":"ok"}']
)
def test_api_bad_response(upstream, data):
    upstream.return_value = reply(data)
    assert client.post(url, json=body).status_code == 502


def test_api_http_error(upstream):
    upstream.side_effect = HTTPError(ollama.BASE_URL, 404, "missing", {}, None)
    assert client.post(url, json=body).status_code == 502


SURROGATES = ["\ud800", "\udbff", "\udc00", "\udfff"]
PAIR = "\ud83d\ude00"


@pytest.mark.parametrize("value", SURROGATES, ids=lambda v: f"u+{ord(v):04x}")
def test_api_surrogate_response(upstream, value):
    upstream.return_value = reply({"response": value})
    response = client.post(url, json=body)
    assert response.status_code == 502
    assert response.json() == {"detail": "Missing Ollama response"}


@pytest.mark.parametrize("value", SURROGATES, ids=lambda v: f"u+{ord(v):04x}")
def test_api_surrogate_model(upstream, value):
    upstream.return_value = reply({"model": value, "response": "ok"})
    response = client.post(url, json=body)
    assert response.status_code == 200
    assert response.json()["model"] == "demo"
    assert response.json()["response"] == "ok"


@pytest.mark.parametrize("value", SURROGATES, ids=lambda v: f"u+{ord(v):04x}")
def test_api_surrogate_name(upstream, value):
    upstream.return_value = reply(
        {
            "models": [
                {"name": value, "size": 1, "modified_at": "2026-01-01"},
                {"name": "other", "size": 2, "modified_at": "2026-01-02"},
            ]
        }
    )
    response = client.get("/api/ollama/status")
    assert response.status_code == 200
    assert response.json() == {
        "available": True,
        "base_url": "http://127.0.0.1:11434",
        "error": None,
        "models": [{"name": "other", "size": 2, "modified_at": "2026-01-02"}],
    }


@pytest.mark.parametrize("value", SURROGATES, ids=lambda v: f"u+{ord(v):04x}")
def test_api_surrogate_modified_at(upstream, value):
    upstream.return_value = reply(
        {
            "models": [
                {"name": "demo", "size": 1, "modified_at": value},
                {"name": "other", "size": 2, "modified_at": "2026-01-02"},
            ]
        }
    )
    response = client.get("/api/ollama/status")
    assert response.status_code == 200
    assert response.json() == {
        "available": True,
        "base_url": "http://127.0.0.1:11434",
        "error": None,
        "models": [
            {"name": "demo", "size": 1, "modified_at": None},
            {"name": "other", "size": 2, "modified_at": "2026-01-02"},
        ],
    }


def test_api_surrogate_pair_allowed(upstream):
    upstream.return_value = reply(
        {
            "models": [
                {"name": PAIR, "size": 1, "modified_at": PAIR},
            ]
        }
    )
    status = client.get("/api/ollama/status")
    assert status.status_code == 200
    assert status.json() == {
        "available": True,
        "base_url": "http://127.0.0.1:11434",
        "error": None,
        "models": [{"name": "😀", "size": 1, "modified_at": "😀"}],
    }

    upstream.return_value = reply({"model": PAIR, "response": PAIR})
    generated = client.post(url, json=body)
    assert generated.status_code == 200
    assert generated.json()["model"] == "😀"
    assert generated.json()["response"] == "😀"
