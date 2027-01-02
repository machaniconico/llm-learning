import io
import json
import subprocess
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
        "eval_duration_ms": None,
        "tok_per_s": None,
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


@pytest.mark.parametrize(
    "tag",
    [
        "-x",
        "a b",
        "a\n",
        "a\t",
        "a\x00",
        "a;b",
        "a|b",
        "$(whoami)",
        "a/b",
        "a\\b",
        "a..b",
        "a:..",
        "大",
        "X",
        "a:",
        "a:b:c",
        "a" * 97,
        "a:" + "b" * 32,
        None,
        1,
        True,
    ],
)
def test_create_rejects_tags(tag, monkeypatch, tmp_path):
    launch = Mock()
    monkeypatch.setattr(subprocess, "run", launch)
    with pytest.raises(ValueError):
        ollama.create(tag, tmp_path)
    launch.assert_not_called()


def test_create_arguments(tmp_path, monkeypatch, upstream):
    upstream.return_value = reply({"models": []})
    monkeypatch.setenv("HTTP_PROXY", "http://invalid")
    monkeypatch.setenv("OLLAMA_HOST", "http://invalid")
    which = Mock(return_value="/usr/bin/ollama")
    monkeypatch.setattr(ollama.shutil, "which", which)
    launch = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(subprocess, "run", launch)
    assert ollama.create("story-q4", tmp_path) == "story-q4:latest"
    which.assert_called_once_with("ollama", path="/usr/local/bin:/usr/bin:/bin")
    launch.assert_called_once_with(
        [
            "/usr/bin/ollama",
            "create",
            "story-q4:latest",
            "-f",
            str(tmp_path / "Modelfile"),
        ],
        cwd=tmp_path,
        shell=False,
        check=False,
        timeout=120,
        env={"OLLAMA_HOST": "http://127.0.0.1:11434", "HOME": str(tmp_path)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


@pytest.mark.parametrize(
    "count,elapsed,ms,rate",
    [
        (24, 600000000, 600, 40),
        (0, 1000000, 1, 0),
        (1, 0, 0, None),
        (1, None, None, None),
        (None, 1000000, 1, None),
        (True, 1000000, 1, None),
        (1, False, None, None),
        (-1, 1000000, 1, None),
        (2, -1, None, None),
        (2, "1", None, None),
    ],
)
def test_generation_speed(upstream, count, elapsed, ms, rate):
    data = {"response": "ok", "total_duration": 1500000000}
    if count is not None:
        data["eval_count"] = count
    if elapsed is not None:
        data["eval_duration"] = elapsed
    upstream.return_value = reply(data)
    result = client.post(url, json=body).json()
    assert result["eval_duration_ms"] == ms
    assert result["tok_per_s"] == rate
    assert result["total_duration_ms"] == 1500
