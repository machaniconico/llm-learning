"""Bounded requests to the local Ollama daemon."""

import json
import logging
import re
import shutil
import subprocess
import urllib.request
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError

BASE_URL = "http://127.0.0.1:11434"
MAX_BYTES = 2 * 1024 * 1024


class OllamaUnavailableError(ConnectionError):
    pass


class OllamaUpstreamError(RuntimeError):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _request(path, timeout, opener, payload=None):
    if opener is None:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), _NoRedirect()
        )
    request = urllib.request.Request(BASE_URL + path)
    if payload is not None:
        request.data = json.dumps(payload).encode()
        request.add_header("Content-Type", "application/json")
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.status != 200:
                raise OllamaUpstreamError(f"Ollama HTTP {response.status}")
            raw = response.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise OllamaUpstreamError("Ollama response exceeds 2 MiB")
        result = json.loads(raw.decode("utf-8"))
        if not isinstance(result, dict):
            raise OllamaUpstreamError("Invalid Ollama response")
        return result
    except HTTPError as exc:
        exc.close()
        raise OllamaUpstreamError(f"Ollama HTTP {exc.code}") from exc
    except OSError as exc:
        raise OllamaUnavailableError("Ollama is unavailable or timed out") from exc
    except (HTTPException, ValueError, RecursionError) as exc:
        raise OllamaUpstreamError("Invalid Ollama response") from exc


def _valid_utf8_str(value):
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _valid_model(name):
    return (
        isinstance(name, str)
        and 0 < len(name) <= 128
        and bool(name.strip())
        and name.isprintable()
    )


def _count(value):
    return value if type(value) is int and 0 <= value < 2**64 else None


def get_status(opener=None) -> dict:
    try:
        entries = _request("/api/tags", 5, opener).get("models")
        if not isinstance(entries, list):
            raise OllamaUpstreamError("Invalid Ollama model list")
        models = []
        for entry in entries:
            if not isinstance(entry, dict) or not _valid_model(entry.get("name")):
                continue
            modified = entry.get("modified_at")
            models.append(
                {
                    "name": entry["name"].strip(),
                    "size": _count(entry.get("size")),
                    "modified_at": modified if _valid_utf8_str(modified) else None,
                }
            )
        return {
            "available": True,
            "base_url": BASE_URL,
            "models": models,
            "error": None,
        }
    except (OllamaUnavailableError, OllamaUpstreamError) as exc:
        return {
            "available": False,
            "base_url": BASE_URL,
            "models": [],
            "error": str(exc),
        }


def generate(
    model: str,
    prompt: str,
    *,
    temperature: float = 0.7,
    num_predict: int = 128,
    opener=None,
) -> dict:
    if not _valid_model(model):
        raise ValueError("Invalid Ollama model name")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
        raise ValueError("Invalid Ollama prompt")
    model = model.strip()
    result = _request(
        "/api/generate",
        30,
        opener,
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
        },
    )
    if not _valid_utf8_str(result.get("response")):
        raise OllamaUpstreamError("Missing Ollama response")
    duration = _count(result.get("total_duration"))
    count = _count(result.get("eval_count"))
    elapsed = _count(result.get("eval_duration"))
    return {
        "model": result["model"] if _valid_model(result.get("model")) else model,
        "response": result["response"],
        "eval_count": count,
        "eval_duration_ms": elapsed / 1_000_000 if elapsed is not None else None,
        "tok_per_s": count * 1_000_000_000 / elapsed
        if count is not None and elapsed
        else None,
        "total_duration_ms": duration / 1_000_000 if duration is not None else None,
    }


def canonical_tag(tag: str) -> str:
    if (
        not isinstance(tag, str)
        or ".." in tag
        or not re.fullmatch(
            r"[a-z0-9][a-z0-9._-]{0,95}(?::[a-z0-9][a-z0-9._-]{0,30})?", tag
        )
    ):
        raise ValueError("Invalid Ollama tag")
    return tag if ":" in tag else tag + ":latest"


def create(tag: str, directory: Path) -> str:
    tag = canonical_tag(tag)
    exe = shutil.which("ollama", path="/usr/local/bin:/usr/bin:/bin")
    if not exe or not get_status()["available"]:
        raise OllamaUnavailableError("Ollama unavailable")
    try:
        result = subprocess.run(
            [exe, "create", tag, "-f", str(directory / "Modelfile")],
            shell=False,
            check=False,
            cwd=directory,
            timeout=120,
            env={"OLLAMA_HOST": BASE_URL, "HOME": str(directory)},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Ollama timeout") from exc
    except OSError as exc:
        raise OllamaUnavailableError("Ollama unavailable") from exc
    logging.getLogger(__name__).log(
        logging.ERROR if result.returncode else logging.INFO,
        "Ollama create exit code %d",
        result.returncode,
    )
    if result.returncode:
        raise OllamaUpstreamError("Ollama create failed")
    return tag
