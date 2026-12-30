"""Public Hub trend snapshot. Derive local paths and readiness on every read."""

import json
import math
import re
import shlex
import tempfile
import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from typing import Literal
from urllib.request import Request, urlopen

from . import paths
from .config import DATA

SOURCE = (
    "https://huggingface.co/api/models?pipeline_tag=text-generation"
    "&sort=trendingScore&direction=-1&limit=30"
)
TTL = timedelta(hours=6)
Sort = Literal["trending", "likes", "downloads", "params"]
_lock = threading.Lock()
_component = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}")
_size = re.compile(
    r"(?<![0-9.])([0-9]{1,5}(?:\.[0-9]{1,6})?)B(?![a-z0-9])", re.IGNORECASE | re.ASCII
)


def fetch_models() -> list[dict]:
    request = Request(SOURCE, headers={"User-Agent": "Small-LLM-Studio/ModelRadar"})
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def estimate_params_b(name: str, tags: Iterable[str] = ()) -> float | None:
    for text in (name, *tags):
        match = _size.search(text)
        if match and (size := float(match[1])) > 0:
            return size
    return None


def _number(value: object) -> float:
    try:
        number = float(value) if type(value) in (int, float, str) else 0.0
    except (ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def normalize_model(raw: dict, root: Path) -> dict | None:
    model_id = raw.get("id")
    if not isinstance(model_id, str) or model_id.count("/") != 1:
        return None
    owner, name = model_id.split("/")
    if any(
        not _component.fullmatch(part)
        or part.endswith((".", "-", ".git"))
        or ".." in part
        or "--" in part
        for part in (owner, name)
    ):
        return None

    slug = f"{owner}--{name}"
    directory = DATA / "hf-models" / slug
    model_root = root / directory.parent
    try:
        local = paths.confined(root / directory, model_root)
    except ValueError:
        return None
    try:
        local_ready = (
            local.is_dir() and paths.confined(local / "config.json", model_root).is_file()
        )
    except (ValueError, OSError):
        local_ready = False
    tags = raw.get("tags")
    tags = [t for t in tags if isinstance(t, str)] if isinstance(tags, list) else []
    library = raw.get("library_name")
    created = raw.get("createdAt")
    size = estimate_params_b(name, tags)
    formats = {t.lower() for t in tags}
    if isinstance(library, str):
        formats.add(library.lower())
    return {
        "id": model_id,
        "owner": owner,
        "name": name,
        "likes": int(_number(raw.get("likes"))),
        "downloads": int(_number(raw.get("downloads"))),
        "trending_score": _number(raw.get("trendingScore")),
        "created_at": created if isinstance(created, str) else None,
        "library_name": library if isinstance(library, str) else None,
        "tags": tags,
        "estimated_params_b": size,
        "lightweight_candidate": size is not None
        and size <= 3.5
        and bool(formats & {"transformers", "safetensors"}),
        "local_slug": slug,
        "local_dir": directory.as_posix(),
        "local_ready": local_ready,
        "download_command": f"hf download {shlex.quote(model_id)} --local-dir {shlex.quote(directory.as_posix())}",
    }


def filter_models(
    items: list[dict],
    query: str = "",
    lightweight_only: bool = False,
    sort: Sort = "trending",
) -> list[dict]:
    needle = query.strip().casefold()
    matches = [
        item
        for item in items
        if (not lightweight_only or item["lightweight_candidate"])
        and any(needle in s.casefold() for s in (item["id"], *item["tags"]))
    ]
    if sort == "params":
        return sorted(matches, key=lambda item: item["estimated_params_b"] or math.inf)
    key = "trending_score" if sort == "trending" else sort
    return sorted(matches, key=lambda item: item[key], reverse=True)


def _read_cache(path: Path) -> tuple[datetime, list] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        stamp = datetime.fromisoformat(data["updated_at"])
        if stamp.tzinfo and isinstance(data["models"], list):
            return stamp, data["models"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return None


def _save_cache(path: Path, stamp: datetime, models: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        target = Path(temporary) / path.name
        target.write_text(
            json.dumps({"updated_at": stamp.isoformat(), "models": models}),
            encoding="utf-8",
        )
        target.replace(path)


def get_radar(
    root: Path,
    *,
    refresh: bool = False,
    query: str = "",
    lightweight_only: bool = False,
    sort: Sort = "trending",
    fetcher: Callable[[], list[dict]] | None = None,
) -> dict:
    path = root / DATA / "model-radar-cache.json"
    if paths.confined(path, root / DATA) != path.absolute():
        raise ValueError("invalid radar cache path")
    warning = None
    stale = False
    with _lock:
        snapshot = _read_cache(path)
        cached = True
        if snapshot:
            stamp, models = snapshot
        if (
            refresh
            or not snapshot
            or not timedelta(0) <= datetime.now(UTC) - stamp < TTL
        ):
            try:
                result = (fetcher or fetch_models)()
                if not isinstance(result, list):
                    raise TypeError("invalid model list")
            except (OSError, HTTPException, ValueError, TypeError, RuntimeError) as exc:
                warning = f"Hugging Face Hub の取得に失敗しました ({exc})"
                if not snapshot:
                    raise RuntimeError(warning) from exc
                stale = True
            else:
                stamp, models = datetime.now(UTC), result
                cached = False
                try:
                    _save_cache(path, stamp, models)
                except OSError as exc:
                    warning = f"キャッシュを保存できませんでした ({exc})"

    items = [
        item
        for raw in models
        if isinstance(raw, dict) and (item := normalize_model(raw, root))
    ]
    items = filter_models(items, query, lightweight_only, sort)
    return {
        "updated_at": stamp.isoformat(),
        "source": SOURCE,
        "cached": cached,
        "stale": stale,
        "warning": warning,
        "total": len(items),
        "items": items,
    }
