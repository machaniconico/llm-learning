"""Public Hub trend snapshot. Derive local paths and readiness on every read."""

import errno
import json
import math
import re
import shlex
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from pathlib import Path
from typing import Literal
from urllib.request import Request, urlopen
from uuid import uuid4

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


def validate_model_id(model_id: str, root: Path) -> tuple[str, Path]:
    if not isinstance(model_id, str) or model_id.count("/") != 1:
        raise ValueError("invalid model ID: expected owner/name")
    owner, name = model_id.split("/")
    if any(
        not _component.fullmatch(part)
        or part.endswith((".", "-", ".git"))
        or ".." in part
        or "--" in part
        for part in (owner, name)
    ):
        raise ValueError("invalid model ID: expected owner/name")

    slug = f"{owner}--{name}"
    base = root / DATA / "hf-models"
    local = base / slug
    if local.is_symlink():
        raise ValueError("モデルの保存先がシンボリックリンクです。")
    resolved = paths.confined(local, base)
    if resolved != local.absolute():
        raise ValueError("invalid model directory")
    return slug, resolved


def _ready(local: Path) -> bool:
    try:
        return (
            paths.confined(local / "config.json", local).is_file()
            and not (local / ".studio-incomplete").exists()
        )
    except (ValueError, OSError):
        return False


def normalize_model(raw: dict, root: Path) -> dict | None:
    model_id = raw.get("id")
    try:
        slug, local = validate_model_id(model_id, root)
    except ValueError:
        return None
    owner, name = model_id.split("/")
    directory = DATA / "hf-models" / slug
    local_ready = _ready(local)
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


def _hub_downloader() -> Callable:
    try:
        from huggingface_hub import HfApi, snapshot_download
        from tqdm.auto import tqdm
    except ImportError as exc:
        raise ImportError("Hugging Face Hub が必要です。uv sync --extra hf") from exc

    def download(model_id, local, report):
        revision = HfApi().model_info(repo_id=model_id).sha
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError(
                "Hugging Face Hub が有効なリビジョン SHA を返しませんでした。"
            )

        class Progress(tqdm):
            def __init__(self, *args, **kwargs):
                # Hub reports both network and reconstructed bytes. Count only
                # reconstructed bytes so compressed transfers aren't counted twice.
                self.transfer = kwargs.get("desc") == "Downloading bytes"
                super().__init__(*args, **kwargs)

            def display(self, *args, **kwargs):
                if not self.transfer:
                    if self.unit == "B":
                        report(downloaded_bytes=self.n, total_bytes=self.total or None)
                    else:
                        report(downloaded_files=self.n, total_files=self.total or None)

        snapshot_download(
            repo_id=model_id, revision=revision, local_dir=local, tqdm_class=Progress
        )

    return download


class DownloadManager:
    def __init__(self, downloader: Callable | None = None):
        self._downloader = downloader
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.copy() if job else None

    def start(self, model_id: str, root: Path) -> dict:
        slug, local = validate_model_id(model_id, root)
        with self._lock:
            if local.is_symlink():
                raise ValueError("モデルの保存先がシンボリックリンクです。")
            if _ready(local):
                raise RuntimeError("このモデルはすでにローカルに配置済みです。")
            if local.exists():
                raise RuntimeError(
                    "保存先ディレクトリがすでに存在します。不要なファイルを確認してから再試行してください。"
                )
            if any(j["status"] == "running" for j in self._jobs.values()):
                raise RuntimeError("別のダウンロードが進行中です。")
            download = self._downloader or _hub_downloader()
            job_id = uuid4().hex
            job = {
                "job_id": job_id,
                "model_id": model_id,
                "local_dir": (DATA / "hf-models" / slug).as_posix(),
                "status": "running",
                "downloaded_files": 0,
                "total_files": None,
                "downloaded_bytes": 0,
                "total_bytes": None,
                "progress_pct": None,
                "message": "ダウンロード中",
                "error": None,
                "local_ready": False,
            }
            worker = threading.Thread(
                target=self._run, args=(job, local, download), daemon=True
            )
            worker.start()
            if len(self._jobs) >= 32:
                self._jobs.pop(next(iter(self._jobs)))
            self._jobs[job_id] = job
            return job.copy()

    def _run(self, job: dict, local: Path, download: Callable) -> None:
        def report(**counts):
            with self._lock:
                if job["status"] != "running":
                    return
                job.update(counts)
                for unit in ("bytes", "files"):
                    if total := job["total_" + unit]:
                        pct = 100 * job["downloaded_" + unit] / total
                        job["progress_pct"] = min(99.9, max(0, round(pct, 1)))
                        break

        try:
            local.parent.mkdir(parents=True, exist_ok=True)
            # The Hub can silently reuse a nonempty local_dir on a tree timeout.
            staging = Path(
                tempfile.mkdtemp(prefix=f".tmp-{local.name}-", dir=local.parent)
            )
            try:
                download(job["model_id"], staging, report)
                if any(entry.is_symlink() for entry in staging.rglob("*")):
                    raise ValueError("モデルの保存先にシンボリックリンクがあります。")
                if not _ready(staging):
                    raise ValueError("保存先に有効な config.json がありません。")

                if local.is_symlink():
                    raise ValueError("モデルの保存先がシンボリックリンクです。")
                if local.exists():
                    raise RuntimeError("保存先ディレクトリがすでに存在します。")
                try:
                    staging.rename(local)
                except OSError as exc:
                    if exc.errno in (
                        errno.EEXIST,
                        errno.ENOTEMPTY,
                        errno.ENOTDIR,
                        errno.EISDIR,
                    ):
                        raise RuntimeError(
                            "保存先ディレクトリがすでに存在します。"
                        ) from exc
                    raise
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        except Exception as exc:  # noqa: BLE001 - release the slot on any worker failure
            with self._lock:
                job.update(status="failed", message="ダウンロード失敗", error=str(exc))
        else:
            with self._lock:
                job.update(
                    status="completed",
                    progress_pct=100,
                    local_ready=True,
                    message="ダウンロード完了",
                )
