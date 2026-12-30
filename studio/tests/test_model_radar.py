import io
import json
import shlex
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from small_llm import model_radar as radar
from small_llm import server

MODELS = [
    {
        "id": "Lab/Tiny-1.5B",
        "tags": ["Transformers", "Japanese", 1],
        "likes": 8,
        "downloads": 5,
        "trendingScore": 4,
    },
    {
        "id": "org/Large-7B",
        "library_name": "transformers",
        "likes": 3,
        "downloads": 10,
        "trendingScore": 6,
    },
    {
        "id": "org/Unknown",
        "tags": ["safetensors"],
        "likes": 5,
        "downloads": 1,
        "trendingScore": 2,
    },
]


@pytest.mark.parametrize("size", [0.5, 1.5, 3, 7, 8, 14, 32, 70])
def test_estimate(size):
    assert radar.estimate_params_b(f"Qwen2.5-{size}B-Instruct") == size
    assert radar.estimate_params_b("unknown", [f"{size}b"]) == size


@pytest.mark.parametrize(
    "bad",
    [
        "",
        None,
        "name",
        "a/",
        "/b",
        "a/b/c",
        "https://hf.co/a",
        "../b",
        "a/..",
        "a/b..c",
        "a/b\\c",
        "-a/b",
        "a/b;ls",
        "a/b\n",
    ],
)
def test_invalid_id(tmp_path, bad):
    assert radar.normalize_model({"id": bad}, tmp_path) is None


def test_fields(tmp_path):
    item = radar.normalize_model(
        {
            "id": "org/Small-3.5B",
            "library_name": "safetensors",
            "createdAt": "today",
            "likes": -1,
            "downloads": None,
            "trendingScore": "nan",
        },
        tmp_path,
    )
    assert item["owner"] == "org" and item["name"] == "Small-3.5B"
    assert item["created_at"] == "today" and item["lightweight_candidate"]
    assert item["likes"] == item["downloads"] == item["trending_score"] == 0
    assert item["local_dir"] == "data/hf-models/org--Small-3.5B"
    assert shlex.split(item["download_command"]) == [
        "hf",
        "download",
        item["id"],
        "--local-dir",
        item["local_dir"],
    ]
    assert not radar.normalize_model({"id": "org/Small-1B"}, tmp_path)[
        "lightweight_candidate"
    ]
    assert radar.estimate_params_b("unknown") is None


def offline():
    raise TimeoutError("offline")


@pytest.mark.parametrize(
    ("config_kind", "expected"),
    [
        ("missing", False),
        ("file", True),
        ("directory", False),
        ("external_symlink", False),
        ("internal_symlink", True),
    ],
)
def test_local_ready(tmp_path, config_kind, expected):
    root = tmp_path / "workspace"
    model_dir = root / "data" / "hf-models" / "Lab--Tiny-1.5B"
    model_dir.mkdir(parents=True)
    config = model_dir / "config.json"
    if config_kind == "file":
        config.write_text("{}")
    elif config_kind == "directory":
        config.mkdir()
    elif config_kind in ("external_symlink", "internal_symlink"):
        target_dir = tmp_path if config_kind == "external_symlink" else model_dir
        target = target_dir / "model-config.json"
        target.write_text("{}")
        config.symlink_to(target)

    assert radar.normalize_model(MODELS[0], root)["local_ready"] is expected


def test_snapshot(tmp_path):
    path = tmp_path / "data/model-radar-cache.json"
    first = radar.get_radar(tmp_path, fetcher=lambda: MODELS, query="tiny")
    assert not first["cached"] and first["total"] == 1
    item = first["items"][0]
    assert not item["local_ready"] and item["tags"] == ["Transformers", "Japanese"]
    local = tmp_path / item["local_dir"]
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}")
    cached = radar.get_radar(tmp_path, fetcher=lambda: pytest.fail("cache miss"))
    assert cached["cached"] and not cached["stale"] and cached["total"] == 3
    assert cached["items"][1]["local_ready"]
    fresh = radar.get_radar(tmp_path, fetcher=lambda: MODELS[:1], refresh=True)
    assert not fresh["cached"] and fresh["total"] == 1
    data = json.loads(path.read_text())
    data["updated_at"] = (datetime.now(UTC) - timedelta(hours=6)).isoformat()
    path.write_text(json.dumps(data))
    stale = radar.get_radar(tmp_path, fetcher=offline)
    assert stale["stale"] and stale["cached"] and "offline" in stale["warning"]
    assert stale["items"] == fresh["items"]
    assert radar.get_radar(tmp_path, fetcher=lambda: MODELS)["total"] == 3


def test_no_snapshot(tmp_path):
    with pytest.raises(RuntimeError, match="offline"):
        radar.get_radar(tmp_path, fetcher=offline)


def test_filters(tmp_path):
    items = [radar.normalize_model(m, tmp_path) for m in MODELS]
    for query in ("LAB/", "tINy", "JAPAN"):
        assert radar.filter_models(items, query=query) == items[:1]
    assert radar.filter_models(items, lightweight_only=True) == items[:1]
    assert radar.filter_models(items, query="missing") == []
    for key, order in {
        "likes": [0, 2, 1],
        "downloads": [1, 0, 2],
        "params": [0, 1, 2],
        "trending": [1, 0, 2],
    }.items():
        assert radar.filter_models(items, sort=key) == [items[i] for i in order]


def test_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = TestClient(server.app)
    url = "/api/models/radar"
    monkeypatch.setattr(radar, "urlopen", lambda *a, **kw: offline())
    response = client.get(url)
    assert response.status_code == 502 and "offline" in response.json()["detail"]
    assert client.get(url + "?sort=bad").status_code == 422

    def fake_open(request, timeout):
        assert request.full_url == radar.SOURCE and request.get_header("User-agent")
        assert timeout == 10
        return io.BytesIO(json.dumps(MODELS).encode())

    monkeypatch.setattr(radar, "urlopen", fake_open)
    result = client.get(url + "?query=lab&lightweight_only=true&sort=params")
    assert result.status_code == 200
    assert (
        result.json()["total"] == 1
        and result.json()["items"][0]["id"] == MODELS[0]["id"]
    )
    monkeypatch.setattr(radar, "fetch_models", offline)
    assert client.get(url).json()["cached"]
    stale = client.get(url + "?refresh=true")
    assert stale.status_code == 200 and stale.json()["stale"]


def test_confined_paths(tmp_path):
    data = tmp_path / "data"
    directory = data / "hf-models"
    directory.mkdir(parents=True)
    (directory / "Lab--Tiny-1.5B").symlink_to(tmp_path, target_is_directory=True)
    assert radar.normalize_model(MODELS[0], tmp_path) is None
    with pytest.raises(ValueError, match="モデルの保存先がシンボリックリンクです。"):
        radar.DownloadManager().start(MODELS[0]["id"], tmp_path)
    (data / "model-radar-cache.json").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        radar.get_radar(tmp_path, fetcher=lambda: MODELS)
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize(
    "bad", ["a/b.git", "a/b.", "a/b-", "a--b/c", "a/b..c", "a/b/c"]
)
def test_download_validation(tmp_path, bad):
    with pytest.raises(ValueError):
        radar.validate_model_id(bad, tmp_path)


def finished(get):
    for _ in range(200):
        job = get()
        if job["status"] != "running":
            return job
        time.sleep(0.01)
    pytest.fail("worker did not finish")


def test_download_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    started, resume = threading.Event(), threading.Event()

    def download(model_id, local, report):
        assert model_id == "Lab/Tiny-1.5B"
        (local / "config.json").write_text("{}")
        report(downloaded_files=1, total_files=2, downloaded_bytes=20, total_bytes=80)
        started.set()
        assert resume.wait(5)

    monkeypatch.setattr(server, "radar_downloads", radar.DownloadManager(download))
    monkeypatch.setattr(server, "require_hf", lambda: ())
    client = TestClient(server.app)
    url = "/api/models/radar/download"
    body = {"model_id": MODELS[0]["id"]}
    assert client.get(url + "s/unknown").status_code == 404
    assert client.post(url, json=body | {"extra": True}).status_code == 422
    assert client.post(url, json={"model_id": "../bad"}).status_code == 422
    response = client.post(url, json=body)
    assert response.status_code == 202
    job = response.json()
    assert job["progress_pct"] is None and job["status"] == "running"

    def get():
        return client.get(url + "s/" + job["job_id"]).json()

    try:
        assert started.wait(3)
        assert get()["progress_pct"] == 25
        assert not radar.normalize_model(MODELS[0], tmp_path)["local_ready"]
        assert client.post(url, json=body).status_code == 409
    finally:
        resume.set()
    done = finished(get)
    assert done["status"] == "completed" and done["local_ready"]
    assert done["progress_pct"] == 100
    assert radar.normalize_model(MODELS[0], tmp_path)["local_ready"]


def test_missing_hub(monkeypatch):
    monkeypatch.setattr(server, "require_hf", lambda: ())
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    response = TestClient(server.app).post(
        "/api/models/radar/download", json={"model_id": "a/b"}
    )
    assert response.status_code == 422 and "uv sync --extra hf" in response.text


def test_download_rejects_ready_model(monkeypatch, tmp_path):
    model_id = MODELS[0]["id"]
    _, local = radar.validate_model_id(model_id, tmp_path)
    local.mkdir(parents=True)
    config = local / "config.json"
    config.write_text('{"model_type": "existing"}')
    original = config.stat()

    download = Mock()
    manager = radar.DownloadManager(download)
    message = "このモデルはすでにローカルに配置済みです。"
    with pytest.raises(RuntimeError) as exc:
        manager.start(model_id, tmp_path)
    assert str(exc.value) == message

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "radar_downloads", manager)
    monkeypatch.setattr(server, "require_hf", lambda: ())
    response = TestClient(server.app).post(
        "/api/models/radar/download", json={"model_id": model_id}
    )
    assert response.status_code == 409
    assert response.json() == {"detail": message}
    download.assert_not_called()
    assert config.stat() == original
    assert config.read_text() == '{"model_type": "existing"}'
    assert list(local.parent.iterdir()) == [local]


def test_download_rejects_existing_empty_directory(tmp_path):
    model_id = MODELS[0]["id"]
    _, local = radar.validate_model_id(model_id, tmp_path)
    local.mkdir(parents=True)
    original_inode = local.stat().st_ino

    def download(model_id, staging, report):
        (staging / "config.json").write_text('{"model_type": "downloaded"}')

    manager = radar.DownloadManager(download)
    message = "保存先ディレクトリがすでに存在します。"
    with pytest.raises(RuntimeError, match=message):
        manager.start(model_id, tmp_path)

    job = {"model_id": model_id, "status": "running"}
    manager._run(job, local, download)

    assert job["status"] == "failed", job
    assert job["error"] == message
    assert local.stat().st_ino == original_inode
    assert list(local.iterdir()) == []


def test_download_rejects_incomplete_staging(tmp_path):
    model_id = MODELS[0]["id"]
    _, local = radar.validate_model_id(model_id, tmp_path)

    def download(model_id, staging, report):
        (staging / "config.json").write_text("{}")
        (staging / ".studio-incomplete").touch()

    manager = radar.DownloadManager(download)
    job = manager.start(model_id, tmp_path)
    done = finished(lambda: manager.get(job["job_id"]))

    assert done["status"] == "failed", done
    assert done["local_ready"] is False
    assert done["error"] == "保存先に有効な config.json がありません。"
    assert radar.normalize_model(MODELS[0], tmp_path)["local_ready"] is False
    assert list(local.parent.iterdir()) == []


@pytest.mark.parametrize("reason", ["missing", "link", "offline"])
def test_download_failure(tmp_path, reason):
    def download(model_id, local, report):
        if reason == "offline":
            raise OSError("offline")
        if reason == "link":
            outside = tmp_path / "config.json"
            outside.touch()
            (local / "config.json").symlink_to(outside)

    manager = radar.DownloadManager(download)
    for _ in range(2):
        job = manager.start("a/b", tmp_path)
        done = finished(lambda job=job: manager.get(job["job_id"]))
        assert done["status"] == "failed" and done["error"] and not done["local_ready"]


def test_offline_partial_snapshot_stays_incomplete(monkeypatch, tmp_path):
    from huggingface_hub import constants

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    # The Hub reads this environment variable at import time.
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", tmp_path / "hub-cache")

    model_id = MODELS[0]["id"]
    _, local = radar.validate_model_id(model_id, tmp_path)
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}")
    marker = local / ".studio-incomplete"
    marker.touch()

    manager = radar.DownloadManager()
    done = {
        "model_id": model_id,
        "status": "running",
        "local_ready": False,
        "progress_pct": None,
    }
    manager._run(done, local, radar._hub_downloader())

    assert done["status"] == "failed", done
    assert done["local_ready"] is False
    assert done["error"]
    assert done["progress_pct"] is None
    assert marker.is_file()
    assert (local / "config.json").read_text() == "{}"
    assert radar.normalize_model(MODELS[0], tmp_path)["local_ready"] is False
    assert list(local.parent.iterdir()) == [local]


def test_tree_timeout_preserves_incomplete_snapshot(monkeypatch, tmp_path):
    import httpx2
    from huggingface_hub import HfApi, constants

    model_id = MODELS[0]["id"]
    _, local = radar.validate_model_id(model_id, tmp_path)
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}")
    marker = local / ".studio-incomplete"
    marker.touch()

    revision = "a" * 40
    tree_requests = []

    def model_info(self, repo_id):
        assert repo_id == model_id
        return SimpleNamespace(sha=revision)

    def list_repo_tree(self, repo_id, revision, **kwargs):
        tree_requests.append((repo_id, revision))
        raise httpx2.ReadTimeout("tree request timed out")

    monkeypatch.setattr(constants, "HF_HUB_CACHE", tmp_path / "hub-cache")
    monkeypatch.setattr(HfApi, "model_info", model_info)
    monkeypatch.setattr(HfApi, "list_repo_tree", list_repo_tree)
    manager = radar.DownloadManager()
    done = {"model_id": model_id, "status": "running", "local_ready": False}
    manager._run(done, local, radar._hub_downloader())

    assert tree_requests == [(model_id, revision)]
    assert done["status"] == "failed", done
    assert done["local_ready"] is False
    assert done["error"]
    assert marker.is_file()
    assert (local / "config.json").read_text() == "{}"
    assert radar.normalize_model(MODELS[0], tmp_path)["local_ready"] is False
    assert list(local.parent.iterdir()) == [local]


def test_download_rejects_partial_snapshot(monkeypatch, tmp_path):
    model_id = MODELS[0]["id"]
    _, local = radar.validate_model_id(model_id, tmp_path)
    local.mkdir(parents=True)
    (local / "config.json").write_text("old")
    marker = local / ".studio-incomplete"
    marker.touch()

    download = Mock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "radar_downloads", radar.DownloadManager(download))
    monkeypatch.setattr(server, "require_hf", lambda: ())
    response = TestClient(server.app).post(
        "/api/models/radar/download", json={"model_id": model_id}
    )

    assert response.status_code == 409
    assert response.json() == {
        "detail": "保存先ディレクトリがすでに存在します。不要なファイルを確認してから再試行してください。"
    }
    download.assert_not_called()
    assert (local / "config.json").read_text() == "old"
    assert marker.is_file()
    assert list(local.parent.iterdir()) == [local]


def test_download_preserves_model_that_arrives_before_rename(monkeypatch, tmp_path):
    model_id = MODELS[0]["id"]
    _, local = radar.validate_model_id(model_id, tmp_path)
    files = {
        "config.json": b'{"model_type": "existing"}',
        "model.safetensors": b"existing weights",
    }
    original = {}

    def download(model_id, staging, report):
        (staging / "config.json").write_text('{"model_type": "downloaded"}')

    rename = Path.rename

    def arrive_before_rename(path, target):
        assert target == local
        local.mkdir()
        for name, content in files.items():
            (local / name).write_bytes(content)
        original.update((entry, entry.stat()) for entry in [local, *local.iterdir()])
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", arrive_before_rename)
    manager = radar.DownloadManager(download)
    job = manager.start(model_id, tmp_path)
    done = finished(lambda: manager.get(job["job_id"]))

    assert done["status"] == "failed", done
    assert done["local_ready"] is False
    assert done["error"] == "保存先ディレクトリがすでに存在します。"
    assert original == {entry: entry.stat() for entry in [local, *local.iterdir()]}
    assert {entry.name: entry.read_bytes() for entry in local.iterdir()} == files
    assert radar.normalize_model(MODELS[0], tmp_path)["local_ready"] is True
    assert list(local.parent.iterdir()) == [local]


def test_snapshot_progress(monkeypatch, tmp_path):
    import huggingface_hub

    def model_info(self, repo_id):
        assert repo_id == "org/tiny"
        return SimpleNamespace(sha="a" * 40)

    def snapshot_download(repo_id, revision, local_dir, tqdm_class):
        assert repo_id == "org/tiny"
        assert revision == "a" * 40
        with tqdm_class(total=2) as files, tqdm_class(unit="B", total=80) as data:
            files.update(2)
            data.update(80)
        (local_dir / "config.json").write_text("{}")

    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", model_info)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    manager = radar.DownloadManager()
    job = manager.start("org/tiny", tmp_path)
    done = finished(lambda: manager.get(job["job_id"]))
    assert done["status"] == "completed", done
    assert done["downloaded_files"] == done["total_files"] == 2
    assert done["downloaded_bytes"] == done["total_bytes"] == 80


def test_missing_hf_extra(monkeypatch):
    def missing():
        raise RuntimeError("Run uv sync --extra hf")

    monkeypatch.setattr(server, "hf_modules", missing)
    response = TestClient(server.app).post(
        "/api/models/radar/download", json={"model_id": "a/b"}
    )
    assert response.status_code == 422 and "uv sync --extra hf" in response.text
