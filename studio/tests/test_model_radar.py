import io
import json
import shlex
from datetime import UTC, datetime, timedelta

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
    (data / "model-radar-cache.json").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError):
        radar.get_radar(tmp_path, fetcher=lambda: MODELS)
    assert not (tmp_path / "outside").exists()
