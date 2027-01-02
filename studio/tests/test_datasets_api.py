import asyncio
import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request
from tokenizers import normalizers

from small_llm import data, dataset_inspection, datasets, server, tokenizer, train_sft

ROOT = "/api/datasets"
JSON_HEADERS = {"Content-Type": "application/json"}
CHECK = ROOT + "/validate"
SAVE = ROOT + "/import"
TXT = {"kind": "pretrain", "format": "txt", "content": "こんにちは\nworld"}
ROW = '{"text":"a"}'
DATA = Path("data")
CORPUS = DATA / "corpus.jsonl"
LIMIT = 8 * 1024**2


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with TestClient(server.app) as session:
        yield session


def error(response, status=422, line=None):
    assert response.status_code == status
    detail = response.json()["detail"]
    assert set(detail) == {"code", "message", "line", "field"}
    assert detail["code"] and detail["message"]
    assert detail["line"] == line
    return detail


def rows(content, kind="pretrain"):
    return {"kind": kind, "format": "jsonl", "content": content}


def file(raw, fmt="jsonl"):
    return {
        "kind": "pretrain",
        "format": fmt,
        "content_b64": base64.b64encode(raw).decode(),
    }


def test_corpus(client):
    assert client.get(ROOT).json() == {
        "datasets": [],
        "limits": {"request_bytes": 2 * LIMIT, "dataset_bytes": LIMIT, "rows": 10000},
    }
    info = client.post(CHECK, json=TXT).json()
    assert not DATA.exists()
    result = client.post(SAVE, json=TXT)
    assert result.status_code == 201
    assert result.json() == {
        "kind": "pretrain",
        "rows": 1,
        "name": "corpus",
        "path": str(CORPUS),
        "bytes": info["bytes"],
        "replaced": False,
    }
    assert json.loads(CORPUS.read_bytes()) == {"text": TXT["content"]}
    assert CORPUS.stat().st_size == info["bytes"]
    error(client.post(SAVE, json=TXT), 409)
    result = client.post(SAVE, json={**TXT, "overwrite": True, "content": "new"})
    assert result.status_code == 200 and result.json()["replaced"]
    assert json.loads(CORPUS.read_bytes())["text"] == "new"


@pytest.mark.parametrize(
    "kind,row",
    [
        (
            "sft",
            {
                "messages": [
                    {"role": role, "content": "x" * 600}
                    for role in ("system", "user", "assistant", "user", "assistant")
                ]
            },
        ),
        ("grpo", {"prompt": "q", "answer": "東京"}),
        ("dpo", {"prompt": "q", "chosen": "yes", "rejected": "no"}),
    ],
)
def test_posttraining(client, kind, row):
    line = json.dumps(row)
    body = rows(line, kind)
    if kind != "sft":
        error(client.post(CHECK, json=body))
        body["content"] += "\r\n" + line
    else:
        assert client.post(CHECK, json=body).json()["rows"] == 1
    error(client.post(SAVE, json=body))
    error(client.post(SAVE, json=dict(body, name="corpus")))
    result = client.post(SAVE, json=dict(body, name=kind))
    assert result.status_code == 201
    assert json.loads(Path(result.json()["path"]).read_bytes().splitlines()[0]) == row


@pytest.mark.parametrize(
    "body",
    [
        {},
        [],
        dict(TXT, kind=[]),
        dict(TXT, format="csv"),
        dict(TXT, kind="sft"),
        dict(TXT, content=None),
        dict(TXT, content=" \n "),
        dict(TXT, content_b64="YQ=="),
        dict(file(b""), content_b64="!"),
        dict(file(b""), content_b64=12),
        rows(""),
        dict(TXT, extra=True),
    ],
)
def test_invalid_request(client, body):
    response = client.post(SAVE, json=body)
    error(response, line=1 if body in (rows(""), dict(TXT, content=" \n ")) else None)
    assert not DATA.exists()


@pytest.mark.parametrize(
    "bad",
    [
        "",
        " ",
        "{",
        "null",
        "[]",
        "{}",
        '{"text":1}',
        '{"text":" "}',
        '{"text":"a","x":NaN}',
        '{"text":"a","x":1e999}',
        '{"text":"a","text":"b"}',
        r'{"text":"\ud800"}',
        r'{"text":"\u0000"}',
        r'{"text":"hi","extra":["\udfff"]}',
        '{"text":"a","x":' + "[" * 2000 + "]" * 2000 + "}",
    ],
)
def test_bad_line(client, bad):
    body = rows(ROW + "\r\n" + bad + "\n")
    error(client.post(CHECK, json=body), line=2)
    error(client.post(SAVE, json=body), line=2)
    assert not DATA.exists()


@pytest.mark.parametrize("fmt", ["jsonl", "txt"])
def test_encoding(client, fmt):
    for bad in (b"\xff", b"\0", b"\xed\xa0\x80"):
        error(client.post(CHECK, json=file(ROW.encode() + b"\n" + bad, fmt)), line=2)
    body = dict(TXT, format=fmt, content=ROW + "\n\ud800")
    error(client.post(CHECK, headers=JSON_HEADERS, content=json.dumps(body)), line=2)
    for raw in (b"\xff", b"{", b'{"kind":NaN}'):
        error(client.post(CHECK, headers=JSON_HEADERS, content=raw))


@pytest.mark.parametrize(
    "kind,bad",
    [
        ("sft", {}),
        ("sft", {"messages": []}),
        ("sft", {"messages": [None]}),
        ("sft", {"messages": [{"role": "user", "content": "hello"}]}),
        ("sft", {"messages": [{"role": "assistant", "content": "<|bos|>"}]}),
        ("sft", {"messages": [{"role": "tool", "content": "hi"}]}),
        ("dpo", {"prompt": "q", "chosen": "a", "rejected": "a"}),
        ("dpo", {"prompt": "q", "chosen": "a"}),
        ("dpo", {"prompt": " ", "chosen": "a", "rejected": "b"}),
        ("grpo", {"prompt": "q", "answer": 3}),
        ("grpo", {"prompt": "<|user|>", "answer": "a"}),
    ],
)
def test_schema(client, kind, bad):
    assert error(client.post(CHECK, json=rows(json.dumps(bad), kind)), line=1)["field"]


def test_limits(client):
    for count in (500, 501):
        line = ROW.replace("a", "あ" * (count - len(ROW) + 1))
        result = client.post(CHECK, json=file(((line + "\r\n") * 10000).encode()))
        # Use ASCII for the row limit below, multibyte for the preview.
        assert result.status_code == 413
        result = client.post(CHECK, json=file(((line + "\r\n") * 4).encode())).json()
        if count > 500:
            assert result["excerpts"]["1"] == [["text", json.loads(line)["text"]]]
        assert result["preview"] == [
            {"line": n, "sample": line[:500], "truncated": count > 500}
            for n in (1, 2, 3)
        ]
    content = (ROW + "\n") * 10000
    assert client.post(CHECK, json=rows(content)).json()["rows"] == 10000
    error(client.post(CHECK, json=rows(content + ROW)), line=10001)
    assert client.post(CHECK, json=rows(ROW.ljust(LIMIT))).status_code == 200
    error(client.post(CHECK, json=file(b"x" * (LIMIT + 1))), 413)
    data = dict(TXT, content="a" * (LIMIT - len('{"text":""}\n')))
    assert client.post(CHECK, json=data).json()["bytes"] == LIMIT
    data["content"] += "a"
    error(client.post(SAVE, json=data), 413, 1)
    error(client.post(CHECK, json=dict(TXT, content="a" + "\n" * (LIMIT // 2))), 413, 1)


@pytest.mark.parametrize("url", [CHECK, SAVE])
@pytest.mark.parametrize(
    "headers",
    [
        {"Content-Type": "text/plain", "Origin": "https://evil.example"},
        {},
    ],
)
def test_reject_non_json_without_overwriting_corpus(client, url, headers):
    assert client.post(SAVE, json=TXT).status_code == 201
    before = CORPUS.read_bytes()
    body = dict(TXT, content="replacement")
    if url == SAVE:
        body.update(name="corpus", overwrite=True)
    response = client.post(url, content=json.dumps(body), headers=headers)
    assert error(response, 415)["code"] == "unsupported_media_type"
    assert CORPUS.read_bytes() == before


@pytest.mark.parametrize("url", [CHECK, SAVE])
def test_json_media_type_with_parameters(client, url):
    headers = {"Content-Type": "Application/JSON ; charset=utf-8"}
    assert client.post(url, content=json.dumps(TXT), headers=headers).is_success


@pytest.mark.parametrize("url", [CHECK, SAVE])
def test_http(client, url):
    raw = json.dumps(TXT).encode().ljust(2 * LIMIT)
    assert client.post(url, content=raw, headers=JSON_HEADERS).is_success
    error(
        client.post(
            url,
            content=b"{",
            headers={**JSON_HEADERS, "Content-Length": str(len(raw) + 1)},
        ),
        413,
    )
    error(client.post(url, content=iter([raw, b" "]), headers=JSON_HEADERS), 413)
    error(
        client.post(
            url, content=raw + b" ", headers={**JSON_HEADERS, "Content-Length": "1"}
        ),
        413,
    )
    error(
        client.post(
            url, content=b"{}", headers={**JSON_HEADERS, "Content-Length": "-1"}
        )
    )


def test_stream_stops_before_last_chunk():
    chunks = iter([b"a" * LIMIT, b"b" * LIMIT, b"c"])

    async def receive():
        return {"type": "http.request", "body": next(chunks), "more_body": True}

    request = Request(
        {"type": "http", "headers": [(b"content-type", b"application/json")]}, receive
    )
    with pytest.raises(datasets.DatasetError) as exc:
        asyncio.run(server.dataset_body(request))
    assert exc.value.status == 413


@pytest.mark.parametrize(
    "name",
    [
        "",
        "..",
        "/tmp/a",
        "a/b",
        "a\\b",
        "a.jsonl",
        "-a",
        "_a",
        "A",
        "a" * 65,
        "sft-demo",
        "custom-kit",
        None,
        23,
    ],
)
def test_names(client, name):
    assert error(client.post(SAVE, json=dict(TXT, name=name)))["field"] == "name"


def test_listing(client):
    DATA.mkdir()
    for name in ("sft-demo", "grpo-kit", "other"):
        (DATA / (name + ".jsonl")).write_bytes(b"abc")
    (DATA / "ignored.txt").touch()
    (DATA / "dir.jsonl").mkdir()
    (DATA / "link.jsonl").symlink_to("other.jsonl")
    os.mkfifo(DATA / "pipe.jsonl")
    for name in ("dir", "link", "pipe"):
        error(client.post(SAVE, json=dict(TXT, name=name)))
    assert client.get(ROOT).json()["datasets"] == [
        {
            "name": name,
            "path": f"data/{name}.jsonl",
            "bytes": 3,
            "builtin": name != "other",
        }
        for name in ("grpo-kit", "other", "sft-demo")
    ]
    CORPUS.symlink_to("other.jsonl")
    error(client.post(SAVE, json=dict(TXT, overwrite=True)))
    assert CORPUS.read_bytes() == b"abc"


def test_directory(client):
    Path("outside").mkdir()
    DATA.symlink_to("outside")
    error(client.get(ROOT))
    error(client.post(SAVE, json=TXT))
    assert not list(Path("outside").iterdir())


def test_conflicts(client):
    body = dict(TXT, name="0_-" + "a" * 61)
    with server.gpu:
        assert client.post(CHECK, json=TXT).is_success
        error(client.post(SAVE, json=body), 409)
    with ThreadPoolExecutor(2) as pool:
        assert sorted(
            pool.map(lambda _: client.post(SAVE, json=body).status_code, range(2))
        ) == [201, 409]
    for value in ("false", 1, True):
        error(client.post(SAVE, json=dict(body, overwrite=value)))
    assert len(list(DATA.iterdir())) == 1


@pytest.mark.parametrize("operation", ["replace", "link", "race"])
def test_cleanup(client, monkeypatch, operation):
    DATA.mkdir()
    CORPUS.write_bytes(b"original")

    def fail(src, dst, **kwargs):
        assert server.gpu.locked()
        if operation == "race":
            (DATA / dst).write_bytes(b"winner")
            raise FileExistsError
        raise OSError

    monkeypatch.setattr(os, "replace" if operation == "replace" else "link", fail)
    body = (
        dict(TXT, overwrite=True) if operation == "replace" else dict(TXT, name="new")
    )
    error(client.post(SAVE, json=body), 409 if operation == "race" else 500)
    assert CORPUS.read_bytes() == b"original"
    assert not list(DATA.glob("*.tmp"))
    if operation == "race":
        assert (DATA / "new.jsonl").read_bytes() == b"winner"


@pytest.mark.parametrize("bad", [r"\ud800", r"\u0000"])
def test_first_error_and_escaped_field(client, bad):
    line = '{"text":"' + bad + '"}'
    result = client.post(
        CHECK, json=file((ROW + "\n" + line + "\n").encode() + b"\xff")
    )
    assert error(result, line=2)["field"] == "text"


def test_named_pretrain_and_regular_file_root(client):
    DATA.touch()
    error(client.get(ROOT))
    error(client.post(SAVE, json=TXT))
    DATA.unlink()
    result = client.post(SAVE, json=dict(TXT, name="notes"))
    assert result.status_code == 201
    assert not CORPUS.exists()
    assert result.json()["path"] == "data/notes.jsonl"
    error(client.post(SAVE, json=dict(TXT, name="notes")), 409)
    assert json.loads((DATA / "notes.jsonl").read_bytes()) == {"text": TXT["content"]}


def test_supplementary_unicode_and_blank_lines(client):
    raw = b'{"text":"\\ud83d\\ude00"}\r\n'
    result = client.post(SAVE, json=file(raw))
    assert result.status_code == 201
    assert json.loads(CORPUS.read_bytes())["text"] == "\U0001f600"
    error(client.post(CHECK, json=file(raw + b"\r\n")), line=2)


@pytest.fixture
def tok(client):
    DATA.mkdir(exist_ok=True)
    model = tokenizer.train_tokenizer(["u", "a", "b"], 262)
    model.normalizer = normalizers.NFKC()
    model.save(str(tokenizer.TOKENIZER))
    return model


def upload(kind, *records):
    return rows("\n".join(json.dumps(r) for r in records), kind)


def inspect_upload(client, body, **options):
    response = client.post(CHECK, json={**body, **options})
    assert response.status_code == 200
    result = response.json()
    info = result["inspection"]
    assert info["inspected_rows"] + info["skipped_rows"] == result["rows"]
    return info


@pytest.mark.parametrize(
    "key,limit", [("context_len", 2**53 - 1), ("max_new_tokens", 128)]
)
@pytest.mark.parametrize("value", [True, "1", 1.5, None, 0, -1, "above", 1, "upper"])
def test_inspection_options(client, tok, key, limit, value):
    value = {"above": limit + 1, "upper": limit}.get(value, value)
    body = upload("grpo", *[{"prompt": "u", "answer": "4"}] * 2)
    request = {**body, key: value}
    error(client.post(SAVE, json={**request, "name": "questions"}))
    response = client.post(CHECK, json=request)
    if type(value) is int and 1 <= value <= limit:
        old = client.post(CHECK, json=body).json()
        new = response.json()
        assert old.pop("inspection")["max_new_tokens"] == 32
        assert new.pop("inspection")[key] == value
        assert old == new
    else:
        assert error(response)["field"] == key


def chat(user="u", answer="a"):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]


def test_inspection_sft_preserves_long_bytelevel_piece(client):
    phrase = "よろしくお願いいたします"
    tok = tokenizer.train_tokenizer([phrase] * 8, 320)
    (expected,) = tok.encode(phrase).tokens
    assert len(expected) == len(phrase.encode("utf-8")) == 36
    DATA.mkdir(exist_ok=True)
    tok.save(str(tokenizer.TOKENIZER))

    body = upload("sft", {"messages": chat(answer=phrase)})
    spans = inspect_upload(client, body)["preview"][0]["mask"]
    piece = next(span for span in spans if span["state"] == "supervised")["pieces"][0]
    assert piece == expected
    assert tok.decoder.decode([piece]) == phrase


@pytest.mark.parametrize("length,remaining", [(3, 0), (4, 1), (5, 2)])
def test_inspection_sft(client, tok, length, remaining):
    records = [
        {"messages": chat()},
        {"messages": [{"role": "system", "content": "s"}, *chat(), *chat()]},
        {"messages": chat("longer")},
    ]
    body = upload("sft", *records)
    info = inspect_upload(client, body, context_len=length)
    first = info["preview"][0]
    assert first["metrics"] == {
        "target_tokens": 5,
        "masked_tokens": 3,
        "supervised_tokens": remaining,
        "truncated_tokens": 5 - length,
        "truncated_supervised_tokens": 2 - remaining,
    }
    assert first["mask"][-1]["pieces"][-1] == "<|eos|>"
    assert first["mask"][-1]["state"] == ("supervised" if length == 5 else "truncated")
    for record, detail in zip(records, info["preview"], strict=True):
        _, y = train_sft.encode_chat(tok, record["messages"], length)
        states = [span["state"] for span in detail["mask"] for _ in span["pieces"]]
        assert states[:length] == ["masked" if t == -100 else "supervised" for t in y]
        assert ("sft_zero_supervised" in detail["warnings"]) == bool((y == -100).all())
    path = Path("train.jsonl")
    path.write_text(body["content"])
    if remaining:
        assert len(train_sft.examples(path, tok, length)) == 1
    else:
        with pytest.raises(ValueError, match="no supervised"):
            train_sft.examples(path, tok, length)


@pytest.mark.parametrize(
    "chosen,rejected,length,warning",
    [
        ("a", "b", 4, "context_exceeded"),
        ("a", "b", 5, None),
        ("aa", "b", 5, "context_exceeded"),
        ("a", "bb", 5, "context_exceeded"),
        ("Ａ", "A", 5, "identical_tokenized"),
        ("Ａ", "A", 4, "context_exceeded"),
    ],
)
def test_inspection_dpo(client, tok, chosen, rejected, length, warning):
    row = {"prompt": "u", "chosen": chosen, "rejected": rejected}
    body = upload("dpo", row, row)
    detail = inspect_upload(client, body, context_len=length)["preview"][0]
    assert detail["metrics"] == {
        "prompt_tokens": 4,
        "chosen_tokens": len(chosen) + 1,
        "rejected_tokens": len(rejected) + 1,
        "chosen_minus_rejected": len(chosen) - len(rejected),
    }
    assert detail["warnings"] == (["dpo_" + warning] if warning else [])
    path = Path("pairs.jsonl")
    path.write_text(body["content"])
    if warning:
        with pytest.raises(
            ValueError,
            match="exceeds" if warning == "context_exceeded" else "identical",
        ):
            data.dpo_pairs(path, tok, length)
    else:
        assert len(data.dpo_pairs(path, tok, length)) == 2


@pytest.mark.parametrize("length", [6, 7])
def test_inspection_grpo(client, tok, length):
    body = upload(
        "grpo", *({"prompt": "u", "answer": a} for a in ["４", "-1.5", "東京", "a\nb"])
    )
    info = inspect_upload(client, body, context_len=length, max_new_tokens=3)
    assert info["answer_formats"] == {
        "integer": 1,
        "decimal": 1,
        "single_line": 1,
        "multi_line": 1,
        "normalization_changed": 1,
    }
    assert info["preview"][0]["answer_format"] == "integer"
    assert info["stats"]["prompt_tokens"]["min"] == 4
    path = Path("problems.jsonl")
    path.write_text(body["content"])
    if length == 6:
        assert info["warnings"] == [
            {"code": "grpo_context_exceeded", "count": 4, "lines": [1, 2, 3, 4]}
        ]
        with pytest.raises(ValueError, match="exceeds"):
            data.grpo_problems(path, tok, length, 3)
    else:
        assert info["warnings"] == []
        assert len(data.grpo_problems(path, tok, length, 3)) == 4


@pytest.mark.parametrize("text", ["aa", "aaa", "<|eos|>"])
def test_inspection_pretrain(client, tok, text):
    for body in ({**TXT, "content": text}, upload("pretrain", {"text": text})):
        info = inspect_upload(client, body, context_len=3)
        size = len(tok.encode(text).ids) + 2
        assert info["stats"]["document_tokens"]["max"] == size
        assert info["preview"][0]["warnings"] == (
            ["pretrain_long_document"] if size > 4 else []
        )


def test_inspection_recovery(client, monkeypatch):
    with server.gpu:
        missing = inspect_upload(client, TXT)
    assert missing == {
        "status": "unavailable",
        "reason": "tokenizer_missing",
        "context_len": 512,
        "max_new_tokens": None,
        "inspected_rows": 0,
        "skipped_rows": 1,
        "stats": {},
        "warnings": [],
        "preview": [],
        "answer_formats": None,
    }
    assert not DATA.exists()
    DATA.mkdir()
    model = tokenizer.train_tokenizer(["a"], 262)
    for broken in ("{", model.to_str().replace("<|bos|>", "wrong")):
        tokenizer.TOKENIZER.write_text(broken)
        assert inspect_upload(client, TXT)["reason"] == "tokenizer_invalid"
    model.save(str(tokenizer.TOKENIZER))
    assert inspect_upload(client, TXT)["status"] == "ok"

    class Broken:
        def encode(self, text):
            if text == "b":
                raise RuntimeError("private path")
            return model.encode(text)

    monkeypatch.setattr(dataset_inspection, "load_tokenizer", Broken)
    failed = inspect_upload(client, upload("pretrain", {"text": "a"}, {"text": "b"}))
    assert failed == dict(missing, reason="tokenization_failed", skipped_rows=2)


def test_inspection_limits(client, tok, monkeypatch):
    body = upload("pretrain", *({"text": "a" * i} for i in range(1, 22)))
    info = inspect_upload(client, body, context_len=1)
    assert info["stats"]["document_tokens"] == {
        "min": 3,
        "max": 23,
        "mean": 13,
        "p95": 22,
    }
    assert info["warnings"] == [
        {"code": "pretrain_long_document", "count": 21, "lines": list(range(1, 21))}
    ]
    long = upload("sft", {"messages": chat("u" * 200, "a" * 200)})
    spans = inspect_upload(client, long, context_len=100)["preview"][0]["mask"]
    positions = [i for s in spans for i in range(s["start"], s["end"])]
    assert len(set(positions)) == len(positions) == 128
    assert {0, 99, 100, 202} <= set(positions)
    monkeypatch.setattr(dataset_inspection, "ROW_BYTES", 2)
    monkeypatch.setattr(dataset_inspection, "TOTAL_BYTES", 3)
    body = upload("pretrain", *({"text": t} for t in ["aa", "あ", "a", "a"]))
    partial = inspect_upload(client, body)
    assert partial["status"] == "partial" and partial["reason"] == "budget_exceeded"
    assert [r["line"] for r in partial["preview"]] == [1, 3]
    error(client.post(CHECK, json=rows(body["content"] + "\nbad")), line=5)
    pair = {"prompt": "u", "chosen": "a", "rejected": "b"}
    body = upload("dpo", pair, pair)
    for key in ("ROW_BYTES", "TOTAL_BYTES", "ROW_CALLS", "TOTAL_CALLS"):
        monkeypatch.setattr(dataset_inspection, key, 4)
    assert inspect_upload(client, body)["inspected_rows"] == 1
    for key in ("ROW_BYTES", "TOTAL_BYTES", "ROW_CALLS", "TOTAL_CALLS"):
        with monkeypatch.context() as patch:
            patch.setattr(dataset_inspection, key, 3)
            empty = inspect_upload(client, body)
            assert empty["status"] == "partial" and empty["inspected_rows"] == 0
            assert not empty["stats"] and not empty["preview"]


def test_multiturn_mask_matches_training(client, tok):
    messages = [{"role": "system", "content": "s"}, *chat(), *chat("user", "reply")]
    body = upload("sft", {"messages": messages})
    for length in (8, 16, 40):
        _, y = train_sft.encode_chat(tok, messages, length)
        detail = inspect_upload(client, body, context_len=length)["preview"][0]
        assert detail["metrics"]["supervised_tokens"] == int((y != -100).sum())
        for span in detail["mask"]:
            for i in range(span["start"], span["end"]):
                expected = (
                    "truncated"
                    if i >= length
                    else "masked"
                    if y[i] == -100
                    else "supervised"
                )
                assert span["state"] == expected
