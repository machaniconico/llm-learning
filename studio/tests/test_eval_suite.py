import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from small_llm import eval_suite as suite
from small_llm import evaluation, ollama, server
from small_llm.cli import app
from small_llm.config import DATA, ChatMessage, TrainConfig
from small_llm.tokenizer import BOS, EOS, SPECIAL, USER
from small_llm.train_pretrain import pretrain

client = TestClient(server.app)
URL = "/api/eval-suite"
CHECKPOINT = {"kind": "checkpoint", "run_id": "demo"}
OLLAMA = {"kind": "ollama", "model": "demo:latest"}
FOUR = len(SPECIAL) + 4


def case(id="math", prompt="2+2?", **rule):
    return {
        "id": id,
        "prompt": prompt,
        "rule": rule or {"type": "exact", "expected": "4"},
    }


def body(*cases, targets=None, **options):
    return {
        "targets": [OLLAMA] if targets is None else targets,
        "source": {"kind": "cases", "cases": list(cases)},
        **options,
    }


def post(request, status=200):
    response = client.post(URL, json=request)
    assert response.status_code == status, response.text
    return response.json()


def cli(*args):
    return CliRunner().invoke(
        app, ["eval-suite", *args], env={"NO_COLOR": "1", "TERM": "dumb", "FORCE_COLOR": ""}
    )


@pytest.fixture
def models(monkeypatch):
    model = SimpleNamespace(config=SimpleNamespace(context_len=8))
    tok = Mock()
    tok.decode.return_value = "4"
    load = Mock(return_value=(model, tok, {"step": 7}))
    generate = Mock(return_value=[(FOUR, []), (EOS, [])])
    upstream = Mock(return_value={"response": "4"})
    monkeypatch.setattr(suite, "device_name", lambda: "cpu")
    monkeypatch.setattr(evaluation, "_load", load)
    monkeypatch.setattr(suite, "generate_ids", generate)
    monkeypatch.setattr(suite, "chat_prompt_ids", Mock(return_value=[BOS, USER]))
    monkeypatch.setattr(suite, "prompt_ids", Mock(return_value=[BOS]))
    monkeypatch.setattr(ollama, "generate", upstream)
    return load, generate, upstream, tok


def test_presets_and_mixed_matrix(models):
    load, generate, upstream, _ = models
    response = client.get(f"{URL}/presets")
    assert response.status_code == 200
    assert response.json() == {
        "presets": [
            {
                "name": "basic-qa",
                "label": "基本 QA",
                "description": "計算・地名・出力形式の5問",
                "case_count": 5,
            }
        ],
        "limits": {
            "max_targets": 4,
            "max_cases": 20,
            "max_prompt_chars": 4096,
            "max_pattern_chars": 256,
            "max_tokens": 128,
            "max_jsonl_bytes": 1048576,
        },
    }
    for mock in (load, generate, upstream):
        mock.assert_not_called()
    request = body(
        case(),
        case("capital", "  日本の首都？\n", type="contains", expected="東京"),
        targets=[OLLAMA | {"model": " demo:latest "}, CHECKPOINT | {"which": "best"}],
        max_tokens=3,
    )

    def ollama_answer(model, prompt, **kwargs):
        assert load.call_count == 1 and generate.call_count == 2
        assert model == "demo:latest"
        assert kwargs == {"temperature": 0.0, "num_predict": 3}
        return {"response": "4" if prompt == "2+2?" else " 東京です。\n"}

    upstream.side_effect = ollama_answer
    result = post(request)["result"]
    ids = ["ollama:demo:latest", "checkpoint:demo/best"]
    assert result["source"] == {"kind": "cases"}
    assert result["settings"] == {
        "max_tokens": 3,
        "chat": True,
        "checkpoint_greedy": True,
        "ollama_temperature": 0.0,
    }
    assert [t["id"] for t in result["targets"]] == ids
    first, second = result["targets"]
    assert first["model"] == "demo:latest"
    assert (second["device"], second["step"], second["which"]) == ("cpu", 7, "best")
    for target, passed in zip(result["targets"], [2, 1], strict=True):
        assert target["summary"] == {
            "total": 2,
            "passed": passed,
            "failed": 2 - passed,
            "errors": 0,
            "pass_rate": passed / 2,
        }
    for i, row in enumerate(result["cases"]):
        expected = request["source"]["cases"][i]
        assert {key: row[key] for key in expected} == expected
        assert [a["target_id"] for a in row["answers"]] == ids
        assert all(a["error"] is None for a in row["answers"])
    assert [
        [(a["text"], a["status"]) for a in c["answers"]] for c in result["cases"]
    ] == [
        [("4", "pass"), ("4", "pass")],
        [(" 東京です。\n", "pass"), ("4", "fail")],
    ]
    cfg, device = load.call_args.args
    assert (cfg.run_id, cfg.which, device) == ("demo", "best", "cpu")
    assert [c.args[1] for c in upstream.call_args_list] == ["2+2?", "  日本の首都？\n"]

    upstream.side_effect = [
        {"response": r} for r in ("4", "東京！", "TOKYO", "{}", "青")
    ]
    result = post(body() | {"source": {"kind": "preset", "name": "basic-qa"}})["result"]
    assert [c["id"] for c in result["cases"]] == [
        "arithmetic",
        "capital-ja",
        "capital-en",
        "json-object",
        "short-color",
    ]
    assert [c["prompt"] for c in result["cases"]] == [
        "2+2 は？半角数字だけで答えてください。",
        "日本の首都はどこですか？",
        "What is the capital of Japan? Answer with the city name only.",
        "ok キーが true の JSON オブジェクトだけを出力してください。",
        "空の色を一語で答えてください。",
    ]
    assert result["targets"][0]["summary"]["passed"] == 5


def test_rule_semantics_and_regex_limits(models):
    load, _, upstream, _ = models
    examples = [
        ({"type": "exact", "expected": " É "}, ["\nÉ \t"], ["é", "E\u0301", "É!"]),
        (
            {"type": "contains", "expected": " 東京\n"},
            ["日本の\n東京です。 "],
            ["東\n京"],
        ),
        ({"type": "regex", "pattern": "(?i)^tokyo$"}, ["\n ToKyO "], ["東京\nTokyo"]),
        ({"type": "regex", "pattern": r"\d+"}, ["東京都123です"], ["東京"]),
        ({"type": "regex", "pattern": "あ" * 256}, ["あ" * 256], ["あ" * 255]),
        ({"type": "regex", "pattern": "^(a+)+$"}, ["aaaa"], ["a" * 4095 + "!"]),
        (
            {"type": "json"},
            [' {"ok":true}\n', "[]", '"東京"', "null", "2", "true"],
            [
                '{"x":0,"x":1}',
                '{"x":NaN}',
                "Infinity",
                "[1e999]",
                r'{"x":"\ud800"}',
                '```json\n{"ok":true}\n```',
                '結果 {"ok":true}',
            ],
        ),
        ({"type": "max_chars", "limit": 3}, [" 😀\n"], [" 😀\n "]),
        ({"type": "max_chars", "limit": 4096}, ["x" * 4096], []),
    ]
    for rule, passing, failing in examples:
        for status, texts in [("pass", passing), ("fail", ["", " \n\t", *failing])]:
            for text in texts:
                upstream.return_value = {"response": text}
                answer = post(body(case(**rule)))["result"]["cases"][0]["answers"][0]
                assert answer == {
                    "target_id": "ollama:demo:latest",
                    "status": status,
                    "text": text,
                    "error": None,
                }
    upstream.reset_mock()
    for pattern in ["x" * 257, "[", r"(x)\1", "a(?=b)", "(?<=a)b", " \n"]:
        post(
            body(case(type="regex", pattern=pattern), targets=[OLLAMA, CHECKPOINT]), 422
        )
    load.assert_not_called()
    upstream.assert_not_called()


def test_request_validation_and_jsonl(models, tmp_path, monkeypatch):
    load, _, upstream, _ = models
    targets = [OLLAMA | {"model": f"m:{i}"} for i in range(5)]
    cases = [case(f"id-{i}") for i in range(21)]
    for n in (1, 4):
        post(body(case(), targets=targets[:n]))
    for n in (1, 20):
        post(body(*cases[:n]))
    post(body(case(prompt="😀" * 4096), max_tokens=128, chat=False))
    post(body(case(), max_tokens=1, chat=True))
    post(body(case(), targets=[CHECKPOINT, CHECKPOINT | {"which": "best"}]))
    upstream.reset_mock()
    load.reset_mock()

    for request in [
        body(case(), targets=[]),
        body(case(), targets=targets),
        body(),
        body(*cases),
        *(body(case(prompt=v)) for v in ("", " \t\n", "😀" * 4097, 1, True)),
        *(body(case(), max_tokens=v) for v in (0, 129, "1", True, 1.0)),
        *(body(case(), chat=v) for v in (1, "true", None)),
        *(body(case(type="max_chars", limit=v)) for v in (0, 4097, "1", True)),
        *(body(case(type="exact", expected=v)) for v in ("", " ", "x" * 4097, False)),
        body(case(), case()),
        body(case(), targets=[CHECKPOINT, CHECKPOINT | {"which": "latest"}]),
        body(case(), targets=[OLLAMA, OLLAMA | {"model": " demo:latest "}]),
        body(case(), targets=[CHECKPOINT | {"run_id": "../wrong"}]),
        *(
            body(case(), targets=[OLLAMA | {"model": v}])
            for v in ("", " ", "x\n", "x" * 129)
        ),
        body(case(), targets=[{"kind": "other"}]),
        body(case(type="other")),
        body(case(), targets=[OLLAMA | {"host": "other"}]),
        body(case(type="json", extra=True)),
        body(case() | {"extra": 1}),
        body(case(), extra=True),
        {"targets": [OLLAMA]},
        {"targets": [OLLAMA], "source": {"kind": "preset", "name": "other"}},
        {"targets": [OLLAMA], "source": {"kind": "other"}},
    ]:
        post(request, 422)
    for request, detail in [
        (body(case(), max_tokens=float("inf")), "Invalid numeric input"),
        (body(case(), unexpected=float("nan")), "Invalid numeric input"),
        (body(case(prompt="\ud800")), "Invalid UTF-8 input"),
        (body(case(type="exact", expected="\udfff")), "Invalid UTF-8 input"),
        (
            body(case(), targets=[CHECKPOINT | {"run_id": "\ud800"}]),
            "Invalid UTF-8 input",
        ),
    ]:
        response = client.post(
            URL,
            content=json.dumps(request),
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422
        assert response.json() == {"detail": detail}
    load.assert_not_called()
    upstream.assert_not_called()

    monkeypatch.chdir(tmp_path)
    folder = DATA / "cases"
    folder.mkdir(parents=True)
    file = folder / "quick.jsonl"
    row = json.dumps(case()).encode()
    another = json.dumps(case("another", "日本語"), ensure_ascii=False).encode()
    request = body() | {"source": {"kind": "jsonl", "path": "cases/quick.jsonl"}}
    for ending in (b"", b"\n", b"\r\n"):
        file.write_bytes(row + b"\r\n" + another + ending)
        result = post(request)["result"]
        assert result["source"] == request["source"]
        assert [c["prompt"] for c in result["cases"]] == ["2+2?", "日本語"]
    file.write_bytes(row.ljust(suite.MAX_JSONL_BYTES, b" "))
    assert len(post(request)["result"]["cases"]) == 1
    upstream.reset_mock()

    for data, line in [
        (b"", 1),
        (b"\xef\xbb\xbf" + row, 1),
        (row + b"\n\xff", 2),
        (row + b"\n{", 2),
        (row + b"\n\n", 2),
        (row + b"\n[]", 2),
        (row + b'\n{"id":"secret","id":"two"}', 2),
        (row + b"\n" + row, 2),
        (row + b'\n{"id":true}', 2),
        (row + b'\n{"id":"two","prompt":"\\ud800","rule":{"type":"json"}}', 2),
        (row + b'\n{"id":"two","prompt":"x","rule":{"type":"regex","pattern":"["}}', 2),
        (b"\n".join(json.dumps(c).encode() for c in cases), 21),
        (b" " * suite.MAX_JSONL_BYTES + b"x", 1),
    ]:
        file.write_bytes(data)
        detail = post(request, 422)["detail"]
        assert (
            f"line {line}:" in detail
            and str(tmp_path) not in detail
            and "secret" not in detail
        )

    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(row)
    (folder / "link.jsonl").symlink_to(outside)
    (folder / "internal.jsonl").symlink_to(file.name)
    (folder / "dir.jsonl").mkdir()
    (DATA / "linked").symlink_to(folder.absolute(), target_is_directory=True)
    os.mkfifo(folder / "fifo.jsonl")
    for name in [
        str(outside),
        "C:/outside.jsonl",
        "../outside.jsonl",
        "cases/../cases/quick.jsonl",
        "cases/dir.jsonl",
        "cases/link.jsonl",
        "cases/internal.jsonl",
        "linked/quick.jsonl",
        "cases/fifo.jsonl",
        r"cases\quick.jsonl",
        "cases/\x00.jsonl",
        "cases/quick.txt",
        "x" * 256 + ".jsonl",
        "x" * 513 + ".jsonl",
    ]:
        detail = post(request | {"source": {"kind": "jsonl", "path": name}}, 422)[
            "detail"
        ]
        assert "line 1:" in detail and name not in detail
    file.unlink()
    post(request, 404)
    upstream.assert_not_called()
    load.assert_not_called()


def test_checkpoint_generation_cell_errors(models):
    load, generate, _, tok = models

    def generate_answer(model, ids, cfg, *, greedy, check_finite):
        assert greedy and check_finite
        if ids[-1] == 7:
            assert cfg.max_tokens == 1
            yield FOUR, []
        elif ids[-1] == 5:
            raise FloatingPointError("non-finite")
        else:
            assert ids == [BOS, USER] and cfg.max_tokens == 3
            yield BOS, []
            yield FOUR, []
            yield USER, []
            yield EOS, []
            pytest.fail("generation consumed a token after EOS")

    generate.side_effect = generate_answer
    request = body(case(), targets=[CHECKPOINT], max_tokens=3)
    result = post(request)["result"]
    assert result["cases"][0]["answers"][0]["text"] == "4"
    tok.decode.assert_called_once_with([FOUR])
    assert suite.chat_prompt_ids.call_args.args == (
        tok,
        [ChatMessage(role="user", content="2+2?")],
        8,
    )
    suite.prompt_ids.assert_not_called()

    cases = [case(name, name) for name in ("exact", "over", "nan", "one")]
    suite.prompt_ids.side_effect = [[1] * 8, [1] * 9, [5], [1] * 6 + [7]]
    suite.chat_prompt_ids.reset_mock()
    generate.reset_mock()
    result = post(body(*cases, targets=[CHECKPOINT], chat=False))["result"]
    answers = [c["answers"][0] for c in result["cases"]]
    assert [a["status"] for a in answers] == ["error", "error", "error", "pass"]
    assert [a["error"]["code"] for a in answers if a["error"]] == [
        "prompt_context",
        "prompt_context",
        "non_finite",
    ]
    assert [a["text"] for a in answers] == [None, None, None, "4"]
    assert [c.args[1] for c in suite.prompt_ids.call_args_list] == [
        "exact",
        "over",
        "nan",
        "one",
    ]
    assert generate.call_count == 2
    suite.chat_prompt_ids.assert_not_called()

    tok.decode.side_effect = ["x" * 4097, "4"]
    result = post(body(case(), case("next"), targets=[CHECKPOINT], max_tokens=3))[
        "result"
    ]
    answer = result["cases"][0]["answers"][0]
    assert answer["error"]["code"] == "answer_too_long" and answer["text"] is None
    assert result["cases"][1]["answers"][0]["status"] == "pass"
    assert result["targets"][0]["summary"] == {
        "total": 2,
        "passed": 1,
        "failed": 0,
        "errors": 1,
        "pass_rate": 0.5,
    }
    json.dumps(result, allow_nan=False)
    for outcome in ([1] * 8, ValueError("prompt exceeds context_len")):
        suite.chat_prompt_ids.side_effect = [outcome]
        result = post(request)["result"]
        assert result["cases"][0]["answers"][0]["error"]["code"] == "prompt_context"
    assert load.call_count == 5


def test_api_gpu_slot_and_ollama_errors(models, caplog, monkeypatch):
    load, generate, upstream, _ = models
    mixed = body(case(), targets=[OLLAMA, CHECKPOINT])
    checkpoint = body(case(), targets=[CHECKPOINT])
    with server.gpu_slot():
        assert "Retry" in post(mixed, 409)["detail"]
        post(checkpoint, 409)
        load.assert_not_called()
        upstream.assert_not_called()
        post(body(case()))
        upstream.assert_called_once()

    def checked_load(*args):
        assert server.gpu.locked()
        return load.return_value

    def checked_generate(*args, **kwargs):
        assert server.gpu.locked()
        return generate.return_value

    def checked_upstream(*args, **kwargs):
        assert not server.gpu.locked()
        return {"response": "4"}

    load.side_effect = checked_load
    generate.side_effect = checked_generate
    upstream.side_effect = checked_upstream
    with monkeypatch.context() as patch:
        slot = Mock(wraps=server.gpu_slot)
        patch.setattr(server, "gpu_slot", slot)
        post(body(case(), targets=[CHECKPOINT, OLLAMA, CHECKPOINT | {"which": "best"}]))
        slot.assert_called_once_with()
    post(mixed)
    post(checkpoint)
    for failure, status in [
        (FileNotFoundError("secret"), 404),
        (ValueError("secret"), 422),
    ]:
        load.side_effect = failure
        upstream.reset_mock()
        assert "secret" not in post(mixed, status)["detail"]
        upstream.assert_not_called()
        load.side_effect = checked_load
        post(checkpoint)
    for failure in [RuntimeError("secret"), ValueError("secret"), TypeError("secret")]:
        generate.side_effect = failure
        assert "secret" not in post(mixed, 500)["detail"]
        generate.side_effect = checked_generate
        post(checkpoint)
    assert "Eval suite failed" in caplog.text
    for failure, status in [
        (ollama.OllamaUpstreamError("Ollama HTTP 404"), 502),
        (ollama.OllamaUnavailableError("offline"), 503),
    ]:
        upstream.reset_mock(side_effect=True)
        upstream.side_effect = [{"response": "4"}, failure]
        response = post(body(case(), case("next"), targets=mixed["targets"]), status)
        assert response == {"detail": str(failure)}
        assert upstream.call_count == 2
        assert not server.gpu.locked()
        post(checkpoint)


def test_cli_api_report_parity(models, tmp_path, monkeypatch):
    load, _, upstream, _ = models
    monkeypatch.chdir(tmp_path)
    DATA.mkdir()
    cases = [
        case(
            prompt="日本語 | <b>\n[link](https://example.com)",
            type="contains",
            expected="東京",
        ),
        case("over"),
    ]
    target = OLLAMA | {"model": " m|<tag>:latest "}
    request = body(*cases, targets=[target, CHECKPOINT], chat=False, max_tokens=2)

    def ollama_answer(model, prompt, **kwargs):
        text = (
            "東京\n|<script> & `code`" if prompt == cases[0]["prompt"] else "x" * 4097
        )
        return {"response": text}

    upstream.side_effect = ollama_answer
    api = post(request)
    args = [
        "--target",
        "ollama:" + target["model"],
        "--target",
        "checkpoint:demo",
        "--cases-json",
        json.dumps(cases),
        "--max-tokens",
        "2",
        "--no-chat",
    ]
    output = cli(*args)
    assert output.exit_code == 0 and not output.stderr, output.output
    assert "東京" in output.stdout and json.loads(output.stdout) == api["result"]
    output = cli(*args, "--format", "markdown")
    assert output.exit_code == 0 and not output.stderr, output.output
    assert output.stdout.rstrip("\n") == api["markdown"]
    assert "東京<br>&#124;&lt;script&gt; &amp; &#96;code&#96;" in api["markdown"]
    assert "日本語 &#124; &lt;b&gt;<br>" in api["markdown"]
    assert "<script>" not in api["markdown"] and "m|<tag>" not in api["markdown"]
    row = next(
        line for line in api["markdown"].splitlines() if line.startswith("| ollama")
    )
    assert row.count("|") == 7 and "m&#124;&lt;tag&gt;&#58;latest" in row
    assert "answer&#95;too&#95;long" in api["markdown"]

    output = cli("--help")
    assert output.exit_code == 0 and "--no-chat" in output.stdout
    assert cli("--target", "ollama:demo").exit_code == 0
    (DATA / "ok.jsonl").write_text(json.dumps(case()), encoding="utf-8")
    assert cli("--target", "ollama:demo", "--jsonl", "ok.jsonl").exit_code == 0
    for invalid in [
        (),
        ("--target", "bad"),
        ("--target", "checkpoint:demo/"),
        ("--target", "checkpoint:demo/other"),
        ("--target", "checkpoint:demo/best/"),
        ("--target", "ollama:demo", "--preset", "bad"),
        ("--target", "ollama:demo", "--preset", "basic-qa", "--jsonl", "ok.jsonl"),
        ("--target", "ollama:demo", "--jsonl", "../ok.jsonl"),
        ("--target", "ollama:demo", "--cases-json", "{"),
        ("--target", "ollama:demo", "--cases-json", "{}"),
        ("--target", "ollama:demo", "--max-tokens", "129"),
        ("--target", "ollama:demo", "--format", "text"),
        (
            "--target",
            "ollama:demo",
            "--cases-json",
            json.dumps([case(type="regex", pattern="[")]),
        ),
    ]:
        output = cli(*invalid)
        assert output.exit_code == 2 and output.stderr and not output.stdout, (
            invalid,
            output.output,
        )
    output = cli("--target", "ollama:demo", "--jsonl", "missing.jsonl")
    assert output.exit_code == 1 and "not found" in output.stderr and not output.stdout
    for failure, code in [
        (FileNotFoundError(), 1),
        (ValueError(), 2),
        (RuntimeError(), 1),
    ]:
        load.side_effect = failure
        output = cli("--target", "checkpoint:demo")
        assert output.exit_code == code and output.stderr and not output.stdout
    for failure in [
        ollama.OllamaUnavailableError("offline"),
        ollama.OllamaUpstreamError("bad upstream"),
    ]:
        upstream.side_effect = failure
        output = cli("--target", "ollama:demo")
        assert (
            output.exit_code == 1
            and str(failure) in output.stderr
            and not output.stdout
        )


def test_real_cpu_checkpoint_smoke(corpus, monkeypatch):
    pretrain(TrainConfig(max_steps=1), device="cpu")
    monkeypatch.setattr(suite, "device_name", lambda: "cpu")
    upstream = Mock(return_value={"response": "日本語"})
    monkeypatch.setattr(ollama, "generate", upstream)
    request = body(
        case(prompt="abc", type="max_chars", limit=12),
        targets=[CHECKPOINT | {"run_id": "pretrain"}, OLLAMA],
        max_tokens=2,
        chat=False,
    )
    result = post(request)["result"]
    assert result["targets"][0]["step"] == 1 and result["targets"][0]["device"] == "cpu"
    real, mock = result["cases"][0]["answers"]
    assert real["status"] in ("pass", "fail") and isinstance(real["text"], str)
    assert real["error"] is None
    assert mock["status"] == "pass" and mock["text"] == "日本語"
    upstream.assert_called_once_with(
        "demo:latest", "abc", temperature=0.0, num_predict=2
    )
