"""Run and report a deterministic evaluation matrix across local models."""

import errno
import json
import os
import stat
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, nullcontext
from html import escape
from io import BytesIO
from pathlib import Path, PureWindowsPath
from string import punctuation
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import SchemaError
from tokenizers import Tokenizer

from . import evaluation, ollama
from .config import (
    DATA,
    ChatMessage,
    EvalCheckpoint,
    GenerateConfig,
    RunID,
    Settings,
    Which,
)
from .data import JsonLineError, json_lines, strict_json
from .export import _safe
from .generate import chat_prompt_ids, generate_ids, prompt_ids
from .model import Transformer, device_name
from .paths import confined, open_directory
from .tokenizer import EOS, SPECIAL

MAX_TARGETS = 4
MAX_CASES = 20
MAX_PROMPT_CHARS = 4096
MAX_ANSWER_CHARS = 4096
MAX_PATTERN_CHARS = 256
MAX_TOKENS = 128
MAX_JSONL_BYTES = 1024 * 1024
DEFAULT_PRESET = "basic-qa"
OLLAMA_TEMPERATURE = 0.0


class EvalSuiteInputError(ValueError):
    """An invalid source or checkpoint discovered before it can be evaluated."""


def _utf8(value: str) -> str:
    value.encode("utf-8")
    return value


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must not be blank")
    return _utf8(value)


CaseText = Annotated[
    str, Field(min_length=1, max_length=MAX_PROMPT_CHARS), AfterValidator(_nonblank)
]
TokenLimit = Annotated[int, Field(strict=True, ge=1, le=MAX_TOKENS)]
Count = Annotated[int, Field(strict=True, ge=0)]


class ExactRule(Settings):
    type: Literal["exact"]
    expected: CaseText


class ContainsRule(Settings):
    type: Literal["contains"]
    expected: CaseText


class RegexRule(Settings):
    type: Literal["regex"]
    pattern: Annotated[
        str,
        Field(min_length=1, max_length=MAX_PATTERN_CHARS),
        AfterValidator(_nonblank),
    ]


class JsonRule(Settings):
    type: Literal["json"]


class MaxCharsRule(Settings):
    type: Literal["max_chars"]
    limit: int = Field(strict=True, ge=1, le=MAX_ANSWER_CHARS)


Rule = Annotated[
    ExactRule | ContainsRule | RegexRule | JsonRule | MaxCharsRule,
    Field(discriminator="type"),
]


class EvalCase(Settings):
    id: RunID
    prompt: CaseText
    rule: Rule


class CheckpointTarget(Settings):
    kind: Literal["checkpoint"]
    run_id: RunID
    which: Which = "latest"

    @property
    def target_id(self) -> str:
        return f"checkpoint:{self.run_id}/{self.which}"


class OllamaTarget(Settings):
    kind: Literal["ollama"]
    model: str = Field(min_length=1, max_length=128)

    @field_validator("model")
    @classmethod
    def normalize_model(cls, value: str) -> str:
        if not ollama._valid_model(value):
            raise ValueError("invalid Ollama model name")
        return value.strip()

    @property
    def target_id(self) -> str:
        return f"ollama:{self.model}"


Target = Annotated[CheckpointTarget | OllamaTarget, Field(discriminator="kind")]


class PresetSource(Settings):
    kind: Literal["preset"]
    name: Annotated[str, AfterValidator(_utf8)]


class JsonlSource(Settings):
    kind: Literal["jsonl"]
    path: Annotated[str, AfterValidator(_utf8)]


class InlineSource(Settings):
    kind: Literal["cases"]


class CasesSource(InlineSource):
    cases: list[EvalCase] = Field(min_length=1, max_length=MAX_CASES)

    @field_validator("cases")
    @classmethod
    def unique_cases(cls, cases: list[EvalCase]) -> list[EvalCase]:
        if len({case.id for case in cases}) != len(cases):
            raise ValueError("duplicate case ID")
        return cases


Source = Annotated[
    PresetSource | JsonlSource | CasesSource, Field(discriminator="kind")
]
ResultSource = Annotated[
    PresetSource | JsonlSource | InlineSource, Field(discriminator="kind")
]


class EvalSuiteRequest(Settings):
    targets: list[Target] = Field(min_length=1, max_length=MAX_TARGETS)
    source: Source
    max_tokens: TokenLimit = 32
    chat: bool = Field(default=True, strict=True)

    @field_validator("targets")
    @classmethod
    def unique_targets(cls, targets: list[Target]) -> list[Target]:
        if len({target.target_id for target in targets}) != len(targets):
            raise ValueError("duplicate target")
        return targets


class EvalSuiteSettings(Settings):
    max_tokens: TokenLimit
    chat: bool = Field(strict=True)
    checkpoint_greedy: Literal[True] = True
    ollama_temperature: Literal[0.0] = OLLAMA_TEMPERATURE


class EvalSummary(Settings):
    total: Count
    passed: Count
    failed: Count
    errors: Count
    pass_rate: float = Field(strict=True, ge=0, le=1)

    @model_validator(mode="after")
    def check_totals(self):
        if (
            self.total == 0
            or self.total != self.passed + self.failed + self.errors
            or self.pass_rate != self.passed / self.total
        ):
            raise ValueError("inconsistent evaluation summary")
        return self


class CheckpointResult(CheckpointTarget):
    id: str
    summary: EvalSummary
    step: Count
    device: str


class OllamaResult(OllamaTarget):
    id: str
    summary: EvalSummary


ResultTarget = Annotated[CheckpointResult | OllamaResult, Field(discriminator="kind")]
CellErrorCode = Literal["prompt_context", "non_finite", "answer_too_long"]


class CellError(Settings):
    code: CellErrorCode
    message: str


class EvalAnswer(Settings):
    target_id: str
    text: (
        Annotated[str, Field(max_length=MAX_ANSWER_CHARS), AfterValidator(_utf8)] | None
    )
    status: Literal["pass", "fail", "error"]
    error: CellError | None

    @model_validator(mode="after")
    def check_status(self):
        if self.status == "error":
            if self.text is None and self.error is not None:
                return self
        elif self.text is not None and self.error is None:
            return self
        raise ValueError("inconsistent answer status")


class CaseResult(EvalCase):
    answers: list[EvalAnswer]


class EvalSuiteResult(Settings):
    source: ResultSource
    settings: EvalSuiteSettings
    targets: list[ResultTarget]
    cases: list[CaseResult]


class EvalSuiteResponse(Settings):
    result: EvalSuiteResult
    markdown: str


BASIC_QA = (
    EvalCase(
        id="arithmetic",
        prompt="2+2 は？半角数字だけで答えてください。",
        rule=ExactRule(type="exact", expected="4"),
    ),
    EvalCase(
        id="capital-ja",
        prompt="日本の首都はどこですか？",
        rule=ContainsRule(type="contains", expected="東京"),
    ),
    EvalCase(
        id="capital-en",
        prompt="What is the capital of Japan? Answer with the city name only.",
        rule=RegexRule(type="regex", pattern="(?i)^tokyo$"),
    ),
    EvalCase(
        id="json-object",
        prompt="ok キーが true の JSON オブジェクトだけを出力してください。",
        rule=JsonRule(type="json"),
    ),
    EvalCase(
        id="short-color",
        prompt="空の色を一語で答えてください。",
        rule=MaxCharsRule(type="max_chars", limit=12),
    ),
)


def preset_catalog() -> dict:
    return {
        "presets": [
            {
                "name": DEFAULT_PRESET,
                "label": "基本 QA",
                "description": "計算・地名・出力形式の5問",
                "case_count": len(BASIC_QA),
            }
        ],
        "limits": {
            "max_targets": MAX_TARGETS,
            "max_cases": MAX_CASES,
            "max_prompt_chars": MAX_PROMPT_CHARS,
            "max_pattern_chars": MAX_PATTERN_CHARS,
            "max_tokens": MAX_TOKENS,
            "max_jsonl_bytes": MAX_JSONL_BYTES,
        },
    }


PreparedCase = tuple[EvalCase, TypeAdapter[str] | None]


def _prepare_case(case: EvalCase) -> PreparedCase:
    if isinstance(case.rule, RegexRule):
        try:
            return case, TypeAdapter(
                Annotated[str, Field(pattern=case.rule.pattern)],
                config=ConfigDict(regex_engine="rust-regex", strict=True),
            )
        except SchemaError as exc:
            raise EvalSuiteInputError("invalid or unsupported regex pattern") from exc
    return case, None


def _read_jsonl(relative: Path) -> bytes:
    # Anchor the open to directories that cannot be symlinks, even if a path is
    # replaced after validation. A concurrent FIFO replacement must not block.
    try:
        try:
            confined(_safe(DATA / relative), DATA)
        except ValueError as exc:
            raise EvalSuiteInputError("JSONL line 1: unsafe path under data/") from exc
        with ExitStack() as stack:
            directory = open_directory(DATA)
            stack.callback(os.close, directory)
            for part in relative.parts[:-1]:
                directory = os.open(
                    part, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=directory
                )
                stack.callback(os.close, directory)
            info = os.stat(relative.name, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise EvalSuiteInputError("JSONL line 1: expected a regular file")
            fd = os.open(
                relative.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory,
            )
            with os.fdopen(fd, "rb", buffering=0) as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise EvalSuiteInputError("JSONL line 1: expected a regular file")
                return stream.read(MAX_JSONL_BYTES + 1)
    except FileNotFoundError as exc:
        raise FileNotFoundError("JSONL file not found under data/") from exc
    except OSError as exc:
        if exc.errno in (errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG):
            raise EvalSuiteInputError("JSONL line 1: unsafe path under data/") from exc
        raise


def _jsonl_cases(path: str) -> list[PreparedCase]:
    relative = Path(path)
    if (
        not 1 <= len(path) <= 512
        or relative.is_absolute()
        or PureWindowsPath(path).is_absolute()
        or ".." in relative.parts
        or "\x00" in path
        or "\\" in path
        or not path.endswith(".jsonl")
    ):
        raise EvalSuiteInputError(
            "JSONL line 1: expected a relative .jsonl path under data/"
        )
    data = _read_jsonl(relative)
    if len(data) > MAX_JSONL_BYTES:
        line = data.count(b"\n", 0, MAX_JSONL_BYTES) + 1
        raise EvalSuiteInputError(f"JSONL line {line}: file exceeds 1 MiB")
    if not data:
        raise EvalSuiteInputError("JSONL line 1: expected at least one case")

    prepared = []
    seen = set()
    try:
        for line, row in json_lines(relative, BytesIO(data), strict=True):
            if line > MAX_CASES:
                raise EvalSuiteInputError(f"JSONL line {line}: too many cases")
            try:
                case = EvalCase.model_validate(row)
                entry = _prepare_case(case)
            except ValidationError as exc:
                raise EvalSuiteInputError(f"JSONL line {line}: invalid case") from exc
            except EvalSuiteInputError as exc:
                raise EvalSuiteInputError(f"JSONL line {line}: {exc}") from exc
            if case.id in seen:
                raise EvalSuiteInputError(f"JSONL line {line}: duplicate case ID")
            seen.add(case.id)
            prepared.append(entry)
    except JsonLineError as exc:
        raise EvalSuiteInputError(
            f"JSONL line {exc.line}: invalid JSON object"
        ) from exc
    return prepared


def _resolve(source: Source) -> tuple[ResultSource, list[PreparedCase]]:
    if isinstance(source, JsonlSource):
        return source, _jsonl_cases(source.path)
    if isinstance(source, PresetSource):
        if source.name != DEFAULT_PRESET:
            raise EvalSuiteInputError("unknown evaluation preset")
        return source, [_prepare_case(case) for case in BASIC_QA]
    return InlineSource(kind="cases"), [_prepare_case(case) for case in source.cases]


def _passes(prepared: PreparedCase, text: str) -> bool:
    case, regex = prepared
    stripped = text.strip()
    if not stripped:
        return False
    rule = case.rule
    if isinstance(rule, ExactRule):
        return stripped == rule.expected.strip()
    if isinstance(rule, ContainsRule):
        return rule.expected.strip() in stripped
    if isinstance(rule, MaxCharsRule):
        return len(text) <= rule.limit
    try:
        if regex is not None:
            regex.validate_python(stripped)
        else:
            value = strict_json(text)
            json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError):
        return False
    return True


CELL_MESSAGES = {
    "prompt_context": "The prompt leaves no room for generation in the context.",
    "non_finite": "Generation produced non-finite logits.",
    "answer_too_long": f"The answer exceeds {MAX_ANSWER_CHARS} characters.",
}


def _cell_error(target_id: str, code: CellErrorCode) -> EvalAnswer:
    return EvalAnswer(
        target_id=target_id,
        text=None,
        status="error",
        error=CellError(code=code, message=CELL_MESSAGES[code]),
    )


def _score(target_id: str, prepared: PreparedCase, text: str) -> EvalAnswer:
    if len(text) > MAX_ANSWER_CHARS:
        return _cell_error(target_id, "answer_too_long")
    return EvalAnswer(
        target_id=target_id,
        text=text,
        error=None,
        status="pass" if _passes(prepared, text) else "fail",
    )


def _checkpoint_answer(
    model: Transformer,
    tok: Tokenizer,
    target_id: str,
    prepared: PreparedCase,
    settings: EvalSuiteSettings,
) -> EvalAnswer:
    case, _ = prepared
    context = model.config.context_len
    if settings.chat:
        try:
            ids = chat_prompt_ids(
                tok, [ChatMessage(role="user", content=case.prompt)], context
            )
        except ValueError as exc:
            if str(exc) != "prompt exceeds context_len":
                raise
            return _cell_error(target_id, "prompt_context")
    else:
        ids = prompt_ids(tok, case.prompt)

    remaining = context - len(ids)
    if remaining <= 0:
        return _cell_error(target_id, "prompt_context")
    cfg = GenerateConfig(max_tokens=min(remaining, settings.max_tokens))
    tokens = []
    try:
        for token, _ in generate_ids(model, ids, cfg, greedy=True, check_finite=True):
            if token == EOS:
                break
            if token >= len(SPECIAL):
                tokens.append(token)
    except FloatingPointError:
        return _cell_error(target_id, "non_finite")
    return _score(target_id, prepared, tok.decode(tokens))


def _summary(answers: list[EvalAnswer]) -> EvalSummary:
    passed = sum(answer.status == "pass" for answer in answers)
    errors = sum(answer.status == "error" for answer in answers)
    total = len(answers)
    return EvalSummary(
        total=total,
        passed=passed,
        failed=total - passed - errors,
        errors=errors,
        pass_rate=passed / total,
    )


def _run_checkpoint(
    target: CheckpointTarget, cases: list[PreparedCase], settings: EvalSuiteSettings
) -> tuple[CheckpointResult, list[EvalAnswer]]:
    device = device_name()
    cfg = EvalCheckpoint(run_id=target.run_id, which=target.which)
    try:
        model, tok, info = evaluation._load(cfg, device)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"checkpoint {target.run_id}/{target.which} not found"
        ) from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise EvalSuiteInputError(
            f"invalid checkpoint {target.run_id}/{target.which}"
        ) from exc

    try:
        answers = [
            _checkpoint_answer(model, tok, target.target_id, case, settings)
            for case in cases
        ]
        result = CheckpointResult(
            **target.model_dump(),
            id=target.target_id,
            summary=_summary(answers),
            step=info["step"],
            device=device,
        )
    except (ValueError, KeyError, TypeError, FileNotFoundError, FileExistsError) as exc:
        # gpu_slot maps these exception types to input errors for existing callers.
        raise RuntimeError("checkpoint evaluation failed") from exc
    return result, answers


def run_eval_suite(
    request: EvalSuiteRequest,
    *,
    gpu_slot: Callable[[], AbstractContextManager] = nullcontext,
) -> EvalSuiteResponse:
    source, cases = _resolve(request.source)
    settings = EvalSuiteSettings(max_tokens=request.max_tokens, chat=request.chat)
    runs: dict[str, tuple[ResultTarget, list[EvalAnswer]]] = {}
    checkpoints = [t for t in request.targets if isinstance(t, CheckpointTarget)]
    if checkpoints:
        with gpu_slot():
            for target in checkpoints:
                runs[target.target_id] = _run_checkpoint(target, cases, settings)
    for target in request.targets:
        if isinstance(target, OllamaTarget):
            answers = [
                _score(
                    target.target_id,
                    prepared,
                    ollama.generate(
                        target.model,
                        prepared[0].prompt,
                        temperature=settings.ollama_temperature,
                        num_predict=settings.max_tokens,
                    )["response"],
                )
                for prepared in cases
            ]
            runs[target.target_id] = (
                OllamaResult(
                    **target.model_dump(),
                    id=target.target_id,
                    summary=_summary(answers),
                ),
                answers,
            )
    ordered = [runs[target.target_id] for target in request.targets]
    result = EvalSuiteResult(
        source=source,
        settings=settings,
        targets=[target for target, _ in ordered],
        cases=[
            CaseResult(
                **case.model_dump(), answers=[answers[index] for _, answers in ordered]
            )
            for index, (case, _) in enumerate(cases)
        ],
    )
    return EvalSuiteResponse(result=result, markdown=render_markdown(result))


# Entities render literally in Markdown, including pipes inside GFM table cells.
_MD_ENTITIES = {ord(c): f"&#{ord(c)};" for c in punctuation if c not in "&<>\"'"}
_MD_ENTITIES.update({ord(c): escape(c) for c in "&<>\"'"})


def _md(text: str) -> str:
    return (
        text.translate(_MD_ENTITIES)
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\n", "<br>")
    )


def render_markdown(result: EvalSuiteResult) -> str:
    source = json.dumps(result.source.model_dump(), ensure_ascii=False)
    settings = json.dumps(result.settings.model_dump(), ensure_ascii=False)
    lines = [
        "# Eval Suite",
        "",
        f"- Source — {_md(source)}",
        f"- Settings — {_md(settings)}",
        "",
        "## Summary",
        "",
        "| Target | Total | Passed | Failed | Errors | Pass rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for target in result.targets:
        s = target.summary
        lines.append(
            f"| {_md(target.id)} | {s.total} | {s.passed} | {s.failed} | "
            f"{s.errors} | {s.pass_rate:.2%} |"
        )
    lines.extend(["", "## Cases"])
    for case in result.cases:
        rule = json.dumps(case.rule.model_dump(), ensure_ascii=False)
        lines.extend(
            [
                "",
                f"### {_md(case.id)}",
                "",
                f"- Prompt — {_md(case.prompt)}",
                f"- Rule — {_md(rule)}",
            ]
        )
        for answer in case.answers:
            detail = (
                _md(answer.text)
                if answer.text is not None
                else (f"{_md(answer.error.code)} — {_md(answer.error.message)}")
            )
            lines.append(f"- {_md(answer.target_id)} ({answer.status}) — {detail}")
    return "\n".join(lines)
