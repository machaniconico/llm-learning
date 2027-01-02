"""Validate uploads without a tokenizer and publish normalized JSONL files."""

import base64
import errno
import json
import os
import re
import stat
from contextlib import contextmanager, suppress
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from .config import DATA
from .data import MIN_SPLIT_ROWS, JsonLineError, checked_text, json_lines, strict_json
from .paths import confined, open_directory

REQUEST_BYTES = 16 * 1024**2
DATASET_BYTES = 8 * 1024**2
MAX_ROWS = 10_000


class DatasetError(Exception):
    def __init__(self, code, message, line=None, field=None, *, status=422):
        super().__init__(message)
        self.status = status
        self.detail = {"code": code, "message": message, "line": line, "field": field}


def parse_request(raw: bytearray, *, saving: bool) -> dict:
    try:
        body = strict_json(raw.decode())
    except (ValueError, RecursionError) as exc:
        raise DatasetError(
            "request", "正しい UTF-8 の JSON を送信してください。"
        ) from exc
    fields = {"kind", "format", "content", "content_b64"}
    if saving:
        fields.update(("name", "overwrite"))
    else:
        fields.update(("context_len", "max_new_tokens"))
    if not isinstance(body, dict) or body.keys() - fields:
        raise DatasetError("request", "リクエストの項目を確認してください。")
    for field, limit in (("context_len", 2**53 - 1), ("max_new_tokens", 128)):
        if field in body and (
            type(body[field]) is not int or not 1 <= body[field] <= limit
        ):
            raise DatasetError(
                "range", f"1 から {limit} までの整数を指定してください。", field=field
            )
    return body


def _input(body: dict) -> bytes:
    if ("content" in body) == ("content_b64" in body):
        raise DatasetError(
            "source", "入力はファイルかテキストの一方を指定してください。"
        )
    if "content_b64" in body:
        try:
            return base64.b64decode(body["content_b64"], validate=True)
        except (TypeError, ValueError) as exc:
            raise DatasetError(
                "base64", "不正な Base64 です。", field="content_b64"
            ) from exc
    text = body["content"]
    if not isinstance(text, str):
        raise DatasetError("type", "文字列が必要です。", field="content")
    # Preserve invalid code points until the corresponding line is decoded.
    return text.encode(errors="surrogatepass")


def _check_strings(value, line: int, field: str | None = None) -> None:
    if isinstance(value, str):
        if "\0" in value:
            raise DatasetError("nul", "NUL 文字は使用できません。", line, field)
        try:
            value.encode()
        except UnicodeEncodeError as exc:
            raise DatasetError(
                "utf8", "孤立サロゲートは使用できません。", line, field
            ) from exc
    elif isinstance(value, list):
        for item in value:
            _check_strings(item, line, field)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_strings(key, line)
            _check_strings(item, line, key)


def _schema(kind: str, row: dict, line: int) -> None:
    def required(obj, key, field):
        try:
            return checked_text(obj, key)
        except ValueError as exc:
            raise DatasetError(
                "text", "予約マーカーを含まない空でない文字列が必要です。", line, field
            ) from exc

    if kind == "pretrain":
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise DatasetError("text", "空でない文字列が必要です。", line, "text")
    elif kind == "sft":
        messages = row.get("messages")
        if not isinstance(messages, list):
            raise DatasetError("messages", "配列が必要です。", line, "messages")
        assistant = False
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict) or msg.get("role") not in (
                "system",
                "user",
                "assistant",
            ):
                raise DatasetError(
                    "role",
                    "system / user / assistant から選んでください。",
                    line,
                    f"messages[{i}].role",
                )
            required(msg, "content", f"messages[{i}].content")
            assistant |= msg["role"] == "assistant"
        if not assistant:
            raise DatasetError(
                "assistant", "assistant の回答が必要です。", line, "messages"
            )
    else:
        required(row, "prompt", "prompt")
        if kind == "grpo":
            required(row, "answer", "answer")
        elif required(row, "chosen", "chosen") == required(row, "rejected", "rejected"):
            raise DatasetError("identical", "異なる回答が必要です。", line, "rejected")


def _rows(raw: bytes, fmt: str):
    if fmt == "txt":
        try:
            text = raw.decode()
        except UnicodeDecodeError as exc:
            raise DatasetError(
                "utf8", "UTF-8 で入力してください。", raw.count(b"\n", 0, exc.start) + 1
            ) from exc
        if "\0" in text:
            raise DatasetError(
                "nul",
                "NUL 文字は使用できません。",
                text.count("\n", 0, text.index("\0")) + 1,
                "text",
            )
        yield 1, {"text": text}
    else:
        try:
            yield from json_lines(Path("upload"), BytesIO(raw), strict=True)
        except JsonLineError as exc:
            if isinstance(exc.__cause__, UnicodeDecodeError):
                raise DatasetError(
                    "utf8", "UTF-8 で入力してください。", exc.line
                ) from exc
            raise DatasetError(
                "json",
                "各行に JSON オブジェクトを 1 件入力してください。空行は使えません。",
                exc.line,
            ) from exc


def _excerpt(kind, row):
    """Keep long previews readable even when the JSON prefix ends mid-string."""
    if kind == "sft":
        fields = [(m["role"], m["content"]) for m in row["messages"][:5]]
    else:
        keys = {
            "pretrain": ("text",),
            "dpo": ("prompt", "chosen", "rejected"),
            "grpo": ("prompt", "answer"),
        }
        fields = [(key, row[key]) for key in keys[kind]]
    limit = 500 // len(fields)
    return [
        [key, value[:limit] + ("…" if len(value) > limit else "")]
        for key, value in fields
    ]


def validate(body: dict) -> tuple[dict, bytes]:
    kind, fmt = body.get("kind"), body.get("format")
    if kind not in ("pretrain", "sft", "dpo", "grpo"):
        raise DatasetError("kind", "学習種別を確認してください。", field="kind")
    if fmt != "jsonl" and not (kind == "pretrain" and fmt == "txt"):
        raise DatasetError("format", "この種別には JSONL が必要です。", field="format")
    raw = _input(body)
    if len(raw) > DATASET_BYTES:
        raise DatasetError("size", "入力は 8 MiB までです。", status=413)
    out = BytesIO()
    preview = []
    excerpts = {}
    line = 0
    for line, row in _rows(raw, fmt):
        if line > MAX_ROWS:
            raise DatasetError("rows", "10,000 件までです。", line)
        try:
            _check_strings(row, line)
            _schema(kind, row, line)
            sample = json.dumps(
                row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            out.write(sample.encode())
            out.write(b"\n")
        except (ValueError, RecursionError) as exc:
            raise DatasetError(
                "json", "文字コード、数値、入れ子の深さを確認してください。", line
            ) from exc
        if out.tell() > DATASET_BYTES:
            raise DatasetError(
                "size", "保存後の JSONL が 8 MiB を超えます。", line, status=413
            )
        if line <= 3:
            if len(sample) > 500:
                excerpts[str(line)] = _excerpt(kind, row)
            preview.append(
                {"line": line, "sample": sample[:500], "truncated": len(sample) > 500}
            )
    if not line:
        raise DatasetError("empty", "データが空です。", 1)
    if kind in ("dpo", "grpo") and line < MIN_SPLIT_ROWS:
        raise DatasetError("rows", "学習用と検証用に最低 2 件必要です。")
    return {
        "kind": kind,
        "rows": line,
        "bytes": out.tell(),
        "preview": preview,
        "excerpts": excerpts,
    }, out.getvalue()


@contextmanager
def _directory(*, create=False):
    try:
        try:
            if create:
                DATA.mkdir(exist_ok=True)
            fd = open_directory(DATA)
        except FileNotFoundError:
            if create:
                raise
            yield None
            return
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EEXIST):
                raise DatasetError(
                    "directory", "data ディレクトリが不正です。"
                ) from exc
            raise
        try:
            yield fd
        finally:
            os.close(fd)
    except OSError as exc:
        raise DatasetError(
            "io", "データの読み書きに失敗しました。", status=500
        ) from exc


def _builtin(name: str) -> bool:
    return name.endswith(("-demo", "-kit"))


def _stat(fd: int, filename: str) -> os.stat_result | None:
    try:
        return os.stat(filename, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def listing() -> dict:
    items = []
    with _directory() as fd:
        for filename in sorted(os.listdir(fd)) if fd is not None else ():
            if not filename.endswith(".jsonl"):
                continue
            try:
                filename.encode()
            except UnicodeEncodeError:
                # POSIX filenames may contain bytes that cannot be sent as JSON.
                continue
            info = _stat(fd, filename)
            if info and stat.S_ISREG(info.st_mode):
                name = filename.removesuffix(".jsonl")
                items.append(
                    {
                        "name": name,
                        "path": str(DATA / filename),
                        "bytes": info.st_size,
                        "builtin": _builtin(name),
                    }
                )
    return {
        "datasets": items,
        "limits": {
            "request_bytes": REQUEST_BYTES,
            "dataset_bytes": DATASET_BYTES,
            "rows": MAX_ROWS,
        },
    }


def save(body: dict, info: dict, data: bytes) -> dict:
    kind = info["kind"]
    name = body.get("name", "corpus" if kind == "pretrain" else None)
    overwrite = body.get("overwrite", False)
    if (
        not isinstance(name, str)
        or not re.fullmatch("[a-z0-9][a-z0-9_-]{0,63}", name)
        or _builtin(name)
        or (name == "corpus" and kind != "pretrain")
    ):
        raise DatasetError(
            "name",
            "先頭は英数字、全体は半角小文字・数字・_・- の 1〜64 文字で、予約名を避けてください。",
            field="name",
        )
    if type(overwrite) is not bool or (overwrite and name != "corpus"):
        raise DatasetError(
            "overwrite", "置換できるのはコーパスだけです。", field="overwrite"
        )
    target = name + ".jsonl"
    path = DATA / target
    with _directory(create=True) as fd:
        before = _stat(fd, target)
        if before and not stat.S_ISREG(before.st_mode):
            raise DatasetError(
                "path", "保存先が通常ファイルではありません。", field="name"
            )
        try:
            confined(path, DATA)
        except ValueError as exc:
            raise DatasetError("path", "保存先が不正です。", field="name") from exc
        if before and not overwrite:
            raise DatasetError(
                "exists", "同名のデータが存在します。", field="name", status=409
            )
        tmp = f".dataset-{uuid4().hex}.tmp"
        file = os.open(
            tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd
        )
        try:
            with os.fdopen(file, "wb") as stream:
                stream.write(data)
            if before:
                current = _stat(fd, target)
                if not current or not os.path.samestat(before, current):
                    raise DatasetError(
                        "changed", "保存先が変更されました。", status=409
                    )
                os.replace(tmp, target, src_dir_fd=fd, dst_dir_fd=fd)
            else:
                try:
                    os.link(
                        tmp, target, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False
                    )
                except FileExistsError as exc:
                    raise DatasetError(
                        "exists", "同名のデータが存在します。", field="name", status=409
                    ) from exc
        finally:
            with suppress(FileNotFoundError):
                os.unlink(tmp, dir_fd=fd)
    return {
        "kind": kind,
        "name": name,
        "path": str(path),
        "rows": info["rows"],
        "bytes": len(data),
        "replaced": before is not None,
    }
