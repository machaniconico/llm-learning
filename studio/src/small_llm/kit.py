"""Prepare the three local datasets without following links or clobbering edits."""

import errno
import json
import os
import stat
from contextlib import ExitStack
from uuid import uuid4

from .config import DATA
from .data import JsonLineError, checked_text, json_lines
from .kit_rows import ROWS
from .paths import confined


class InvalidDataset(ValueError):
    pass


def _validate(kind: str, row: dict) -> None:
    if row.keys() != ROWS[kind][0].keys():
        raise ValueError("fields")
    if kind == "sft":
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) != 2:
            raise ValueError("messages")
        for msg, role in zip(messages, ("user", "assistant")):
            if (
                not isinstance(msg, dict)
                or msg.keys() != {"role", "content"}
                or msg["role"] != role
            ):
                raise ValueError("role")
        prompt, answer = [checked_text(msg, "content") for msg in messages]
        answers = [answer]
    else:
        prompt = checked_text(row, "prompt")
        if kind == "dpo":
            answers = [checked_text(row, key) for key in ("chosen", "rejected")]
            if answers[0] == answers[1]:
                raise ValueError("identical answers")
        else:
            answer = checked_text(row, "answer")
            if not answer.isdecimal() or len(answer.encode()) > 12:
                raise ValueError("answer")
            answers = []
    # ByteLevel without merges uses one token per byte plus three chat markers.
    if (
        len(prompt.encode()) + 3 + max((len(a.encode()) for a in answers), default=12)
        > 512
    ):
        raise ValueError("context")


def _result(
    kind: str,
    state: str,
    code: str | None = None,
    line: int | None = None,
    samples: list[dict] | None = None,
) -> dict:
    expected = len(ROWS[kind])
    error = {"code": code} if code else None
    if line is not None:
        error["line"] = line
    return {
        "path": str(DATA / f"{kind}-kit.jsonl"),
        "state": state,
        "expected_count": expected,
        "count": {"ready": expected, "missing": 0}.get(state),
        "samples": samples or [],
        "error": error,
    }


def _inspect(directory: int, kind: str, name: str) -> dict:
    path = DATA / name
    expected = len(ROWS[kind])

    try:
        if not stat.S_ISREG(
            os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode
        ):
            return _result(kind, "unsafe", "not_regular")
        confined(path, DATA)
        fd = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return _result(kind, "unsafe", "not_regular")
            samples = []
            count = 0
            for count, row in json_lines(path, stream):
                if count > expected:
                    return _result(kind, "invalid", "count", count)
                try:
                    _validate(kind, row)
                except ValueError:
                    return _result(kind, "invalid", "schema", count)
                if count <= 2:
                    samples.append(row)
            if count != expected:
                return _result(kind, "invalid", "count")
            return _result(kind, "ready", samples=samples)
    except JsonLineError as exc:
        code = "utf8" if isinstance(exc.__cause__, UnicodeDecodeError) else "json"
        return _result(kind, "invalid", code, exc.line)
    except FileNotFoundError:
        return _result(kind, "missing")
    except ValueError:
        return _result(kind, "unsafe", "path")
    except OSError:
        return _result(kind, "unreadable", "io")


def _scan(directory: int) -> dict:
    datasets = {k: _inspect(directory, k, f"{k}-kit.jsonl") for k in ROWS}
    return {
        "ready": all(d["state"] == "ready" for d in datasets.values()),
        "datasets": datasets,
    }


def _open_data() -> int:
    return os.open(DATA, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)


def status() -> dict:
    try:
        directory = _open_data()
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            state = "missing"
        elif exc.errno in (errno.ENOTDIR, errno.ELOOP):
            state = "unsafe"
        else:
            state = "unreadable"
        return {
            "ready": False,
            "datasets": {
                k: _result(k, state, None if state == "missing" else "directory")
                for k in ROWS
            },
        }
    try:
        return _scan(directory)
    finally:
        os.close(directory)


def _discard(directory: int, name: str) -> None:
    try:
        os.unlink(name, dir_fd=directory)
    except FileNotFoundError:
        pass


def prepare(force: bool = False) -> dict:
    try:
        DATA.mkdir(exist_ok=True)
        directory = _open_data()
    except OSError as exc:
        if exc.errno in (errno.EEXIST, errno.ENOTDIR, errno.ELOOP):
            raise ValueError("unsafe data directory") from exc
        raise
    with ExitStack() as cleanup:
        cleanup.callback(os.close, directory)
        datasets = _scan(directory)["datasets"]
        states = {d["state"] for d in datasets.values()}
        if "unsafe" in states:
            raise ValueError("unsafe kit path")
        if "unreadable" in states:
            raise OSError("cannot read kit")
        if "invalid" in states and not force:
            raise InvalidDataset("invalid kit data: uv run llm kit prepare --force")

        # Validate every staged file before publishing any of them.
        staged = {}
        for kind, info in datasets.items():
            if info["state"] == "ready" and not force:
                continue
            name = f".kit-{uuid4().hex}.tmp"
            fd = os.open(
                name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=directory
            )
            cleanup.callback(_discard, directory, name)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                for row in ROWS[kind]:
                    print(json.dumps(row, ensure_ascii=False), file=stream)
            if _inspect(directory, kind, name)["state"] != "ready":
                raise OSError("kit validation failed")
            staged[kind] = name

        for kind, name in staged.items():
            target = f"{kind}-kit.jsonl"
            if force and datasets[kind]["state"] != "missing":
                if not stat.S_ISREG(
                    os.stat(target, dir_fd=directory, follow_symlinks=False).st_mode
                ):
                    raise ValueError("unsafe kit path")
                os.replace(name, target, src_dir_fd=directory, dst_dir_fd=directory)
            else:
                # Unlike replace, link fails if another writer won the race.
                os.link(
                    name,
                    target,
                    src_dir_fd=directory,
                    dst_dir_fd=directory,
                    follow_symlinks=False,
                )
        report = _scan(directory)
        if not report["ready"]:
            raise OSError("kit changed during preparation")
        return report
