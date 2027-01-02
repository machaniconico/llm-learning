import asyncio
import json
import logging
import re
import tempfile
import threading
from collections.abc import AsyncIterator, Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

import torch
from fastapi import FastAPI, HTTPException
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field, TypeAdapter, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request as HTTPRequest
from starlette.types import Receive, Scope, Send

from . import dataset_inspection, datasets, kit, model_radar, ollama, paths
from .benchmark import benchmark_export
from .config import (
    DATA,
    PRESETS,
    RUNS,
    ChatInput,
    DataPrepareConfig,
    DPOConfig,
    EvalConfig,
    ExportBenchmarkConfig,
    ExportConfig,
    ExportGenerateConfig,
    GenerateConfig,
    GRPOConfig,
    HFGenerateConfig,
    HFSFTConfig,
    KitPrepareConfig,
    ModelConfig,
    PreferenceConfig,
    RunID,
    Settings,
    SFTConfig,
    TokenizerTrainConfig,
    TrainConfig,
    Which,
)
from .data import build_data, json_lines, prepare, read_split
from .eval_suite import (
    EvalSuiteInputError,
    EvalSuiteRequest,
    EvalSuiteResponse,
    preset_catalog,
    run_eval_suite,
)
from .evaluation import evaluate_model
from .export import (
    ExportChanged,
    Manifest,
    _safe,
    build_ollama_guide,
    delete_export,
    export_model,
    export_tokenizer,
    list_exports,
    load_export_model,
    read_export,
    stage_gguf,
    validate_export_weights,
)
from .generate import chat_prompt_ids, generate, prompt_ids
from .hf_generate import hf_chat_prompt_ids, load_hf_adapter, stream_hf
from .lora import merge_adapter_run
from .model import device_name, environment, inspect_attention
from .tokenizer import (
    TOKENIZER,
    fingerprint,
    inspect_text,
    load_tokenizer,
    trace_bpe_merges,
)
from .train_dpo import dpo
from .train_grpo import grpo
from .train_hf import chat_ids, hf_modules, hf_sft
from .train_pretrain import (
    checkpoint,
    file_id,
    load_model,
    pretrain,
    read_state,
    reference_path,
)
from .train_sft import sft

logger = logging.getLogger(__name__)
app = FastAPI()
gpu = threading.Lock()
jobs: dict[str, dict] = {}
signals: dict[str, threading.Event] = {}
CHECKPOINT_SELECTORS = ("latest", "best")
RUN_ID_ADAPTER = TypeAdapter(RunID)
HF_FILES = ("studio.json", "adapter_config.json", "adapter_model.safetensors")


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    try:
        return await request_validation_exception_handler(request, exc)
    except UnicodeEncodeError:
        # FastAPI echoes invalid input, including unpaired JSON surrogates.
        return JSONResponse({"detail": "Invalid UTF-8 input"}, status_code=422)
    except ValueError:
        # JSONResponse cannot serialize non-finite numbers in validation errors.
        return JSONResponse({"detail": "Invalid numeric input"}, status_code=422)


class Inspection(Settings):
    text: str


class AttentionRequest(Settings):
    run_id: RunID
    which: Which
    text: str = Field(min_length=1, max_length=4096)
    max_tokens: int = Field(default=32, ge=1, le=64, strict=True)


class TraceRequest(Settings):
    text: str = Field(max_length=256)


class Request(ChatInput, GenerateConfig):
    prompt: str = ""
    run_id: RunID = "pretrain"
    which: str = "latest"


class MergeRequest(Settings):
    adapter_run: RunID
    run_id: RunID


class HFRequest(ChatInput, HFGenerateConfig):
    chat: Literal[True] = True


def acquire() -> None:
    if not gpu.acquire(blocking=False):
        raise HTTPException(409, "GPU busy")


def confined(path: Path, root: Path) -> Path:
    try:
        return paths.confined(path, root)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def check_tree(path: Path, root: Path) -> None:
    try:
        paths.check_tree(path, root)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def require_hf() -> tuple:
    try:
        return hf_modules()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@contextmanager
def gpu_slot(*, streaming: bool = False) -> Iterator[None]:
    """A successful stream transfers ownership to GenerationStream."""
    acquire()
    transferred = False
    try:
        yield
        transferred = streaming
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, FileExistsError, KeyError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        if not transferred:
            gpu.release()


def required(path: Path) -> Path:
    confined(path, RUNS)
    if not path.is_file():
        raise HTTPException(404, f"{path} not found")
    return path


def valid_run_id(run_id: str) -> bool:
    try:
        RUN_ID_ADAPTER.validate_python(run_id)
    except ValidationError:
        return False
    return True


def listed_artifact(path: Path) -> bool:
    if not valid_run_id(path.parent.name):
        return False
    try:
        confined(path, RUNS)
    except HTTPException:
        return False
    return True


class OllamaGenerateRequest(Settings):
    model: str = Field(min_length=1, max_length=128)
    prompt: str = Field(min_length=1, max_length=4096)
    temperature: float = Field(0.7, strict=True, ge=0.0, le=2.0, allow_inf_nan=False)
    num_predict: int = Field(128, strict=True, ge=1, le=512)


@app.get("/api/ollama/status")
def ollama_status() -> dict:
    return ollama.get_status()


@app.post("/api/ollama/generate")
def ollama_generate(request: OllamaGenerateRequest) -> dict:
    try:
        return ollama.generate(**request.model_dump())
    except ollama.OllamaUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ollama.OllamaUpstreamError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/exports/{export_name}/ollama")
def ollama_guide(export_name: str) -> dict:
    try:
        RUN_ID_ADAPTER.validate_python(export_name)
        return build_ollama_guide(read_export(export_name, strict_files=False))
    except FileNotFoundError as exc:
        raise HTTPException(404, "export not found") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


class OllamaCreateRequest(Settings):
    model_tag: str
    export_created_at: float = Field(strict=True, gt=0)
    confirmed: bool = Field(strict=True)


def _register_export(name: str, body: OllamaCreateRequest) -> dict:
    try:
        RUN_ID_ADAPTER.validate_python(name)
        tag = ollama.canonical_tag(body.model_tag)
        if not body.confirmed:
            raise ValueError
        with tempfile.TemporaryDirectory(prefix="studio-ollama-", dir="/tmp") as temp:
            directory = Path(temp)
            try:
                stage_gguf(name, body.export_created_at, directory)
            except FileNotFoundError as exc:
                raise HTTPException(404, "Export not found") from exc
            ollama.create(tag, directory)
        return {"export_name": name, "model_tag": tag, "registered": True}
    except ExportChanged as exc:
        raise HTTPException(409, "Export changed") from exc
    except ValueError as exc:
        raise HTTPException(422, "Invalid export or confirmation") from exc
    except ollama.OllamaUnavailableError as exc:
        logger.warning("Ollama create unavailable")
        raise HTTPException(503, "Ollama unavailable") from exc
    except ollama.OllamaUpstreamError as exc:
        raise HTTPException(502, "Ollama create failed") from exc
    except TimeoutError as exc:
        logger.warning("Ollama create timeout")
        raise HTTPException(504, "Ollama create timeout") from exc
    except OSError as exc:
        logger.error("Ollama staging I/O error")
        raise HTTPException(500, "Staging failed") from exc


@app.post("/api/exports/{export_name}/ollama/create", status_code=201)
async def ollama_create(export_name: str, request: HTTPRequest) -> dict:
    headers = request.headers
    host = headers.get("host", "").lower()
    match = re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?", host)
    if (
        not request.client
        or request.client.host not in {"127.0.0.1", "::1"}
        or not match
        or not 1 <= int(match[1] or 80) <= 65535
        or len(headers.getlist("host")) != 1
        or headers.getlist("origin") != [f"{request.scope['scheme']}://{host}"]
        or any(k == "forwarded" or k.startswith("x-forwarded-") for k in headers)
    ):
        raise HTTPException(403, "Local same-origin requests only")
    if (
        len(headers.getlist("content-type")) != 1
        or headers["content-type"].split(";")[0].strip().lower() != "application/json"
    ):
        raise HTTPException(415, "Expected application/json")
    try:
        body = OllamaCreateRequest.model_validate_json(await request.body())
    except ValidationError as exc:
        raise HTTPException(422, "Invalid registration request") from exc
    return await run_in_threadpool(_register_export, export_name, body)


@app.get("/api/exports")
def exports() -> list[dict]:
    try:
        return list_exports()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(500, "cannot read exports") from exc


@app.post("/api/eval")
def evaluate(body: EvalConfig) -> dict:
    with gpu_slot():
        try:
            return evaluate_model(body)
        except (FileNotFoundError, ValueError):
            raise
        except Exception as exc:
            logger.exception("Evaluation failed")
            raise HTTPException(
                500, "評価に失敗しました。サーバーログを確認してください。"
            ) from exc


@app.get("/api/eval-suite/presets")
def eval_suite_presets() -> dict:
    return preset_catalog()


@app.post("/api/eval-suite")
def evaluate_suite(body: EvalSuiteRequest) -> EvalSuiteResponse:
    try:
        return run_eval_suite(body, gpu_slot=gpu_slot)
    except HTTPException as exc:
        if exc.status_code == 409:
            raise HTTPException(409, "GPU busy. Retry the evaluation later.") from exc
        raise
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except EvalSuiteInputError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ollama.OllamaUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ollama.OllamaUpstreamError as exc:
        raise HTTPException(502, str(exc)) from exc
    except Exception as exc:
        logger.exception("Eval suite failed")
        raise HTTPException(
            500, "評価に失敗しました。サーバーログを確認してください。"
        ) from exc


@app.post("/api/export/benchmark")
def benchmark(body: ExportBenchmarkConfig) -> dict:
    with gpu_slot():
        return benchmark_export(body, require_hf=require_hf)


@app.post("/api/export", status_code=201)
def export(body: ExportConfig) -> dict:
    with gpu_slot():
        required(checkpoint(body.run_id, body.which))
        confined(TOKENIZER, DATA)
        try:
            return export_model(body)
        except FileExistsError as exc:
            raise HTTPException(409, str(exc)) from exc
        except FileNotFoundError:
            raise
        except (OSError, RuntimeError) as exc:
            logger.exception("Export failed")
            raise HTTPException(500, "cannot write export") from exc


@app.get("/api/env")
def env() -> dict:
    return environment()


@app.get("/api/runs")
def runs() -> list[str]:
    return sorted(
        path.parent.name
        for path in RUNS.glob("*/metrics.jsonl")
        if listed_artifact(path)
    )


TRAINING = {
    "pretrain": TrainConfig,
    "sft": SFTConfig,
    "dpo": DPOConfig,
    "grpo": GRPOConfig,
    "hf-sft": HFSFTConfig,
}


def legacy_kind(state: dict) -> str | None:
    kind = state.get("artifact_kind")
    cfg = state["train_config"]
    if kind:
        return "sft" if kind == "lora" and cfg.get("lora") else kind
    if "source" in cfg:
        if "beta" in cfg:
            return "dpo"
        if "group_size" in cfg:
            return "grpo"
        return "sft" if "dataset" in cfg and "reference" not in cfg else None
    if cfg.get("preset") is not None:
        return "pretrain"
    model = ModelConfig.model_validate(state["model_config"])
    matches = [
        name
        for name, preset in PRESETS.items()
        if preset.model_copy(update={"vocab_size": model.vocab_size}) == model
    ]
    if len(matches) == 1 and "batch_size" in cfg and "dataset" not in cfg:
        cfg["preset"] = matches[0]
        return "pretrain"
    return None


def restore_config(
    directory: Path, warnings: list[str]
) -> tuple[str | None, dict | None, str | None]:
    for name in (
        "run_config.json",
        "latest.pt",
        "best.pt",
        "adapter.pt",
        "adapter/studio.json",
    ):
        path = directory / name
        try:
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError
            if not path.is_file():
                continue
            paths.confined(path, RUNS)
            if name == "run_config.json":
                saved = json.loads(path.read_bytes())
                if type(saved["version"]) is not int or saved["version"] != 1:
                    raise ValueError
                kind, raw = saved["kind"], saved["config"]
            elif name.endswith(".pt"):
                state = read_state(path)
                kind, raw = legacy_kind(state), state["train_config"]
                if kind not in TRAINING:
                    warnings.append("学習種別を特定できません")
                    return None, None, None
            else:
                base = Path(json.loads(path.read_bytes())["base"])
                model = paths.confined(base, DATA / "hf-models")
                if not model.is_dir():
                    raise ValueError
                paths.check_tree(model, DATA / "hf-models")
                kind, raw = "hf-sft", {"model": str(model.relative_to(Path.cwd()))}
                warnings.append("モデル以外は既定値を使用します")
            if (
                not isinstance(raw, dict)
                or raw.get("run_id", directory.name) != directory.name
            ):
                raise ValueError
            cfg = TRAINING[kind].model_validate(raw | {"run_id": directory.name})
            config = cfg.model_dump(mode="json")
            json.dumps(config, allow_nan=False, ensure_ascii=False).encode()
            return kind, config, name
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RecursionError,
            OverflowError,
            AttributeError,
        ):
            warnings.append(f"{name} の設定を復元できません")
    return None, None, None


def run_summary(directory: Path, status: str) -> dict:
    warnings = []
    kind, config, source = restore_config(directory, warnings)
    path = directory / "metrics.jsonl"
    values = dict.fromkeys(
        ("step", "loss", "tokens_per_second", "val_loss", "val_reward")
    )
    has_metrics = path.is_file() and not path.is_symlink()
    modified = directory.stat().st_mtime_ns
    if has_metrics:
        try:
            modified = max(modified, path.stat().st_mtime_ns)
            for _, row in complete_lines(path, warnings=warnings):
                if (
                    type(row.get("step")) is not int
                    or row["step"] < 0
                    or any(
                        row.get(k) is not None and type(row[k]) not in (float, int)
                        for k in values
                    )
                ):
                    if "不正な計測行を除外しました" not in warnings:
                        warnings.append("不正な計測行を除外しました")
                    continue
                for key in values:
                    if row.get(key) is not None or not key.startswith("val_"):
                        values[key] = row.get(key)
        except OSError:
            warnings.append("metrics.jsonl を読み込めません")
    return dict(
        run_id=directory.name,
        status=status,
        kind=kind,
        config=config,
        config_source=source,
        has_metrics=has_metrics,
        warnings=warnings,
        mtime_ms=modified // 1_000_000,
        **values,
    )


@app.get("/api/runs/summary")
def summaries() -> list[dict]:
    latest = {
        job["run_id"]: job["status"]
        for job in jobs.copy().values()
        if job.get("training", True)
    }
    try:
        if RUNS.is_symlink():
            raise OSError
        directories = sorted(RUNS.iterdir())
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise HTTPException(500, "cannot read runs") from exc
    result = []
    for directory in directories:
        if (
            valid_run_id(directory.name)
            and not directory.is_symlink()
            and directory.is_dir()
        ):
            try:
                paths.confined(directory, RUNS)
                result.append(
                    run_summary(directory, latest.get(directory.name, "unknown"))
                )
            except (OSError, ValueError):
                continue
    return result


def delete_artifact(name: str, *, export: bool) -> dict:
    if not valid_run_id(name):
        raise HTTPException(422, "invalid identifier")
    with gpu_slot():
        if any(
            j["status"] == "running" and j.get("training", True) for j in jobs.values()
        ):
            raise HTTPException(409, "training in progress")
        try:
            if export:
                delete_export(name)
                return {"export_name": name, "deleted": True}
            paths.delete_tree(RUNS, name)
            return {"run_id": name, "deleted": True}
        except FileNotFoundError as exc:
            raise HTTPException(404, "directory not found") from exc
        except OSError as exc:
            raise HTTPException(500, "cannot delete directory") from exc


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str) -> dict:
    return delete_artifact(run_id, export=False)


@app.delete("/api/exports/{export_name}")
def remove_export(export_name: str) -> dict:
    return delete_artifact(export_name, export=True)


@app.get("/api/checkpoints")
def checkpoints() -> list[dict]:
    items = []
    for path in sorted(RUNS.glob("*/*.pt")):
        if path.stem not in CHECKPOINT_SELECTORS or not listed_artifact(path):
            continue
        try:
            state = read_state(path)
            items.append(
                {
                    "run_id": path.parent.name,
                    "which": path.stem,
                    "mtime_ms": path.stat().st_mtime_ns // 1_000_000,
                    "step": state["step"],
                    "posttrained": "source" in state["train_config"],
                    "config": state["model_config"],
                }
            )
            del state
        except (OSError, ValueError, TypeError):
            continue
    return items


def complete_lines(
    path: Path, offset: int = 0, *, warnings: list[str] | None = None
) -> Iterator[tuple[int, dict]]:
    with path.open("rb") as f:
        f.seek(offset)
        while (line := f.readline()).endswith(b"\n"):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError
                json.dumps(row, allow_nan=False, ensure_ascii=False).encode()
            except (TypeError, ValueError, RecursionError):
                if (
                    warnings is not None
                    and "不正な計測行を除外しました" not in warnings
                ):
                    warnings.append("不正な計測行を除外しました")
                continue
            yield f.tell(), row


@app.get("/api/runs/{run_id}/metrics")
def metrics(run_id: RunID) -> list[dict]:
    return [row for _, row in complete_lines(required(RUNS / run_id / "metrics.jsonl"))]


def event(name: str, payload: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def follow(path: Path) -> AsyncIterator[str]:
    offset = 0
    while True:
        try:
            if path.stat().st_size < offset:
                offset = 0
            for position, row in complete_lines(path, offset):
                offset = position
                yield event("metric", row)
        except FileNotFoundError:
            return
        await asyncio.sleep(0.1)


@app.get("/api/runs/{run_id}/stream")
def stream(run_id: RunID) -> StreamingResponse:
    return StreamingResponse(
        follow(required(RUNS / run_id / "metrics.jsonl")),
        media_type="text/event-stream",
    )


@app.get("/api/lora/adapters")
def lora_adapters() -> list[str]:
    return sorted(
        path.parent.name
        for path in RUNS.glob("*/adapter.pt")
        if listed_artifact(path) and path.is_file()
    )


def adapter_summary(path: Path) -> dict:
    directory = path.parent
    summary = dict.fromkeys(
        (
            "rank",
            "alpha",
            "dropout",
            "targets",
            "param_count",
            "base_source",
            "final_loss",
            "best_val_loss",
        )
    )
    summary.update(run_id=directory.name, adapter_bytes=path.stat().st_size)
    try:
        state = read_state(path)
        weights = state["model"]
        if (
            isinstance(weights, dict)
            and weights
            and all(isinstance(v, torch.Tensor) for v in weights.values())
        ):
            summary["param_count"] = sum(v.numel() for v in weights.values())
        cfg = SFTConfig.model_validate(state["train_config"]).model_dump(mode="json")
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        _, cfg, _ = restore_config(directory, [])
    if cfg and cfg.get("lora"):
        summary.update(cfg["lora"], base_source=cfg["source"])

    try:
        metrics = _safe(directory / "metrics.jsonl")
        paths.confined(metrics, RUNS)
        if metrics.is_file():
            for _, row in complete_lines(metrics):
                if type(row.get("loss")) in (float, int):
                    summary["final_loss"] = row["loss"]
                val = row.get("val_loss")
                best = summary["best_val_loss"]
                if type(val) in (float, int) and (best is None or val < best):
                    summary["best_val_loss"] = val
    except (OSError, ValueError):
        pass
    return summary


@app.get("/api/lora/adapters/summary")
def lora_adapter_summaries() -> list[dict]:
    results = []
    for run_id in lora_adapters():
        try:
            path = _safe(checkpoint(run_id, "adapter"))
            paths.confined(path, RUNS)
            results.append(adapter_summary(path))
        except (OSError, ValueError):
            continue
    return results


class RadarDownloadRequest(Settings):
    model_id: str


radar_downloads = model_radar.DownloadManager()


@app.post("/api/models/radar/download", status_code=202)
def radar_download(body: RadarDownloadRequest) -> dict:
    try:
        require_hf()
    except HTTPException as exc:
        raise HTTPException(422, exc.detail) from exc
    try:
        return radar_downloads.start(body.model_id, Path.cwd())
    except (ImportError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/models/radar/downloads/{job_id}")
def radar_progress(job_id: str) -> dict:
    job = radar_downloads.get(job_id)
    if job is None:
        raise HTTPException(404, "download not found")
    return job


@app.get("/api/models/radar")
def radar(
    refresh: bool = False,
    query: str = "",
    lightweight_only: bool = False,
    sort: model_radar.Sort = "trending",
) -> dict:
    try:
        return model_radar.get_radar(
            Path.cwd(),
            refresh=refresh,
            query=query,
            lightweight_only=lightweight_only,
            sort=sort,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/hf/adapters")
def hf_adapters() -> dict:
    try:
        hf_modules()
        available = True
    except RuntimeError:
        available = False
    return {"available": available, "adapters": hf_adapter_runs()}


def hf_adapter_runs() -> list[str]:
    return sorted(
        path.parent.name
        for path in RUNS.glob("*/adapter")
        if listed_artifact(path) and all((path / name).is_file() for name in HF_FILES)
    )


def corpus_status() -> dict:
    path = DATA / "corpus.jsonl"
    try:
        confined(path, DATA)
        docs = 0
        for docs, row in json_lines(path):
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError("invalid document")
        return {"ready": docs > 0, "docs": docs, "bytes": path.stat().st_size}
    except (HTTPException, OSError, ValueError, RecursionError):
        return {"ready": False, "docs": 0, "bytes": 0}


def tokenizer_status() -> dict:
    result = {"ready": False, "vocab_size": None, "train_tokens": 0, "val_tokens": 0}
    try:
        confined(TOKENIZER, DATA)
        tok = load_tokenizer()
        result["vocab_size"] = tok.get_vocab_size()
        identity = fingerprint(tok)
        for split in ("train", "val"):
            path = DATA / f"{split}.bin"
            confined(path, DATA)
            confined(path.with_suffix(".json"), DATA)
            result[f"{split}_tokens"] = len(read_split(path, 0, identity))
        result["ready"] = True
    except Exception:
        # Tokenizer.from_str also raises plain Exception on malformed JSON.
        logger.debug("Tokenizer or splits unavailable", exc_info=True)
    return result


@app.get("/api/workspace/status")
def workspace_status() -> dict:
    return {
        "corpus": corpus_status(),
        "demos": {
            name: (DATA / f"{name}-demo.jsonl").is_file()
            for name in ("sft", "dpo", "grpo")
        },
        "tokenizer": tokenizer_status(),
        "checkpoints_count": len(checkpoints()),
        "lora_count": len(lora_adapters()),
        "hf_count": len(hf_adapter_runs()),
    }


@app.exception_handler(datasets.DatasetError)
async def dataset_error(request, exc):
    return JSONResponse({"detail": exc.detail}, status_code=exc.status)


@app.get("/api/datasets")
def list_datasets() -> dict:
    return datasets.listing()


async def dataset_body(request: HTTPRequest) -> bytearray:
    media_type = (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
    )
    if media_type != "application/json":
        raise datasets.DatasetError(
            "unsupported_media_type",
            "Content-Type は application/json を指定してください。",
            status=415,
        )
    limit = datasets.REQUEST_BYTES
    too_large = datasets.DatasetError(
        "request_size", "HTTP 本文は 16 MiB までです。", status=413
    )
    length = request.headers.get("content-length")
    if length is not None:
        try:
            size = int(length)
            if size < 0:
                raise ValueError
        except ValueError as exc:
            raise datasets.DatasetError(
                "length", "Content-Length が不正です。"
            ) from exc
        if size > limit:
            raise too_large
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > limit:
            raise too_large
        raw.extend(chunk)
    return raw


def process_dataset(raw: bytearray, saving: bool):
    body = datasets.parse_request(raw, saving=saving)
    info, data = datasets.validate(body)
    if not saving:
        info["inspection"] = dataset_inspection.inspect(body, info, data)
        return info
    try:
        with gpu_slot():
            result = datasets.save(body, info, data)
    except HTTPException as exc:
        if exc.status_code != 409:
            raise
        raise datasets.DatasetError(
            "busy", "GPU 使用中です。処理完了後に再試行してください。", status=409
        ) from exc
    return JSONResponse(result, status_code=200 if result["replaced"] else 201)


@app.post("/api/datasets/validate")
async def validate_dataset(request: HTTPRequest):
    return await run_in_threadpool(process_dataset, await dataset_body(request), False)


@app.post("/api/datasets/import")
async def import_dataset(request: HTTPRequest):
    return await run_in_threadpool(process_dataset, await dataset_body(request), True)


@app.get("/api/kit/status")
def kit_status() -> dict:
    return kit.status()


@app.post("/api/kit/prepare")
def prepare_kit(body: KitPrepareConfig | None = None) -> dict:
    with gpu_slot():
        try:
            return kit.prepare(body.force if body else False)
        except kit.InvalidDataset as exc:
            raise HTTPException(409, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, "kit I/O failure") from exc


@app.post("/api/lora/merge")
def merge(body: MergeRequest) -> dict:
    with gpu_slot():
        confined(RUNS / body.run_id, RUNS)
        path = required(checkpoint(body.adapter_run, "adapter"))
        cfg = SFTConfig.model_validate(read_state(path)["train_config"])
        confined(checkpoint(cfg.source, cfg.source_which), RUNS)
        out = merge_adapter_run(body.adapter_run, body.run_id)
        return {"run_id": body.run_id, "which": out.stem}


TrainingConfig = TrainConfig | SFTConfig | DPOConfig | GRPOConfig | HFSFTConfig


def save_config(cfg: TrainingConfig) -> None:
    output = RUNS / cfg.run_id
    kind = next(k for k, model in TRAINING.items() if isinstance(cfg, model))
    data = {"version": 1, "kind": kind, "config": cfg.model_dump(mode="json")}
    with tempfile.NamedTemporaryFile(
        dir=output, delete_on_close=False, mode="w", encoding="utf-8"
    ) as f:
        json.dump(data, f, allow_nan=False)
        f.close()
        Path(f.name).replace(output / "run_config.json")


def start(cfg: TrainingConfig, fresh: bool = False) -> dict:
    if fresh and cfg.resume:
        raise HTTPException(422, "fresh and resume are incompatible")
    output = RUNS / cfg.run_id
    if (
        output.is_symlink()
        or RUNS.is_symlink()
        or (output / "run_config.json").is_symlink()
    ):
        raise HTTPException(422, "unsafe run directory")
    confined(output / "metrics.jsonl", RUNS)
    confined(output / "adapter", RUNS)
    for selector in (*CHECKPOINT_SELECTORS, "adapter"):
        path = checkpoint(cfg.run_id, selector)
        confined(path, RUNS)
        confined(path.with_suffix(".tmp"), RUNS)
    if not isinstance(cfg, TrainConfig):
        dataset = confined(cfg.dataset, DATA)
        if (
            cfg.dataset.suffix != ".jsonl"
            or dataset.suffix != ".jsonl"
            or dataset.is_dir()
        ):
            raise HTTPException(422, "expected a JSONL file under data/")
    if isinstance(cfg, (SFTConfig, PreferenceConfig)):
        confined(checkpoint(cfg.source, cfg.source_which), RUNS)
    if isinstance(cfg, PreferenceConfig):
        confined(reference_path(cfg), RUNS)
    if isinstance(cfg, HFSFTConfig):
        check_tree(cfg.model, DATA / "hf-models")
        require_hf()
        if not cfg.model.is_dir():
            raise HTTPException(422, "expected a model directory under data/hf-models/")

    def train(stop: threading.Event) -> None:
        if isinstance(cfg, SFTConfig):
            sft(cfg, stop)
        elif isinstance(cfg, DPOConfig):
            dpo(cfg, stop)
        elif isinstance(cfg, GRPOConfig):
            grpo(cfg, stop)
        elif isinstance(cfg, HFSFTConfig):
            hf_sft(cfg, stop)
        else:
            pretrain(cfg, stop)

        if cfg.resume:
            save_config(cfg)

    return launch(cfg.run_id, train, cfg=cfg, fresh=fresh)


def launch(
    run_id: str,
    task: Callable[[threading.Event], object],
    *,
    stoppable: bool = True,
    cfg: TrainingConfig | None = None,
    fresh: bool = False,
) -> dict:
    job_id = uuid4().hex
    stop = threading.Event()
    acquire()
    job = {"job_id": job_id, "run_id": run_id, "status": "running"}
    if not stoppable:
        job["training"] = False

    output = RUNS / run_id
    created = False

    def cleanup_empty_run() -> None:
        if not created:
            return
        try:
            config = output / "run_config.json"
            if RUNS.is_symlink() or output.is_symlink():
                return
            if any(entry != config for entry in output.iterdir()):
                return
            config.unlink(missing_ok=True)
            output.rmdir()
        except OSError:
            logger.exception("Could not clean up %s", output)

    def worker() -> None:
        try:
            # Keep the previous settings intact if the thread cannot start.
            if cfg and not cfg.resume and not created:
                save_config(cfg)
            task(stop)
            job["status"] = "stopped" if stop.is_set() else "completed"
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            cleanup_empty_run()
            job.update(status="failed", error=str(exc))
        finally:
            signals.pop(job_id, None)
            gpu.release()

    try:
        if cfg and not cfg.resume:
            try:
                output.mkdir(parents=True)
                created = True
            except FileExistsError:
                if fresh or any(
                    (output / n).exists()
                    for n in ("latest.pt", "best.pt", "adapter.pt", "adapter")
                ):
                    raise HTTPException(409, "run already exists")
            if created:
                save_config(cfg)
        if stoppable:
            signals[job_id] = stop
        jobs[job_id] = job
        threading.Thread(target=worker, daemon=True).start()
    except Exception as exc:
        signals.pop(job_id, None)
        jobs.pop(job_id, None)
        try:
            cleanup_empty_run()
        finally:
            gpu.release()
        if isinstance(exc, OSError):
            raise HTTPException(500, "cannot prepare run") from exc
        raise
    return job.copy()


@app.post("/api/jobs/data")
def start_data(cfg: DataPrepareConfig) -> dict:
    if cfg.name.endswith("-demo"):
        confined(DATA / f"{cfg.name}.jsonl", DATA)
    else:
        confined(DATA / "corpus.tmp", DATA)
        confined(DATA / "corpus.jsonl", DATA)
    return launch(
        "data",
        lambda _: prepare(cfg.name, cfg.max_docs, cfg.max_bytes),
        stoppable=False,
    )


@app.post("/api/jobs/tokenizer")
def start_tokenizer(cfg: TokenizerTrainConfig) -> dict:
    corpus = DATA / "corpus.jsonl"
    confined(corpus, DATA)
    if not corpus.is_file():
        raise HTTPException(422, "prepare data/corpus.jsonl first")
    confined(TOKENIZER, DATA)
    for split in ("train", "val"):
        for suffix in ("bin", "json"):
            confined(DATA / f"{split}.{suffix}", DATA)
    return launch("tokenizer", lambda _: build_data(cfg.vocab_size), stoppable=False)


@app.post("/api/jobs/pretrain")
def start_pretrain(cfg: TrainConfig, fresh: bool = False) -> dict:
    return start(cfg, fresh)


@app.post("/api/jobs/sft")
def start_sft(cfg: SFTConfig, fresh: bool = False) -> dict:
    return start(cfg, fresh)


@app.post("/api/jobs/dpo")
def start_dpo(cfg: DPOConfig, fresh: bool = False) -> dict:
    return start(cfg, fresh)


@app.post("/api/jobs/grpo")
def start_grpo(cfg: GRPOConfig, fresh: bool = False) -> dict:
    return start(cfg, fresh)


@app.post("/api/jobs/hf-sft")
def start_hf_sft(cfg: HFSFTConfig, fresh: bool = False) -> dict:
    return start(cfg, fresh)


@app.get("/api/jobs/{job_id}")
def status(job_id: str) -> dict:
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    return jobs[job_id].copy()


@app.post("/api/jobs/{job_id}/stop")
def stop_job(job_id: str) -> dict:
    if signal := signals.get(job_id):
        signal.set()
    return status(job_id)


@app.post("/api/tokenizer/inspect")
def inspect(body: Inspection) -> dict:
    try:
        return inspect_text(None, body.text)
    except FileNotFoundError as exc:
        raise HTTPException(404, "train tokenizer first") from exc


@app.post("/api/tokenizer/merges")
def tokenizer_merges(body: TraceRequest) -> dict:
    try:
        return {"steps": trace_bpe_merges(TOKENIZER, body.text)}
    except FileNotFoundError as exc:
        raise HTTPException(404, "train tokenizer first") from exc


@app.post("/api/inspect/attention")
def attention(body: AttentionRequest) -> dict:
    with gpu_slot():
        path = required(checkpoint(body.run_id, body.which))
        tok = load_tokenizer()
        model = load_model(path, tok, device_name())
        enc = tok.encode(body.text)
        limit = min(body.max_tokens, model.config.context_len)
        weights = inspect_attention(model, torch.tensor(enc.ids[:limit]))
        return {
            "tokens": enc.tokens[:limit],
            "n_layers": model.config.n_layers,
            "n_heads": model.config.n_heads,
            "weights": weights.tolist(),
        }


class GenerationStream(StreamingResponse):
    """Own the slot for the whole ASGI response, even before the first yield."""

    def __init__(self, parts: Generator[dict, None, None]) -> None:
        self.parts = parts
        super().__init__(self.events(), media_type="text/event-stream")

    async def events(self) -> AsyncIterator[str]:
        try:
            while (part := await run_in_threadpool(next, self.parts, None)) is not None:
                yield event("token", part)
        except Exception:
            logger.exception("Generation failed")
            raise
        yield event("done", {})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                self.parts.close()
            finally:
                gpu.release()


def source_model(m: Manifest, tok, device: str):
    def identity(path: Path):
        stat = path.stat()
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    try:
        source = paths.confined(_safe(checkpoint(m.run_id, m.which)), RUNS)
        try:
            before = identity(source)
        except FileNotFoundError as exc:
            raise HTTPException(404, "Source checkpoint not found") from exc
        if not source.is_file():
            raise ValueError("invalid checkpoint")
        if m.source_sha256 is not None and file_id(source) != m.source_sha256:
            raise ValueError("checkpoint mismatch")
        model = load_model(source, tok, device, m.model, expected_step=m.step)
        if before != identity(source):
            raise ValueError("checkpoint replaced")
    except (FileNotFoundError, TypeError, ValueError) as exc:
        raise HTTPException(
            422, "Source checkpoint changed, re-export the model"
        ) from exc
    return model


@app.post("/api/export/generate/stream")
def export_generate_stream(body: ExportGenerateConfig) -> StreamingResponse:
    with gpu_slot(streaming=True):
        try:
            m = read_export(body.export_name, strict_files=True)
            if m.format == "gguf":
                raise HTTPException(422, "GGUF inference requires llama.cpp")
            transformers = require_hf()[0] if m.format == "hf" else None
            tok = export_tokenizer(m)
            if body.messages is not None:
                try:
                    ids = chat_prompt_ids(
                        tok, body.messages, m.model.context_len - body.max_tokens
                    )
                except ValueError as exc:
                    raise HTTPException(422, "prompt exceeds context_len") from exc
            else:
                ids = prompt_ids(tok, body.prompt, body.chat)
            if len(ids) + body.max_tokens > m.model.context_len:
                raise HTTPException(422, "prompt + max_tokens exceeds context_len")
            device = device_name()
            if body.side == "fp32":
                model = source_model(m, tok, device)
            else:
                validate_export_weights(m)
                model = load_export_model(m, tok, device, transformers)
            hf = m.format == "hf" and body.side == "exported"
            return GenerationStream(generate(model, tok, ids, body, hf=hf))
        except HTTPException:
            raise
        except FileNotFoundError as exc:
            raise HTTPException(404, "Export not found") from exc
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise HTTPException(422, "Invalid export, re-export the model") from exc
        except Exception as exc:
            logger.exception("Export load failed")
            raise HTTPException(500, "Model load failed, please retry") from exc


@app.post("/api/generate/stream")
def generate_stream(body: Request) -> StreamingResponse:
    if body.which not in CHECKPOINT_SELECTORS:
        raise HTTPException(422, "invalid checkpoint selector")
    with gpu_slot(streaming=True):
        path = required(checkpoint(body.run_id, body.which))
        tok = load_tokenizer()
        model = load_model(path, tok, device_name())
        context_len = model.config.context_len
        ids = (
            chat_prompt_ids(tok, body.messages, context_len, reserve=body.max_tokens)
            if body.messages is not None
            else prompt_ids(tok, body.prompt, body.chat)
        )
        if len(ids) > context_len:
            raise ValueError("prompt exceeds context_len")
        return GenerationStream(generate(model, tok, ids, body))


@app.post("/api/hf/generate/stream")
def hf_generate_stream(body: HFRequest) -> StreamingResponse:
    require_hf()
    with gpu_slot(streaming=True):
        path = RUNS / body.run_id / "adapter"
        check_tree(path, RUNS)
        metadata = json.loads(required(path / "studio.json").read_text())
        check_tree(Path(metadata["base"]), DATA / "hf-models")
        for name in HF_FILES[1:]:
            required(path / name)
        tok, model = load_hf_adapter(body, device_name())
        context_len = model.config.max_position_embeddings
        # Validate before sending SSE headers, even for max_tokens=0.
        ids = (
            hf_chat_prompt_ids(tok, body.messages, context_len, reserve=body.max_tokens)
            if body.messages is not None
            else chat_ids(tok, [{"role": "user", "content": body.prompt}], True)
        )
        if len(ids) > context_len:
            raise ValueError("prompt exceeds context length")
        return GenerationStream(stream_hf(model, tok, body.prompt, body, ids))


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))
