import asyncio
import json
import logging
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
from starlette.types import Receive, Scope, Send

from . import kit, paths
from .benchmark import benchmark_export
from .config import (
    DATA,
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
    PreferenceConfig,
    RunID,
    Settings,
    SFTConfig,
    TokenizerTrainConfig,
    TrainConfig,
    Which,
)
from .data import build_data, json_lines, prepare, read_split
from .evaluation import evaluate_model
from .export import (
    Manifest,
    _safe,
    export_model,
    export_tokenizer,
    list_exports,
    load_export_model,
    read_export,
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
    resolved = confined(path, root)
    for entry in resolved.rglob("*"):
        if entry.is_symlink():
            confined(entry, root)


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


def complete_lines(path: Path, offset: int = 0) -> Iterator[tuple[int, dict]]:
    with path.open("rb") as f:
        f.seek(offset)
        while (line := f.readline()).endswith(b"\n"):
            yield f.tell(), json.loads(line)


@app.get("/api/runs/{run_id}/metrics")
def metrics(run_id: RunID) -> list[dict]:
    return [row for _, row in complete_lines(required(RUNS / run_id / "metrics.jsonl"))]


def event(name: str, payload: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def follow(path: Path) -> AsyncIterator[str]:
    offset = 0
    while True:
        if path.stat().st_size < offset:
            offset = 0
        for position, row in complete_lines(path, offset):
            offset = position
            yield event("metric", row)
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


def start(cfg: TrainConfig | SFTConfig | DPOConfig | GRPOConfig | HFSFTConfig) -> dict:
    output = RUNS / cfg.run_id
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

    return launch(cfg.run_id, train)


def launch(
    run_id: str, task: Callable[[threading.Event], object], *, stoppable: bool = True
) -> dict:
    job_id = uuid4().hex
    stop = threading.Event()
    acquire()
    if stoppable:
        signals[job_id] = stop
    job = jobs[job_id] = {"job_id": job_id, "run_id": run_id, "status": "running"}

    def worker() -> None:
        try:
            task(stop)
            job["status"] = "stopped" if stop.is_set() else "completed"
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            job.update(status="failed", error=str(exc))
        finally:
            signals.pop(job_id, None)
            gpu.release()

    try:
        threading.Thread(target=worker, daemon=True).start()
    except Exception:
        signals.pop(job_id, None)
        jobs.pop(job_id, None)
        gpu.release()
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
def start_pretrain(cfg: TrainConfig) -> dict:
    return start(cfg)


@app.post("/api/jobs/sft")
def start_sft(cfg: SFTConfig) -> dict:
    return start(cfg)


@app.post("/api/jobs/dpo")
def start_dpo(cfg: DPOConfig) -> dict:
    return start(cfg)


@app.post("/api/jobs/grpo")
def start_grpo(cfg: GRPOConfig) -> dict:
    return start(cfg)


@app.post("/api/jobs/hf-sft")
def start_hf_sft(cfg: HFSFTConfig) -> dict:
    return start(cfg)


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
