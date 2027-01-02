import json
from pathlib import Path
from typing import Annotated, Literal

import typer
import uvicorn
from rich import print_json

from . import kit, ollama
from .benchmark import benchmark_export
from .config import (
    DATA,
    DPOConfig,
    EvalCheckpoint,
    EvalExport,
    ExportBenchmarkConfig,
    ExportConfig,
    ExportFormat,
    ExportPrecision,
    GenerateConfig,
    GRPOConfig,
    HFGenerateConfig,
    HFSFTConfig,
    LoRAConfig,
    SFTConfig,
    TrainConfig,
    Which,
)
from .data import build_data, prepare, strict_json
from .eval_suite import (
    DEFAULT_PRESET,
    EvalSuiteInputError,
    EvalSuiteRequest,
    run_eval_suite,
)
from .evaluation import evaluate_model
from .export import export_model
from .generate import generate, prompt_ids
from .hf_generate import hf_generate
from .lora import merge_adapter_run
from .model import device_name, environment
from .tokenizer import inspect_text, load_tokenizer
from .train_dpo import dpo
from .train_grpo import grpo
from .train_hf import hf_sft
from .train_pretrain import checkpoint, load_model, pretrain
from .train_sft import sft

app = typer.Typer(no_args_is_help=True)
data = typer.Typer()
tokenizer = typer.Typer()
train = typer.Typer()
lora = typer.Typer()
kit_app = typer.Typer()
app.add_typer(kit_app, name="kit")
app.add_typer(lora, name="lora")
app.add_typer(data, name="data")
app.add_typer(tokenizer, name="tokenizer")
app.add_typer(train, name="train")


@kit_app.command("status")
def kit_status() -> None:
    typer.echo(json.dumps(kit.status(), ensure_ascii=False))


@kit_app.command("prepare")
def kit_prepare(force: bool = False) -> None:
    try:
        typer.echo(json.dumps(kit.prepare(force), ensure_ascii=False))
    except (ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command()
def env() -> None:
    print_json(data=environment())


@data.command("prepare")
def prepare_command(
    name: str,
    max_docs: int = 5000,
    max_bytes: int = 100_000_000,
    source: Path | None = None,
) -> None:
    typer.echo(prepare(name, max_docs, max_bytes, source))


@tokenizer.command("train")
def train_bpe(vocab_size: int = 8192) -> None:
    typer.echo(build_data(vocab_size).get_vocab_size())


@tokenizer.command("inspect")
def inspect_command(text: str) -> None:
    print_json(data=inspect_text(None, text))


@train.command("pretrain")
def pretrain_command(
    preset: str = "nano",
    run_id: str = "pretrain",
    max_steps: int = 300,
    batch_size: int = 4,
    warmup: int = 10,
    grad_accum: int = 1,
    lr: float = 3e-4,
    eval_interval: int = 50,
    compile: bool = False,
    resume: bool = False,
) -> None:
    pretrain(TrainConfig(**locals()))


@train.command("sft")
def sft_command(
    source: str = "pretrain",
    dataset: Path = DATA / "sft-demo.jsonl",
    run_id: str = "sft",
    max_steps: int = 50,
    batch_size: int = 4,
    lr: float = 5e-5,
    compile: bool = False,
    resume: bool = False,
    source_which: Which = "latest",
    lora: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 16,
    lora_dropout: float = 0,
) -> None:
    adapter = (
        LoRAConfig(rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
        if lora
        else None
    )
    sft(
        SFTConfig(
            source=source,
            source_which=source_which,
            dataset=dataset,
            run_id=run_id,
            max_steps=max_steps,
            batch_size=batch_size,
            lr=lr,
            compile=compile,
            resume=resume,
            lora=adapter,
        )
    )


@lora.command("merge")
def merge_command(
    adapter_run: Annotated[str, typer.Option()], run_id: Annotated[str, typer.Option()]
) -> None:
    typer.echo(merge_adapter_run(adapter_run, run_id))


@train.command("dpo")
def dpo_command(
    source: str = "sft",
    source_which: Which = "latest",
    reference: str | None = None,
    reference_which: Which | None = None,
    dataset: Path = DATA / "dpo-demo.jsonl",
    run_id: str = "dpo",
    beta: float = 0.1,
    max_steps: int = 50,
    batch_size: int = 4,
    lr: float = 5e-6,
    compile: bool = False,
    resume: bool = False,
) -> None:
    dpo(DPOConfig(**locals()))


@train.command("grpo")
def grpo_command(
    source: str = "sft",
    source_which: Which = "latest",
    reference: str | None = None,
    reference_which: Which | None = None,
    dataset: Path = DATA / "grpo-demo.jsonl",
    run_id: str = "grpo",
    group_size: int = 4,
    max_new_tokens: int = 32,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    policy_updates: int = 2,
    max_steps: int = 50,
    batch_size: int = 4,
    lr: float = 5e-6,
    compile: bool = False,
    resume: bool = False,
) -> None:
    grpo(GRPOConfig(**locals()))


@train.command("hf-sft")
def hf_sft_command(
    model: Annotated[Path, typer.Option()],
    dataset: Path = DATA / "sft-demo.jsonl",
    run_id: str = "hf-sft",
    max_steps: int = 50,
    batch_size: int = 4,
    lr: float = 5e-5,
    lora_rank: int = 8,
    lora_alpha: float = 16,
    lora_dropout: float = 0,
    max_length: int = 512,
) -> None:
    cfg = HFSFTConfig(
        model=model,
        dataset=dataset,
        run_id=run_id,
        max_steps=max_steps,
        batch_size=batch_size,
        lr=lr,
        rank=lora_rank,
        alpha=lora_alpha,
        dropout=lora_dropout,
        max_length=max_length,
    )
    try:
        hf_sft(cfg)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command("hf-generate")
def hf_complete(prompt: str, run_id: str = "hf-sft", max_tokens: int = 128) -> None:
    cfg = HFGenerateConfig(run_id=run_id, max_tokens=max_tokens)
    try:
        for part in hf_generate(prompt, cfg):
            typer.echo(part["text"], nl=False)
        typer.echo()
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command("eval")
def evaluate(
    run_id: str | None = None,
    which: str | None = None,
    export_name: str | None = None,
    val_batches: int = 4,
) -> None:
    try:
        if export_name is not None:
            if run_id is not None or which is not None:
                raise ValueError(
                    "--export-name cannot be combined with --run-id or --which"
                )
            cfg = EvalExport(export_name=export_name, val_batches=val_batches)
        else:
            cfg = EvalCheckpoint(
                run_id="pretrain" if run_id is None else run_id,
                which="latest" if which is None else which,
                val_batches=val_batches,
            )
        typer.echo(json.dumps(evaluate_model(cfg), ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


def _suite_target(value: str) -> dict:
    kind, _, name = value.partition(":")
    if kind == "checkpoint":
        run_id, slash, which = name.partition("/")
        return {"kind": kind, "run_id": run_id, "which": which if slash else "latest"}
    if kind == "ollama":
        return {"kind": kind, "model": name}
    raise ValueError("expected checkpoint:RUN_ID[/WHICH] or ollama:MODEL")


@app.command("eval-suite")
def evaluate_suite(
    target: Annotated[
        list[str],
        typer.Option(
            help="Repeat for checkpoint:RUN_ID, checkpoint:RUN_ID/WHICH, or ollama:MODEL."
        ),
    ],
    preset: str | None = None,
    jsonl: Annotated[str | None, typer.Option(help="Case file relative to data/.")] = None,
    cases_json: str | None = None,
    max_tokens: int = 32,
    chat: bool = True,
    format: Literal["json", "markdown"] = "json",
) -> None:
    try:
        if sum(option is not None for option in (preset, jsonl, cases_json)) > 1:
            raise ValueError("choose at most one of --preset, --jsonl, and --cases-json")
        if jsonl is not None:
            source = {"kind": "jsonl", "path": jsonl}
        elif cases_json is not None:
            source = {"kind": "cases", "cases": strict_json(cases_json)}
        else:
            source = {
                "kind": "preset",
                "name": DEFAULT_PRESET if preset is None else preset,
            }
        request = EvalSuiteRequest.model_validate(
            {
                "targets": [_suite_target(value) for value in target],
                "source": source,
                "max_tokens": max_tokens,
                "chat": chat,
            }
        )
    except (ValueError, RecursionError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc

    try:
        response = run_eval_suite(request)
    except EvalSuiteInputError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    except (
        FileNotFoundError,
        ollama.OllamaUnavailableError,
        ollama.OllamaUpstreamError,
    ) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    except Exception as exc:
        typer.echo("Eval suite execution failed.", err=True)
        raise typer.Exit(1) from exc

    if format == "markdown":
        typer.echo(response.markdown)
    else:
        typer.echo(
            json.dumps(response.result.model_dump(), ensure_ascii=False, allow_nan=False)
        )


@app.command("generate")
def complete(
    prompt: str,
    run_id: str = "pretrain",
    max_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.95,
    repetition_penalty: float = 1,
) -> None:
    cfg = GenerateConfig(
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    tok = load_tokenizer()
    model = load_model(checkpoint(run_id), tok, device_name())
    for part in generate(model, tok, prompt_ids(tok, prompt), cfg):
        typer.echo(part["text"], nl=False)
    typer.echo()


@app.command()
def chat(run_id: str = "sft", max_tokens: int = 128) -> None:
    tok = load_tokenizer()
    model = load_model(checkpoint(run_id), tok, device_name())
    cfg = GenerateConfig(max_tokens=max_tokens)
    while True:
        question = typer.prompt("You")
        if question == "/exit":
            return
        for part in generate(model, tok, prompt_ids(tok, question, True), cfg):
            typer.echo(part["text"], nl=False)
        typer.echo()


@app.command()
def studio(port: int = 8765) -> None:
    uvicorn.run("small_llm.server:app", host="127.0.0.1", port=port)


@app.command("export")
def export_command(
    run_id: Annotated[str, typer.Option()],
    format: Annotated[ExportFormat, typer.Option()],
    precision: Annotated[ExportPrecision, typer.Option()],
    export_name: Annotated[str, typer.Option()],
    which: Which = "latest",
) -> None:
    try:
        cfg = ExportConfig(**locals())
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        typer.echo(json.dumps(export_model(cfg)))
    except (ValueError, RuntimeError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command("benchmark-export")
def benchmark_export_command(
    export_name: Annotated[str, typer.Option()],
    prompt: Annotated[str, typer.Option()],
    max_tokens: int = 32,
    chat: bool = False,
) -> None:
    try:
        cfg = ExportBenchmarkConfig(**locals())
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    try:
        typer.echo(json.dumps(benchmark_export(cfg), ensure_ascii=False))
    except (ValueError, RuntimeError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
