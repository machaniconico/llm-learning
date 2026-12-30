from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

DATA = Path("data")
RUNS = Path("runs")
Preset = Literal["nano", "micro", "small", "medium"]
RunID = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class KitPrepareConfig(Settings):
    force: bool = Field(default=False, strict=True)


class DataPrepareConfig(Settings):
    name: Literal[
        "tinystories-en",
        "wiki-ja",
        "bilingual-mix",
        "sft-demo",
        "dpo-demo",
        "grpo-demo",
    ] = "tinystories-en"
    max_docs: int = Field(default=5000, ge=1, le=200000)
    max_bytes: int = Field(default=50_000_000, ge=1024, le=500_000_000)


class TokenizerTrainConfig(Settings):
    vocab_size: int = Field(default=8192, ge=262, le=65536)


class ModelConfig(Settings):
    vocab_size: PositiveInt = 8192
    d_model: PositiveInt = 384
    n_layers: PositiveInt = 6
    n_heads: PositiveInt = 6
    n_kv_heads: PositiveInt = 2
    context_len: PositiveInt = 512
    rope_theta: float = Field(default=10000, gt=0)
    tie_weights: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @model_validator(mode="after")
    def dimensions(self) -> Self:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.head_dim % 2:
            raise ValueError("head_dim must be even")
        return self


PRESETS = {
    "nano": ModelConfig(),
    "micro": ModelConfig(d_model=512, n_layers=8, n_heads=8, context_len=1024),
    "small": ModelConfig(
        d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, context_len=1024
    ),
    "medium": ModelConfig(
        d_model=1024, n_layers=24, n_heads=16, n_kv_heads=4, context_len=2048
    ),
}


def preset_config(name: Preset, vocab_size: int) -> ModelConfig:
    return PRESETS[name].model_copy(update={"vocab_size": vocab_size})


class TrainingSettings(Settings):
    batch_size: PositiveInt = 4
    max_steps: PositiveInt = 300
    warmup: int = Field(default=10, ge=0)
    lr: float = Field(default=3e-4, gt=0)
    grad_accum: PositiveInt = 1
    grad_clip: float = Field(default=1, gt=0)
    eval_interval: PositiveInt = 50
    seed: int = 42
    compile: bool = False
    resume: bool = False


class TrainConfig(TrainingSettings):
    run_id: RunID = "pretrain"
    preset: Preset = "nano"


class LoRAConfig(Settings):
    rank: PositiveInt = 8
    alpha: float = Field(default=16, gt=0)
    dropout: float = Field(default=0, ge=0, lt=1)
    targets: tuple[Literal["attn.qkv", "attn.out"], ...] = ("attn.qkv", "attn.out")

    @model_validator(mode="after")
    def unique_targets(self) -> Self:
        if not self.targets or len(set(self.targets)) != len(self.targets):
            raise ValueError("expected distinct LoRA targets")
        return self


Which = Literal["latest", "best"]


class EvalSettings(Settings):
    val_batches: int = Field(default=4, ge=1, le=32, strict=True)


class EvalCheckpoint(EvalSettings):
    run_id: RunID
    which: Which = "latest"


class EvalExport(EvalSettings):
    export_name: RunID


EvalConfig = EvalCheckpoint | EvalExport


class SFTConfig(TrainingSettings):
    lora: LoRAConfig | None = None
    source_which: Which = "latest"
    preset: Preset | None = None
    run_id: RunID = "sft"
    source: RunID = "pretrain"
    dataset: Path = DATA / "sft-demo.jsonl"
    max_steps: PositiveInt = 50
    lr: float = Field(default=5e-5, gt=0)


class GenerateConfig(Settings):
    max_tokens: int = Field(default=128, ge=0)
    temperature: float = Field(default=0.8, ge=1e-4)
    top_k: int = Field(default=40, ge=0)
    top_p: float = Field(default=0.95, gt=0, le=1)
    repetition_penalty: float = Field(default=1, ge=1e-4)


class ChatMessage(Settings):
    role: Literal["user", "assistant"]
    content: str


class ChatInput(Settings):
    prompt: str
    messages: list[ChatMessage] | None = Field(
        default=None, min_length=1, max_length=64
    )
    chat: bool = False

    @model_validator(mode="before")
    @classmethod
    def allow_messages_only(cls, data):
        if isinstance(data, dict) and data.get("messages") is not None:
            return {"prompt": "", **data}
        return data

    @model_validator(mode="after")
    def check_messages(self) -> Self:
        if self.messages is None:
            return self
        if not self.chat:
            raise ValueError("messages require chat mode")
        for index, msg in enumerate(self.messages):
            if msg.role != ("assistant" if index % 2 else "user"):
                raise ValueError("messages must alternate starting with user")
            msg.content.encode("utf-8")
            if not msg.content.strip():
                raise ValueError("messages must have nonempty content")
        if self.messages[-1].role != "user":
            raise ValueError("messages must end with a user message")
        return self


class ExportGenerateConfig(ChatInput, GenerateConfig):
    export_name: RunID
    side: Literal["exported", "fp32"] = "exported"
    chat: bool = Field(default=False, strict=True)
    max_tokens: int = Field(default=128, ge=0, le=1024, strict=True)

    @model_validator(mode="after")
    def check_prompt(self) -> Self:
        if self.messages is None and self.chat and not self.prompt.strip():
            raise ValueError("chat requires a nonempty prompt")
        return self


class PreferenceConfig(TrainingSettings):
    source: RunID = "sft"
    source_which: Which = "latest"
    reference: RunID | None = None
    reference_which: Which | None = None
    lr: float = Field(default=5e-6, gt=0)
    max_steps: PositiveInt = 50


class DPOConfig(PreferenceConfig):
    run_id: RunID = "dpo"
    dataset: Path = DATA / "dpo-demo.jsonl"
    beta: float = Field(default=0.1, gt=0)


class GRPOConfig(PreferenceConfig):
    run_id: RunID = "grpo"
    dataset: Path = DATA / "grpo-demo.jsonl"
    group_size: int = Field(default=4, ge=2, le=8)
    max_new_tokens: int = Field(default=32, ge=1, le=128)
    clip_eps: float = Field(default=0.2, gt=0, lt=1)
    kl_beta: float = Field(default=0.04, ge=0)
    policy_updates: PositiveInt = 2


class HFSFTConfig(TrainingSettings):
    model: Path
    run_id: RunID = "hf-sft"
    dataset: Path = DATA / "sft-demo.jsonl"
    max_steps: PositiveInt = 50
    lr: float = Field(default=5e-5, gt=0)
    rank: PositiveInt = 8
    alpha: float = Field(default=16, gt=0)
    dropout: float = Field(default=0, ge=0, lt=1)
    targets: tuple[str, ...] = ("q_proj", "v_proj")
    max_length: PositiveInt = 512
    resume: Literal[False] = False

    @model_validator(mode="after")
    def unique_targets(self) -> Self:
        if (
            not self.targets
            or any(not t.strip() for t in self.targets)
            or len(set(self.targets)) != len(self.targets)
        ):
            raise ValueError("expected distinct HF targets")
        return self


class HFGenerateConfig(GenerateConfig):
    run_id: RunID = "hf-sft"


EXPORTS = Path("exports")
ExportFormat = Literal["gguf", "hf", "checkpoint"]
ExportPrecision = Literal["f32", "f16", "bf16", "q8_0", "q4_0", "int8"]


class ExportConfig(Settings):
    run_id: RunID
    which: Which = "latest"
    export_name: RunID
    format: ExportFormat
    precision: ExportPrecision

    @model_validator(mode="after")
    def compatible(self) -> Self:
        supported = {
            "gguf": ("f32", "f16", "q8_0", "q4_0"),
            "hf": ("f32", "f16", "bf16"),
            "checkpoint": ("int8",),
        }
        if self.precision not in supported[self.format]:
            raise ValueError(
                f"unsupported precision for {self.format}: {self.precision}"
            )
        return self


class ExportBenchmarkConfig(Settings):
    export_name: RunID
    prompt: str = Field(pattern=r"\S")
    max_tokens: int = Field(default=32, strict=True, ge=1, le=128)
    chat: bool = Field(default=False, strict=True)
