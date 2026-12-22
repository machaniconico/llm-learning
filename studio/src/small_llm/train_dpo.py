from threading import Event

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import DPOConfig
from .data import Batch, dpo_pairs, split_rows
from .model import device_name
from .train_pretrain import backward, fit, preference_models, update


def token_logps(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits = model(x)
    return -F.cross_entropy(
        logits.float().transpose(1, 2), y, reduction="none", ignore_index=-100
    )


def dpo_loss(policy: Tensor, reference: Tensor, beta: float) -> tuple[Tensor, dict]:
    chosen, rejected = (beta * (policy.float() - reference.detach().float())).unbind(-1)
    margin = chosen - rejected
    return -F.logsigmoid(margin).mean(), {
        "reward_chosen": chosen.detach().mean().item(),
        "reward_rejected": rejected.detach().mean().item(),
        "margin": margin.detach().mean().item(),
        "accuracy": (margin > 0).float().mean().item(),
    }


def dpo(cfg: DPOConfig, stop: Event | None = None, device: str | None = None) -> None:
    device = device or device_name()
    tok, policy, reference = preference_models(cfg, device)
    train, val = split_rows(dpo_pairs(cfg.dataset, tok, policy.config.context_len))

    def objective(network: nn.Module, rows: list[tuple[Batch, Batch]]):
        x, y = (
            torch.stack(t).to(device)
            for t in zip(*(pair for row in rows for pair in row))
        )

        def scores(model):
            return token_logps(model, x, y).sum(-1).view(-1, 2)

        return dpo_loss(scores(network), scores(reference), cfg.beta)

    def step(network, optimizer):
        optimizer.zero_grad(set_to_none=True)
        totals = {}
        for _ in range(cfg.grad_accum):
            rows = [
                train[i] for i in torch.randint(len(train), (cfg.batch_size,)).tolist()
            ]
            loss, metrics = objective(network, rows)
            backward(loss, cfg.grad_accum)
            for key, value in dict(metrics, loss=loss.item()).items():
                totals[key] = totals.get(key, 0) + value / cfg.grad_accum
        update(network, optimizer, cfg.grad_clip)
        return totals, 2 * cfg.batch_size * cfg.grad_accum * policy.config.context_len

    def evaluate(network):
        return sum(
            objective(network, batch)[0].item() * len(batch)
            for i in range(0, len(val), cfg.batch_size)
            if (batch := val[i : i + cfg.batch_size])
        ) / len(val)

    fit(
        cfg,
        policy,
        tok,
        stop=stop,
        device=device,
        train_step=step,
        evaluate_step=evaluate,
    )
