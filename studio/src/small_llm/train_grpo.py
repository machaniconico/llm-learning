import unicodedata
from threading import Event

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from .config import GenerateConfig, GRPOConfig
from .data import Problem, grpo_problems, split_rows
from .generate import generate_ids
from .model import device_name
from .tokenizer import PAD
from .train_dpo import token_logps
from .train_pretrain import backward, fit, preference_models, update


def reward(text: str, answer: str) -> float:
    return float(
        unicodedata.normalize("NFKC", text).strip()
        == unicodedata.normalize("NFKC", answer).strip()
    )


def advantages(rewards: Tensor) -> Tensor:
    rewards = rewards.float()
    std = rewards.std(dim=-1, correction=0, keepdim=True)
    return (rewards - rewards.mean(-1, keepdim=True)) / std.masked_fill(std == 0, 1)


def grpo_loss(
    current: Tensor,
    old: Tensor,
    reference: Tensor,
    advantage: Tensor,
    mask: Tensor,
    clip_eps: float,
    kl_beta: float,
) -> tuple[Tensor, dict]:
    # Average over completion tokens first so each candidate has equal weight.
    def mean(value):
        return ((value * mask).sum(-1) / mask.sum(-1)).mean()

    current = current.float()
    ratio = (current - old.detach().float()).exp()
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    delta = reference.detach().float() - current
    kl = torch.expm1(delta) - delta
    adv = advantage.detach().reshape(-1, 1)
    objective = torch.minimum(ratio * adv, clipped * adv)
    loss = mean(kl_beta * kl - objective)
    return loss, {
        "kl": mean(kl.detach()).item(),
        "clip_fraction": mean((ratio != clipped).float()).item(),
    }


def grpo(cfg: GRPOConfig, stop: Event | None = None, device: str | None = None) -> None:
    device = device or device_name()
    tok, policy, reference = preference_models(cfg, device)
    train, val = split_rows(
        grpo_problems(cfg.dataset, tok, policy.config.context_len, cfg.max_new_tokens)
    )
    sampling = GenerateConfig(
        max_tokens=cfg.max_new_tokens, temperature=1, top_k=0, top_p=1
    )

    def rollout(problem: Problem):
        prompt, answer = problem
        for _ in range(cfg.group_size):
            ids = [t for t, _ in generate_ids(policy, prompt, sampling)]
            yield ids, reward(tok.decode(ids), answer)

    @torch.no_grad()
    def collect(network):
        xs, ys, scores = [], [], []
        for i in torch.randint(len(train), (cfg.batch_size,)).tolist():
            prompt, _ = train[i]
            for ids, score in rollout(train[i]):
                xs.append(torch.tensor(prompt + ids[:-1]))
                ys.append(torch.tensor([-100] * (len(prompt) - 1) + ids))
                scores.append(score)
        x = pad_sequence(xs, batch_first=True, padding_value=PAD).to(device)
        y = pad_sequence(ys, batch_first=True, padding_value=-100).to(device)
        rewards = torch.tensor(scores, device=device).view(-1, cfg.group_size)
        return x, y, token_logps(network, x, y), token_logps(reference, x, y), rewards

    def step(network, optimizer):
        batches = [collect(network) for _ in range(cfg.grad_accum)]
        rewards = torch.cat([b[-1] for b in batches])
        std = rewards.std(-1, correction=0)
        row = {
            "reward": rewards.mean().item(),
            "reward_std": std.mean().item(),
            "zero_advantage_fraction": (std == 0).float().mean().item(),
            "optimizer_steps": 0,
        }
        active = cfg.kl_beta > 0 or bool(std.any())
        tokens = 0
        for _ in range(cfg.policy_updates):
            optimizer.zero_grad(set_to_none=True)
            for x, y, old, ref, r in batches:
                with torch.set_grad_enabled(active):
                    loss, metrics = grpo_loss(
                        token_logps(network, x, y),
                        old,
                        ref,
                        advantages(r),
                        y != -100,
                        cfg.clip_eps,
                        cfg.kl_beta,
                    )
                if active:
                    backward(loss, cfg.grad_accum)
                tokens += x.numel()
                for key, value in dict(metrics, loss=loss.item()).items():
                    row[key] = row.get(key, 0) + value / (
                        cfg.grad_accum * cfg.policy_updates
                    )
            if active:
                update(network, optimizer, cfg.grad_clip)
                row["optimizer_steps"] += 1
        return row, tokens

    def evaluate(network):
        return sum(score for problem in val for _, score in rollout(problem)) / (
            len(val) * cfg.group_size
        )

    fit(
        cfg,
        policy,
        tok,
        stop=stop,
        device=device,
        train_step=step,
        evaluate_step=evaluate,
    )
