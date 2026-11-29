import torch
from torch import nn, Tensor
from einops import rearrange, einsum
from jaxtyping import Float, Int, Bool
from collections.abc import Callable, Iterable
from typing import Optional
import math


def cross_entropy(logits: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]) -> Float[
    Tensor, ""]:
    logits = logits - logits.amax(dim=-1, keepdim=True)
    return torch.mean(
        torch.log(torch.sum(torch.exp(logits), dim=-1)) - logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1))


class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]  # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]  # Get state associated with p.
                t = state.get("t", 0)  # Get iteration number from the state, or 0.
                grad = p.grad.data  # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad  # Update weight tensor in-place.
                state["t"] = t + 1  # Increment iteration number.
        return loss


class AdamW(torch.optim.Optimizer):
    def __init__(self, params,
                 lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8):
        defaults = {"lr": lr, "weight_decay": weight_decay, "betas": tuple(betas), "eps": eps}
        super().__init__(params, defaults)

    def set_lr(self, lr):
        for group in self.param_groups:
            group["lr"] = lr

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr, weight_decay, (beta1, beta2), eps = group["lr"], group["weight_decay"], group["betas"], group[
                "eps"]  # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]  # Get state associated with p.
                t = state.get("t", 1)  # Get iteration number from the state, or 0.
                m = state.get("m")
                v = state.get("v")
                if m is None:
                    m = torch.zeros_like(p.data)
                if v is None:
                    v = torch.zeros_like(p.data)
                grad = p.grad.data  # Get the gradient of loss with respect to p.
                lr_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                p.data *= (1 - lr * weight_decay)
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad ** 2
                p.data -= lr_t * m / (v.sqrt() + eps)  # Update weight tensor in-place.
                state["t"] = t + 1  # Increment iteration number.
                state["m"] = m
                state["v"] = v
        return loss


def get_lr_cosine_schedule(it: int, max_learning_rate: float, min_learning_rate: float, warmup_iters: int,
                           cosine_cycle_iters: int):
    if it < warmup_iters:
        return it / warmup_iters * max_learning_rate
    elif it <= cosine_cycle_iters:
        return min_learning_rate + 0.5 * (
                1 + math.cos((it - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi)) * (
                max_learning_rate - min_learning_rate)
    return min_learning_rate


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    eps = 1e-6
    parameters = list(parameters)
    norm = math.sqrt(sum(map(lambda param: 0 if param.grad is None else (param.grad ** 2).sum(), parameters)))
    scale = 1 if norm < max_l2_norm else max_l2_norm / (norm + eps)
    for param in parameters:
        if param.grad is not None:
            param.grad *= scale
    return norm
