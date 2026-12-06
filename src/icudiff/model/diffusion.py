"""Train the DDPM using EMA checkpoint callbacks."""

from copy import deepcopy
from time import perf_counter

import numpy as np
import torch

from .denoiser import Denoiser, NULL_LABEL
from ..utils.seed import set_seed


def make_denoiser(dimension, config):
    return Denoiser(dimension, **{key: config[key] for key in ("width", "conditioning", "depth", "dropout")})


def train(values, labels, *, schedule, seed, config, on_checkpoint, deterministic):
    steps = config["steps"]
    batch_size = config["batch_size"]
    conditional = config["conditional"]
    device = schedule.signal.device
    set_seed(seed, deterministic)
    model = make_denoiser(values.shape[1], config).to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    source = [p.detach() for p in model.parameters()]
    target = list(ema.parameters())
    values = torch.as_tensor(values, device=device)
    labels = torch.as_tensor(labels, device=device, dtype=torch.long)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"], fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    started = perf_counter()
    loss_sum = torch.zeros((), device=device)
    loss_count = 0
    history = []
    for step in range(1, steps + 1):
        batch = torch.randint(len(values), (batch_size,), device=device)
        clean = values[batch]
        time = torch.randint(schedule.steps, (batch_size,), device=device)
        noise = torch.randn_like(clean)
        drop = torch.rand(batch_size, device=device) < config["p_uncond"]
        condition = torch.where(drop, NULL_LABEL, labels[batch]) if conditional else torch.full_like(time, NULL_LABEL)
        noisy = schedule.signal[time, None] * clean + schedule.noise[time, None] * noise
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            estimate = model(noisy, time, condition)
            loss = (estimate.float() - noise).square().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        torch._foreach_lerp_(target, source, round(1 - config["ema"], 12))
        loss_sum.add_(loss.detach())
        loss_count += 1
        if step == 1 or step % config["log_every"] == 0 or step == steps:
            value = float(loss_sum / loss_count)
            if not np.isfinite(value):
                raise RuntimeError(f"Non-finite training loss at update {step}")
            history.append({"step": step, "loss": value, "elapsed_s": perf_counter() - started})
            print(f"step {step}/{steps}, mean noise MSE {value:.5f}", flush=True)
            loss_sum.zero_()
            loss_count = 0
        if step % config["checkpoint_every"] == 0 or step == steps:
            on_checkpoint(step, ema, history, perf_counter() - started)
    return sum(p.numel() for p in model.parameters())
