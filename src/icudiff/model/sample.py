"""Ancestral sampling with classifier-free guidance."""

import numpy as np
import torch

from .denoiser import NULL_LABEL


@torch.inference_mode()
def sample(schedule, model, labels, dimension, binary_count, seed, guidance, batch_size, normalized_clip):
    model.eval()
    device = schedule.signal.device
    random = torch.Generator(device=device).manual_seed(seed)
    outputs = []
    # Bound predicted x0 to the fitted Normal quantile range and analog
    # bit support before computing the DDPM posterior mean.
    continuous = dimension - binary_count
    lower = torch.tensor([-normalized_clip] * continuous + [-1.0] * binary_count, device=device)
    upper = -lower
    for batch in torch.as_tensor(labels, dtype=torch.long, device=device).split(batch_size):
        if guidance and batch.eq(NULL_LABEL).any():
            raise ValueError("Guidance requires conditional labels")
        noisy = torch.randn((len(batch), dimension), device=device, generator=random)
        time = torch.empty_like(batch)
        null = torch.full_like(batch, NULL_LABEL)
        condition = torch.cat([batch, null]) if guidance else batch
        for step in reversed(range(schedule.steps)):
            time.fill_(step)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                if guidance:
                    both = model(torch.cat([noisy, noisy]), time.repeat(2), condition).float()
                    conditional, unconditioned = both.chunk(2)
                    epsilon = conditional + guidance * (conditional - unconditioned)
                else:
                    epsilon = model(noisy, time, batch).float()
            clean = ((noisy - schedule.noise[step] * epsilon) / schedule.signal[step]).clamp(lower, upper)
            noisy = schedule.coef_clean[step] * clean + schedule.coef_noisy[step] * noisy
            if step:
                noisy.add_(torch.randn(noisy.shape, device=device, generator=random) * schedule.std[step])
        if not torch.isfinite(noisy).all():
            raise RuntimeError("Non-finite output in ancestral sampling")
        outputs.append(noisy.cpu().numpy())
    return np.concatenate(outputs, axis=0)
