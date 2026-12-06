"""Gaussian forward and posterior schedule coefficients."""

from math import pi

import torch

class Schedule:
    def __init__(self, steps, name, device, params):
        if steps < 2:
            raise ValueError("T must be at least 2")
        self.steps = steps
        if name == "cosine":
            points = torch.linspace(0, 1, steps + 1, dtype=torch.float64, device=device)
            cumulative = ((points + params["cosine_offset"]) / (1 + params["cosine_offset"]) * pi / 2).cos().square()
            beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=params["max_beta"])
        elif name == "linear":
            scale = params["reference_steps"] / steps
            beta = torch.linspace(params["beta_start"] * scale, params["beta_end"] * scale,
                                  steps, dtype=torch.float64, device=device).clamp(max=params["max_beta"])
        else:
            raise ValueError(name)
        alpha_bar = (1 - beta).cumprod(dim=0)
        previous = torch.cat([alpha_bar.new_ones(1), alpha_bar[:-1]])
        self.signal = alpha_bar.sqrt().float()
        self.noise = (1 - alpha_bar).sqrt().float()
        self.coef_clean = (beta * previous.sqrt() / (1 - alpha_bar)).float()
        self.coef_noisy = ((1 - previous) * (1 - beta).sqrt() / (1 - alpha_bar)).float()
        self.std = (beta * (1 - previous) / (1 - alpha_bar)).sqrt().float()
