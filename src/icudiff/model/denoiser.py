"""Conditional residual denoiser."""

from math import log

import torch
from torch import nn

NULL_LABEL = 2


class ResidualBlock(nn.Module):
    def __init__(self, width, conditioning, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.condition = nn.Linear(conditioning, width)
        self.layers = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, width),
        )

    def forward(self, rows, condition):
        return rows + self.layers(self.norm(rows) + self.condition(condition))


class Denoiser(nn.Module):
    def __init__(self, dimension, *, width, conditioning, depth, dropout):
        super().__init__()
        frequency = torch.exp(-log(10000) * torch.arange(conditioning // 2) / (conditioning // 2))
        self.register_buffer("frequency", frequency)
        self.time = nn.Sequential(nn.Linear(conditioning, conditioning), nn.SiLU(),
                                  nn.Linear(conditioning, conditioning))
        self.label = nn.Embedding(3, conditioning)
        self.input = nn.Linear(dimension, width)
        self.blocks = nn.ModuleList(ResidualBlock(width, conditioning, dropout) for _ in range(depth))
        self.output = nn.Linear(width, dimension)

    def forward(self, rows, time, labels):
        angle = time[:, None].float() * self.frequency
        condition = self.time(torch.cat([angle.sin(), angle.cos()], dim=1)) + self.label(labels)
        value = self.input(rows)
        for block in self.blocks:
            value = block(value, condition)
        return self.output(value)
