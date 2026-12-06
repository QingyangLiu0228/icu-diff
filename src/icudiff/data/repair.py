"""Encode ordered ICU summaries for the reparameterized diffusion sensitivity."""

import numpy as np
from scipy.special import expit, logit

from .preprocess import TableTransform

EPS = 1e-6


def repair_summaries(rows, spec):
    result = rows.copy()
    for name, stats in spec.summaries.items():
        low, high = f"{name}_min", f"{name}_max"
        result[low], result[high] = np.minimum(rows[low], rows[high]), np.maximum(rows[low], rows[high])
        for stat in stats:
            if stat in ("mean", "last"):
                field = f"{name}_{stat}"
                result[field] = result[field].clip(lower=result[low], upper=result[high])
    return result


class OrderedTableTransform(TableTransform):
    def to_representation(self, clean):
        encoded = clean.copy()
        for name, stats in self.spec.summaries.items():
            low, high = f"{name}_min", f"{name}_max"
            width = (clean[high] - clean[low]).clip(lower=0)
            encoded[high] = np.log(width + EPS)
            for stat in stats:
                if stat in ("mean", "last"):
                    field = f"{name}_{stat}"
                    fraction = ((clean[field] - clean[low]) / width.where(width > 0)).clip(0, 1)
                    fraction = fraction.mask(width.eq(0), 0.5)
                    encoded[field] = logit(EPS + (1 - 2 * EPS) * fraction)
        return encoded

    def from_representation(self, encoded):
        decoded = encoded.copy()
        for name, stats in self.spec.summaries.items():
            low, high = f"{name}_min", f"{name}_max"
            width = (np.exp(encoded[high]) - EPS).clip(lower=0)
            decoded[high] = encoded[low] + width
            for stat in stats:
                if stat in ("mean", "last"):
                    field = f"{name}_{stat}"
                    fraction = ((expit(encoded[field]) - EPS) / (1 - 2 * EPS)).clip(0, 1)
                    decoded[field] = (encoded[low] + width * fraction).clip(
                        lower=decoded[low], upper=decoded[high]
                    )
        return decoded
