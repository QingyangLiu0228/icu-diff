"""Mixed-type nearest-neighbor oversampling."""

import numpy as np
from imblearn.over_sampling import SMOTENC


def generate(values, labels, count, seed, numeric_count, k_neighbors):
    positives = int(labels.sum())
    if positives < 2:
        raise ValueError("SMOTENC requires two or more real deaths")
    categories = list(range(numeric_count, values.shape[1]))
    augmented, targets = SMOTENC(
        categorical_features=categories, sampling_strategy={1: positives + count},
        k_neighbors=min(k_neighbors, positives - 1), random_state=seed,
    ).fit_resample(values, labels)
    samples = augmented[len(labels):]
    if not (targets[len(labels):] == 1).all() or not np.isin(samples[:, categories], [-1, 1]).all():
        raise RuntimeError("SMOTENC changed labels or categorical support")
    return samples
