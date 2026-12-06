"""Patient-clustered average-precision bootstrap."""

import numpy as np
import pandas as pd


def paired_bootstrap(rows, predictions, repetitions, seed):
    patient = pd.factorize(rows["subject_id"])[0]
    labels = rows["label"].to_numpy(dtype=int)
    if (patient < 0).any():
        raise ValueError("Bootstrap requires patient identifiers")
    groups = patient.max() + 1
    orders = []
    for scores in predictions.values():
        order = np.argsort(-scores, kind="stable")
        ordered = scores[order]
        ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered) - 1]
        orders.append((order, ends, labels[order]))
    rng = np.random.default_rng(seed)
    bootstrap = np.empty((repetitions, len(orders)))
    for repetition in range(repetitions):
        weights = np.bincount(rng.integers(groups, size=groups), minlength=groups)[patient]
        for index, (order, ends, positives) in enumerate(orders):
            count = weights[order]
            total = count.cumsum()[ends]
            tp = (count * positives).cumsum()[ends]
            precision = np.divide(tp, total, out=np.zeros(len(tp)), where=total > 0)
            bootstrap[repetition, index] = np.dot(np.diff(tp, prepend=0), precision) / max(tp[-1], 1)
    return bootstrap
