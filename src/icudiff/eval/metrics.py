"""Test metrics and seed-aware paired comparisons."""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score

from .bootstrap import paired_bootstrap


def reliability(labels, scores, bins):
    index = np.minimum((scores * bins).astype(int), bins - 1)
    counts = np.bincount(index, minlength=bins)
    prob = np.bincount(index, weights=scores, minlength=bins)
    deaths = np.bincount(index, weights=labels, minlength=bins)
    return counts, prob, deaths


def score_probabilities(labels, scores, bins):
    _, prob, deaths = reliability(labels, scores, bins)
    return {"auprc": average_precision_score(labels, scores), "auroc": roc_auc_score(labels, scores),
            "brier": brier_score_loss(labels, scores), "ece": np.abs(deaths - prob).sum() / len(labels)}


def summarize(rows, predictions, experiment):
    config = experiment["evaluation"]
    repetitions = config["bootstrap_repetitions"]
    seed = experiment["bootstrap_seed"]
    tail = (1 - config["confidence"]) / 2
    boot = paired_bootstrap(rows, predictions, repetitions, seed)
    labels = rows["label"].to_numpy()
    idx = {key: j for j, key in enumerate(predictions)}
    scores = np.array([average_precision_score(labels, p) for p in predictions.values()])
    groups = defaultdict(list)
    for method, generator_seed in predictions:
        groups[method].append(generator_seed)
    rng = np.random.default_rng(seed)
    seed_draws = {}

    def interval(values):
        count = values.shape[1]
        if count not in seed_draws:
            seed_draws[count] = rng.integers(count, size=(repetitions, count))
        return np.quantile(values[np.arange(repetitions)[:, None], seed_draws[count]].mean(axis=1),
                           [tail, 1 - tail])

    summary, paired = [], []
    for method, seeds in groups.items():
        selected = [idx[method, s] for s in seeds]
        lo, hi = interval(boot[:, selected])
        summary.append(dict(method=method, n_seeds=len(seeds), auprc=scores[selected].mean(), low=lo, high=hi))
    primary = "icudiff"
    for baseline, seeds in groups.items():
        if baseline == primary or primary not in groups:
            continue
        pair_seeds = sorted(groups[primary] if baseline == "real_only" else set(groups[primary]).intersection(seeds))
        if not pair_seeds:
            continue
        first = [idx[primary, s] for s in pair_seeds]
        second = [idx[baseline, seeds[0] if baseline == "real_only" else s] for s in pair_seeds]
        lo, hi = interval(boot[:, first] - boot[:, second])
        paired.append(dict(method=primary, comparator=baseline, paired_seeds=len(pair_seeds),
                           delta=(scores[first] - scores[second]).mean(), low=lo, high=hi))
    return pd.DataFrame(summary), pd.DataFrame(paired)


def mean_precision_recall(labels, scores):
    endpoints, heights = [], []
    for score in scores:
        precision, recall, _ = precision_recall_curve(labels, score)
        jump = np.diff(recall) < 0
        endpoints.append(recall[:-1][jump][::-1])
        heights.append(precision[:-1][jump][::-1])
    edges = np.unique(np.concatenate(([0.0], *endpoints)))
    mid = (edges[1:] + edges[:-1]) / 2
    precision = np.mean([height[np.searchsorted(ends, mid)]
                         for ends, height in zip(endpoints, heights)], axis=0)
    return edges, np.r_[precision, precision[-1]]
