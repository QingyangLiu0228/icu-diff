"""Correlation and two-sample classification diagnostics."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def correlation_difference(real, synthetic, features):
    return (real[list(features)].corr() - synthetic[list(features)].corr()).abs()


def c2st(real, synthetic, features, seed, threads, config):
    real = real[list(features)]
    synthetic = synthetic[list(features)].sample(n=len(real), random_state=seed)
    table = pd.concat([real, synthetic], ignore_index=True)
    labels = np.r_[np.zeros(len(real)), np.ones(len(synthetic))]
    train, test = train_test_split(np.arange(len(table)), test_size=config["test_fraction"], stratify=labels, random_state=seed)
    model = XGBClassifier(
        **{key: config[key] for key in ("n_estimators", "max_depth", "learning_rate")},
        n_jobs=threads, tree_method="hist", random_state=seed,
    ).fit(table.iloc[train], labels[train])
    return roc_auc_score(labels[test], model.predict_proba(table.iloc[test])[:, 1])


def tail_profile(reference, synthetic, features):
    rows = []
    for field in features:
        real = reference[field].dropna()
        fake = synthetic[field].dropna()
        cutoff = real.quantile(.95)
        rows.append(dict(feature=field, real_n=len(real), synthetic_n=len(fake),
                         real_q05=real.quantile(.05), synthetic_q05=fake.quantile(.05),
                         real_q95=cutoff, synthetic_q95=fake.quantile(.95),
                         real_above_real_q95=(real > cutoff).mean(),
                         synthetic_above_real_q95=(fake > cutoff).mean()))
    return rows
