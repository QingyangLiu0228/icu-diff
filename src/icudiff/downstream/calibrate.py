"""Validation-only probability calibration."""

import numpy as np
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def calibrators(labels, score, original_rate, augmented_rate, platt_c):
    score = np.asarray(score, dtype=np.float64)
    train_logits = logit(np.clip(score, 1e-12, 1 - 1e-12))
    platt = LogisticRegression(C=platt_c).fit(train_logits[:, None], labels)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(score, labels)
    offset = logit(original_rate) - logit(augmented_rate)

    def apply(test_score):
        test_score = np.asarray(test_score, dtype=np.float64)
        test_logits = logit(np.clip(test_score, 1e-12, 1 - 1e-12))
        return {
            "raw": test_score,
            "prior_shift": expit(test_logits + offset),
            "platt": platt.predict_proba(test_logits[:, None])[:, 1],
            "isotonic": isotonic.predict(test_score),
        }

    return apply
