import numpy as np

from icudiff.data.repair import repair_summaries
from icudiff.downstream.calibrate import calibrators
from icudiff.eval.gates import gate
from icudiff.eval.metrics import mean_precision_recall
from sklearn.metrics import average_precision_score


def test_gate_rejects_invalid_or_changed_missingness(clinical, spec):
    assert gate(clinical, clinical, spec, .05)[0]["pass"]
    invalid = clinical.copy()
    invalid.loc[0, "age"] = 900
    assert not gate(clinical, invalid, spec, .05)[0]["pass"]
    invalid = clinical.copy()
    invalid.loc[:, "hr_missing"] = 1
    invalid.loc[:, [f"hr_{s}" for s in spec.summaries["hr"]]] = np.nan
    report = gate(clinical, invalid, spec, .05)[0]
    assert not report["pass"] and report["failed_missingness"] == ["hr"]


def test_order_repair_does_not_change_masks(clinical, spec):
    sample = clinical.copy()
    sample.loc[0, ["hr_min", "hr_max", "hr_mean", "hr_last"]] = [100, 40, 130, 30]
    assert gate(clinical, sample, spec, .05)[0]["inconsistent_summary_fraction"] > 0
    repaired = repair_summaries(sample, spec)
    assert repaired.loc[0, ["hr_min", "hr_max", "hr_mean", "hr_last"]].tolist() == [40, 100, 100, 40]
    assert gate(clinical, repaired, spec, .05)[0]["inconsistent_summary_fraction"] == 0
    assert repaired[list(spec.binary)].equals(sample[list(spec.binary)])
    assert repaired.isna().equals(sample.isna())


def test_precision_recall_area_with_tied_probabilities():
    y = np.array([0, 1, 0, 1, 1, 0])
    scores = [[.1,.7,.7,.9,.1,.0], [.2,.2,.1,.5,.8,.1]]
    recall, precision = mean_precision_recall(y, scores)
    np.testing.assert_allclose(np.dot(np.diff(recall), precision[:-1]),
                               np.mean([average_precision_score(y, p) for p in scores]))


def test_calibration_accepts_saturated_float32_scores():
    score = np.array([0.0, .1, .3, .7, .9, 1.0], dtype=np.float32)
    labels = np.array([0, 0, 1, 0, 1, 1])
    apply = calibrators(labels, score, .1, .33, 1000000.0)
    assert all(np.isfinite(values).all() for values in apply(score).values())
