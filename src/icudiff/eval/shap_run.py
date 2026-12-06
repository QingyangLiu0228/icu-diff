"""TreeSHAP for the frozen real-only and augmented classifiers."""

import numpy as np
import pandas as pd


def explain(rows, models, output, seed, n_rows, cohort, method):
    import shap
    from matplotlib import pyplot as plt

    data = rows.sample(n=min(n_rows, len(rows)), random_state=seed)
    parts = [shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")(
        data, check_additivity=True
    ) for model in models]
    values = np.mean([part.values for part in parts], axis=0)
    explanation = shap.Explanation(values, base_values=np.mean([p.base_values for p in parts], axis=0),
                                   data=data.to_numpy(), feature_names=list(data))
    _, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    shap.plots.beeswarm(explanation, max_display=10, group_remaining_features=False,
                        ax=axis, show=False, plot_size=None)
    axis.set_title(f"{cohort} · {method}")
    axis.figure.savefig(output, dpi=160)
    plt.close(axis.figure)
    frame = pd.DataFrame({"feature": list(data), "mean_abs_shap": abs(values).mean(axis=0)})
    return frame.sort_values("mean_abs_shap", ascending=False).assign(cohort=cohort, method=method)
