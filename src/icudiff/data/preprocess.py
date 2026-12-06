"""MIMIC-fitted clinical preprocessing and inverse transforms."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer


class TableTransform:
    def __init__(self, training, spec, seed, max_quantiles):
        self.spec = spec
        self.sex_mode = int(training["sex"].mode().iloc[0])
        clean = self.to_representation(self.clean(training))
        numeric = clean[list(self.spec.continuous)]
        self.medians = numeric.median()
        if self.medians.isna().any():
            raise ValueError(f"Missing train observations for {list(self.medians[self.medians.isna()].index)}")
        self.quantile = QuantileTransformer(
            n_quantiles=min(max_quantiles, len(training)), output_distribution="normal", subsample=None,
            random_state=seed,
        ).fit(numeric.fillna(self.medians).to_numpy(dtype=np.float64))

    def clean(self, rows):
        result = rows[list(self.spec.features)].copy()
        result["sex"] = result["sex"].fillna(self.sex_mode)
        for field in self.spec.continuous:
            lower, upper = self.spec.limits[field.split("_", 1)[0]]
            result[field] = result[field].clip(lower, upper)
        return result

    def to_representation(self, clean):
        return clean

    def from_representation(self, encoded):
        return encoded

    def encode(self, rows, dtype=np.float32):
        clean = self.to_representation(self.clean(rows))
        continuous = self.quantile.transform(clean[list(self.spec.continuous)].fillna(self.medians).to_numpy(dtype=np.float64))
        binary = 2 * clean[list(self.spec.binary)].to_numpy(dtype=np.float32) - 1
        return np.column_stack([continuous, binary]).astype(dtype)

    def decode(self, values):
        width = len(self.spec.continuous)
        result = pd.DataFrame(self.quantile.inverse_transform(values[:, :width]), columns=self.spec.continuous)
        result[list(self.spec.binary)] = (values[:, width:] >= 0).astype(np.int8)
        return self.restore_clinical(self.from_representation(result))

    def restore_clinical(self, rows):
        result = self.clean(rows)
        for name, stats in self.spec.summaries.items():
            result.loc[result[f"{name}_missing"].eq(1), [f"{name}_{stat}" for stat in stats]] = np.nan
        return result
