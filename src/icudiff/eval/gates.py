"""Round-trip and clinical quality gates."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance


def round_trip(transform, raw):
    clean = transform.clean(raw)
    decoded = transform.decode(transform.encode(raw, dtype=np.float64))
    rows = []
    for name in transform.spec.features:
        expected = clean[name].to_numpy(dtype=float)
        recovered = decoded[name].to_numpy(dtype=float)
        delta = np.abs(recovered - expected)
        original = raw[name].to_numpy(dtype=float)
        rows.append({
            "feature": name,
            "pass": bool(np.allclose(expected, recovered, atol=1e-8, rtol=1e-10, equal_nan=True)),
            "max_abs_error": float(np.nanmax(delta)) if np.isfinite(delta).any() else 0.0,
            "changed_by_fixed_cleaning": int(np.count_nonzero(~np.isclose(original, expected, equal_nan=True))),
            "reference_median": clean[name].median(),
            "recovered_median": decoded[name].median(),
        })
    return pd.DataFrame(rows)


def gate(real, synthetic, spec, missingness_tolerance):
    if not len(real) or not len(synthetic):
        raise ValueError("Quality gates require nonempty class-matched reference and generated samples")
    invalid = np.zeros(len(synthetic), dtype=bool)
    impossible_order = np.zeros(len(synthetic), dtype=bool)
    for name in spec.continuous:
        low, high = spec.limits[name.split("_", 1)[0]]
        values = synthetic[name].to_numpy(dtype=float)
        invalid |= (~np.isnan(values)) & ((values < low) | (values > high) | ~np.isfinite(values))
    invalid |= synthetic["age"].isna().to_numpy() | ~synthetic["sex"].isin([0, 1]).to_numpy()
    missing_rows = []
    for name in spec.summaries:
        missing = synthetic[f"{name}_missing"].eq(1)
        fields = [f"{name}_{stat}" for stat in spec.summaries[name]]
        invalid |= synthetic[fields].isna().ne(missing, axis=0).any(axis=1).to_numpy()
        real_rate = real[f"{name}_missing"].mean()
        synth_rate = missing.mean()
        missing_rows.append({
            "variable": name, "real_missing": real_rate, "synthetic_missing": synth_rate,
            "difference": synth_rate - real_rate, "pass": abs(synth_rate - real_rate) <= missingness_tolerance + 1e-12,
        })
        low = synthetic[f"{name}_min"]
        high = synthetic[f"{name}_max"]
        impossible_order |= (low > high).to_numpy()
        for stat in set(spec.summaries[name]) - {"min", "max"}:
            values = synthetic[f"{name}_{stat}"]
            impossible_order |= ((values < low) | (values > high)).to_numpy()
    invalid |= ~synthetic[list(spec.binary)].isin([0, 1]).all(axis=1).to_numpy()
    missing_table = pd.DataFrame(missing_rows)
    marginals = []
    for name in spec.continuous:
        x, z = real[name].dropna(), synthetic[name].dropna()
        marginals.append({
            "feature": name, "real_n": len(x), "synthetic_n": len(z),
            "real_median": x.median(), "synthetic_median": z.median(),
            "wasserstein": wasserstein_distance(x, z) if len(x) and len(z) else np.nan,
            "ks": ks_2samp(x, z).statistic if len(x) and len(z) else np.nan,
        })
    summary = {
        "pass": bool(not invalid.any() and missing_table["pass"].all()),
        "outside_limits_fraction": float(invalid.mean()),
        "inconsistent_summary_fraction": float(impossible_order.mean()),
        "max_missingness_error": float(missing_table["difference"].abs().max()),
        "failed_missingness": missing_table.loc[~missing_table["pass"], "variable"].tolist(),
    }
    return summary, missing_table, pd.DataFrame(marginals)
