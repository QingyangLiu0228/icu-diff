"""Conditional generation through SDV CTGAN."""

import numpy as np
import pandas as pd
import torch


def fit_ctgan(values, labels, spec, seed, config, device):
    from sdv.metadata import SingleTableMetadata
    from sdv.sampling import Condition
    from sdv.single_table import CTGANSynthesizer

    table = pd.DataFrame(values, columns=spec.features)
    table[list(spec.binary)] = table[list(spec.binary)].astype(np.int8)
    table["mortality"] = labels
    metadata = SingleTableMetadata()
    for field in spec.continuous:
        metadata.add_column(field, sdtype="numerical", computer_representation="Float")
    for field in (*spec.binary, "mortality"):
        metadata.add_column(field, sdtype="categorical")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CTGANSynthesizer(
        metadata, epochs=config["epochs"], cuda=device.type == "cuda", enforce_min_max_values=False, enforce_rounding=False, verbose=True,
    )
    model.fit(table)

    def draw(label, count):
        result = model.sample_from_conditions(
            [Condition(column_values={"mortality": int(label)}, num_rows=count)],
            max_tries_per_batch=config["max_tries_per_batch"], batch_size=min(count, config["sample_batch_size"]),
        )
        if len(result) != count or not result["mortality"].eq(label).all():
            raise RuntimeError(f"CTGAN returned {len(result)} rows for {count} requested class-{label} samples")
        return result[list(spec.features)].to_numpy(dtype=np.float32)

    return draw
