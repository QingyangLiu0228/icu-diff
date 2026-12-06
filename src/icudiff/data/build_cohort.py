"""Build stay-level tables from YAIB mortality24 exports."""

from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd
import polars as pl
from sklearn.model_selection import train_test_split

from ..utils.io import resolve_path


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=30) as response, NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        while block := response.read(1024 * 1024):
            stream.write(block)
        temporary = Path(stream.name)
    temporary.replace(path)


def demo_paths(conf):
    root = resolve_path(conf["paths"]["demo_root"])
    stays = resolve_path(conf["paths"]["demo_mimic_stays"])
    source = conf["demo_sources"]
    base = f'{source["yaib_repository"]}/{source["yaib_revision"]}/demo_data/mortality24'
    for site in ("mimic_demo", "eicu_demo"):
        for file in ("dyn.parquet", "sta.parquet", "outc.parquet"):
            if not (root / site / file).is_file():
                fetch(f"{base}/{site}/{file}", root / site / file)
    if not stays.is_file():
        fetch(source["mimic_stays_url"], stays)
    return root, stays


def build_table(folder, spec, hours):
    times = pl.scan_parquet(folder / "dyn.parquet")
    elapsed = pl.col("time").dt.total_milliseconds()
    expressions = []
    for name, stats in spec.summaries.items():
        observed = pl.col(name).cast(pl.Float64).fill_nan(None)
        for stat in stats:
            values = observed.sort_by("time").drop_nulls().last() if stat == "last" else getattr(observed, stat)()
            expressions.append(values.alias(f"{name}_{stat}"))
        expressions.append(observed.count().alias(f"{name}_hours_observed"))
    dynamic = (times.filter((elapsed >= 0) & (elapsed < hours * 3600000)).group_by("stay_id").agg(expressions)
               .collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))
               .with_columns(pl.col("stay_id").cast(pl.Int64)))
    outcomes = pl.read_parquet(folder / "outc.parquet", columns=["stay_id", "label"])
    static = pl.read_parquet(folder / "sta.parquet", columns=["stay_id", "age", "sex"])
    joined = (outcomes.with_columns(pl.col("stay_id").cast(pl.Int64))
              .join(static.with_columns(pl.col("stay_id").cast(pl.Int64)), on="stay_id", how="left", validate="1:1")
              .join(dynamic, on="stay_id", how="left", validate="1:1")
              .with_columns(
                  (pl.col(f"{name}_hours_observed").fill_null(0) == 0).cast(pl.UInt8).alias(f"{name}_missing")
                  for name in spec.summaries
              ).sort("stay_id"))
    frame = pd.DataFrame(joined.to_dict(as_series=False))
    frame["sex"] = frame["sex"].map({"Female": 0, "Male": 1, "female": 0, "male": 1, "F": 0, "M": 1,
                                    0: 0, 1: 1})
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("All outcomes must have binary labels")
    return frame


def attach_patient_ids(rows, path, columns):
    meta = pl.read_csv(path).rename(str.lower)
    fields = {columns["stay"]: "stay_id", columns["patient"]: "subject_id", columns["unit"]: "unit_type"}
    ids = pd.DataFrame(meta.select(list(fields)).rename(fields).to_dict(as_series=False))
    result = rows.merge(ids, on="stay_id", how="left", validate="1:1")
    if result["subject_id"].isna().any():
        raise ValueError(f"Unmapped patient identifiers in {path.name}")
    return result


def split_mimic(rows, split, seed):
    patient_labels = rows.groupby("subject_id")["label"].max()
    train, held = train_test_split(
        patient_labels.index, test_size=split["held_out_fraction"], random_state=seed, stratify=patient_labels,
    )
    valid, test = train_test_split(
        held, test_size=split["test_fraction_of_held_out"], random_state=seed, stratify=patient_labels.loc[held],
    )
    return {name: rows.loc[rows["subject_id"].isin(ids)].reset_index(drop=True)
            for name, ids in (("train", train), ("validation", valid), ("test", test))}


def cohorts(config, spec, seed):
    if config["mode"] == "demo":
        root, stays = demo_paths(config)
        mimic = attach_patient_ids(build_table(root / "mimic_demo", spec, config["window_hours"]),
                                   stays, config["sources"]["mimic_demo"])
        eicu = build_table(root / "eicu_demo", spec, config["window_hours"])
        eicu = eicu.assign(subject_id=eicu["stay_id"], unit_type="demo")
    else:
        datasets = {}
        for site in ("mimic", "eicu"):
            columns = config["sources"][site]
            raw = resolve_path(config["paths"][f"{site}_raw"]) / columns["file"]
            cohort = resolve_path(config["paths"][f"{site}_cohort"])
            datasets[site] = attach_patient_ids(build_table(cohort, spec, config["window_hours"]), raw, columns)
        mimic, eicu = datasets["mimic"], datasets["eicu"]
    return split_mimic(mimic, config["split"], seed) | {"eicu": eicu}
