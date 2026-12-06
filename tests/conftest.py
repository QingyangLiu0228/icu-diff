import numpy as np
import pandas as pd
import pytest

from icudiff.data.features import FeatureSpec
from icudiff.utils.io import CONFIG_ROOT, load_config


@pytest.fixture
def config():
    return load_config(CONFIG_ROOT, ["data=demo"])


@pytest.fixture
def spec(config):
    return FeatureSpec.from_config(config["data"])


@pytest.fixture
def clinical(spec):
    size = 10
    frame = pd.DataFrame({
        field: np.linspace(*spec.limits[field.split("_", 1)[0]], size) for field in spec.continuous
    })
    frame["sex"] = np.arange(size) % 2
    for name, stats in spec.summaries.items():
        frame[f"{name}_missing"] = 0
        frame.loc[1, f"{name}_missing"] = 1
        frame.loc[1, [f"{name}_{stat}" for stat in stats]] = np.nan
    return frame[list(spec.features)]
