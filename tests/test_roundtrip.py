import numpy as np
import pytest

from icudiff.data.preprocess import TableTransform
from icudiff.data.repair import OrderedTableTransform
from icudiff.eval.gates import round_trip


@pytest.mark.parametrize("transform_type", [TableTransform, OrderedTableTransform])
def test_roundtrip(clinical, config, spec, transform_type):
    pre = transform_type(clinical, spec, config["experiment"]["split_seed"], config["data"]["max_quantiles"])
    status = round_trip(pre, clinical)
    assert len(status) == 59
    assert status["pass"].all()
    assert np.isnan(pre.decode(pre.encode(clinical)).loc[1, "hr_mean"])
