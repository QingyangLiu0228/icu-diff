import numpy as np
import pytest
import torch

from icudiff.model.diffusion import make_denoiser
from icudiff.model.sample import sample
from icudiff.model.schedule import Schedule
from icudiff.utils.seed import set_seed


@pytest.mark.parametrize("name", ["cosine", "linear"])
def test_schedule_and_draw(config, name):
    settings = config["model"]
    schedule = Schedule(settings["T"], name, torch.device("cpu"), settings["schedule_parameters"])
    assert len(schedule.signal) == settings["T"]
    assert torch.all(schedule.signal[:-1] > schedule.signal[1:])
    torch.testing.assert_close(schedule.signal.square() + schedule.noise.square(), torch.ones(settings["T"]))
    assert schedule.std[0] == 0
    assert torch.isfinite(schedule.coef_clean).all()
    set_seed(config["experiment"]["seeds"][0])
    network = make_denoiser(5, settings)
    args = (schedule, network, np.ones(4), 5, 2, 11, 1, 4, settings["normalized_clip"])
    first, second = sample(*args), sample(*args)
    np.testing.assert_array_equal(first, second)
    assert (np.abs(first[:, -2:]) <= 1.00001).all()
