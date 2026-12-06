"""Train the pinned upstream TabDDPM with paired clinical-unit normalization."""

import sys

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import QuantileTransformer

from ..utils.logging import git_revision


def train(values, labels, spec, config, seed, device, checkout):
    if not (checkout / "tab_ddpm" / "__init__.py").is_file():
        raise FileNotFoundError("TABDDPM_DIR must point to the upstream checkout")
    if git_revision(checkout) != config["revision"]:
        raise ValueError("TabDDPM checkout differs from the configured revision")
    sys.path.insert(0, str(checkout))
    from tab_ddpm import GaussianMultinomialDiffusion, MLPDiffusion

    torch.manual_seed(seed)
    continuous = len(spec.continuous)
    options = np.full(len(spec.binary), 2, dtype=int)
    rows = torch.as_tensor(values, device=device)
    labels = torch.as_tensor(labels, device=device, dtype=torch.long)
    model = MLPDiffusion(
        continuous + int(options.sum()), num_classes=2, is_y_cond=True,
        rtdl_params={"d_layers": config["widths"].copy(), "dropout": config["dropout"]},
    )
    diffusion = GaussianMultinomialDiffusion(
        options, continuous, model, num_timesteps=config["T"], scheduler=config["schedule"], device=device,
    ).to(device)
    optimizer = torch.optim.AdamW(diffusion.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    size = min(config["batch_size"], len(rows))
    steps = config["steps"]
    for step in range(steps):
        batch = torch.randint(len(rows), (size,), device=device)
        optimizer.param_groups[0]["lr"] = config["lr"] * (1 - step / steps)
        optimizer.zero_grad(set_to_none=True)
        categorical, gaussian = diffusion.mixed_loss(rows[batch], {"y": labels[batch]})
        (categorical + gaussian).backward()
        optimizer.step()
        if step in (0, steps - 1) or (step + 1) % 500 == 0:
            print(f"TabDDPM update {step + 1}/{steps}, loss {float((categorical + gaussian).detach()):.5f}")
    diffusion.eval()

    def draw(label, count):
        distribution = torch.tensor([float(label == 0), float(label == 1)])
        with torch.no_grad():
            data, sampled_labels = diffusion.sample_all(count, min(config["sample_batch_size"], count), distribution, ddim=False)
        if not sampled_labels.eq(label).all():
            raise RuntimeError("Upstream TabDDPM returned a different class from the requested one")
        return data.numpy()

    return draw


def clinical_generator(training, pre, config, seed, device, checkout):
    spec = pre.spec
    numeric = pre.clean(training)[list(spec.continuous)].fillna(pre.medians)
    categorical = pre.clean(training)[list(spec.binary)]
    # The pinned upstream quantile transform uses these settings. An integer
    # cap is required by recent scikit-learn.
    norm = config["normalization"]
    n_quantiles = max(min(len(numeric) // norm["rows_per_quantile"], norm["max_quantiles"]), norm["min_quantiles"])
    quantiles = QuantileTransformer(
        output_distribution="normal", n_quantiles=n_quantiles,
        subsample=10**9, random_state=seed,
    ).fit(numeric)
    values = np.column_stack((quantiles.transform(numeric), categorical)).astype(np.float32)
    draw = train(values, training["label"].to_numpy(), spec, config, seed, device, checkout)

    def generate(label, count):
        output = pd.DataFrame(draw(label, count), columns=spec.features)
        x = output[list(spec.continuous)]
        c = output[list(spec.binary)]
        if not c.isin([0, 1]).all().all():
            raise ValueError("TabDDPM generated invalid categories")
        clinical = pd.DataFrame(quantiles.inverse_transform(x), columns=x.columns)
        return pre.restore_clinical(clinical.join(c.astype(np.int8))).assign(label=label)

    return generate
