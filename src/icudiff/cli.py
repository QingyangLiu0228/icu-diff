"""Console and script entry points for the five stages."""

import argparse
import os
from pathlib import Path

from .utils.io import CONFIG_ROOT, load_config, read_yaml, resolve_path, save_config, save_json
from .utils.logging import runtime_info, setup_logging
from .workflow import Run, build, evaluate, fit_downstream, fit_generators

STAGES = ("build", "generators", "augment", "evaluate", "figures")


def main(stage=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if stage is None:
        parser.add_argument("stage", choices=(*STAGES, "all", "tasks"))
    parser.add_argument("--config-dir", type=Path, default=CONFIG_ROOT)
    parser.add_argument("--task", nargs=3, metavar=("FRACTION", "METHOD", "SEED"))
    parser.add_argument("overrides", nargs="*", metavar="key=value")
    args = parser.parse_intermixed_args()
    stage = stage or args.stage
    config = load_config(args.config_dir, args.overrides)
    output = resolve_path(config["data"]["paths"]["output"])
    repository = Path(__file__).resolve().parents[2]
    if output.is_relative_to(repository) and not output.is_relative_to(repository / "results"):
        parser.error("Output inside the repository must be under the ignored results directory")
    if output == repository / "results":
        parser.error("Choose a run subdirectory under results")
    os.umask(0o077)
    setup_logging()
    run = Run.from_config(config, output)
    if stage == "tasks":
        for fraction, method, seed in run.matrix():
            if method not in ("real_only", "real_weighted", "icudiff_repair"):
                print(fraction, method, seed)
        return

    def execute(name):
        output.mkdir(parents=True, exist_ok=True)
        actual = config | {
            "resolved_paths": {key: str(path) if (path := resolve_path(value, required=False)) else None
                               for key, value in config["data"]["paths"].items()},
        }
        built = output / "config_build.yaml"
        if name != "build" or built.is_file():
            previous = read_yaml(built)
            data_paths = ("mimic_raw", "eicu_raw", "mimic_cohort", "eicu_cohort", "demo_root", "demo_mimic_stays")
            changed_path = any(actual["resolved_paths"][key] != previous["resolved_paths"][key] for key in data_paths)
            if (actual["data"] != previous["data"] or changed_path
                    or actual["experiment"]["split_seed"] != previous["experiment"]["split_seed"]):
                raise ValueError("Cohort configuration changed. Use a new OUT_DIR and rerun stage 01.")
        if name in ("evaluate", "figures"):
            prior = read_yaml(output / ("config_augment.yaml" if name == "evaluate" else "config_evaluate.yaml"))
            if prior != actual:
                raise ValueError("The prior stage used different settings. Use the same overrides for both stages.")
        slug = name + ("_" + "_".join(args.task) if name == "generators" and args.task else "")
        if name == "build":
            build(run)
        elif name == "generators":
            fit_generators(run, args.task)
        elif name == "augment":
            fit_downstream(run)
        elif name == "evaluate":
            evaluate(run)
        else:
            from .plots import make_figures

            make_figures(run)
        save_config(output / f"config_{slug}.yaml", actual)
        save_json(output / f"runtime_{slug}.json", runtime_info(run.device))

    for name in STAGES if stage == "all" else (stage,):
        execute(name)


if __name__ == "__main__":
    main()
