#!/usr/bin/env python3
"""Validate the Git index before creating a report tag or publishing."""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = "results/report_summary.csv"
ALLOWED = {".py", ".md", ".yml", ".yaml", ".toml", ".sh", ".sbatch", ".patch"}
SPECIAL = {".gitignore", "LICENSE", "NOTICE"}
PRIVATE_PATH = re.compile(r"(/home[0-9]*/[^/\s$]+|/data/data[0-9]+/[^\s]+|[A-Z]:\\Users\\[^\s]+)")
SECRET = re.compile(r"(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----)")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout


def main():
    files = [p.decode() for p in git("ls-files", "-z").split(b"\0") if p]
    problems = []
    for file in files:
        path = ROOT / file
        suffix = path.suffix
        protected = file.startswith(("data/", "results/"))
        if path.is_symlink() or ((protected or suffix not in ALLOWED) and file not in SPECIAL and file != SUMMARY):
            problems.append(f"Unexpected tracked path {file}")
            continue
        content = git("show", f":{file}")
        if len(content) > 512_000 or b"\0" in content:
            problems.append(f"Unexpected binary or large file {file}")
        elif PRIVATE_PATH.search(content.decode()) or SECRET.search(content.decode()):
            problems.append(f"Private path or credential-like string in {file}")
        elif file == SUMMARY and content.splitlines()[0] != (
            b"cohort,retained_deaths_pct,method,n_seeds,auprc,ci_low,ci_high,quality_status"
        ):
            problems.append("Aggregate summary has an unexpected schema")
    for should_ignore in ("data/patients.csv", "results/run/model.pt", "private.parquet", "outcomes.csv",
                          "model.ubj", "model.pkl", ".env"):
        result = subprocess.run(["git", "check-ignore", "--quiet", should_ignore], cwd=ROOT)
        if result.returncode:
            problems.append(f"Expected Git ignore rule for {should_ignore}")
    if problems:
        sys.exit("\n".join(problems))
    print(f"Release check passed for {len(files)} tracked paths. Aggregate data exception: {SUMMARY}.")


if __name__ == "__main__":
    main()
