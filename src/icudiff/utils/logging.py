"""Runtime provenance and structured pipeline logs."""

import logging
import platform
import re
import shutil
import subprocess
from pathlib import Path

import torch


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def git_revision(root=None):
    start = Path(root or Path.cwd()).resolve()
    if shutil.which("git"):
        result = subprocess.run(["git", "-C", str(start), "rev-parse", "HEAD"], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    # BioHPC compute images can lack a Git executable. An ordinary checkout
    # still records its revision in the index directory.
    for folder in (start, *start.parents):
        marker = folder / ".git"
        if marker.exists():
            break
    else:
        return None
    if marker.is_file():
        git_dir = marker.parent / marker.read_text().strip().removeprefix("gitdir: ")
    else:
        git_dir = marker
    head_file = git_dir / "HEAD"
    if not head_file.exists():
        return None
    head = head_file.read_text().strip()
    if head.startswith("ref: "):
        ref = head.removeprefix("ref: ")
        common = git_dir / "commondir"
        refs = git_dir / common.read_text().strip() if common.exists() else git_dir
        if (refs / ref).exists():
            head = (refs / ref).read_text().strip()
        elif (refs / "packed-refs").exists():
            for line in (refs / "packed-refs").read_text().splitlines():
                rev, _, name = line.partition(" ")
                if name == ref:
                    head = rev
                    break
    return head if re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", head) else None


def runtime_info(device):
    return {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "commit": git_revision(),
    }
