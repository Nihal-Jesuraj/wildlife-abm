#!/usr/bin/env python3
"""Publish the live visualisation to a Hugging Face Docker Space.

The Space is built from the files listed in ``INCLUDE`` plus the Space-specific README in
``deploy/hf-space/README.md`` (the one with the ``sdk: docker`` frontmatter). Only what the
container needs is uploaded, so the Space stays small and builds quickly.

    python deploy/push_space.py            # upload and wait for the build
    python deploy/push_space.py --no-wait  # upload only

Authenticate first with ``hf auth login`` (or set ``HF_TOKEN``). Override the target with
``HF_SPACE_ID=<user>/<space>``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE_ID = os.environ.get("HF_SPACE_ID", "Novablaze765/wildlife-abm")
INCLUDE = (
    "Dockerfile",
    ".dockerignore",
    ".streamlit",
    "pyproject.toml",
    "requirements.lock",
    "requirements-viz.lock",
    "src",
)
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")


def stage(dest: Path) -> None:
    """Copy the files the container needs into ``dest``, with the Space README at its root."""
    for name in INCLUDE:
        source = ROOT / name
        if not source.exists():
            raise SystemExit(f"missing {source}")
        if source.is_dir():
            shutil.copytree(source, dest / name, ignore=SKIP)
        else:
            shutil.copy2(source, dest / name)
    shutil.copy2(ROOT / "deploy" / "hf-space" / "README.md", dest / "README.md")


def wait_for_build(api, timeout: float = 1200.0) -> str:
    """Poll the Space runtime until it is running (or failed) and return the final stage."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        runtime = api.get_space_runtime(SPACE_ID)
        stage_name = str(runtime.stage)
        if stage_name != last:
            print(f"  stage: {stage_name}", flush=True)
            last = stage_name
        if "RUNNING" in stage_name:
            return stage_name
        if "ERROR" in stage_name or "PAUSED" in stage_name or "STOPPED" in stage_name:
            return stage_name
        time.sleep(15)
    return "TIMEOUT"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-wait", action="store_true", help="do not wait for the build")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception as exc:  # pragma: no cover - network/auth failure
        print(f"not authenticated with Hugging Face: {exc}", file=sys.stderr)
        print("run `hf auth login` first", file=sys.stderr)
        return 2

    api.create_repo(SPACE_ID, repo_type="space", space_sdk="docker", exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        stage(dest)
        print(f"uploading {SPACE_ID} as {user} ...")
        api.upload_folder(
            repo_id=SPACE_ID,
            repo_type="space",
            folder_path=dest,
            commit_message="Deploy wildlife-abm live visualisation",
        )

    print(f"Space page: https://huggingface.co/spaces/{SPACE_ID}")
    print(f"Live app:   https://{SPACE_ID.replace('/', '-').lower()}.hf.space")
    if args.no_wait:
        return 0

    print("waiting for the build ...")
    final = wait_for_build(api)
    if "RUNNING" in final:
        print("build finished: the app is live")
        return 0
    print(f"build did not finish cleanly: {final}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
