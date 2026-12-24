"""Deploy the Gradio app to its Hugging Face Spaces.

    uv run python -m main.scripts.deploy_space            # deploy every Space
    uv run python -m main.scripts.deploy_space --dry-run  # show what would change
    uv run python -m main.scripts.deploy_space --repo-id kaushikpaul/Manga-Translator-OCR

For each Space this makes one commit that:
- uploads the git-visible files minus DEPLOY_IGNORE_PATTERNS,
- uploads README.md with that Space's front matter (from SPACES) added on top,
  so the GitHub README never carries Space metadata,
- deletes every other file on the Space (left over from older deploys).

It then waits until the Space runs the new commit. It refuses to deploy from
anything but a clean `master`, because uncommitted files would be uploaded.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.utils import filter_repo_objects

PROJECT_ROOT = Path(__file__).resolve().parents[2]
README_PATH = PROJECT_ROOT / "README.md"
DEPLOY_BRANCH = "master"

# Space front matter (https://huggingface.co/docs/hub/spaces-config-reference).
# `sdk_version` is always the locally installed Gradio version.
_COMMON_METADATA = {
    "app_file": "main/app.py",
    "sdk": "gradio",
    "python_version": "3.12",
}
SPACES: dict[str, dict[str, str]] = {
    "kaushikpaul/Manga-Translator-OCR": {
        "title": "Manga-Translator-OCR",
        "emoji": "🔥",
        "colorFrom": "purple",
        "colorTo": "gray",
    },
    "kaushikpaul/Manga-Translator-OCR_Copy": {
        "title": "Manga-Translator-OCR_Copy",
        "emoji": "💦",
        "colorFrom": "yellow",
        "colorTo": "gray",
    },
}

# Only git-visible files are uploaded, so anything in .gitignore never reaches
# the Space. These patterns drop the rest that the Space does not need.
DEPLOY_IGNORE_PATTERNS = [
    # Secrets and local config; gitignored too, listed again as a safety net.
    ".env",
    ".env.*",
    # Tracked, but not needed to run the Space.
    "output/**",
    "AGENTS.md",
    "CLAUDE.md",
    "FUTURE_FIXES.md",
    "main/cli.py",
    "main/scripts/**",
    # Colab GPU worker/runner run locally or on Colab, never inside the Space.
    "main/colab/local_models.py",
    "main/colab/worker.py",
    "main/colab/runner.py",
]

# Remote files a deploy must never delete even though they are not uploaded.
KEEP_REMOTE_FILES = {".gitattributes"}

_FAILED_STAGES = {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"}
_WAIT_TIMEOUT_SECONDS = 15 * 60


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def git_problems() -> list[str]:
    """Return reasons the working tree is not a clean deploy branch."""
    problems = []
    branch = _git("rev-parse", "--abbrev-ref", "HEAD").strip()
    if branch != DEPLOY_BRANCH:
        problems.append(f"on branch '{branch}', not '{DEPLOY_BRANCH}'")
    if _git("status", "--porcelain").strip():
        problems.append("the working tree has uncommitted or untracked files")
    return problems


def upload_files() -> list[str]:
    """Git-visible files minus the deploy ignore list."""
    visible = [
        line
        for line in _git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()
        if line and (PROJECT_ROOT / line).is_file()
    ]
    return list(filter_repo_objects(visible, ignore_patterns=DEPLOY_IGNORE_PATTERNS))


def space_readme(space_id: str) -> bytes:
    """README.md with the Space's front matter on top."""
    readme = README_PATH.read_text(encoding="utf-8")
    if readme.startswith("---"):
        raise SystemExit("README.md already starts with front matter; remove it first.")
    metadata = {**SPACES[space_id], **_COMMON_METADATA, "sdk_version": gr.__version__}
    front_matter = "\n".join(f"{key}: {value}" for key, value in metadata.items())
    return f"---\n{front_matter}\n---\n\n{readme}".encode("utf-8")


def wait_until_running(api: HfApi, space_id: str, commit_sha: str) -> bool:
    """Wait until the Space runs `commit_sha`. Returns False on failure or timeout."""
    deadline = time.monotonic() + _WAIT_TIMEOUT_SECONDS
    last_stage = None
    while time.monotonic() < deadline:
        runtime = api.get_space_runtime(space_id)
        if runtime.stage != last_stage:
            print(f"  {space_id}: {runtime.stage}")
            last_stage = runtime.stage
        if runtime.stage in _FAILED_STAGES:
            return False
        if runtime.stage == "RUNNING" and runtime.raw.get("sha") == commit_sha:
            return True
        time.sleep(15)
    print(f"  {space_id}: timed out waiting for RUNNING")
    return False


def deploy(api: HfApi, space_id: str, files: list[str], dry_run: bool, wait: bool) -> bool:
    remote_files = set(api.list_repo_files(repo_id=space_id, repo_type="space"))
    keep = set(files) | KEEP_REMOTE_FILES
    stale = sorted(remote_files - keep)
    print(f"{space_id}: upload {len(files)} files, delete {len(stale)} stale files")

    if dry_run:
        for path in files:
            print(f"  upload: {path}")
        for path in stale:
            print(f"  delete: {path}")
        return True

    operations: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd(
            path_in_repo=path,
            path_or_fileobj=space_readme(space_id) if path == "README.md" else str(PROJECT_ROOT / path),
        )
        for path in files
    ]
    operations += [CommitOperationDelete(path_in_repo=path) for path in stale]
    commit = api.create_commit(
        repo_id=space_id,
        repo_type="space",
        operations=operations,
        commit_message=f"Deploy {_git('rev-parse', '--short', 'HEAD').strip()}",
    )
    print(f"  committed {commit.oid[:7]}: https://huggingface.co/spaces/{space_id}")
    return wait_until_running(api, space_id, commit.oid) if wait else True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deploy the app to its Hugging Face Spaces.")
    parser.add_argument(
        "--repo-id",
        choices=sorted(SPACES),
        help="Deploy only this Space (default: every Space in SPACES).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the files each Space would get and lose, without changing anything.",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Do not wait for the Spaces to run the new commit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(PROJECT_ROOT / ".env")  # HF_TOKEN

    problems = git_problems()
    if problems and not args.dry_run:
        raise SystemExit(f"Refusing to deploy: {'; '.join(problems)}.")
    for problem in problems:
        print(f"Warning: {problem} (a real deploy would refuse).")

    api = HfApi()
    files = upload_files()
    space_ids = [args.repo_id] if args.repo_id else list(SPACES)
    for space_id in space_ids:
        # Stop at the first failure so a broken build does not reach every Space.
        if not deploy(api, space_id, files, args.dry_run, not args.no_wait):
            sys.exit(f"Deploy failed for {space_id}; later Spaces were not deployed.")


if __name__ == "__main__":
    main()
