"""Download the IslamicEval 2026 Task 4 files at a pinned upstream commit.

Usage (from the repository root):

    python src/download_data.py                    # use commit from config, or resolve latest main
    python src/download_data.py --commit <SHA>     # pin an explicit commit
    python src/download_data.py --update-config    # also write the commit SHA into configs/experiment.json
    python src/download_data.py --verify           # check local files against data/raw/manifest.json

Outputs:
    data/raw/<file>              the five upstream files
    data/raw/manifest.json       repo, commit SHA, download time, SHA-256 and size of each file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "experiment.json"
USER_AGENT = "islamiceval-course-project"

# Expected data rows (excluding header), from the project plan / upstream metadata.
EXPECTED_TSV_ROWS = {"train_task_4.tsv": 6231, "dev_task_4.tsv": 282}


def load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_commit_to_config(commit: str) -> None:
    config = load_config()
    config["data"]["upstream_commit"] = commit
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")


def http_get(url: str, accept: str | None = None) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def resolve_latest_commit(repo: str, branch: str = "main") -> str:
    """Return the full SHA of the branch head using the GitHub API."""
    url = f"https://api.github.com/repos/{repo}/commits/{branch}"
    sha = http_get(url, accept="application/vnd.github.sha").decode("ascii").strip()
    if len(sha) != 40:
        raise RuntimeError(f"Unexpected commit SHA from GitHub API: {sha!r}")
    return sha


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    """Count non-empty lines (JSONL records, or TSV lines including the header)."""
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def print_summary(raw_dir: Path, file_names: list[str]) -> None:
    print("\nQuick counts (full audit is done in prepare_data.py):")
    for name in file_names:
        path = raw_dir / name
        if name.endswith(".jsonl"):
            print(f"  {name}: {count_lines(path)} records")
        elif name.endswith(".tsv"):
            rows = count_lines(path) - 1  # minus header
            expected = EXPECTED_TSV_ROWS.get(name)
            flag = ""
            if expected is not None:
                flag = "  OK" if rows == expected else f"  WARNING: expected {expected}"
            print(f"  {name}: {rows} data rows{flag}")


def download(commit: str | None, update_config: bool) -> None:
    config = load_config()
    repo = config["data"]["upstream_repo"]
    files = config["data"]["files"]
    raw_dir = ROOT / config["data"]["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    commit = commit or config["data"].get("upstream_commit")
    if not commit:
        print(f"No commit pinned; resolving latest main of {repo} ...")
        commit = resolve_latest_commit(repo)
    print(f"Using {repo} @ {commit}")

    manifest = {
        "upstream_repo": repo,
        "upstream_commit": commit,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {},
    }

    for upstream_path in files.values():
        name = Path(upstream_path).name
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{upstream_path}"
        print(f"  downloading {upstream_path}")
        content = http_get(url)
        target = raw_dir / name
        target.write_bytes(content)
        manifest["files"][name] = {
            "upstream_path": upstream_path,
            "sha256": sha256_of(target),
            "bytes": target.stat().st_size,
        }

    with open(raw_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Wrote {raw_dir / 'manifest.json'}")

    if update_config:
        save_commit_to_config(commit)
        print(f"Saved upstream_commit to {CONFIG_PATH.relative_to(ROOT)}")
    elif config["data"].get("upstream_commit") != commit:
        print("Tip: rerun with --update-config to pin this commit for the whole team.")

    print_summary(raw_dir, list(manifest["files"]))


def verify() -> bool:
    config = load_config()
    raw_dir = ROOT / config["data"]["raw_dir"]
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"No manifest at {manifest_path}; run the download first.")
        return False

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    pinned = config["data"].get("upstream_commit")
    ok = True
    if pinned and pinned != manifest["upstream_commit"]:
        print(f"MISMATCH: config pins {pinned}, manifest has {manifest['upstream_commit']}")
        ok = False

    for name, info in manifest["files"].items():
        path = raw_dir / name
        if not path.exists():
            print(f"MISSING: {name}")
            ok = False
        elif sha256_of(path) != info["sha256"]:
            print(f"CHANGED: {name} (hash differs from manifest)")
            ok = False
        else:
            print(f"OK: {name}")

    print("All files verified." if ok else "Verification failed.")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--commit", help="Upstream commit SHA to download from")
    parser.add_argument("--update-config", action="store_true", help="Write the commit SHA into configs/experiment.json")
    parser.add_argument("--verify", action="store_true", help="Only verify local files against the manifest")
    args = parser.parse_args()

    if args.verify:
        sys.exit(0 if verify() else 1)
    download(args.commit, args.update_config)


if __name__ == "__main__":
    main()
