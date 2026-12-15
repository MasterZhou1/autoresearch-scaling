#!/usr/bin/env python3
"""Download the Autoresearch Scaling dataset from Hugging Face (`MasterZhou/autoresearch-scaling`).

Usage:
    python scripts/download_dataset.py --out data/hf_dataset --subset manifest
    python scripts/download_dataset.py --out data/hf_dataset --subset benchmarks
    python scripts/download_dataset.py --out data/hf_dataset --subset all
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

REPO_ID = "MasterZhou/autoresearch-scaling"
DEFAULT_REVISION = "v1.0"

# Lightweight manifest files (~7 MB) covering all 1,473 runs and 52,875 experiments
MANIFEST_FILES = (
    "manifest/runs.parquet",
    "manifest/experiments.parquet",
    "manifest/runs.csv",
    "manifest/cells.csv",
    "manifest/tasks.json",
    "manifest/scrub_report.json",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> dict[str, tuple[int, str]]:
    entries: dict[str, tuple[int, str]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            entries[row["path"]] = (int(row["bytes"]), row["sha256"])
    return entries


def verify_files(root: Path, rel_paths: list[str], manifest: dict[str, tuple[int, str]]) -> int:
    verified = 0
    for rel in rel_paths:
        if rel not in manifest:
            continue
        expected_bytes, expected_sha = manifest[rel]
        target = root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing downloaded file: {target}")
        actual_bytes = target.stat().st_size
        actual_sha = sha256_file(target)
        if actual_bytes != expected_bytes or actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {rel}: expected {expected_bytes}B/{expected_sha[:12]}, "
                f"got {actual_bytes}B/{actual_sha[:12]}"
            )
        verified += 1
    return verified


def download_dataset(
    out_dir: Path,
    *,
    subset: str = "manifest",
    repo_id: str = REPO_ID,
    revision: str = DEFAULT_REVISION,
) -> list[Path]:
    """Download the requested slice of MasterZhou/autoresearch-scaling from Hugging Face."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if subset == "manifest":
        rel_files = list(MANIFEST_FILES)
    elif subset == "benchmarks":
        api = HfApi()
        all_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
        rel_files = [*MANIFEST_FILES, *[f for f in all_files if f.startswith("benchmarks/")]]
    elif subset == "all":
        snapshot_download(repo_id=repo_id, repo_type="dataset", revision=revision, local_dir=str(out_dir))
        downloaded = [p for p in out_dir.rglob("*") if p.is_file() and ".cache" not in p.parts]
        print(f"Downloaded full trajectory release ({len(downloaded)} files, rev {revision}) to {out_dir}.")
        return downloaded
    else:
        raise ValueError(f"Unknown subset {subset!r}: choose manifest, benchmarks, or all")

    downloaded: list[Path] = []
    for rel in rel_files:
        cached = Path(hf_hub_download(repo_id=repo_id, filename=rel, repo_type="dataset", revision=revision))
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, dest)
        downloaded.append(dest)

    print(f"Downloaded {len(downloaded)} files ({subset}, rev {revision}) to {out_dir}.")
    return downloaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download MasterZhou/autoresearch-scaling (Parquet manifests or full trajectories) from Hugging Face."
    )
    parser.add_argument("--out", type=Path, default=Path("data/hf_dataset"), help="Output directory")
    parser.add_argument(
        "--subset",
        choices=("manifest", "benchmarks", "all"),
        default="manifest",
        help="Dataset slice: manifest (~7 MB, all 1,473 runs + 52,875 experiments), benchmarks, or all (~2.9 GB full transcripts)",
    )
    parser.add_argument("--repo-id", default=REPO_ID, help="Hugging Face dataset repository id")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="Hugging Face dataset revision or tag")
    args = parser.parse_args(argv)

    download_dataset(args.out, subset=args.subset, repo_id=args.repo_id, revision=args.revision)
    return 0


if __name__ == "__main__":
    sys.exit(main())
