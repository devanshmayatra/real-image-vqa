import argparse
import hashlib
import json
import random

from pathlib import Path

from huggingface_hub import (
    HfApi,
    hf_hub_download,
)

from configs.data import DATA_CONFIG


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        while True:
            chunk = file.read(8 * 1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def save_manifest(path, manifest):
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_CONFIG.raw_text_dir,
    )

    parser.add_argument(
        "--repo",
        type=str,
        default=DATA_CONFIG.text_repository,
    )

    parser.add_argument(
        "--subset",
        type=str,
        default=DATA_CONFIG.text_subset,
    )

    parser.add_argument(
        "--revision",
        type=str,
        default="main",
    )

    parser.add_argument(
        "--max-gb",
        type=float,
        default=100.0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.max_gb <= 0:
        parser.error("--max-gb must be positive.")

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = (
        args.output_dir / "download_manifest.json"
    )

    api = HfApi()

    if manifest_path.exists():
        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            manifest["repository"] != args.repo
            or manifest["subset"] != args.subset
            or manifest["seed"] != args.seed
        ):
            raise RuntimeError(
                "Existing manifest has different settings."
            )

        revision = manifest["revision"]

        if (
            args.revision != "main"
            and args.revision != revision
        ):
            raise RuntimeError(
                "Requested revision differs from manifest."
            )

    else:
        info = api.dataset_info(
            repo_id=args.repo,
            revision=args.revision,
        )

        revision = info.sha

        manifest = {
            "repository": args.repo,
            "revision": revision,
            "subset": args.subset,
            "seed": args.seed,
            "files": {},
        }

        save_manifest(manifest_path, manifest)

    print(f"Repository: {args.repo}")
    print(f"Revision: {revision}")
    print(f"Subset: {args.subset}")

    entries = api.list_repo_tree(
        repo_id=args.repo,
        repo_type="dataset",
        revision=revision,
        path_in_repo=args.subset,
        recursive=True,
    )

    files = [
        entry
        for entry in entries
        if entry.path.endswith(".parquet")
    ]

    files.sort(key=lambda item: item.path)

    if not files:
        raise RuntimeError(
            "No Parquet files found."
        )

    rng = random.Random(args.seed)
    rng.shuffle(files)

    byte_limit = int(args.max_gb * 1_000_000_000)

    used_bytes = 0
    selected = []

    for entry in files:
        if used_bytes + entry.size > byte_limit:
            continue

        selected.append(entry)
        used_bytes += entry.size

    if not selected:
        raise RuntimeError(
            "Download budget cannot fit a Parquet shard."
        )

    print(f"Available files: {len(files):,}")
    print(f"Selected files: {len(selected):,}")

    print(
        f"Selected size: "
        f"{used_bytes / 1e9:.2f} GB"
    )

    for index, entry in enumerate(selected, start=1):
        destination = args.output_dir / entry.path

        previous = manifest["files"].get(
            entry.path
        )

        if (
            destination.exists()
            and previous is not None
            and destination.stat().st_size
            == entry.size
            and sha256_file(destination)
            == previous["sha256"]
        ):
            print(
                f"[{index}/{len(selected)}] "
                f"Verified {entry.path}",
                flush=True,
            )

            continue

        print(
            f"[{index}/{len(selected)}] "
            f"Downloading {entry.path}",
            flush=True,
        )

        downloaded = Path(
            hf_hub_download(
                repo_id=args.repo,
                repo_type="dataset",
                filename=entry.path,
                revision=revision,
                local_dir=args.output_dir,
                force_download=destination.exists(),
            )
        )

        if downloaded.stat().st_size != entry.size:
            raise RuntimeError(
                f"Invalid file size: {downloaded}"
            )

        checksum = sha256_file(downloaded)

        manifest["files"][entry.path] = {
            "bytes": entry.size,
            "sha256": checksum,
        }

        save_manifest(
            manifest_path,
            manifest,
        )

    print("Dataset acquisition complete.")

    print(
        f"Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()