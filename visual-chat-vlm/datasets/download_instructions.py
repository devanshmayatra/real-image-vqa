import argparse
import json

from pathlib import Path

from huggingface_hub import (
    HfApi,
    hf_hub_download,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    root = args.output_dir

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    repo = "HuggingFaceTB/smoltalk"

    api = HfApi()

    info = api.dataset_info(repo)

    revision = info.sha

    files = sorted(
        api.list_repo_files(
            repo_id=repo,
            repo_type="dataset",
            revision=revision,
        )
    )

    selected = [
        name
        for name in files
        if name.startswith("data/all/train-")
        and name.endswith(".parquet")
    ]

    if not selected:
        raise RuntimeError(
            "No SmolTalk training files found."
        )

    print("=" * 60)
    print("Downloading general instruction dataset")
    print("=" * 60)

    print(f"Repository: {repo}")
    print(f"Revision: {revision}")
    print(f"Training files: {len(selected)}")

    manifest = {
        "repository": repo,
        "revision": revision,
        "files": [],
    }

    for index, filename in enumerate(selected):
        print(
            f"[{index + 1}/{len(selected)}] "
            f"{filename}",
            flush=True,
        )

        path = Path(
            hf_hub_download(
                repo_id=repo,
                repo_type="dataset",
                filename=filename,
                revision=revision,
                local_dir=root,
            )
        )

        manifest["files"].append({
            "filename": filename,
            "bytes": path.stat().st_size,
        })

    temporary = root / "manifest.tmp"

    temporary.write_text(
        json.dumps(manifest, indent=2)
    )

    temporary.replace(root / "manifest.json")

    total = sum(
        item["bytes"]
        for item in manifest["files"]
    )

    print("=" * 60)
    print("Instruction download completed")
    print(f"Total size: {total / 1e9:.3f} GB")
    print("=" * 60)


if __name__ == "__main__":
    main()
