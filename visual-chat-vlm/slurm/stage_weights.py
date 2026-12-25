import hashlib
import json
import os
import shutil

from pathlib import Path


def checksum(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def resolve_checkpoint(
    archive,
    preference=("best.pt", "final.pt"),
):
    archive = Path(archive)

    index_path = archive / "current.json"

    if not index_path.is_file():
        raise FileNotFoundError(index_path)

    index = json.loads(
        index_path.read_text()
    )

    for name in preference:
        if name not in index:
            continue

        slot, expected_hash = index[name]

        if slot not in (0, 1):
            raise RuntimeError(
                "Invalid checkpoint slot."
            )

        path = archive / str(slot) / name

        if not path.is_file():
            raise FileNotFoundError(path)

        if checksum(path) != expected_hash:
            raise RuntimeError(
                f"Corrupt checkpoint: {path}"
            )

        return path, expected_hash

    raise RuntimeError(
        f"No exported weights found in {archive}"
    )


def stage_weights(bridge, components):
    bridge = Path(bridge)

    destination = bridge / "pretrained"

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {}

    for name, archive in components.items():
        if name not in {
            "language.pt",
            "vision.pt",
            "vlm.pt",
        }:
            raise ValueError(name)

        source, expected_hash = resolve_checkpoint(
            archive
        )

        output = destination / name

        temporary = output.with_suffix(
            ".pt.partial"
        )

        print(
            f"Staging {name} from {source}",
            flush=True,
        )

        with source.open("rb") as src:
            with temporary.open("wb") as dst:
                shutil.copyfileobj(
                    src,
                    dst,
                    length=8 * 1024 * 1024,
                )

                dst.flush()
                os.fsync(dst.fileno())

        if checksum(temporary) != expected_hash:
            raise RuntimeError(
                f"Transfer verification failed: {name}"
            )

        temporary.replace(output)

        manifest[name] = {
            "bytes": output.stat().st_size,
            "sha256": expected_hash,
            "source": str(source),
        }

        print(
            f"Verified {name}",
            flush=True,
        )

    manifest_path = destination / "manifest.json"

    temporary = destination / "manifest.tmp"

    temporary.write_text(
        json.dumps(manifest, indent=2)
    )

    temporary.replace(manifest_path)

    print(
        "Pretrained weights ready.",
        flush=True,
    )


def cleanup_staged_weights(bridge):
    bridge = Path(bridge)

    if not (bridge / "pretrained.received").exists():
        raise RuntimeError(
            "GPU worker has not verified the weights."
        )

    destination = bridge / "pretrained"

    for name in (
        "language.pt",
        "vision.pt",
        "vlm.pt",
    ):
        (destination / name).unlink(
            missing_ok=True
        )

    print("Temporary weight copies released.")
