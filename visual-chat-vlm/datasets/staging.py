import argparse
import hashlib
import json
import os
import shutil
import time

from pathlib import Path


def checksum(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def atomic_copy(source, destination):
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = destination.with_suffix(
        destination.suffix + ".partial"
    )

    with open(source, "rb") as src:
        with open(temporary, "wb") as dst:
            shutil.copyfileobj(
                src,
                dst,
                length=8 * 1024 * 1024,
            )

            dst.flush()
            os.fsync(dst.fileno())

    temporary.replace(destination)


def wait_for_file(path, timeout):
    start = time.monotonic()

    while not path.exists():
        if time.monotonic() - start > timeout:
            raise TimeoutError(
                f"Timed out waiting for {path}"
            )

        time.sleep(2)


def read_manifest(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def get_shards(manifest):
    shards = (
        manifest["train"]["shards"]
        + manifest["val"]["shards"]
    )

    for shard in shards:
        name = shard["file"]

        if (
            Path(name).name != name
            or not name.endswith(".bin")
        ):
            raise ValueError(
                f"Invalid shard name: {name}"
            )

    return shards


def validate_shard(path, shard):
    return (
        path.is_file()
        and path.stat().st_size == shard["bytes"]
        and checksum(path) == shard["sha256"]
    )


def send_shards(
    archive,
    buffer,
    timeout,
):
    buffer.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = archive / "manifest.json"

    manifest = read_manifest(manifest_path)

    shards = get_shards(manifest)

    atomic_copy(
        manifest_path,
        buffer / "manifest.json",
    )

    wait_for_file(
        buffer / "receiver.ready",
        timeout,
    )

    for index, shard in enumerate(shards):
        name = shard["file"]

        source = archive / name
        staged = buffer / name

        acknowledgement = (
            buffer / f"{name}.received"
        )

        if acknowledgement.exists():
            if (
                acknowledgement.read_text().strip()
                != shard["sha256"]
            ):
                raise RuntimeError(
                    f"Invalid acknowledgement: {name}"
                )

            staged.unlink(missing_ok=True)
            continue

        if not validate_shard(source, shard):
            raise RuntimeError(
                f"Invalid archive shard: {source}"
            )

        if not validate_shard(staged, shard):
            atomic_copy(source, staged)

        print(
            f"Staged {index + 1}/{len(shards)} "
            f"{name}",
            flush=True,
        )

        wait_for_file(
            acknowledgement,
            timeout,
        )

        if (
            acknowledgement.read_text().strip()
            != shard["sha256"]
        ):
            raise RuntimeError(
                f"Checksum acknowledgement failed: {name}"
            )

        # Delete only the verified staging copy.
        staged.unlink(missing_ok=True)

    (buffer / "sender.complete").touch()

    print("All token shards transferred.")


def receive_shards(
    buffer,
    local,
    timeout,
):
    buffer.mkdir(
        parents=True,
        exist_ok=True,
    )

    local.mkdir(
        parents=True,
        exist_ok=True,
        mode=0o700,
    )

    manifest_path = buffer / "manifest.json"

    wait_for_file(
        manifest_path,
        timeout,
    )

    manifest = read_manifest(manifest_path)

    shards = get_shards(manifest)

    required_bytes = sum(
        shard["bytes"]
        for shard in shards
    )

    available_bytes = shutil.disk_usage(
        local
    ).free

    if available_bytes < required_bytes:
        raise RuntimeError(
            "Insufficient node-local storage."
        )

    (buffer / "receiver.ready").touch()

    for index, shard in enumerate(shards):
        name = shard["file"]

        staged = buffer / name
        destination = local / name

        acknowledgement = (
            buffer / f"{name}.received"
        )

        if not validate_shard(destination, shard):
            wait_for_file(staged, timeout)

            atomic_copy(
                staged,
                destination,
            )

            if not validate_shard(
                destination,
                shard,
            ):
                raise RuntimeError(
                    f"Transfer verification failed: {name}"
                )

        temporary = acknowledgement.with_suffix(
            ".received.tmp"
        )

        temporary.write_text(
            shard["sha256"],
            encoding="utf-8",
        )

        temporary.replace(acknowledgement)

        print(
            f"Received {index + 1}/{len(shards)} "
            f"{name}",
            flush=True,
        )

    atomic_copy(
        manifest_path,
        local / "manifest.json",
    )

    wait_for_file(
        buffer / "sender.complete",
        timeout,
    )

    print("Node-local dataset ready.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["send", "receive"],
    )

    parser.add_argument(
        "--archive",
        type=Path,
    )

    parser.add_argument(
        "--buffer",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--local",
        type=Path,
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
    )

    args = parser.parse_args()

    if args.mode == "send":
        if args.archive is None:
            parser.error("--archive is required.")

        send_shards(
            args.archive,
            args.buffer,
            args.timeout,
        )

    else:
        if args.local is None:
            parser.error("--local is required.")

        receive_shards(
            args.buffer,
            args.local,
            args.timeout,
        )


if __name__ == "__main__":
    main()