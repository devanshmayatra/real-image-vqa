import hashlib
import json
import os
import subprocess
import sys
import time

from pathlib import Path


names = (
    "last.pt",
    "best.pt",
    "final.pt",
    "status.json",
)


def put(path, obj):
    temporary = path.with_name(
        path.name + ".tmp"
    )

    temporary.write_text(
        json.dumps(obj, indent=2)
    )

    temporary.replace(path)


def wait(path, seconds=1800):
    deadline = time.monotonic() + seconds

    while not path.exists():
        if (
            (bridge / "worker.failed").exists()
            or (bridge / "relay.failed").exists()
        ):
            raise RuntimeError(
                "Checkpoint transfer peer failed."
            )

        if time.monotonic() > deadline:
            raise TimeoutError(path)

        time.sleep(2)


def digest(path):
    checksum = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            checksum.update(block)

    return checksum.hexdigest()


def copy(source, destination, expected=None):
    temporary = destination.with_name(
        destination.name + ".part"
    )

    checksum = hashlib.sha256()

    with source.open("rb") as src:
        with temporary.open("wb") as dst:
            for block in iter(
                lambda: src.read(8 * 1024 * 1024),
                b"",
            ):
                checksum.update(block)
                dst.write(block)

            dst.flush()
            os.fsync(dst.fileno())

    sha = checksum.hexdigest()

    if expected and sha != expected:
        raise RuntimeError(
            f"Source checksum mismatch: {source}"
        )

    if digest(temporary) != sha:
        raise RuntimeError(
            f"Copy checksum mismatch: {temporary}"
        )

    temporary.replace(destination)

    return sha


def send(tag, source=None, sha=None):
    if source is not None:
        sha = copy(
            source,
            bridge / "payload",
            sha,
        )

    put(
        bridge / f"{tag}.ready",
        [
            source.name if source else None,
            sha,
        ],
    )

    wait(bridge / f"{tag}.ack")


def receive(tag, root, index=None):
    message = bridge / f"{tag}.ready"

    wait(message)

    name, sha = json.loads(
        message.read_text()
    )

    if name:
        if name not in names:
            raise ValueError(
                f"Unexpected checkpoint file: {name}"
            )

        if index is None:
            copy(
                bridge / "payload",
                root / name,
                sha,
            )

        else:
            slot = 1 - index.get(name, [1])[0]

            destination = (
                root / str(slot) / name
            )

            copy(
                bridge / "payload",
                destination,
                sha,
            )

            index[name] = [slot, sha]

        # Remove the temporary transfer copy only.
        (bridge / "payload").unlink()

        print(
            "Verified",
            tag,
            name,
            flush=True,
        )

    (bridge / f"{tag}.ack").touch()

    return name


def host(root):
    print("=" * 60)
    print("Persistent checkpoint coordinator")
    print("=" * 60)

    for slot in ("0", "1"):
        (root / slot).mkdir(
            parents=True,
            exist_ok=True,
        )

    path = root / "current.json"

    index = (
        json.loads(path.read_text())
        if path.exists()
        else {}
    )

    if index:
        print("Restoring archived checkpoints.")

    else:
        print("Starting a new training run.")

    for i, name in enumerate(index):
        if name not in names:
            raise ValueError(name)

        slot, sha = index[name]

        if slot not in (0, 1):
            raise ValueError(
                f"Invalid checkpoint slot: {slot}"
            )

        send(
            f"restore{i}",
            root / str(slot) / name,
            sha,
        )

    send(f"restore{len(index)}")

    print("Checkpoint restoration complete.")

    i = 0

    while True:
        batch_path = bridge / f"batch{i}"

        wait(batch_path, 86400)

        if json.loads(batch_path.read_text()) == 0:
            (bridge / "archived").touch()

            print("Final archive synchronization complete.")

            return

        print(f"Receiving checkpoint batch {i}")

        j = 0

        while receive(
            f"save{i}-{j}",
            root,
            index,
        ):
            j += 1

        # Publish only after the entire batch is verified.
        put(path, index)

        (bridge / f"commit{i}").touch()

        print(
            f"Checkpoint batch {i} committed.",
            flush=True,
        )

        i += 1


def worker(root, command):
    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    i = 0

    while receive(
        f"restore{i}",
        root,
    ):
        i += 1

    print("Local checkpoint restoration complete.")

    def state():
        return {
            path.name: (
                stat.st_ino,
                stat.st_mtime_ns,
                stat.st_size,
            )
            for path in (
                root / name for name in names
            )
            if path.is_file()
            for stat in [path.stat()]
        }

    previous = state()
    i = 0

    process = subprocess.Popen(command)

    try:
        while True:
            return_code = process.poll()

            current = state()

            changed = [
                name
                for name in current
                if current[name] != previous.get(name)
            ]

            if changed:
                print(
                    f"Detected checkpoint updates: {changed}",
                    flush=True,
                )

                put(bridge / f"batch{i}", 1)

                for j, name in enumerate(changed):
                    send(
                        f"save{i}-{j}",
                        root / name,
                    )

                send(f"save{i}-{len(changed)}")

                wait(bridge / f"commit{i}")

                previous = current

                print(
                    f"Checkpoint batch {i} archived.",
                    flush=True,
                )

                i += 1

            if return_code is not None:
                put(bridge / f"batch{i}", 0)

                wait(bridge / "archived")

                return return_code

            time.sleep(10)

    finally:
        if process.poll() is None:
            process.terminate()


if __name__ == "__main__":
    mode, buffer, directory, *command = sys.argv[1:]

    bridge = Path(buffer)

    try:
        if mode == "host":
            host(Path(directory))

        elif mode == "worker":
            sys.exit(
                worker(Path(directory), command)
            )

        else:
            raise ValueError(
                f"Unknown relay mode: {mode}"
            )

    except Exception:
        (bridge / "relay.failed").touch()
        raise
