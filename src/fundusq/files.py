"""Small file helpers. Writes are atomic, so a stopped run leaves no half file."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd  # the service uses this file and has no pandas

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(path: Path) -> str:
    """Hash of a text file, the same with Windows and Linux line endings."""
    return sha256(path.read_text(encoding="utf-8").encode("utf-8"))


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    partial.write_bytes(data)
    partial.replace(path)


@contextmanager
def only_run(folder: Path) -> Iterator[None]:
    """Hold the folder for one run. A second run stops instead of writing over the first.

    The system drops the lock when the process ends, so a crashed run does not block the
    next one. The lock file itself stays and means nothing on its own.
    """
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("ab") as handle:
        try:
            if sys.platform == "win32":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"another run is using {folder}. Wait for it or stop it.") from error
        try:
            yield
        finally:
            if sys.platform == "win32":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def write_report(path: Path, content: Mapping[str, object]) -> None:
    """Write a JSON report for the repo, and show it."""
    text = json.dumps(content, indent=2) + "\n"
    write_bytes(path, text.encode("utf-8"))
    print(text)


def write_csv(path: Path, table: pd.DataFrame) -> None:
    """Write the same bytes on Windows and Linux."""
    write_bytes(path, table.to_csv(index=False, lineterminator="\n").encode("utf-8"))
