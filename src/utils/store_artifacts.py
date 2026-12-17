"""Store scene records atomically, verify file contents and lock a publication directory."""

import ctypes
import errno
import fcntl
import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def read_json(path: Path | str):
    """Read a required UTF-8 record, propagating missing files and malformed JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path | str, value, *, allow_nan: bool = False, newline: bool = False) -> None:
    """Replace a record only after serialization succeeds. Preserve the writer's signed encoding."""
    path = Path(path)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=allow_nan)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as scratch:
        temp = Path(scratch) / path.name
        temp.write_text(text + ("\n" if newline else ""), encoding="utf-8")
        temp.replace(path)


def write_stage_record(path: Path | str, value) -> None:
    """Preserve the newline and numeric encoding of existing refinement checkpoint records."""
    write_json(path, value, allow_nan=True, newline=True)


def file_sha256(path: Path | str) -> str:
    """Hash file contents in bounded memory, including multi-gigabyte geometry or weights."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    """Share an immutable file on one volume and copy its contents across volumes."""
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(source, destination)


def clone_editable_file(source: Path | str, destination: Path | str) -> Path | str:
    """Clone file data when supported and keep editable files independent on every filesystem."""
    with open(source, "rb") as src, open(destination, "xb") as dst:
        try:
            fcntl.ioctl(dst.fileno(), 0x40049409, src.fileno())  # Linux FICLONE.
        except OSError as exc:
            if exc.errno not in (
                errno.EXDEV,
                errno.EOPNOTSUPP,
                errno.ENOTTY,
                errno.EINVAL,
                errno.ENOSYS,
            ):
                raise
            shutil.copyfileobj(src, dst, length=1024 * 1024)
    shutil.copystat(source, destination)
    return destination


@contextmanager
def lock_directory(path: Path) -> Iterator[None]:
    """Hold an exclusive nonblocking directory lock across input checks and publication."""
    descriptor = os.open(path, os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing {path}") from error
        yield
    finally:
        os.close(descriptor)


def publish_directory(source: Path, target: Path, *, exchange: bool) -> None:
    """Atomically exchange two directory trees or publish a new one without overwriting a peer."""
    # Linux renameat2 uses RENAME_EXCHANGE (2) and RENAME_NOREPLACE (1).
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 2 if exchange else 1):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(target))
