"""Verify release files in a source archive or Git checkout."""
import hashlib
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def verify(folder):
    manifest = folder / "SHA256SUMS"
    if manifest.is_symlink():
        raise ValueError("Unexpected manifest link")
    expected = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name in expected:
            raise ValueError("Duplicate file")
        expected[name] = digest
    actual = {}

    def fail(error):
        raise error

    for base, dirs, files in os.walk(folder, onerror=fail):
        for name in dirs[:] + files:
            path = Path(base, name)
            if path.is_symlink():
                raise ValueError("Unexpected link")
            if Path(base) == folder and name == ".git":
                if name in dirs:
                    dirs.remove(name)
                elif not path.is_file() or not path.read_bytes().startswith(b"gitdir: "):
                    raise ValueError("Unexpected Git metadata")
                continue
            if name in dirs:
                if name == "__pycache__" or (Path(base) == folder and name == ".venv"):
                    dirs.remove(name)
                continue
            if path == manifest or name == ".DS_Store":
                continue
            if not path.is_file():
                raise ValueError("Unexpected file type")
            actual[path.relative_to(folder).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    if expected != actual:
        raise ValueError("Missing, extra or modified release files")
    return len(actual)


if __name__ == "__main__":
    try:
        print(f"Verified {verify(root)} files")
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
