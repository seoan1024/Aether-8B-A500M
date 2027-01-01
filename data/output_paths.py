"""Protect input artifacts when writing generated files."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile


def require_new_output(*paths):
    for path in map(Path, paths):
        if path.exists():
            raise FileExistsError(f"output already exists; choose a new path: {path}")


def ensure_separate_output(output, *inputs):
    dest = Path(output)
    resolved = dest.resolve()
    for source in map(Path, inputs):
        original = source.resolve()
        if (resolved == original or (source.is_dir() and resolved.is_relative_to(original))
                or (dest.exists() and source.exists() and dest.samefile(source))):
            raise ValueError(f"output must be separate from input: {source}")
    return dest


@contextmanager
def atomic_text_output(output):
    """Publish only complete output, keeping any existing file on failure."""
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent,
                                         prefix=dest.name + ".", suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            yield stream
        os.replace(temp, dest)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
