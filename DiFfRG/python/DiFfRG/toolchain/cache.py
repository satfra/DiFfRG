"""The build cache: one folder per distinct (generated sources, build options, installed DiFfRG)."""

import fcntl
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

# Bump when the generated C++ changes meaning without changing its text (e.g. a template fix).
GENERATOR_VERSION = "1"


def cache_root() -> Path:
    """$DIFFRG_CACHE_DIR, else $XDG_CACHE_HOME/DiFfRG/builds, else ~/.cache/DiFfRG/builds."""
    if os.environ.get("DIFFRG_CACHE_DIR"):
        return Path(os.environ["DIFFRG_CACHE_DIR"]).expanduser()
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "DiFfRG" / "builds"


def build_key(sources, install) -> str:
    """Hash of everything that determines the compiled binary."""
    digest = hashlib.sha256(GENERATOR_VERSION.encode())
    for name in sorted(sources.files):
        digest.update(name.encode() + b"\0" + sources.files[name].encode() + b"\0")
    digest.update(json.dumps(asdict(sources.options), sort_keys=True).encode())
    digest.update(install.fingerprint().encode())
    return digest.hexdigest()


def build_dir(key) -> Path:
    return cache_root() / key[:16]


class BuildLock:
    """Exclusive lock on a build folder, so that concurrent processes do not build the same model twice."""

    def __init__(self, directory: Path):
        self.path = Path(directory) / ".lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w")
        fcntl.flock(self._file, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self._file, fcntl.LOCK_UN)
        self._file.close()


def list_builds():
    """[(folder, metadata)] of all complete builds, newest first."""
    builds = []
    root = cache_root()
    if root.is_dir():
        for folder in root.iterdir():
            meta = folder / "metadata.json"
            if meta.is_file():
                builds.append((folder, json.loads(meta.read_text())))
    return sorted(builds, key=lambda b: b[1].get("built_at", 0), reverse=True)


def clear_builds(older_than_days=None):
    """Delete cached builds (all, or those built more than `older_than_days` ago). Returns the deleted folders."""
    root = cache_root()
    if not root.is_dir():
        return []
    deleted = []
    now = time.time()
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        # The lock file stays, so that a build waiting for it locks the same file.
        with BuildLock(folder):
            # Read the age under the lock: a build in progress has no metadata yet.
            meta = folder / "metadata.json"
            if older_than_days is not None and meta.is_file():
                built_at = json.loads(meta.read_text()).get("built_at", 0)
                if now - built_at < older_than_days * 86400:
                    continue
            for entry in folder.iterdir():
                if entry.name != ".lock":
                    shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
        deleted.append(folder)
    return deleted
