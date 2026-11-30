"""Finding the installed DiFfRG library and the tools needed to build against it."""

import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PREFIX = Path.home() / ".local" / "share" / "DiFfRG"
_CONFIG_SUBDIRS = (Path("lib") / "cmake" / "DiFfRG", Path("lib64") / "cmake" / "DiFfRG")
MINIMUM_CMAKE = (3, 27)

INSTALL_INSTRUCTIONS = f"""\
To install DiFfRG, run the interactive installer (see https://github.com/satfra/DiFfRG#quick-start):

    bash <(curl -s -L https://github.com/satfra/DiFfRG/raw/refs/heads/main/install_diffrg.sh)

It installs to {DEFAULT_PREFIX} by default, where it is found automatically. From a checkout of the
repository, ./install_diffrg.sh does the same; the container recipes in containers/ provide a ready
environment. If DiFfRG is installed elsewhere, set the environment variable DiFfRG_DIR to its install
prefix (the folder containing lib/cmake/DiFfRG)."""


class ToolchainError(RuntimeError):
    """DiFfRG or a tool needed to build against it is missing."""


@dataclass(frozen=True)
class DiFfRGInstall:
    """An installed DiFfRG library."""

    prefix: Path
    config_dir: Path  # the folder with DiFfRGConfig.cmake, passed to CMake as DiFfRG_DIR
    version: str
    uses_mpi: bool

    def fingerprint(self):
        """Changes whenever the installed library or its headers change (headers carry all templates)."""
        digest = hashlib.sha256(self.version.encode())
        for file in sorted(self.config_dir.glob("*.cmake")):
            digest.update(file.name.encode())
            digest.update(file.read_bytes())
        roots = [self.prefix / "include" / "DiFfRG", self.prefix / "lib", self.prefix / "lib64"]
        for root in roots:
            if not root.is_dir():
                continue
            pattern = "libDiFfRG*" if root.name.startswith("lib") else "**/*"
            for file in sorted(root.glob(pattern)):
                if file.is_file():
                    stat = file.stat()
                    digest.update(f"{file.relative_to(self.prefix)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return digest.hexdigest()


def _config_dir(candidate):
    candidate = Path(candidate).expanduser()
    for path in [candidate / sub for sub in _CONFIG_SUBDIRS] + [candidate]:
        if (path / "DiFfRGConfig.cmake").is_file():
            return path.resolve()
    return None


def _read_cmake_variable(text, name):
    match = re.search(rf'set\({name}\s+"?([^")]*)"?\)', text)
    return match.group(1).strip() if match else ""


def find_diffrg() -> DiFfRGInstall:
    """The DiFfRG install in $DiFfRG_DIR, else in ~/.local/share/DiFfRG. Raises ToolchainError if there is none."""
    searched = []
    for candidate in [os.environ.get("DiFfRG_DIR"), DEFAULT_PREFIX]:
        if not candidate:
            continue
        searched.append(str(candidate))
        config_dir = _config_dir(candidate)
        if config_dir is None:
            continue
        config = (config_dir / "DiFfRGConfig.cmake").read_text()
        version_file = config_dir / "DiFfRGConfigVersion.cmake"
        version = _read_cmake_variable(version_file.read_text(), "PACKAGE_VERSION") if version_file.is_file() else ""
        return DiFfRGInstall(
            prefix=config_dir.parents[2] if config_dir.parent.name == "cmake" else config_dir,
            config_dir=config_dir,
            version=version or "unknown",
            uses_mpi=_read_cmake_variable(config, "DiFfRG_MPI").upper() in ("ON", "TRUE", "1"),
        )
    raise ToolchainError(
        f"DiFfRG is not installed (looked for lib/cmake/DiFfRG/DiFfRGConfig.cmake in {', '.join(searched)}).\n\n"
        + INSTALL_INSTRUCTIONS
    )


def find_cmake():
    """Path of a cmake >= 3.27. Raises ToolchainError if there is none."""
    cmake = shutil.which("cmake")
    if cmake is None:
        raise ToolchainError(
            "cmake was not found on PATH. Install CMake >= 3.27 (e.g. from your package manager or `pip install "
            "cmake`); it is also needed to install DiFfRG itself."
        )
    output = subprocess.run([cmake, "--version"], capture_output=True, text=True).stdout
    match = re.search(r"(\d+)\.(\d+)", output)
    if match and tuple(int(g) for g in match.groups()) < MINIMUM_CMAKE:
        raise ToolchainError(f"{cmake} is version {match.group(0)}; DiFfRG needs CMake >= 3.27.")
    return cmake


@dataclass
class ToolchainReport:
    """What `check_toolchain` found; `ok` is True if models can be built."""

    install: DiFfRGInstall | None = None
    cmake: str | None = None
    problems: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.problems

    def __str__(self):
        lines = []
        if self.install:
            mpi = " (MPI)" if self.install.uses_mpi else ""
            lines.append(f"DiFfRG {self.install.version} at {self.install.prefix}{mpi}")
        if self.cmake:
            lines.append(f"cmake: {self.cmake}")
        lines += [f"problem: {p}" for p in self.problems]
        return "\n".join(lines) if lines else "nothing found"


def check_toolchain() -> ToolchainReport:
    """Check that DiFfRG and cmake are available to build models; print the result for details."""
    report = ToolchainReport()
    try:
        report.install = find_diffrg()
    except ToolchainError as e:
        report.problems.append(str(e))
    try:
        report.cmake = find_cmake()
    except ToolchainError as e:
        report.problems.append(str(e))
    return report


def default_jobs():
    """Parallel compile jobs: $DIFFRG_BUILD_JOBS, else the number of cores, at most 10 (each compiler process
    takes several GB)."""
    if "DIFFRG_BUILD_JOBS" in os.environ:
        value = os.environ["DIFFRG_BUILD_JOBS"]
        if not value.isdigit() or int(value) < 1:
            raise ToolchainError(f"DIFFRG_BUILD_JOBS must be a positive integer, got {value!r}.")
        return int(value)
    return max(1, min(os.cpu_count() or 1, 10))
