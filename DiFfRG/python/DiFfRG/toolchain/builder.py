"""Compiling generated sources against the installed DiFfRG."""

import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from DiFfRG.toolchain.cache import BuildLock, build_dir, build_key
from DiFfRG.toolchain.install import default_jobs, find_cmake, find_diffrg

_MAX_ERROR_LINES = 25


class BuildError(RuntimeError):
    """Compiling a model failed. `log` is the full compiler output, `sources` the generated folder."""

    def __init__(self, message, log, sources):
        super().__init__(message)
        self.log, self.sources = Path(log), Path(sources)


def _run_logged(command, log, cwd=None, verbose=False):
    """Run `command`, appending its output to `log` (and to the terminal if verbose). Returns the exit code."""
    with open(log, "a") as out:
        out.write(f"$ {' '.join(map(str, command))}\n")
        out.flush()
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            out.write(line)
            if verbose:
                sys.stdout.write(line)
        return process.wait()


def _part_at(model_hh, line):
    """The hook (or "members") a line of the generated model.hh belongs to, from its `// @hook` and
    `// @members` markers; None outside of them."""
    part = None
    for number, text in enumerate(model_hh.splitlines(), start=1):
        if number > line:
            break
        match = re.match(r"\s*// @(hook (\w+)|members)", text)
        if match:
            part = match.group(2) or "members"
        elif text.startswith("};"):
            part = None
    return part


def error_summary(log_text, src, hook_sources):
    """The first compiler errors, each pointed back to the hook (and its Python source) it comes from."""
    model_hh = (src / "model.hh").read_text() if (src / "model.hh").is_file() else ""
    lines = []
    for text in log_text.splitlines():
        if not re.search(r"\berror\b", text):
            continue
        match = re.search(r"model\.hh[:(](\d+)", text)
        part = _part_at(model_hh, int(match.group(1))) if match else None
        if part == "members":
            text += "\n    -> in the C++ given to cpp_members"
        elif part:
            text += f"\n    -> in the {part} hook ({hook_sources.get(part, 'C++ given to cpp_hook')})"
        lines.append(text)
        if len(lines) == _MAX_ERROR_LINES:
            break
    return "\n".join(lines) if lines else "\n".join(log_text.splitlines()[-_MAX_ERROR_LINES:])


def configure_and_build(src, build, install, *, jobs, build_type="Release", log, verbose=False, hook_sources=None):
    """Configure and compile the CMake project in `src`; raises BuildError on failure."""
    cmake = find_cmake()
    build.mkdir(parents=True, exist_ok=True)
    configure = [cmake, "-S", src, "-B", build, f"-DCMAKE_BUILD_TYPE={build_type}", f"-DDiFfRG_DIR={install.config_dir}"]
    for command in (configure, [cmake, "--build", build, "-j", str(jobs)]):
        if _run_logged(command, log, verbose=verbose) != 0:
            summary = error_summary(Path(log).read_text(), Path(src), hook_sources or {})
            raise BuildError(
                f"Building the model failed. Errors:\n{summary}\n\nFull log: {log}\nGenerated sources: {src}",
                log,
                src,
            )


def default_parameters(executable):
    """The parameters the executable writes with --gen-json (the generic DiFfRG defaults)."""
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run(
            [str(executable), "--gen-json", "-p", "parameter.json"], cwd=tmp, capture_output=True, text=True
        )
        file = Path(tmp) / "parameter.json"
        if result.returncode != 0 or not file.is_file():
            raise RuntimeError(f"{executable} --gen-json failed:\n{result.stdout}\n{result.stderr}")
        return json.loads(file.read_text())


def build(model, sources, *, jobs=None, rebuild=False, verbose=False):
    """Build `sources` (generated from `model`) unless an identical build is cached; returns the Executable."""
    from DiFfRG.simulation.executable import Executable

    install = find_diffrg()
    key = build_key(sources, install)
    folder = build_dir(key)
    with BuildLock(folder):
        metadata_file = folder / "metadata.json"
        if rebuild and metadata_file.exists():
            metadata_file.unlink()
        if not metadata_file.exists():
            src, log = folder / "src", folder / "build.log"
            src.mkdir(parents=True, exist_ok=True)
            for name, content in sources.files.items():
                (src / name).write_text(content)
            log.write_text("")
            start = time.time()
            if not verbose:
                print(f"Compiling {sources.model_name} (about a minute; log: {log}) ...", flush=True)
            configure_and_build(
                src,
                folder / "build",
                install,
                jobs=jobs or default_jobs(),
                build_type=sources.options.build_type,
                log=log,
                verbose=verbose,
                hook_sources=sources.hook_sources,
            )
            executable = folder / "build" / sources.model_name
            (folder / "defaults.json").write_text(json.dumps(default_parameters(executable), indent=2))
            metadata = {
                "model": sources.model_name,
                "executable": str(executable.relative_to(folder)),
                "options": asdict(sources.options),
                "diffrg_version": install.version,
                "diffrg_prefix": str(install.prefix),
                "key": key,
                "built_at": time.time(),
                "build_seconds": round(time.time() - start, 1),
            }
            metadata_file.write_text(json.dumps(metadata, indent=2))  # written last: marks the build complete
            if not verbose:
                print(f"Compiled {sources.model_name} in {metadata['build_seconds']:.0f} s.", flush=True)
    return Executable(folder, overlay=sources.overlay, parameter_types=sources.parameter_types)
