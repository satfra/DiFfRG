"""`Executable`: a compiled model, run with runtime parameters."""

import json
import subprocess
import threading
import time
import uuid
from pathlib import Path

from DiFfRG.simulation.parameters import ParameterTree, Unset, deep_merge
from DiFfRG.simulation.result import Result


class RunError(RuntimeError):
    """A simulation failed. If it wrote output before failing, that is in `result`."""

    result = None


def _encode(data):
    if isinstance(data, dict):
        return {k: _encode(v) for k, v in data.items()}
    if isinstance(data, Unset):
        return {"__unset__": data.cpp_type}
    return data


def _decode(data):
    if isinstance(data, dict):
        if set(data) == {"__unset__"}:
            return Unset(data["__unset__"])
        return {k: _decode(v) for k, v in data.items()}
    return data


class Executable:
    """A compiled model. Get one from `Model.build(...)`, or `Executable.load(folder)` for an earlier build.

    Typical use::

        params = flow.parameters()        # all runtime parameters, with defaults
        params.physical.update(Lambda=0.65, T=0.1)
        result = flow.run(params)
    """

    def __init__(self, folder, overlay=None, parameter_types=None):
        self.folder = Path(folder)
        self.metadata = json.loads((self.folder / "metadata.json").read_text())
        self.name = self.metadata["model"]
        self.path = self.folder / self.metadata["executable"]
        # The overlay (model parameters and their defaults) can change without a rebuild; the last one is kept.
        overlay_file = self.folder / "overlay.json"
        if overlay is None:
            stored = json.loads(overlay_file.read_text())
            overlay, parameter_types = _decode(stored["values"]), stored["types"]
        else:
            overlay_file.write_text(json.dumps({"values": _encode(overlay), "types": parameter_types}, indent=2))
        self._overlay, self._parameter_types = overlay, parameter_types or {}

    @classmethod
    def load(cls, folder):
        """The build in `folder` (a folder of the build cache), with the parameters of its last build call."""
        return cls(folder)

    def __repr__(self):
        return f"Executable({self.name!r}, {self.path})"

    def parameters(self) -> ParameterTree:
        """All runtime parameters with their defaults; entries shown as <unset> must be set before running."""
        defaults = json.loads((self.folder / "defaults.json").read_text())
        return ParameterTree(deep_merge(defaults, self._overlay), self._parameter_types)

    def write_parameter_file(self, path, params=None):
        """Write `params` (default: `parameters()`) as a .json or .toml parameter file for the executable."""
        params = params or self.parameters()
        path = Path(path)
        path.write_text(params.to_toml() if path.suffix == ".toml" else params.to_json())
        return path

    def export(self, directory, params=None):
        """Write the generated C++ project and a parameter.toml to `directory`, to continue by hand in C++.

        `params` (default: `parameters()`) must have all entries set. Build it like any DiFfRG application:
        cmake -S <directory> -B <directory>/build && cmake --build <directory>/build.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for file in (self.folder / "src").iterdir():
            (directory / file.name).write_text(file.read_text())
        self.write_parameter_file(directory / "parameter.toml", params)
        return directory

    def run(self, params=None, name=None, *, folder=None, verbose=False, timeout=None) -> Result:
        """Run the simulation and return its Result. Raises RunError if it fails.

        Args:
            params: a ParameterTree (default: `parameters()`); all entries must be set.
            name: name of the run, used for its output files. Default: model name, time and a random suffix.
            folder: where the output goes. Default: ./diffrg_runs/<model>.
            verbose: print the simulation's output while it runs (it always goes to <name>.stdout.log).
            timeout: seconds after which the run is stopped.
        """
        params = (params or self.parameters()).copy()
        missing = params.missing()
        if missing:
            raise RunError(
                f"Set these parameters before running: {', '.join(missing)}. E.g. params['{missing[0]}'] = ..."
            )
        folder = Path(folder or Path.cwd() / "diffrg_runs" / self.name).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        if name is None:
            name = f"{self.name}_{time.strftime('%Y%m%d-%H%M%S')}_{uuid.uuid4().hex[:6]}"
        params.output.folder = str(folder) + "/"
        params.output.name = name

        h5 = folder / f"{name}.h5"
        h5.unlink(missing_ok=True)  # never mistake an earlier run's output for this one's
        parameter_file = folder / f"{name}.parameter.json"
        parameter_file.write_text(params.to_json())
        log = folder / f"{name}.stdout.log"
        returncode = _run_logged([str(self.path), "-p", str(parameter_file)], folder, log, verbose, timeout)

        def failure(what):
            tail = "".join(log.read_text().splitlines(keepends=True)[-30:])
            return RunError(f"{what} End of {log}:\n{tail}")

        if returncode is None:
            raise failure(f"The simulation was stopped after the timeout of {timeout} s.")
        if not h5.is_file():
            raise failure(f"The simulation wrote no output (exit code {returncode}).")
        result = Result(h5, returncode=returncode, log=log)
        if returncode != 0 or result.crashed:
            error = failure(f"The simulation failed (exit code {returncode}); its partial output is error.result.")
            error.result = result
            raise error
        return result


def _run_logged(command, cwd, log, verbose, timeout):
    """Run `command`, writing its output to `log` (and the terminal if verbose). Returns the exit code, or None
    if it was stopped after `timeout` seconds."""
    with open(log, "w") as out:
        process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def copy():
            for line in process.stdout:
                out.write(line)
                if verbose:
                    print(line, end="", flush=True)

        reader = threading.Thread(target=copy, daemon=True)
        reader.start()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            reader.join()
            return None
        reader.join()
        return process.returncode
