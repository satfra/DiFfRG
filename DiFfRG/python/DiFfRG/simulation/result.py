"""`Result`: the output of one simulation run, read from its HDF5 file."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from DiFfRG.file_io.hdf5 import get_config_from_hdf5


@dataclass
class Frame:
    """One output step of an FE function: values at the nodes x (shape (n_nodes, dim)) at RG time t."""

    t: float
    x: np.ndarray
    values: np.ndarray

    def sorted_unique(self):
        """(x, values) sorted along the first coordinate, with duplicate nodes (shared by cells) removed."""
        order = np.lexsort(self.x.T[::-1])
        x, values = self.x[order], self.values[order]
        keep = np.ones(len(x), dtype=bool)
        keep[1:] = np.any(np.diff(x, axis=0) != 0, axis=1)
        return x[keep], values[keep]


class FunctionSeries:
    """All output steps of one FE function. `series[i]` is a Frame, `series.final()` the last one."""

    def __init__(self, file, name, groups, times):
        self._file, self.name, self._groups = file, name, groups
        self.times = np.asarray(times)

    def __len__(self):
        return len(self._groups)

    def __getitem__(self, i):
        group = self._groups[i]
        with h5py.File(self._file, "r") as f:
            g = f["FE"][group]
            return Frame(float(g.attrs["time"]), g["nodes"][()], g[self.name][()])

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def final(self):
        return self[len(self) - 1]

    def __repr__(self):
        return f"FunctionSeries({self.name!r}, {len(self)} frames, t = {self.times[0]:g} .. {self.times[-1]:g})"


def _function_names(datasets):
    """The FE functions among the datasets of an /FE frame: not the nodes, nor u_dot / u_residual of a u."""
    present = set(datasets)

    def derived(name):
        return any(name.endswith(s) and name[: -len(s)] in present for s in ("_dot", "_residual"))

    return [n for n in datasets if n != "nodes" and not derived(n)]


class Result:
    """The output of a run.

    Attributes:
        path: the HDF5 file.
        params: the parameters the run used (nested dict).
        scalars: {name: array over output steps} of the readouts, plus "time".
        functions: {name: FunctionSeries} of the FE functions.
        finished: whether the run reached its final time; crashed: whether it ended by an exception.
        returncode: exit code of the executable, if it was run from Python.
        log: its output, if it was run from Python.
    """

    def __init__(self, path, *, returncode=None, log=None):
        self.path = Path(path)
        self.returncode, self.log = returncode, log
        self.params = get_config_from_hdf5(self.path)
        with h5py.File(self.path, "r") as f:
            # DiFfRG marks a crashed run as finished too: it closed its output after the exception.
            self.crashed = bool(f.attrs.get("crashed", 0))
            self.finished = bool(f.attrs.get("finished", 0)) and not self.crashed
            self.scalars = {k: v[()] for k, v in f["scalars"].items()} if "scalars" in f else {}
            groups = sorted(f["FE"], key=int) if "FE" in f else []
            times = [float(f["FE"][g].attrs["time"]) for g in groups]
            names = _function_names(list(f["FE"][groups[0]])) if groups else []
        self.functions = {name: FunctionSeries(self.path, name, groups, times) for name in names}

    @property
    def k(self):
        """The RG scale k = Lambda exp(-t) at the readout steps (needs a readout hook)."""
        if "time" not in self.scalars:
            raise ValueError("The run has no readouts, so no readout steps; see functions[name].times instead.")
        return self.params["physical"]["Lambda"] * np.exp(-np.asarray(self.scalars["time"]))

    def __repr__(self):
        state = "finished" if self.finished else ("crashed" if self.crashed else "not finished")
        return f"Result({self.path.name}, {state}, functions={list(self.functions)}, scalars={list(self.scalars)})"
