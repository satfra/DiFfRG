r'''
# The DiFfRG python package

The DiFfRG python package is a collection of tools for the analysis of results from simulations created with [DiFfRG](https://github.com/satfra/DiFfRG).

# Installation

```shell
pip install "git+https://github.com/satfra/DiFfRG.git#subdirectory=DiFfRG/python"
```

An installed DiFfRG also carries the package of its own version:

```shell
pip install $HOME/.local/share/DiFfRG/python
```

# Usage

The DiFfRG python package provides a number of modules that can be used to analyze the results of DiFfRG simulations. The main modules are:

- `DiFfRG.file_io`: read DiFfRG simulation results from files
- `DiFfRG.plot`: plotting tools
- `DiFfRG.phasediagram`: tools to run DiFfRG simulations with different parameters directly from python
- `DiFfRG.parallel`: run an analysis over many simulations at once, and remember the results
- `DiFfRG.model`: define a model in Python (`DiFfRG.Model`); it is compiled to C++ and run from Python

'''
import importlib as _importlib

# The model front-end (sympy) is imported on first use, so that the analysis tools stay light.
_LAZY_EXPORTS = {
    "Model": "DiFfRG.model",
    "cpp": "DiFfRG.model",
    "TraceError": "DiFfRG.model",
    "Executable": "DiFfRG.simulation",
    "ParameterTree": "DiFfRG.simulation",
    "Result": "DiFfRG.simulation",
    "check_toolchain": "DiFfRG.toolchain",
}


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        return getattr(_importlib.import_module(_LAZY_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY_EXPORTS))
