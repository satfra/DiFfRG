# Python API

The DiFfRG Python package defines models in Python (see
[Models in Python](getting_started/python_models.md)) and collects tools for analysing the results of
DiFfRG simulations:

- `DiFfRG.model` — define a model in Python; `DiFfRG.Model` compiles and runs it.
- `DiFfRG.file_io` — read simulation output (VTK / HDF5 / CSV).
- `DiFfRG.plot` — plotting helpers built on matplotlib.
- `DiFfRG.phasediagram` — run parameter scans / phase-diagram sweeps from Python.
- `DiFfRG.utilities` — assorted helpers.

## Installation

```shell
pip install "git+https://github.com/satfra/DiFfRG.git#subdirectory=DiFfRG/python"
```

An installed DiFfRG also carries the package of its own version:

```shell
pip install $HOME/.local/share/DiFfRG/python
```

The full API reference below is generated automatically from the package
docstrings.

```{toctree}
:maxdepth: 2

API Reference <autoapi/DiFfRG/index>
```
