import h5py
import numpy as np

from DiFfRG.file_io.hdf5 import get_config_from_hdf5, read_meta
from DiFfRG.phasediagram import sim_exists
from DiFfRG.simulation.result import Result


def write_run(path):
    """An .h5 file in the layout DiFfRG writes (see output_session.hh)."""
    with h5py.File(path, "w") as f:
        f.attrs["finished"] = 1
        f.attrs["crashed"] = 0
        f.create_group("config/physical").attrs["Lambda"] = 2.0
        grid = f.create_group("config/discretization/grid")
        grid.attrs["x_grid"] = "0:0.5:1"
        f["config/discretization"].attrs["fe_order"] = 3
        s = f.create_group("scalars")
        s["time"] = np.array([0.0, 1.0])
        s["sigma"] = np.array([0.1, 0.09])
        for i, t in enumerate([0.0, 1.0]):
            g = f.create_group(f"FE/{i:06d}")
            g.attrs["time"] = t
            g["nodes"] = np.array([[0.0], [0.5], [0.5], [1.0]])
            g["u"] = np.array([1.0, 2.0, 2.0, 3.0]) * (i + 1)
            g["u_dot"] = np.zeros(4)
            g["u_residual"] = np.zeros(4)


def test_result(tmp_path):
    path = tmp_path / "run.h5"
    write_run(path)
    r = Result(path)
    assert r.finished and not r.crashed
    assert list(r.functions) == ["u"]
    final = r.functions["u"].final()
    assert final.t == 1.0 and final.values[-1] == 6.0
    x, values = final.sorted_unique()
    assert x[:, 0].tolist() == [0.0, 0.5, 1.0] and values.tolist() == [2.0, 4.0, 6.0]
    assert np.allclose(r.k, 2.0 * np.exp(-np.array([0.0, 1.0])))
    assert r.params["discretization"]["grid"]["x_grid"] == "0:0.5:1"


def test_nested_config_is_read(tmp_path):
    path = tmp_path / "run.h5"
    write_run(path)
    config = get_config_from_hdf5(path)
    assert config["discretization"] == {"fe_order": 3, "grid": {"x_grid": "0:0.5:1"}}
    assert read_meta(path)[0] == config


def test_sim_exists():
    class Sim:
        params = {"physical": {"T": 0.1, "muq": 0.2}}

    assert sim_exists([Sim()], [["physical/T", 0.1], ["physical/muq", 0.2]])
    assert not sim_exists([Sim()], [["physical/T", 0.3]])
