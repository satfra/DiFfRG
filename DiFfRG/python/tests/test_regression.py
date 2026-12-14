"""Python models against the hand-written tutorials they reproduce. Compiles both: slow."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from DiFfRG.simulation import ParameterTree, Result
from DiFfRG.toolchain.builder import configure_and_build
from DiFfRG.toolchain.cache import BuildLock, cache_root
from DiFfRG.toolchain.install import default_jobs, find_diffrg
from models import every_hook, qm_lpa, tut5

pytestmark = [pytest.mark.slow, pytest.mark.needs_diffrg]

TUTORIALS = Path(__file__).resolve().parents[3] / "Tutorials"


def build_tutorial(name):
    """Build Tutorials/<name> once per installed DiFfRG; returns the executable."""
    install = find_diffrg()
    folder = cache_root() / "tutorials" / f"{name}-{install.fingerprint()[:16]}"
    executable = folder / "build" / name
    with BuildLock(folder):
        if not executable.is_file():
            log = folder / "build.log"
            log.write_text("")
            configure_and_build(TUTORIALS / name, folder / "build", install, jobs=default_jobs(), log=log)
    return executable


def run_reference(executable, params, folder, name):
    params = params.copy()
    params.output.folder, params.output.name = str(folder) + "/", name
    file = folder / f"{name}.json"
    file.write_text(params.to_json())
    subprocess.run([str(executable), "-p", str(file)], cwd=folder, check=True, capture_output=True)
    return Result(folder / f"{name}.h5")


def assert_same_flow(a, b, rtol):
    assert a.finished and b.finished
    fa, fb = a.functions["u"], b.functions["u"]
    assert len(fa) == len(fb)
    assert np.allclose(fa.times, fb.times)
    for frame_a, frame_b in zip(fa, fb):
        assert np.array_equal(frame_a.x, frame_b.x)
        np.testing.assert_allclose(frame_a.values, frame_b.values, rtol=rtol, atol=1e-10)


def test_tut2(tmp_path):
    reference = build_tutorial("tut2")
    params = ParameterTree(json.loads((TUTORIALS / "tut2" / "parameter.json").read_text()))
    params.timestepping.final_time = 1.0
    params.set("/output/hdf5", True, create=True)
    params.set("/output/vtk", False, create=True)

    expected = run_reference(reference, params, tmp_path, "reference")
    result = qm_lpa().build(discretization="CG", stepper="IDA").run(params, "python", folder=tmp_path)
    assert_same_flow(result, expected, rtol=1e-6)


def test_tut5(tmp_path):
    """KT with a diffusion flux, a variable, extractors at a C++ extractor_point and HDF5 readouts."""
    import tomllib

    reference = build_tutorial("tut5")
    config = tomllib.loads((TUTORIALS / "tut5" / "parameter.toml").read_text())
    config["timestepping"]["final_time"] = 2.0
    config["output"].update(hdf5=True, vtk=False)
    expected = run_reference(reference, ParameterTree(config), tmp_path, "reference")

    # the Python model reads the detector knobs from /physical (tut5 has them in /shock) and has T
    config["physical"].update(config.pop("shock"), T=0.0)
    flow = tut5().build(discretization="KT", stepper="IDA_ABM")
    result = flow.run(ParameterTree(config), "python", folder=tmp_path)

    assert_same_flow(result, expected, rtol=1e-5)
    assert set(result.scalars) == set(expected.scalars)
    for name, values in expected.scalars.items():
        # A is integrated explicitly (ABM) and coupled to IDA's adaptive steps, so it moves by ~6e-5 when the
        # step sequence changes at all: perturbing the reference's own initial dt by 1e-4 does the same.
        rtol = 2e-4 if name == "A" else 1e-5
        np.testing.assert_allclose(result.scalars[name], values, rtol=rtol, atol=1e-10, err_msg=name)


@pytest.mark.parametrize("discretization", ["CG", "DG", "KT"])
@pytest.mark.parametrize("jacobian", ["AD", "FE_AD"])
def test_every_hook_compiles_and_runs(tmp_path, discretization, jacobian):
    flow = every_hook(discretization).build(discretization=discretization, stepper="IDA", jacobian=jacobian)
    params = flow.parameters()
    params.physical.Lambda = 1.0
    params.discretization.grid.x_grid = "0:0.05:1"
    params.timestepping.final_time = 0.2
    result = flow.run(params, folder=tmp_path)
    assert result.finished, result.log.read_text()[-2000:]
    assert {"x0", "c", "u0"} <= set(result.scalars)
    assert set(result.functions) == {"u", "w"}
