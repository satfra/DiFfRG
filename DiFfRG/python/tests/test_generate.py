import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from DiFfRG.toolchain.cache import build_key
from DiFfRG.toolchain.install import DiFfRGInstall
from models import burgers, qm_lpa

HERE = Path(__file__).parent

_DIGEST = """
import hashlib, sys
sys.path.insert(0, {here!r})
from models import qm_lpa
files = qm_lpa().generate(discretization="CG").files
print(hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest())
"""


def test_generation_is_deterministic():
    """The build cache relies on identical sources for an identical model, also across processes."""
    digests = set()
    for seed in ("0", "1", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out = subprocess.run([sys.executable, "-c", _DIGEST.format(here=str(HERE))], env=env, capture_output=True,
                             text=True, check=True)
        digests.add(out.stdout.strip())
    assert len(digests) == 1


def test_qm_sources():
    sources = qm_lpa().generate(discretization="CG")
    hh = sources.files["model.hh"]
    assert "class QM_LPA : public def::AbstractModel<QM_LPA, Components>, public def::fRG" in hh
    assert "public def::FlowBoundaries<QM_LPA>" in hh and "public def::AD<QM_LPA>" in hh
    assert 'Lambda(config.get_double("/physical/Lambda"))' in hh
    assert "DiFfRG::fRG::TFLitimSpatial::lB<0>(" in hh
    assert "#include <DiFfRG/physics/threshold_functions/litim.hh>" in hh
    main = sources.files["main.cc"]
    assert "using Assembler = CG::Assembler<Discretization>;" in main
    assert "TimeStepperSUNDIALS_IDA<Assembler>" in main
    assert sources.overlay["physical"]["Nf"] == 2.0
    assert sources.overlay["output"] == {"hdf5": True, "vtk": False}


def test_kt_sources():
    sources = burgers().generate(discretization="KT", kt_boundaries="origin_odd")
    assert "def::OriginOddLinearExtrapolationBoundaries<Burgers>" in sources.files["model.hh"]
    assert "FV::KurganovTadmor::Assembler<Discretization, Model, Reconstructor>" in sources.files["main.cc"]
    assert sources.overlay["discretization"] == {"fe_order": 0}


def test_non_finite_constants():
    m = burgers()
    m.source(lambda x, sol: {"u": np.where(x[0] > 0.5, 1.0, np.inf)})
    assert "select(x[0] > 0.5, 1.0, INFINITY)" in m.generate(discretization="CG").files["model.hh"]

    m = burgers()
    m.source(lambda x, sol: {"u": 1.0 / (sol.functions.u - sol.functions.u)})
    with pytest.raises(ValueError, match=r"Hook source has no C\+\+ form: .*complex infinity"):
        m.generate(discretization="CG")


def test_build_key(tmp_path):
    (tmp_path / "DiFfRGConfig.cmake").write_text("set(DiFfRG_MPI OFF)")
    install = DiFfRGInstall(tmp_path, tmp_path, "1.0.0", False)
    a = qm_lpa().generate(discretization="CG")
    assert build_key(a, install) == build_key(qm_lpa().generate(discretization="CG"), install)
    assert build_key(a, install) != build_key(qm_lpa().generate(discretization="DG"), install)

    # parameter defaults are runtime values: they do not change the build
    m = qm_lpa()
    m.parameter("Nf", 3.0)
    assert build_key(m.generate(discretization="CG"), install) == build_key(a, install)

    # a reinstall of DiFfRG invalidates the build
    before = build_key(a, install)
    (tmp_path / "DiFfRGConfig.cmake").write_text("set(DiFfRG_MPI ON)")
    assert build_key(a, install) != before
