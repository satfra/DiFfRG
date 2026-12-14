import tomllib

import pytest

from DiFfRG.simulation.parameters import ParameterTree, Unset, deep_merge


def tree():
    return ParameterTree(
        {
            "physical": {"Lambda": Unset(), "T": 0.0, "Nc": 3.0},
            "discretization": {
                "fe_order": 3,
                "EoM_patch_direction": [],  # list-valued, as in DiFfRG's defaults
                "EoM_patch_parity": [],
                "grid": {"x_grid": "0:0.1:1"},
            },
            "output": {"hdf5": True},
        }
    )


def test_attribute_and_path_access():
    t = tree()
    t.physical.T = 0.1
    t["/discretization/fe_order"] = 2
    t.discretization.grid.x_grid = "0:0.01:1"
    assert t["/physical/T"] == 0.1 and t.discretization.fe_order == 2
    assert t["discretization"]["grid"]["x_grid"] == "0:0.01:1"


def test_declared_types_are_kept():
    t = ParameterTree({"physical": {"Nc": 3.0, "N": Unset("uint"), "flag": True}}, {"/physical/Nc": "double",
                                                                                    "/physical/N": "uint"})
    t.physical.Nc = 3
    assert isinstance(t.physical.Nc, float)
    t.physical.N = 2
    with pytest.raises(TypeError):
        t.physical.N = -1  # still a uint after the first value
    with pytest.raises(TypeError):
        t.physical.N = 0.5
    t.physical.N = 4.0
    assert t.physical.N == 4 and isinstance(t.physical.N, int)
    with pytest.raises(TypeError):
        t.physical.flag = 1
    assert t.copy()._types == t._types


def test_undeclared_numbers_take_any_number():
    t = tree()
    t.discretization.fe_order = 2
    t.discretization.fe_order = 1.5  # DiFfRG's defaults do not say whether a number is an integer
    with pytest.raises(TypeError):
        t.discretization.fe_order = "2"
    with pytest.raises(TypeError):
        t.output.hdf5 = 1


def test_lists():
    t = tree()
    t.discretization.EoM_patch_direction = (1, 0)
    t["/discretization/EoM_patch_parity"] = [(1, -1), [0, 1]]
    assert t.discretization.EoM_patch_direction == [1, 0]
    assert t.discretization.EoM_patch_parity == [[1, -1], [0, 1]]
    with pytest.raises(TypeError, match="takes a list"):
        t.discretization.EoM_patch_direction = 1
    with pytest.raises(TypeError, match="list entry"):
        t.discretization.EoM_patch_direction = [None]
    with pytest.raises(TypeError):
        t.discretization.fe_order = [1]


def test_unknown_entries():
    t = tree()
    with pytest.raises(KeyError, match="Did you mean 'T'"):
        t.physical.Tt = 1.0
    t.set("/physical/new", 1.0, create=True)
    assert t.physical.new == 1.0


def test_missing_and_serialization():
    t = tree()
    assert t.missing() == ["/physical/Lambda"]
    with pytest.raises(ValueError, match="Lambda"):
        t.to_json()
    t.physical.update(Lambda=0.6, T=0.2)
    assert tomllib.loads(t.to_toml()) == t.to_dict()
    t.discretization.EoM_patch_parity = [[1, -1], [0, 1]]
    assert tomllib.loads(t.to_toml()) == t.to_dict()


def test_copy_is_independent():
    t = tree()
    c = t.copy()
    c.physical.T = 5.0
    assert t.physical.T == 0.0


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}, "d": 4}) == {"a": {"b": 1, "c": 3}, "d": 4}
