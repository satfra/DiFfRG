"""The discretizations, timesteppers and jacobians a model can be built with."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Discretization:
    """A spatial discretization and the C++ it needs. `{M}` in the strings is replaced by the model class."""

    name: str
    discretization: str
    assembler: str
    flowing_variables: str
    mixins: tuple
    extra_types: str = ""
    fe_order: int | None = None  # forced /discretization/fe_order, if any
    hooks: tuple = ()  # hooks only this discretization supports
    flux_reads_hessians: bool = True


DISCRETIZATIONS = {
    d.name: d
    for d in (
        Discretization(
            "CG",
            "CG::Discretization<Model, Mesh>",
            "CG::Assembler<Discretization>",
            "FE::FlowingVariables<Discretization>",
            ("def::FlowBoundaries<{M}>",),
        ),
        Discretization(
            "DG",
            "DG::Discretization<Model, Mesh>",
            "DG::Assembler<Discretization>",
            "FE::FlowingVariables<Discretization>",
            ("def::LLFFlux<{M}>", "def::FlowBoundaries<{M}>"),
        ),
        Discretization(
            "KT",
            "FV::Discretization<Model, Mesh>",
            "FV::KurganovTadmor::Assembler<Discretization, Model, Reconstructor>",
            "FV::FlowingVariables<Discretization>",
            ("{boundaries}",),
            extra_types="  using Reconstructor = def::TVDReconstructor<dim, def::MinModLimiter, double>;\n",
            fe_order=0,
            hooks=("diffusion_flux",),
            flux_reads_hessians=False,
        ),
    )
}

KT_BOUNDARIES = {
    "default": "def::FVDefaultBoundaries<{M}>",
    "origin_odd": "def::OriginOddLinearExtrapolationBoundaries<{M}>",
}

STEPPERS = {
    "IDA": "TimeStepperSUNDIALS_IDA<Assembler>",
    "IDA_ABM": "TimeStepperSUNDIALS_IDA_BoostABM<Assembler>",
}

JACOBIANS = {
    "AD": "def::AD<{M}>",
    "FE_AD": "def::FE_AD<{M}>",
}


@dataclass(frozen=True)
class BuildOptions:
    """The compile-time choices of a build."""

    discretization: str
    stepper: str = "IDA"
    jacobian: str = "AD"
    kt_boundaries: str = "default"
    build_type: str = "Release"

    def __post_init__(self):
        for value, table, what in (
            (self.discretization, DISCRETIZATIONS, "discretization"),
            (self.stepper, STEPPERS, "stepper"),
            (self.jacobian, JACOBIANS, "jacobian"),
            (self.kt_boundaries, KT_BOUNDARIES, "kt_boundaries"),
        ):
            if value not in table:
                raise ValueError(f"Unknown {what} {value!r}; choose one of {', '.join(table)}.")
        if self.kt_boundaries != "default" and self.discretization != "KT":
            raise ValueError("kt_boundaries only applies to discretization='KT'.")
