Needs["AUMP`"];
Needs["DiFfRG`CodeTools`MakeKernel`"];
Needs["DiFfRG`CodeTools`Directory`"];

(* MakeKernelGroup and the "SharedGrids" option: the generated files are checked as text here; that they
   compile and agree with separate kernels is checked against the C++ library (tests/physics/integration). *)

containsAll[text_String, patterns_List] :=
    AllTrue[patterns, StringContainsQ[text, #] &];

$groupParameters = {
    <|"Name" -> "k", "Type" -> "double", "Const" -> True|>,
    <|"Name" -> "ZA", "Type" -> "SplineInterpolator1D<double, LinearCoordinates1D<double>>", "Const" -> True|>,
    <|"Name" -> "ZB", "Type" -> "SplineInterpolator1D<double, LinearCoordinates1D<double>>", "Const" -> True|>
};

(* Generate into a fresh flow directory and return the files of flow `name` as name -> text. *)
generateFlow[name_String, make_] :=
    Module[{tmp, dir},
        tmp = FileNameJoin[{AUMPTestTempDirectory[], "generated"}];
        CreateDirectory[tmp];
        SetFlowDirectory[tmp <> "/"];
        dir = FileNameJoin[{tmp, "flows", name}];
        CreateDirectory[FileNameJoin[{dir, "src"}], CreateIntermediateDirectories -> True];
        make[];
        Association @ Map[FileNameTake[#] -> Import[#, "Text"]&, Select[FileNames["*", {dir, FileNameJoin[{dir, "src"}]}], !DirectoryQ[#]&]]
    ];

groupOf[opts___] :=
    MakeKernelGroup[
        {{ZA[p] * ZB[l1] / (l1^2 + k^2), ZA[p], "first"}, {ZB[p] * ZA[l1] * l1 / (l1^2 + k^2), "second"}},
        (* first, so that they override the defaults below: the first occurrence of an option wins *)
        opts,
        "Name" -> "grp", "Integrator" -> "DiFfRG::Integrator_p2", "d" -> 4, "Device" -> "GPU",
        "IntegrationVariables" -> {"l1"}, "Coordinates" -> {"LinearCoordinates1D<double>"}, "CoordinateArguments" -> {"p"},
        "Parameters" -> $groupParameters];

AUMPTestCase["MakeKernelGroup emits a MultiValue integrator", {"make-kernel", "group", "funkit"},
    Module[{files = generateFlow["grp", groupOf[]&]},
        AUMPCHECK[containsAll[files["grp.hh"], {
            "DiFfRG::Integrator_p2<4, DiFfRG::MultiValue<double, 2>, grp_kernel<Regulator>, DiFfRG::GPU_exec> integrator;",
            "map(const std::array<double*, 2>& dest, const LinearCoordinates1D<double>& coordinates",
            "void get(DiFfRG::MultiValue<double, 2>& dest",
            "output_names{{\"first\", \"second\"}}"}]];
        AUMPCHECK[containsAll[files["kernel.hh"], {"DiFfRG/common/multi_value.hh", "static KOKKOS_INLINE_FUNCTION DiFfRG::MultiValue<double, 2> kernel("}]];
        (* kernel() and constant() both return the pair; the body of kernel() is in kernel_impl.hh *)
        AUMPCHECKEqual[StringCount[files["kernel.hh"], "return DiFfRG::MultiValue<double, 2>("], 1];
        AUMPCHECKEqual[StringCount[files["kernel_impl.hh"], "return DiFfRG::MultiValue<double, 2>("], 1];
        AUMPCHECK[StringContainsQ[files["CT_map_1.cc"], "return integrator.map(dest, coordinates, k, ZA, ZB);"]];
    ];
];

AUMPTestCase["MakeKernelGroup with a float ComputeType still hands back double", {"make-kernel", "group", "precision", "funkit"},
    Module[{files = generateFlow["grp", groupOf["ComputeType" -> "float"]&]},
        AUMPCHECK[containsAll[files["grp.hh"], {
            "DiFfRG::MultiValue<float, 2>, grp_kernel<Regulator>",
            "map(const std::array<double*, 2>& dest",
            "void get(DiFfRG::MultiValue<double, 2>& dest"}]];
        AUMPCHECK[StringContainsQ[files["kernel_impl.hh"], "return DiFfRG::MultiValue<float, 2>("]];
    ];
];

AUMPTestCase["MakeKernelGroup map_points takes one PointSpan per output", {"make-kernel", "group", "map-points", "funkit"},
    Module[{files = generateFlow["grp", groupOf["MapPoints" -> True]&]},
        AUMPCHECK[StringContainsQ[files["grp.hh"], "map_points(const std::array<DiFfRG::PointSpan<double>, 2>& dest"]];
        AUMPCHECK[StringContainsQ[files["CT_map_points.cc"], "integrator.map_points(dest, "]];
    ];
];

AUMPTestCase["MakeKernelGroup rejects what it does not support", {"make-kernel", "group", "abort"},
    AUMPCHECKAbort[groupOf["AD" -> True]];
    AUMPCHECKAbort[groupOf["SplitKernel" -> True]];
    AUMPCHECKAbort[groupOf["Integrator" -> "DiFfRG::IntegratorLat"]];
    AUMPCHECKAbort[MakeKernelGroup[{{ZA[p], "only"}}, "Name" -> "grp"]];
    AUMPCHECKAbort[MakeKernelGroup[{{ZA[p], "same"}, {ZB[p], "same"}}, "Name" -> "grp"]];
];

AUMPTestCase["MakeKernel and MakeKernelGroup abort on an unknown option", {"make-kernel", "group", "abort"},
    AUMPCHECKAbort[groupOf["NoSuchOption" -> True]];
    AUMPCHECKAbort[MakeKernel[ZA[p], 0, "Name" -> "k", "NoSuchOption" -> True]];
    AUMPCHECKAbort[MakeKernel[ZA[p], "Name" -> "k", "NoSuchOption" -> True]];
    AUMPCHECKMessage[CheckAbort[groupOf["NoSuchOption" -> True], Null], MakeKernel::UnknownOption];
    AUMPCHECKMessage[CheckAbort[MakeKernel[ZA[p], 0, "Name" -> "k", "NoSuchOption" -> True], Null], MakeKernel::UnknownOption];
    AUMPCHECKMessage[CheckAbort[MakeKernel[ZA[p], "Name" -> "k", "NoSuchOption" -> True], Null], MakeKernel::UnknownOption];
];

AUMPTestCase["SharedGrids shares the coordinate transform and checks the grid", {"make-kernel", "shared-grids", "funkit"},
    Module[{files},
        files = generateFlow["sg", MakeKernel[ZA[l1] * ZB[l1] + ZA[p] / (l1^2 + k^2),
            "Name" -> "sg", "Integrator" -> "DiFfRG::Integrator_p2", "d" -> 4, "Device" -> "GPU",
            "IntegrationVariables" -> {"l1"}, "Coordinates" -> {"LinearCoordinates1D<double>"}, "CoordinateArguments" -> {"p"},
            "Parameters" -> $groupParameters, "SharedGrids" -> {{ZA, ZB}}]&];
        (* l1 is transformed once for ZA and ZB; p is looked up once and keeps the plain call *)
        AUMPCHECKEqual[StringCount[files["kernel_impl.hh"], ".index(l1)"], 1];
        AUMPCHECK[containsAll[files["kernel_impl.hh"], {"ZA.at(_gix1)", "ZB.at(_gix1)", "ZA(p)"}]];
        AUMPCHECK[containsAll[files["CT_map_1.cc"], {
            "#if !defined(NDEBUG) || defined(DIFFRG_CHECK_SHARED_GRIDS)",
            "DiFfRG::check_shared_grid(\"ZA, ZB\", ZA, ZB);"}]];
        (* not in get(), which is often called per point *)
        AUMPCHECK[StringFreeQ[files["CT_get.cc"], "check_shared_grid"]];
    ];
];

AUMPTestCase["Without SharedGrids nothing is shared or checked", {"make-kernel", "shared-grids", "funkit"},
    Module[{files},
        files = generateFlow["sg", MakeKernel[ZA[l1] * ZB[l1],
            "Name" -> "sg", "Integrator" -> "DiFfRG::Integrator_p2", "d" -> 4,
            "IntegrationVariables" -> {"l1"}, "Coordinates" -> {"LinearCoordinates1D<double>"}, "CoordinateArguments" -> {"p"},
            "Parameters" -> $groupParameters]&];
        AUMPCHECK[StringFreeQ[files["kernel.hh"] <> files["kernel_impl.hh"], "_gix"]];
        AUMPCHECK[StringContainsQ[files["kernel_impl.hh"], "ZA(l1)"]];
        AUMPCHECK[StringFreeQ[files["CT_map_1.cc"], "check_shared_grid"]];
    ];
];

(* "Get" -> False: a map()-only flow, without get() and the translation unit it is compiled in *)
AUMPTestCase["Get -> False emits no get()", {"make-kernel", "get"},
    Module[{files},
        files = generateFlow["ng", MakeKernel[ZA[l1] / (l1^2 + k^2),
            "Name" -> "ng", "Integrator" -> "DiFfRG::Integrator_p2", "d" -> 4, "Device" -> "GPU",
            "IntegrationVariables" -> {"l1"}, "Coordinates" -> {"LinearCoordinates1D<double>"}, "CoordinateArguments" -> {"p"},
            "Parameters" -> $groupParameters, "Get" -> False]&];
        AUMPCHECK[StringFreeQ[files["ng.hh"], "void get("]];
        AUMPCHECK[StringContainsQ[files["ng.hh"], "map(double* dest"]];
        AUMPCHECK[!KeyExistsQ[files, "CT_get.cc"]];
        AUMPCHECK[KeyExistsQ[files, "CT_map_1.cc"]];
        AUMPCHECK[StringFreeQ[files["sources.m"], "CT_get.cc"]];
    ];
];

AUMPTestCase["get() is emitted by default", {"make-kernel", "get"},
    Module[{files},
        files = generateFlow["dg", MakeKernel[ZA[l1] / (l1^2 + k^2),
            "Name" -> "dg", "Integrator" -> "DiFfRG::Integrator_p2", "d" -> 4,
            "IntegrationVariables" -> {"l1"}, "Coordinates" -> {"LinearCoordinates1D<double>"}, "CoordinateArguments" -> {"p"},
            "Parameters" -> $groupParameters]&];
        AUMPCHECK[StringContainsQ[files["dg.hh"], "void get("]];
        AUMPCHECK[StringContainsQ[files["CT_get.cc"], "integrator.get(dest, "]];
        AUMPCHECK[StringContainsQ[files["sources.m"], "CT_get.cc"]];
    ];
];

AUMPTestCase["MakeKernelGroup with Get -> False emits no get()", {"make-kernel", "group", "get", "funkit"},
    Module[{files = generateFlow["grp", groupOf["Get" -> False]&]},
        AUMPCHECK[StringFreeQ[files["grp.hh"], "void get("]];
        AUMPCHECK[!KeyExistsQ[files, "CT_get.cc"]];
    ];
];

AUMPTestCase["Get must be a Boolean", {"make-kernel", "get", "abort"},
    AUMPCHECKAbort[groupOf["Get" -> "no"]];
];

(* An interpolator parameter declared `const auto&` makes the kernel an abbreviated function template,
   which nvcc 12.8 cannot compile (internal error in check_name_hiding_by_template_parameters). The
   generator names the handle type instead; kernel_handle_t is by definition what the integrator passes. *)
AUMPTestCase["interpolator parameters are named, not auto", {"make-kernel", "group", "interpolator", "funkit"},
    Module[{files = generateFlow["grp", groupOf[]&]},
        AUMPCHECK[containsAll[files["kernel.hh"], {
            "const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, LinearCoordinates1D<double>>, double>& ZA",
            "const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, LinearCoordinates1D<double>>, double>& ZB"}]];
        AUMPCHECK[!StringContainsQ[files["kernel.hh"], "const auto& ZA"]];
        AUMPCHECK[!StringContainsQ[files["kernel.hh"], "const auto& ZB"]];
    ];
];

(* The named type must keep the precision dependence the `auto` was there for: a single-precision kernel
   still receives the single-precision copy of a double interpolator. *)
AUMPTestCase["a float kernel names the single-precision handle", {"make-kernel", "group", "interpolator", "precision", "funkit"},
    Module[{files = generateFlow["grp", groupOf["ComputeType" -> "float"]&]},
        AUMPCHECK[StringContainsQ[files["kernel.hh"],
            "const DiFfRG::kernel_handle_t<SplineInterpolator1D<double, LinearCoordinates1D<double>>, float>& ZA"]];
    ];
];

(* kernel.hh holds the complete class but only declares kernel(); its body is in kernel_impl.hh, which only the
   sources that evaluate the kernel include. constructor.cc, and everything that includes <Name>.hh, compiles
   without it. *)
AUMPTestCase["the kernel body is compiled only where the kernel is evaluated", {"make-kernel", "kernel-impl", "funkit"},
    Module[{files},
        files = generateFlow["ki", MakeKernel[ZA[l1] / (l1^2 + k^2), ZA[p],
            "Name" -> "ki", "Integrator" -> "DiFfRG::Integrator_p2", "d" -> 4, "MapPoints" -> True,
            "IntegrationVariables" -> {"l1"}, "Coordinates" -> {"LinearCoordinates1D<double>"}, "CoordinateArguments" -> {"p"},
            "Parameters" -> $groupParameters]&];
        (* the declaration names the compute type, so constructor.cc needs no body to deduce it from *)
        AUMPCHECK[StringContainsQ[files["kernel.hh"], RegularExpression[
            "static KOKKOS_INLINE_FUNCTION double kernel\\(const double& l1, const double& p, const double& k, [^;{]*\\);"]]];
        AUMPCHECK[StringFreeQ[files["kernel.hh"], "ZA(l1)"]];
        (* constant() stays in the class: provides_constant reads its return type *)
        AUMPCHECK[containsAll[files["kernel.hh"], {"static KOKKOS_INLINE_FUNCTION auto constant(", "ZA(p)"}]];
        AUMPCHECK[containsAll[files["kernel_impl.hh"], {
            "#include \"kernel.hh\"",
            "template<typename _Regulator>\nKOKKOS_INLINE_FUNCTION double ki_kernel<_Regulator>::kernel(const double& l1",
            "ZA(l1)"}]];
        AUMPCHECK[StringStartsQ[files["constructor.cc"], "#include \"../kernel.hh\""]];
        AUMPCHECK[StringFreeQ[files["constructor.cc"], "kernel_impl.hh"]];
        AUMPCHECK[StringFreeQ[files["ki.hh"], "kernel_impl.hh"]];
        Scan[AUMPCHECK[StringStartsQ[files[#], "#include \"../kernel_impl.hh\""]]&, {"CT_get.cc", "CT_map_1.cc", "CT_map_points.cc"}];
    ];
];

(* a preprocessor line of the "KernelBody", e.g. an #error that keeps an unfinished flow from building, stays
   with the body *)
AUMPTestCase["a preprocessor line of the KernelBody goes to kernel_impl.hh", {"make-kernel", "kernel-impl", "funkit"},
    Module[{files},
        files = generateFlow["kb", MakeKernel[ZA[l1], "KernelBody" -> "#error unfinished",
            "Name" -> "kb", "Integrator" -> "DiFfRG::Integrator_p2", "d" -> 4,
            "IntegrationVariables" -> {"l1"}, "Coordinates" -> {"LinearCoordinates1D<double>"}, "CoordinateArguments" -> {"p"},
            "Parameters" -> $groupParameters]&];
        AUMPCHECK[StringContainsQ[files["kernel_impl.hh"], "compute;\n  #error unfinished\n"]];
        AUMPCHECK[StringFreeQ[files["kernel.hh"], "#error"]];
    ];
];
