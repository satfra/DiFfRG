Needs["AUMP`"];
Needs["DiFfRG`CodeTools`Utils`"];

sortKeys[assoc_] := Association[SortBy[Normal[assoc], First]];

$ADReplacements = {
    "double" -> "autodiff::real",
    "complex" -> "complex<autodiff::real>"
};

AUMPTestCase["appendDefaultAssociation supplies all defaults", {"make-kernel", "parameters"},
    AUMPCHECKEqual[
        sortKeys[appendDefaultAssociation[<||>]],
        sortKeys[<|"Type" -> "double", "Reference" -> True, "Const" -> True|>]
    ];
];

AUMPTestCase["appendDefaultAssociation preserves a custom type", {"make-kernel", "parameters"},
    AUMPCHECKEqual[
        sortKeys[appendDefaultAssociation[<|"Type" -> "float"|>]],
        sortKeys[<|"Type" -> "float", "Reference" -> True, "Const" -> True|>]
    ];
];

AUMPTestCase["appendDefaultAssociation preserves explicit flags", {"make-kernel", "parameters"},
    AUMPCHECKEqual[
        sortKeys[appendDefaultAssociation[<|"Type" -> "float", "Reference" -> False, "Const" -> False|>]],
        sortKeys[<|"Type" -> "float", "Reference" -> False, "Const" -> False|>]
    ];
];

AUMPTestCase["appendDefaultAssociation preserves extra keys", {"make-kernel", "parameters"},
    AUMPCHECKEqual[
        sortKeys[appendDefaultAssociation[<|"Extra" -> "Value"|>]],
        sortKeys[<|"Type" -> "double", "Reference" -> True, "Const" -> True, "Extra" -> "Value"|>]
    ];
];

AUMPTestCase["appendDefaultAssociation combines custom types and extra keys", {"make-kernel", "parameters"},
    AUMPCHECKEqual[
        sortKeys[appendDefaultAssociation[<|"Type" -> "float", "Extra" -> "Value"|>]],
        sortKeys[<|"Type" -> "float", "Reference" -> True, "Const" -> True, "Extra" -> "Value"|>]
    ];
];

AUMPTestCase["appendDefaultAssociation rejects a non-Association", {"make-kernel", "parameters", "abort"},
    AUMPCHECKAbort[appendDefaultAssociation["bad"]];
];

AUMPTestCase["processParameters rejects a non-List first argument", {"make-kernel", "parameters", "abort"},
    AUMPCHECKAbort[processParameters["bad", {}]];
];

AUMPTestCase["processParameters applies AD replacements", {"make-kernel", "parameters", "ad"},
    AUMPCHECKEqual[
        Map[
            sortKeys,
            processParameters[
                {
                    <|"Name" -> "p1", "Type" -> "double", "AD" -> True|>,
                    <|"Name" -> "p2", "Type" -> "complex", "AD" -> True|>
                },
                $ADReplacements
            ],
            {2}
        ],
        Map[
            sortKeys,
            {
                {
                    <|"AD" -> True, "Name" -> "p1", "Type" -> "double", "Reference" -> True, "Const" -> True|>,
                    <|"AD" -> True, "Name" -> "p2", "Type" -> "complex", "Reference" -> True, "Const" -> True|>
                },
                {
                    <|"AD" -> True, "Name" -> "p1", "Type" -> "autodiff::real", "Reference" -> True, "Const" -> True|>,
                    <|"AD" -> True, "Name" -> "p2", "Type" -> "complex<autodiff::real>", "Reference" -> True, "Const" -> True|>
                }
            },
            {2}
        ]
    ];
];

AUMPTestCase["processParameters handles empty input", {"make-kernel", "parameters"},
    AUMPCHECKEqual[processParameters[{}, {}], {{}, {}}];
];

AUMPTestCase["GetStandardKernelDefinitions returns compiler-inlineable definitions", {"make-kernel", "funkit"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECK[
        ListQ[GetStandardKernelDefinitions[]] &&
            Length[GetStandardKernelDefinitions[]] === 6 &&
            AllTrue[GetStandardKernelDefinitions[], Not @ FreeQ[#, "static KOKKOS_INLINE_FUNCTION"] &] &&
            AllTrue[GetStandardKernelDefinitions[], FreeQ[#, "static KOKKOS_FORCEINLINE_FUNCTION"] &]
    ];
];

(* KernelTraits: the C++ detectors read false for a missing trait, so check the emitted members *)
AUMPTestCase["KernelTraits emits a bare name as a true trait", {"make-kernel", "kernel-traits"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKEqual[
        DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{"matsubara_finite_extent"}],
        {"static constexpr bool matsubara_finite_extent = true;"}
    ];
];

AUMPTestCase["KernelTraits honours an explicit Boolean", {"make-kernel", "kernel-traits"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKEqual[
        DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{"matsubara_split" -> True, "matsubara_even" -> False}],
        {"static constexpr bool matsubara_split = true;", "static constexpr bool matsubara_even = false;"}
    ];
];

AUMPTestCase["KernelTraits emits nothing by default", {"make-kernel", "kernel-traits"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKEqual[DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{}], {}];
];

AUMPTestCase["KernelTraits deduplicates", {"make-kernel", "kernel-traits"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKEqual[
        DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{"matsubara_split", "matsubara_split"}],
        {"static constexpr bool matsubara_split = true;"}
    ];
];

AUMPTestCase["KernelTraits aborts on a name that is not a C++ identifier", {"make-kernel", "kernel-traits", "abort"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKAbort[DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{"not an identifier"}]];
];

AUMPTestCase["KernelTraits aborts on a non-Boolean value", {"make-kernel", "kernel-traits", "abort"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKAbort[DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{"matsubara_split" -> "yes"}]];
];

AUMPTestCase["KernelTraits emits a list as a std::array", {"make-kernel", "kernel-traits"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKEqual[
        DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{"lattice_even" -> {True, False}, "lattice_permutation_blocks" -> {0, 1, 1}}],
        {"static constexpr std::array<bool, 2> lattice_even{{true, false}};",
         "static constexpr std::array<int, 3> lattice_permutation_blocks{{0, 1, 1}};"}
    ];
    AUMPCHECKAbort[DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{"lattice_even" -> {}}]];
    AUMPCHECKAbort[DiFfRG`CodeTools`MakeKernel`Private`kernelTraitMembers[{"lattice_even" -> {True, 1}}]];
];

(* LatticeSymmetries: the evenness and exchange checks behind lattice_even and lattice_permutation_blocks *)
latticeTraits[expr_, given_ : {}] :=
    DiFfRG`CodeTools`MakeKernel`Private`latticeSymmetryTraits[expr, {"q0", "q1", "q2", "q3"}, given];

AUMPTestCase["LatticeSymmetries finds an isotropic kernel", {"make-kernel", "lattice"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKEqual[
        latticeTraits[1 / (m2 + Sin[q0 / 2]^2 + Sin[q1 / 2]^2 + Sin[q2 / 2]^2 + Sin[q3 / 2]^2)],
        {"lattice_even" -> {True, True, True, True}, "lattice_permutation_blocks" -> {0, 0, 0, 0}}
    ];
];

AUMPTestCase["LatticeSymmetries finds odd axes and partial blocks", {"make-kernel", "lattice"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKEqual[
        latticeTraits[q0^3 + q1^2 q2^2 + Cos[q3]],
        {"lattice_even" -> {False, True, True, True}, "lattice_permutation_blocks" -> {0, 1, 1, 2}}
    ];
    (* a list of outputs is symmetric only where every output is *)
    AUMPCHECKEqual[
        latticeTraits[{q1^2 + q2^2 + q3^2, q1 q2 q3^2}],
        {"lattice_even" -> {True, False, False, True}, "lattice_permutation_blocks" -> {0, 1, 1, 2}}
    ];
];

AUMPTestCase["LatticeSymmetries keeps axes of different boundary conditions apart", {"make-kernel", "lattice"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKEqual[
        latticeTraits[q0^2 + q1^2 + q2^2 + q3^2, {"lattice_antiperiodic" -> {True, False, False, False}}],
        {"lattice_even" -> {True, True, True, True}, "lattice_permutation_blocks" -> {0, 1, 1, 1}}
    ];
    (* a given trait is neither checked nor emitted again *)
    AUMPCHECKEqual[
        latticeTraits[q0^2 + q1^2 + q2^2 + q3^2, {"lattice_even" -> {False, True, True, True}}],
        {"lattice_permutation_blocks" -> {0, 1, 1, 1}}
    ];
];

(* SplitKernelHeader: what leaves the class, what stays, conditionals and namespaces around the definitions *)
$splitTestHeader = "#pragma once

#include \"x.hh\"

namespace DiFfRG
{
  template <typename _Regulator> class t_kernel
  {
  public:
    using Regulator = _Regulator;
    static constexpr bool has_split = true;

#if A == 1
    // clang-format off
    static KOKKOS_INLINE_FUNCTION double kernel(const double &x, const double &k)
    // clang-format on
    {
      return RB(k, x) * x;
    }
#else
    static KOKKOS_INLINE_FUNCTION double kernel(const double &x, const double &k)
    {
      return x;
    }
#endif

    template <typename T> static KOKKOS_FUNCTION auto helper(const T &x) { return x * 2; }

    static inline int defaulted(int a = 1) { return a; }

    static KOKKOS_INLINE_FUNCTION auto constant(const double &k) { return k; }

  private:
    static KOKKOS_INLINE_FUNCTION auto RB(const auto &k2, const auto &p2) { return Regulator::RB(k2, p2); }
  };
} // namespace DiFfRG
using DiFfRG::t_kernel;
";

AUMPTestCase["SplitKernelHeader declares the public static functions and defines them out of the class", {"make-kernel", "kernel-impl"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    Module[{header, impl},
        {header, impl} = SplitKernelHeader[$splitTestHeader];
        AUMPCHECKStringContainsAll[header, {
            "    // clang-format off\n    static KOKKOS_INLINE_FUNCTION double kernel(const double &x, const double &k);\n    // clang-format on\n#else\n",
            "#else\n    static KOKKOS_INLINE_FUNCTION double kernel(const double &x, const double &k);\n#endif",
            "    template <typename T>\n    static inline KOKKOS_FUNCTION auto helper(const T &x);",
            (* a default argument, constant(), data members and the private helpers stay *)
            "static constexpr bool has_split = true;",
            "    static inline int defaulted(int a = 1) { return a; }",
            "    static KOKKOS_INLINE_FUNCTION auto constant(const double &k) { return k; }",
            "  private:\n    static KOKKOS_INLINE_FUNCTION auto RB(const auto &k2, const auto &p2) { return Regulator::RB(k2, p2); }"}];
        AUMPCHECK[StringFreeQ[header, "return RB(k, x) * x;"]];
        AUMPCHECK[StringStartsQ[impl, "#pragma once\n\n#include \"kernel.hh\"\n\nnamespace DiFfRG\n{\n#if A == 1\n"]];
        AUMPCHECKStringContainsAll[impl, {
            "template <typename _Regulator>\nKOKKOS_INLINE_FUNCTION double t_kernel<_Regulator>::kernel(const double &x, const double &k)\n{\n  return RB(k, x) * x;\n}\n\n#else\n\n",
            "{\n  return x;\n}\n\n#endif\n\n",
            "template <typename _Regulator>\ntemplate <typename T>\ninline KOKKOS_FUNCTION auto t_kernel<_Regulator>::helper(const T &x)\n{ return x * 2; }\n}\n"}];
        AUMPCHECK[StringFreeQ[impl, "defaulted" | "constant" | "Regulator::RB"]];
    ];
];

AUMPTestCase["SplitKernelHeader leaves a header without a kernel class whole", {"make-kernel", "kernel-impl"},
    AUMPAssume[Length @ PacletFind["FunKit"] > 0, "FunKit is not installed"];
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKMessage[SplitKernelHeader["#error not a kernel\n"], SplitKernelHeader::fallback];
    AUMPCHECKEqual[Quiet[SplitKernelHeader["#error not a kernel\n"]], {"#error not a kernel\n", "#pragma once\n\n#include \"kernel.hh\"\n"}];
    (* a class whose functions all stay *)
    AUMPCHECKEqual[
        SplitKernelHeader["template <typename R> class c_kernel\n{\npublic:\n  static auto constant() { return 0.; }\n};\n"],
        {"template <typename R> class c_kernel\n{\npublic:\n  static auto constant() { return 0.; }\n};\n", "#pragma once\n\n#include \"kernel.hh\"\n"}];
];

(* body groups: a constexpr, an array without initialiser, a type alias, an accumulator, a block *)
$groupTestHeader = "#pragma once

namespace DiFfRG
{
  template <typename _Regulator> class g_kernel
  {
  public:
    using Regulator = _Regulator;

    static KOKKOS_INLINE_FUNCTION double kernel(const double &x, const double &k)
    {
      using namespace DiFfRG;
      constexpr int n = 3;
      double buf[n];
      fill(buf, x);
      const auto a = RB(k, x) * buf[0];
      const auto b = a * x;
      using _T = decltype(a + b);
      _T _acc{};
      { // block
        const auto c = a * b;
        _acc += c;
      }
      _acc += b * k;
      return _acc + a;
    }

    static KOKKOS_INLINE_FUNCTION auto constant(const double &k) { return k; }

  private:
    static KOKKOS_INLINE_FUNCTION auto RB(const auto &k2, const auto &p2) { return Regulator::RB(k2, p2); }
  };
} // namespace DiFfRG
";

AUMPTestCase["SplitKernelHeader groups by default only bodies above the threshold", {"make-kernel", "kernel-impl", "kernel-groups"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    Module[{plain = SplitKernelHeader[$groupTestHeader, "KernelBodyGroups" -> False]},
        AUMPCHECKEqual[OptionValue[SplitKernelHeader, {"KernelBodyGroups", "KernelBodyGroupThreshold"}], {Automatic, 2000000}];
        AUMPCHECKEqual[SplitKernelHeader[$groupTestHeader], plain];
        AUMPCHECK[StringFreeQ[StringJoin[plain], "_kg" | "noinline"]];
        (* the threshold is the size of the body, and only Automatic reads it *)
        AUMPCHECK[StringContainsQ[Last @ SplitKernelHeader[$groupTestHeader, "KernelBodyGroupThreshold" -> 100, "KernelBodyGroupSize" -> 100],
            "struct g_kernel<_Regulator>::_kg_kernel"]];
        AUMPCHECKEqual[SplitKernelHeader[$groupTestHeader, "KernelBodyGroups" -> False, "KernelBodyGroupThreshold" -> 100, "KernelBodyGroupSize" -> 100], plain];
    ];
];

AUMPTestCase["SplitKernelHeader groups a body into non-inlined member function templates", {"make-kernel", "kernel-impl", "kernel-groups"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    Module[{header, impl},
        (* one statement per group *)
        {header, impl} = SplitKernelHeader[$groupTestHeader, "KernelBodyGroups" -> True, "KernelBodyGroupSize" -> 1];
        AUMPCHECK[StringContainsQ[header, "    struct _kg_kernel;\n    static KOKKOS_INLINE_FUNCTION double kernel(const double &x, const double &k);"]];
        AUMPCHECKStringContainsAll[impl, {
            "template <typename _Regulator>\nstruct g_kernel<_Regulator>::_kg_kernel\n{\n  template <typename _kgA0, typename _kgA1>\n  static __attribute__((noinline)) KOKKOS_FUNCTION auto _kg1(_kgA0 &x, _kgA1 &buf)\n  {",
            (* the parameters and the array, which two groups use, are arguments by reference *)
            "{\n  using namespace DiFfRG;\n  constexpr int n = 3;\n  double buf[n];\n  _kg_kernel::_kg1(x, buf);\n  auto _kgr2 = _kg_kernel::_kg2(x, k, buf);",
            (* a value a later group reads is returned in a struct, which that group takes by const reference *)
            "struct _kgres\n    {\n      decltype(a) _kgv0;\n    };\n    return _kgres{a};",
            "  template <typename _kgR2, typename _kgA0>\n  static __attribute__((noinline)) KOKKOS_FUNCTION auto _kg3(_kgA0 &x, const _kgR2 &_kgr2)\n  {\n    using namespace DiFfRG;\n    auto &a = _kgr2._kgv0;",
            "auto _kgr3 = _kg_kernel::_kg3(x, _kgr2);",
            (* so is a type *)
            "using _kgt0 = _T;",
            "auto _kg5(const _kgR4 &_kgr4)\n  {\n    using namespace DiFfRG;\n    using _T = typename _kgR4::_kgt0;",
            (* the accumulator: a copy in every group that updates it, returned to the next *)
            "auto _kg6(_kgA0 _acc, const _kgR2 &_kgr2, const _kgR3 &_kgr3)\n",
            "      _acc += c;\n    }\n    struct _kgres\n    {\n      decltype(_acc) _kgv0;\n    };\n    return _kgres{_acc};",
            "  auto _kgr5 = _kg_kernel::_kg5(_kgr4);\n  auto _kgr6 = _kg_kernel::_kg6(_kgr5._kgv0, _kgr2, _kgr3);\n  auto _kgr7 = _kg_kernel::_kg7(k, _kgr6._kgv0, _kgr3);\n  return _kg_kernel::_kg8(_kgr7._kgv0, _kgr2);\n}"}];
        (* the constexpr only where it is read, in kernel() for the array; the using-directive in every group *)
        AUMPCHECKEqual[StringCount[impl, "constexpr int n = 3;"], 1];
        AUMPCHECKEqual[StringCount[impl, "using namespace DiFfRG;"], 9];
        AUMPCHECKEqual[StringCount[impl, "__attribute__((noinline))"], 8];
        (* a body that fits one group, here at the default size, stays one function *)
        AUMPCHECKEqual[SplitKernelHeader[$groupTestHeader, "KernelBodyGroups" -> True], SplitKernelHeader[$groupTestHeader, "KernelBodyGroups" -> False]];
        (* an array that only one group uses is declared in that group *)
        impl = Last @ SplitKernelHeader[$groupTestHeader, "KernelBodyGroups" -> True, "KernelBodyGroupSize" -> 100];
        AUMPCHECKEqual[StringCount[impl, "__attribute__((noinline))"], 3];
        AUMPCHECKStringContainsAll[impl, {
            "auto _kg1(_kgA0 &x, _kgA1 &k)\n  {\n    using namespace DiFfRG;\n    constexpr int n = 3;\n    double buf[n];\n    fill(buf, x);",
            "{\n  using namespace DiFfRG;\n  auto _kgr1 = _kg_kernel::_kg1(x, k);"}];
    ];
];

AUMPTestCase["SplitKernelHeader leaves a body it cannot group in one function", {"make-kernel", "kernel-impl", "kernel-groups"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    Module[{early = StringReplace[$groupTestHeader, "      _acc += b * k;\n" -> "      if (b > 0.) return a;\n"]},
        AUMPCHECKMessage[SplitKernelHeader[early, "KernelBodyGroups" -> True], SplitKernelHeader::nogroups];
        AUMPCHECKEqual[Quiet[SplitKernelHeader[early, "KernelBodyGroups" -> True], SplitKernelHeader::nogroups], SplitKernelHeader[early, "KernelBodyGroups" -> False]];
        (* a declaration of several names *)
        AUMPCHECKMessage[SplitKernelHeader[StringReplace[$groupTestHeader, "const auto b = a * x;" -> "const auto b = a * x, b2 = b;"], "KernelBodyGroups" -> True, "KernelBodyGroupSize" -> 1],
            SplitKernelHeader::nogroups];
        (* a reference to a local that a later group reads *)
        AUMPCHECKMessage[SplitKernelHeader[StringReplace[$groupTestHeader, "const auto b = a * x;" -> "const auto &b = a;"], "KernelBodyGroups" -> True, "KernelBodyGroupSize" -> 1],
            SplitKernelHeader::nogroups];
        (* a parameter it cannot name: unnamed, or an array *)
        Do[
            AUMPCHECKMessage[SplitKernelHeader[StringReplace[$groupTestHeader, "kernel(const double &x, const double &k)" -> "kernel(const double &x, const double &k, " <> extra <> ")"],
                "KernelBodyGroups" -> True, "KernelBodyGroupSize" -> 1], SplitKernelHeader::nogroups],
            {extra, {"double", "const double", "const double w[2]"}}];
    ];
];

AUMPTestCase["SplitKernelHeader aborts on an invalid grouping option", {"make-kernel", "kernel-groups", "abort"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKAbort[SplitKernelHeader[$groupTestHeader, "KernelBodyGroups" -> "yes"]];
    AUMPCHECKAbort[SplitKernelHeader[$groupTestHeader, "KernelBodyGroupSize" -> 6.*^5]];
    AUMPCHECKAbort[SplitKernelHeader[$groupTestHeader, "KernelBodyGroupThreshold" -> -1]];
    AUMPCHECKMessage[CheckAbort[SplitKernelHeader[$groupTestHeader, "KernelBodyGroupSize" -> 0], Null], SplitKernelHeader::badopt];
];

AUMPTestCase["MakeKernel knows KernelBodyGroups", {"make-kernel", "kernel-groups"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECK[MemberQ[Keys[Options[MakeKernel]], "KernelBodyGroups"]];
    AUMPCHECKEqual[OptionValue[MakeKernel, "KernelBodyGroups"], Automatic];
    AUMPCHECKEqual[DiFfRG`CodeTools`MakeKernel`Private`checkKnownOptions[{"KernelBodyGroups" -> True}], Null];
];

(* sub-kernel functions: a using-directive, a constexpr that reads another, an array, a const local, an accumulator,
   an output parameter and two blocks *)
$subkernelTestHeader = "#pragma once

namespace DiFfRG
{
  template <typename _Regulator> class s_kernel
  {
  public:
    using Regulator = _Regulator;

    static KOKKOS_INLINE_FUNCTION double kernel(const double &x, const double &k, double &out)
    {
      using namespace DiFfRG;
      constexpr int n = 1;
      constexpr int m = n + 1;
      double buf[m];
      fill(buf, x);
      const auto a = RB(k, x) * buf[0];
      double _acc{};
      { // subkernel 1
        const auto c = a * x;
        _acc += c;
      }
      { // subkernel 2
        _acc += a * buf[m - 1] * k;
        out = _acc;
      }
      return _acc;
    }

    static KOKKOS_INLINE_FUNCTION auto constant(const double &k) { return k; }

  private:
    static KOKKOS_INLINE_FUNCTION auto RB(const auto &k2, const auto &p2) { return Regulator::RB(k2, p2); }
  };
} // namespace DiFfRG
";

AUMPTestCase["SplitKernelHeader emits sub-kernel functions only when asked", {"make-kernel", "kernel-impl", "subkernel-functions"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    Module[{plain = SplitKernelHeader[$subkernelTestHeader], one},
        AUMPCHECKEqual[OptionValue[SplitKernelHeader, "SubkernelFunctions"], False];
        AUMPCHECK[StringFreeQ[StringJoin[plain], "_kg" | "noinline"]];
        AUMPCHECKEqual[SplitKernelHeader[$subkernelTestHeader, "SubkernelFunctions" -> False], plain];
        (* a body with one block stays as it is *)
        one = StringReplace[$subkernelTestHeader, "      }\n      { // subkernel 2\n" -> ""];
        AUMPCHECKEqual[SplitKernelHeader[one, "SubkernelFunctions" -> True], SplitKernelHeader[one]];
    ];
];

AUMPTestCase["SplitKernelHeader emits each sub-kernel block as a non-inlined function", {"make-kernel", "kernel-impl", "subkernel-functions"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    Module[{header, impl},
        {header, impl} = SplitKernelHeader[$subkernelTestHeader, "SubkernelFunctions" -> True];
        AUMPCHECK[StringContainsQ[header, "    struct _kg_kernel;\n    static KOKKOS_INLINE_FUNCTION double kernel(const double &x, const double &k, double &out);"]];
        AUMPCHECKStringContainsAll[impl, {
            "template <typename _Regulator>\nstruct s_kernel<_Regulator>::_kg_kernel\n{",
            (* const arithmetic parameters and const locals by value; the accumulator by value, and returned *)
            "  template <typename _kgA0, typename _kgA1, typename _kgA2>\n  static __attribute__((noinline)) KOKKOS_FUNCTION auto _kg1(const _kgA0 x, const _kgA1 a, _kgA2 _acc)\n  {\n    using namespace DiFfRG;\n    { // subkernel 1\n      const auto c = a * x;\n      _acc += c;\n    }\n    return _acc;\n  }",
            (* other parameters and arrays by reference; the constexprs a block reads, and those they read, repeated *)
            "auto _kg2(const _kgA0 k, _kgA1 &out, _kgA2 &buf, const _kgA3 a, _kgA4 _acc)\n  {\n    using namespace DiFfRG;\n    constexpr int n = 1;\n    constexpr int m = n + 1;\n    { // subkernel 2\n",
            (* the calls in place of the blocks *)
            "  double _acc{};\n  _acc = _kg_kernel::_kg1(x, a, _acc);\n  _acc = _kg_kernel::_kg2(k, out, buf, a, _acc);\n  return _acc;\n}"}];
        AUMPCHECKEqual[StringCount[impl, "__attribute__((noinline))"], 2];
        AUMPCHECKEqual[StringCount[impl, "constexpr int n = 1;"], 2];
        (* several accumulators, as for the outputs of MakeKernelGroup: by reference, and nothing returned *)
        impl = Last @ SplitKernelHeader[StringReplace[$subkernelTestHeader, {"      double _acc{};\n" -> "      double _acc{};\n      double _acc2{};\n",
            "        out = _acc;\n" -> "        _acc2 += a;\n"}], "SubkernelFunctions" -> True];
        AUMPCHECKStringContainsAll[impl, {"auto _kg2(const _kgA0 k, _kgA1 &buf, const _kgA2 a, _kgA3 &_acc, _kgA4 &_acc2)\n", "\n  _kg_kernel::_kg2(k, buf, a, _acc, _acc2);\n"}];
    ];
];

AUMPTestCase["SplitKernelHeader leaves sub-kernels it cannot outline in the body", {"make-kernel", "kernel-impl", "subkernel-functions"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    Module[{alias = StringReplace[$subkernelTestHeader, {"      double _acc{};\n" -> "      using _T = double;\n      _T _acc{};\n", "const auto c = a * x;" -> "const _T c = a * x;"}],
            early = StringReplace[$subkernelTestHeader, "        out = _acc;\n" -> "        if (_acc > 0.) return a;\n"],
            (* a repeated constexpr can only read constexprs: a function parameter is no constant expression *)
            nonconst = StringReplace[$subkernelTestHeader, "      constexpr int n = 1;\n" -> "      const int n0 = 1;\n      constexpr int n = n0;\n"],
            several = StringReplace[$subkernelTestHeader, "const auto a = RB(k, x) * buf[0];" -> "const auto a = RB(k, x) * buf[0], a2 = a;"], grouped},
        Do[
            AUMPCHECKMessage[SplitKernelHeader[h, "SubkernelFunctions" -> True], SplitKernelHeader::nosubfunctions];
            AUMPCHECKEqual[Quiet[SplitKernelHeader[h, "SubkernelFunctions" -> True], SplitKernelHeader::nosubfunctions], SplitKernelHeader[h]]
            ,
            {h, {alias, early, nonconst, several}}];
        (* such a body is grouped instead, if asked *)
        grouped = SplitKernelHeader[alias, "KernelBodyGroups" -> True, "KernelBodyGroupSize" -> 1];
        AUMPCHECK[StringContainsQ[Last[grouped], "_kgres"]];
        AUMPCHECKEqual[Quiet[SplitKernelHeader[alias, "SubkernelFunctions" -> True, "KernelBodyGroups" -> True, "KernelBodyGroupSize" -> 1], SplitKernelHeader::nosubfunctions], grouped];
        (* an outlined body is not grouped as well *)
        AUMPCHECKEqual[SplitKernelHeader[$subkernelTestHeader, "SubkernelFunctions" -> True, "KernelBodyGroups" -> True, "KernelBodyGroupSize" -> 1],
            SplitKernelHeader[$subkernelTestHeader, "SubkernelFunctions" -> True]];
    ];
];

AUMPTestCase["SplitKernelHeader aborts on an invalid SubkernelFunctions", {"make-kernel", "subkernel-functions", "abort"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECKAbort[SplitKernelHeader[$subkernelTestHeader, "SubkernelFunctions" -> Automatic]];
    AUMPCHECKMessage[CheckAbort[SplitKernelHeader[$subkernelTestHeader, "SubkernelFunctions" -> 1], Null], SplitKernelHeader::badopt];
];

AUMPTestCase["MakeKernel emits sub-kernel functions by default", {"make-kernel", "subkernel-functions"},
    Needs["DiFfRG`CodeTools`MakeKernel`"];
    AUMPCHECK[MemberQ[Keys[Options[MakeKernel]], "SubkernelFunctions"]];
    AUMPCHECKEqual[OptionValue[MakeKernel, "SubkernelFunctions"], True];
    AUMPCHECKEqual[DiFfRG`CodeTools`MakeKernel`Private`checkKnownOptions[{"SubkernelFunctions" -> False}], Null];
];
