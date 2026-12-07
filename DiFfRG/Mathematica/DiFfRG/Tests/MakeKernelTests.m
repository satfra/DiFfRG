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

(* KernelTraits — the trait emitter. Asserted rather than trusted: every trait detector on the
   C++ side is `requires { requires K::trait; }`, which reads FALSE for a trait it cannot see, so
   a name that never fired is silently a disabled trait and a wrong right-hand side. *)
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

(* SplitKernelHeader on a hand-written header: what leaves the class, what stays, and the preprocessor
   conditionals and namespace around the definitions *)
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
