(* ::Package:: *)

(* Exported symbols added here with SymbolName::usage *)

BeginPackage["DiFfRG`CodeTools`MakeKernel`"]

GetStandardKernelDefinitions::usage = "GetStandardKernelDefinitions[] returns a list of standard kernel definitions used in DiFfRG."

MakeKernel::usage = "MakeKernel[kernel_Association, parameterList_List,integrandFlow_,constantFlow_:0., integrandDefinitions_String:\"\", constantDefinitions_String:\"\"]
Make a kernel from a given flow equation, parmeter list and kernel. The kernel must be a valid specification of an integration kernel.
This Function creates an integrator that evaluates (constantFlow + \[Integral]integrandFlow). One can prepend additional c++ definitions to the flow equation by using the integrandDefinitions and constantDefinitions parameters.
These are prepended to the respective methods of the integration kernel, allowing one to e.g. define specific angles one needs for the flow code.

The options \"KernelReturnTransform\" and \"ConstantReturnTransform\" (default Identity) accept a Mathematica function applied to the optimized expression before code generation, which lets you wrap the return value, e.g. \"KernelReturnTransform\" -> Re renders the kernel return as real(...).
The option \"ComputeType\" (default \"double\") is the value type the kernel is evaluated and integrated in: \"double\", \"float\", \"DiFfRG::complex<double>\" or \"DiFfRG::complex<float>\". With a float type the kernel, its literals and the integrator run in single precision, while map()/get() still write double results.
The option \"MapPoints\" (default False) additionally emits map_points(dest, args...), which evaluates the integral at dest.size() points in one launch (dest is a DiFfRG::PointSpan); every argument is a DiFfRG::PointArg, i.e. a single value or one value per point (a DiFfRG::PointSpan or std::vector). A model's evaluate_batch calls this.
The option \"Get\" (default True) emits get(dest, args...), the integral at one point. Set it to False for a flow that is only ever mapped: get() is compiled in a translation unit of its own, with its own copy of the whole kernel, so on a large GPU flow it costs as much compile time and memory as map() does.
The lattice integrator \"Integrator\" -> \"DiFfRG::IntegratorLat\" with \"d\" -> 1..4 sums over the momenta of a lattice; its \"IntegrationVariables\" are the momentum components {q0, ..., q(d-1)}. It reads /integration/lattice/{N_t, N_s, a_t, a_s} from the parameter file; d = 1 reads only N_t and a_t. The option \"LatticeSymmetries\" (default Automatic) checks the kernel symbolically for evenness in each momentum component and for invariance under swapping two components, and emits the traits lattice_even and lattice_permutation_blocks, with which the integrator sums only the halved axes and the sorted index tuples of each block; False emits neither, and the integrator then assumes the kernel even in every spatial component but not in q0. The check sees the kernel expression only, not C++ code in \"KernelBody\"; a trait given in \"KernelTraits\" is not checked. Antiperiodic axes and the regulator window are declared through \"KernelTraits\", e.g. \"lattice_antiperiodic\" -> {True, True, True, True}, \"lattice_regulated\" -> {True, True, True, True}; see the C++ IntegratorLat.
The option \"SharedGrids\" lists groups of interpolator parameters that live on one coordinate grid, e.g. \"SharedGrids\" -> {{ZA, ZA3, ZA4}}. Lookups of a group with identical arguments then share the coordinate transform (one index(), then at() per interpolator). map() and map_points() check at run time that the group really shares one grid, in builds without NDEBUG or with DIFFRG_CHECK_SHARED_GRIDS.
The option \"KernelTraits\" declares integrator traits on the emitted kernel class, as a list of names or name -> value rules, e.g. \"KernelTraits\" -> {\"matsubara_finite_extent\"} or {\"matsubara_split\" -> True}. A name or a Boolean value becomes a `static constexpr bool <name> = <value>;` member, a list of Booleans or of integers a `static constexpr std::array<bool|int, n> <name>{{...}};` member. \"MatsubaraEven\" stays a separate option because it carries a symbolic evenness check that a generic mechanism cannot.
The kernel class goes to kernel.hh, which declares kernel(), and the body of kernel() to kernel_impl.hh, which only the sources that evaluate the kernel (src/CT_*.cc, src/AD_*.cc) include; see SplitKernelHeader.
The option \"KernelBodyGroups\" (default Automatic) emits the body of kernel() as groups of statements, each a function the compiler does not inline, so that the device compiler optimises several small functions instead of one large one: True always, Automatic for bodies above SplitKernelHeader's \"KernelBodyGroupThreshold\" (2 MB), False never. It cuts the compile time and memory of large kernels several times; on the GPU the grouped kernel runs up to ~8% slower, or faster for kernels that spill heavily.
The option \"SubkernelFunctions\" (default True) emits each sub-kernel of a large kernel (the blocks FunKit splits its sum into) as a function the compiler does not inline, which takes the lookups and propagators it uses as arguments. The GPU then holds the temporaries of one sub-kernel at a time instead of spilling those of all of them: on the Yang-Mills vertex flows this took 36% off the time on an A100, 60% on an H100 and 23% on an AMD Radeon Pro VII, and 24% longer on a GPU with slow double precision (RTX 4070 laptop); the results agree to rounding. With thousands of sub-kernels the device compiler takes far longer (16000 sub-kernels: more than 15 instead of 3 hours), so switch it off for such kernels. A body whose sub-kernels became functions is not grouped by \"KernelBodyGroups\".";

MakeKernelGroup::usage = "MakeKernelGroup[{{kernelExpr1, constExpr1, \"output1\"}, {kernelExpr2, constExpr2, \"output2\"}, ...}, opts]
Make one kernel that computes several integrals of the same loop at once, e.g. several projections of one diagram onto different tensor structures. The outputs share everything that is common to their integrands (lookups, propagators, subexpressions), which makes the group substantially cheaper than separate kernels. A member may also be given as {kernelExpr, \"output\"} (no constant).
Takes the options of MakeKernel; all outputs share the parameters, integrator, coordinates and \"ComputeType\". \"KernelReturnTransform\" and \"ConstantReturnTransform\" may also be lists with one function per output.
The generated <Name>_integrator returns a DiFfRG::MultiValue: map() takes one destination per output, e.g. flows.<Name>.map({&res[i], &res[j]}, coordinates, args...), get() a DiFfRG::MultiValue<double, N>&, and map_points() an array of PointSpans. The member output_names lists the outputs in order.
Not available with \"AD\" -> True, \"SplitKernel\" or \"SeparateLookups\".";

MakeKernelGroup::members = "MakeKernelGroup expects a list of at least two members {kernelExpr, constExpr, \"name\"} or {kernelExpr, \"name\"}, with distinct names.";

MakeKernelGroup::unsupported = "MakeKernelGroup does not support `1`.";

MakeKernel::Invalid = "The given arguments are invalid. See MakeKernel::usage";

MakeKernel::InvalidSpec = "The given kernel specification is invalid.";

MakeKernel::InvalidSpec = "The parameters given to MakeKernel are not valid.";

MakeKernel::MissingKey = "The key \"`1`\" is missing.";

MakeKernel::MissingType = "Parameter \"`1`\" has no Type specified, defaulting to double.";

MakeKernel::InvalidKey = "The key \"`1`\" is invalid: `2`";

MakeKernel::exportFailed = "Export of sources.m to `1` failed.";

MakeKernel::symmetryTimeout = "A symbolic symmetry check timed out after 180 s and counts as failed. If the symmetry holds, declare it: \"lattice_even\" or \"lattice_permutation_blocks\" in \"KernelTraits\" for a lattice kernel.";

MakeKernel::notEven = "MatsubaraEven requested for kernel \"`1`\" but it is not even in \"`2`\"; emitting the standard kernel (the integrator keeps the explicit kernel(+f0)+kernel(-f0) form). This is expected when the loop contains fermionic dressings evaluated at f0-shifted arguments.";

MakeKernel::ctypedeprecated = "The option \"ctype\" is deprecated; use \"ComputeType\" -> `1` instead.";

MakeKernel::InvalidTrait = "KernelTraits entry `1` is not a C++ identifier optionally followed by -> a Boolean, or a list of Booleans or of integers.";

MakeKernel::UnknownOption = "Unknown option(s) `1`; Keys[Options[MakeKernel]] lists the known ones. A DiFfRG Mathematica package older than the C++ library does not know the library's newer options.";

SplitKernelHeader::usage = "SplitKernelHeader[header] splits the text of a kernel header, a class template whose member functions are all defined in the class, into {kernelHeader, kernelImpl}, the texts of kernel.hh and kernel_impl.hh.
kernel.hh keeps the complete class, with its traits, constant() and its private members, and only declares the other public static member functions. kernel_impl.hh includes kernel.hh and defines those out of the class. The flow's <Name>.hh and src/constructor.cc include kernel.hh only; the sources that evaluate the kernel (src/CT_*.cc, src/AD_*.cc) include kernel_impl.hh, so the kernel bodies are compiled only there.
MakeKernel writes this layout. A generator that overwrites a flow's kernel.hh with its own class must write it in the same two files.
With the option \"KernelBodyGroups\" -> True the body of every moved function is emitted as groups of consecutive statements of about \"KernelBodyGroupSize\" (default 600000) characters each, non-inlined member function templates of a struct that kernel.hh declares in the class; the function itself calls them in order. A body that fits one group stays one function. Automatic (the default) groups only bodies larger than \"KernelBodyGroupThreshold\" (default 2000000 characters); False groups none. Grouping cuts the compile time and memory of large bodies but makes the kernel slower on the GPU; see MakeKernel. A body whose top level the grouping does not understand (control flow, preprocessor lines, a return before the end) stays one function, with a message.
With the option \"SubkernelFunctions\" -> True (default False) every top-level block { ... } of a moved function with at least two of them becomes a non-inlined member function template of that struct, which takes the parameters and locals the block reads as arguments; the function calls it in place of the block. A body with sub-kernel functions is not grouped. A body with a block this cannot move (one that returns, names a type declared in the body or reads a constexpr that reads anything but constexprs; also preprocessor lines and other statements it does not understand) keeps all its blocks inline, with a message. NumTracer's kernels keep the default: on them the functions gained little (16% less time on an H100, 2% more on an A100 and an RTX 4070).
MakeKernel passes its own \"SubkernelFunctions\" and \"KernelBodyGroups\"; SetOptions[SplitKernelHeader, ...] sets the sizes for it, and all options for other generators that call SplitKernelHeader.";

SplitKernelHeader::fallback = "Cannot split the kernel header (`1`); kernel.hh keeps every body and kernel_impl.hh only includes it.";

SplitKernelHeader::nogroups = "The body of `1` stays one function: `2`.";

SplitKernelHeader::nosubfunctions = "The sub-kernels of `1` stay inlined: `2`.";

SplitKernelHeader::badopt = "\"`1`\" -> `2`: must be `3`.";

Begin["`Private`"]

Needs["DiFfRG`CodeTools`Utils`"]

Needs["DiFfRG`CodeTools`Directory`"]

Needs["DiFfRG`CodeTools`Export`"]

Needs["DiFfRG`CodeTools`TemplateParameterGeneration`"]

Needs["DiFfRG`CodeTools`Regulator`"]

(* "float": single-precision kernel, AD in single precision too *)
$ADReplacements = {"double" -> "autodiff::real", "DiFfRG::complex<double>" -> "cxreal", "float" -> "autodiff::Real<1, float>"};

$AD2Replacements = {"double" -> "autodiff::Real<2, double>", "DiFfRG::complex<double>" -> "cxReal<2, double>", "float" -> "autodiff::Real<2, float>"};

$ADSpecializations = {<|"Suffix" -> "AD", "Replacements" -> $ADReplacements|>, <|"Suffix" -> "AD2", "Replacements" -> $AD2Replacements|>};

$PredefRegFunc = {"RB", "RF", "RBdot", "RFdot", "dq2RB", "dq2RF"};

$StandardKernelDefinitions = Map[FunKit`MakeCppFunction["Name" -> #, "Body" -> "return Regulator::" <> # <> "(k2, p2);", "Prefix" -> "static KOKKOS_INLINE_FUNCTION", "Suffix" -> "", "Parameters" -> {"k2", "p2"}]&, $PredefRegFunc];

CheckKey[kernel_Association, name_String, test_, msg_String] :=
    Module[{valid},
        If[Not @ KeyExistsQ[kernel, name],
            Message[MakeKernel::MissingKey, name];
            Return[False]
        ];
        If[Not @ test[kernel[name]],
            Message[MakeKernel::InvalidKey, name, msg];
            Return[False]
        ];
        Return[True];
    ];

KernelSpecQ[spec_Association] :=
    Module[{validKeys, validKeyTypes},
        validKeys = CheckKey[spec, "Name", StringQ[#] && StringLength[#] > 0&, "Cannot be empty"] && CheckKey[spec, "Integrator", StringQ[#] && StringLength[#] > 0&, "Cannot be empty"] && CheckKey[spec, "d", IntegerQ[#] && # >= 0&, "Must be an Integer >= 0"] && CheckKey[spec, "AD", BooleanQ, "Must be a Boolean"] && CheckKey[spec, "Get", BooleanQ, "Must be a Boolean"] && CheckKey[spec, "Device", MemberQ[{"Threads", "TBB", "GPU"}, #]&, "Must be Threads, TBB or GPU."] && CheckKey[spec, "Type", StringQ[#] && StringLength[#] > 0&, "Cannot be empty"] && CheckKey[spec, "ComputeType", StringQ[#] && StringLength[#] > 0&, "Cannot be empty"];
        Return[validKeys];
    ];

GetStandardKernelDefinitions[] :=
    $StandardKernelDefinitions

(* deprecated "ctype" overrides "ComputeType" *)
resolveComputeType[spec_Association] :=
    Module[{s = spec},
        If[s["ctype"] =!= Automatic,
            Message[MakeKernel::ctypedeprecated, ToString[s["ctype"], InputForm]];
            s["ComputeType"] = s["ctype"]
        ];
        KeyDrop[s, "ctype"]
    ];

singlePrecisionQ[spec_Association] :=
    StringContainsQ[spec["ComputeType"], "float"];

(* Real type of the kernel's arguments. *)
realType[spec_Association] :=
    If[singlePrecisionQ[spec], "float", "double"];

(* map()/get() return double, also for a float integrator *)
resultType[spec_Association] :=
    StringReplace[spec["ComputeType"], "float" -> "double"];

(* float literals in single precision: a double literal promotes the expression *)
SetAttributes[withComputePrecision, HoldRest];

withComputePrecision[spec_Association, body_] :=
    Block[{FunKit`Private`$codePrecision = If[singlePrecisionQ[spec], "single", FunKit`Private`$codePrecision]},
        body
    ];

(* Integrator traits as class members. The C++ detectors read false for a misspelled trait, so validate here. *)
kernelTraitMembers[traits_] :=
    Module[{list, entries},
        list =
            If[ListQ[traits],
                traits
                ,
                {traits}
            ];
        entries =
            Map[
                Function[t,
                    Module[{name, value},
                        {name, value} =
                            Switch[t,
                                _String, {t, True},
                                _Rule, {First[t], Last[t]},
                                _, {None, None}
                            ];
                        If[Not[StringQ[name]] || Not[StringMatchQ[name, RegularExpression["[A-Za-z_][A-Za-z0-9_]*"]]] || Not[BooleanQ[value] || (ListQ[value] && Length[value] > 0 && (AllTrue[value, BooleanQ] || AllTrue[value, IntegerQ]))],
                            Message[MakeKernel::InvalidTrait, t];
                            Abort[]
                        ];
                        If[ListQ[value],
                            "static constexpr std::array<" <> If[BooleanQ[First[value]], "bool", "int"] <> ", " <> ToString[Length[value]] <> "> " <> name <> "{{" <> StringRiffle[Map[If[BooleanQ[#], If[#, "true", "false"], ToString[#]]&, value], ", "] <> "}};"
                            ,
                            "static constexpr bool " <> name <> " = " <> If[TrueQ[value], "true", "false"] <> ";"
                        ]
                    ]
                ]
                ,
                list
            ];
        DeleteDuplicates[entries]
    ];

(* Whether every component of diff simplifies to zero; a check that times out counts as failed, with a message. *)
symbolicZeroQ[diff_] := AllTrue[Flatten[{diff}],
    TrueQ[TimeConstrained[Quiet[PossibleZeroQ[Simplify[#]]], 180, (Message[MakeKernel::symmetryTimeout]; False)]]&];

variableName[v_] := If[StringQ[v], v, v["Name"]];

(* expr with the symbols of the given names replaced, by name: the variables are FunKit symbols of any context *)
renameVariables[expr_, rules_List] := expr /. s_Symbol /; MemberQ[rules[[All, 1]], SymbolName[s]] :> Replace[SymbolName[s], rules];

(* Whether expr (or every member of a list) is even in the variable called `name`. *)
evenQ[expr_, name_String] := Module[{t}, symbolicZeroQ[renameVariables[expr, {name -> t}] - renameVariables[expr, {name -> -t}]]];

(* Whether expr (or every member of a list) is invariant under exchanging the variables called a and b. *)
swapSymmetricQ[expr_, a_String, b_String] :=
    Module[{x, y}, symbolicZeroQ[renameVariables[expr, {a -> x, b -> y}] - renameVariables[expr, {a -> y, b -> x}]]];

(* The traits lattice_even and lattice_permutation_blocks of a lattice kernel, as KernelTraits rules: the axes in
   which expr is even, and blocks of axes that can be exchanged. Transpositions that hold join their axes (they
   generate every permutation of the joined block). Axes join only where the traits the integrator requires to
   agree within a block do; a trait already in `traits` is taken as given. *)
latticeSymmetryTraits[expr_, variables_List, traits_] :=
    Module[{names = variableName /@ variables, given, even, compatible, parent, root, blocks},
        given = Association @ Cases[Flatten[{traits}], (n_String -> v_List) :> (n -> v)];
        even = Lookup[given, "lattice_even", evenQ[expr, #]& /@ names];
        compatible[i_, j_] := even[[i]] === even[[j]] && AllTrue[{"lattice_antiperiodic", "lattice_regulated"}, !KeyExistsQ[given, #] || given[#][[i]] === given[#][[j]]&];
        parent = Range[Length[names]];
        root[i_] := If[parent[[i]] == i, i, root[parent[[i]]]];
        If[!KeyExistsQ[given, "lattice_permutation_blocks"],
            Do[
                If[root[i] =!= root[j] && compatible[i, j] && swapSymmetricQ[expr, names[[i]], names[[j]]],
                    parent[[root[j]]] = root[i]
                ],
                {i, Length[names]}, {j, i + 1, Length[names]}
            ]
        ];
        blocks = root /@ Range[Length[names]];
        blocks = blocks /. Thread[DeleteDuplicates[blocks] -> Range[0, Length[DeleteDuplicates[blocks]] - 1]];
        Join[
            If[KeyExistsQ[given, "lattice_even"], {}, {"lattice_even" -> even}],
            If[KeyExistsQ[given, "lattice_permutation_blocks"], {}, {"lattice_permutation_blocks" -> blocks}]
        ]
    ];

(* Internal functions added here with Internal`*::usage *)

(* ---- kernel.hh / kernel_impl.hh ----
   kernel.hh keeps the complete class; the bodies the integrator calls move to kernel_impl.hh, which only the
   evaluating sources include. Text-based: comments, preprocessor lines and literals are single tokens, bodies
   are skipped by brace depth. *)

$cppTokenRx = RegularExpression["(?m)^[ \\t]*#(?:[^\\n\\\\]|\\\\[\\s\\S])*|//[^\\n]*|/\\*[\\s\\S]*?\\*/|\"(?:[^\"\\\\\\n]|\\\\.)*\"|'(?:[^'\\\\\\n]|\\\\.)*'|[{};]"];

$cppCommentRx = RegularExpression["//[^\\n]*|/\\*[\\s\\S]*?\\*/"];

$accessLabelRx = RegularExpression["\\b(public|private|protected)\\s*:(?!:)"];

$kernelImplStub = "#pragma once\n\n#include \"kernel.hh\"\n";

(* s without its (nested) parenthesised groups and angle brackets *)
stripNested[s_String] :=
    FixedPoint[StringReplace[#, {RegularExpression["\\([^()]*\\)"] -> "", RegularExpression["<[^<>]*>"] -> ""}]&, s];

(* the position of the bracket closing the one at position `open` of s *)
matchingBracket[s_String, open_Integer, {l_String, r_String}] :=
    Module[{chars = Characters[s], depth = 0, i},
        For[i = open, i <= Length[chars], i++,
            Which[chars[[i]] === l, depth++, chars[[i]] === r, depth--];
            If[depth == 0, Return[i, Module]]
        ];
        None
    ];

(* {the leading `template<...>` heads of a function header, the rest} *)
splitTemplateHeads[header_String] :=
    Module[{heads = "", rest = StringTrim[header], end},
        While[StringStartsQ[rest, RegularExpression["template\\s*<"]],
            end = matchingBracket[rest, First @ First @ StringPosition[rest, "<", 1], {"<", ">"}];
            heads = heads <> StringTake[rest, end] <> "\n";
            rest = StringTrim[StringDrop[rest, end]]
        ];
        {heads, rest}
    ];

(* {the position of the name of function `name` in its header `rest` (without template heads), the text of
   its parameter list} *)
parameterList[rest_String, name_String] :=
    Module[{namePos, open},
        namePos = First @ First @ StringPosition[rest, RegularExpression["\\b" <> name <> "\\s*\\("], 1];
        open = namePos - 1 + First @ First @ StringPosition[StringDrop[rest, namePos - 1], "(", 1];
        {namePos, StringTake[rest, {open + 1, matchingBracket[rest, open, {"(", ")"}] - 1}]}
    ];

(* keep the implicit inline of an in-class definition *)
inlineQ[header_String] :=
    StringContainsQ[header, RegularExpression["\\binline\\b|KOKKOS_INLINE_FUNCTION|KOKKOS_FORCEINLINE_FUNCTION|__forceinline__"]];

(* a definition without the class's indentation *)
unindent[text_String, indent_String] :=
    If[indent === "", text, StringReplace[text, "\n" <> indent -> "\n"]];

(* <|"Declaration", "Definition", ...|> of member `fn` of class template `cls` (e.g. V_kernel<_Regulator>), or
   None if it stays in the class: constant() (provides_constant reads its return type), private helpers,
   constexpr functions, and headers with default arguments, requires clauses, attributes or preprocessor lines. *)
splitMember[fn_Association, cls_String, classHead_String] :=
    Module[{header, heads, rest, name, namePos, parameters, specifiers, def},
        header = StringTrim[StringReplace[fn["Header"], $cppCommentRx -> ""]];
        {heads, rest} = splitTemplateHeads[header];
        name = First[StringCases[rest, RegularExpression["([A-Za-z_]\\w*)\\s*\\("] -> "$1", 1], None];
        If[name === None || name === "constant" || fn["Access"] =!= "public" ||
            !StringContainsQ[rest, RegularExpression["\\bstatic\\b"]] ||
            StringContainsQ[header, RegularExpression["\\b(?:constexpr|consteval|requires|virtual|friend|operator|decltype|__attribute__|__declspec|__launch_bounds__)\\b|\\[\\[|(?m)^\\s*#"]] ||
            (* a default template argument: an `=` outside the brackets nested in a template head *)
            StringContainsQ[stripNested[StringReplace[heads, RegularExpression["template\\s*<"] -> "("]], "="],
            Return[None, Module]
        ];
        {namePos, parameters} = parameterList[rest, name];
        (* a default argument *)
        If[StringContainsQ[stripNested[parameters], "="],
            Return[None, Module]
        ];
        specifiers = StringTrim[StringReplace[StringTake[rest, namePos - 1], RegularExpression["\\bstatic\\b\\s*"] -> "", 1]];
        def = classHead <> "\n" <> heads <> If[inlineQ[rest], "", "inline "] <> specifiers <> " " <> cls <> "::" <> StringDrop[rest, namePos - 1] <> "\n";
        <|
            (* comments in the header, e.g. a closing `// clang-format on`, stay in kernel.hh after the declaration *)
            "Declaration" -> StringReplace[heads, "\n" -> "\n" <> fn["Indent"]] <> If[inlineQ[rest], rest, StringReplace[rest, RegularExpression["\\bstatic\\b"] -> "static inline", 1]] <> ";" <>
                StringJoin[Map["\n" <> fn["Indent"] <> #&, StringCases[fn["Header"], $cppCommentRx]]],
            "Definition" -> unindent[def <> fn["Body"], fn["Indent"]],
            (* for groupMember *)
            "Name" -> name, "Rest" -> rest, "Heads" -> heads, "DefinitionHead" -> def
        |>
    ];

splitFailure[header_String, reason_String] :=
    (
        Message[SplitKernelHeader::fallback, reason];
        {header, $kernelImplStub}
    );

(* ---- kernel body groups ----
   nvcc's compile time and memory grow faster than the function size, so a large body is split into groups of
   consecutive top-level statements, noinline member function templates of a nested struct, called in order.
   Argument types are template parameters, not auto: cudafe++ 12.x crashes on a local struct returned from a
   function with auto parameters. Values for later groups are returned in a struct, passed on by const
   reference. Parameters are separate references (they stay in registers); non-const locals are passed by
   value and returned, not written through a reference. Arrays without initialiser are declared in the
   function and passed by reference, or in the one group that uses them. Using-directives, constexpr
   declarations and references to parameters are repeated.
   Unsupported top level (control flow, preprocessor lines, early return) or a single group: one function.
   Groups share no subexpressions, which costs runtime; below ~2 MB grouping saves no compile time. *)

$cppBlankRx = RegularExpression["//[^\\n]*|/\\*[\\s\\S]*?\\*/|\"(?:[^\"\\\\\\n]|\\\\.)*\"|'(?:[^'\\\\\\n]|\\\\.)*'"];

(* builtin types: a parameter declarator ending in one of these is unnamed *)
$cppTypeNames = {"bool", "char", "short", "int", "long", "float", "double", "void", "signed", "unsigned", "auto", "size_t"};

(* identifiers a statement may refer to: not after `.`, `->` or `::` *)
$cppUseRx = RegularExpression["(?<![\\w.])(?<!->)(?<!::)[A-Za-z_]\\w*"];

(* Top-level statements of a body (character codes `c`, comments and literals blanked): the end position of
   each statement, 0, then the positions of top-level commas. {-1} on unmatched brackets or trailing text. *)
scanStatements =
    Compile[{{c, _Integer, 1}},
        Module[{depth = 0, started = 0, block = 0, x = 0, ends = Internal`Bag[Most[{0}]], commas = Internal`Bag[Most[{0}]]},
            Do[
                x = c[[i]];
                If[x != 32 && x != 9 && x != 10 && x != 13,
                    If[started == 0,
                        started = 1;
                        block = Boole[x == 123]
                    ];
                    Which[
                        x == 40 || x == 91 || x == 123,
                            depth++
                        ,
                        x == 41 || x == 93 || x == 125,
                            depth--;
                            If[depth < 0,
                                Return[{-1}]
                            ];
                            If[depth == 0 && block == 1,
                                Internal`StuffBag[ends, i];
                                started = 0
                            ]
                        ,
                        x == 59 && depth == 0,
                            Internal`StuffBag[ends, i];
                            started = 0
                        ,
                        x == 44 && depth == 0,
                            Internal`StuffBag[commas, i]
                    ]
                ]
                ,
                {i, Length[c]}
            ];
            If[started == 1 || depth != 0,
                {-1}
                ,
                Join[Internal`BagPart[ends, All], {0}, Internal`BagPart[commas, All]]
            ]
        ]
    ];

(* Kind of a blanked top-level statement `b`: <|"Kind" -> "Using"|"Alias"|"Decl"|"Expr"|"Block"|"Return", ...|>,
   or a String with the reason it is unsupported. "Decl" adds "Name", "Ref", "Array", "Constexpr", "Const" and
   "HeadEnd" (position of the terminator `=`, `{`, `[`, `(` or `;`). *)
classifyStatement[b_String] :=
    Module[{s = StringTrim[b], attrs, toks, depth = 0, head = {}, term = None, name, before, pos},
        Which[
            StringStartsQ[s, "{"], Return[<|"Kind" -> "Block"|>, Module],
            StringStartsQ[s, RegularExpression["return\\b"]], Return[<|"Kind" -> "Return"|>, Module],
            StringStartsQ[s, RegularExpression["using\\s+namespace\\b|using\\s+[\\w:]+\\s*;"]], Return[<|"Kind" -> "Using"|>, Module],
            StringStartsQ[s, RegularExpression["using\\s+[A-Za-z_]\\w*\\s*="]],
                Return[<|"Kind" -> "Alias", "Name" -> First @ StringCases[s, RegularExpression["^using\\s+([A-Za-z_]\\w*)"] -> "$1"]|>, Module],
            StringStartsQ[s, RegularExpression["(?:if|else|for|while|do|switch|case|default|try|catch|goto|break|continue|co_return|co_yield|throw|asm|typedef|template|static|thread_local|extern|struct|class|union|enum|namespace)\\b|[A-Za-z_]\\w*\\s*:(?!:)"]],
                Return["a statement other than a declaration or an expression", Module]
        ];
        attrs = First[StringCases[s, RegularExpression["^(?:\\[\\[[^\\[\\]]*\\]\\]\\s*)+"], 1], ""];
        toks = StringCases[StringTake[StringDrop[s, StringLength[attrs]], UpTo[2000]], RegularExpression["[A-Za-z_]\\w*|::|->|\\d[\\w.']*|\\S"]];
        (* the tokens up to the first `=`, `{`, `[`, `(` or `;` outside angle brackets, with their depth in them *)
        Do[
            Which[
                depth == 0 && MemberQ[{"=", "{", "[", "(", ";"}, t], term = t; Break[],
                t === "<", depth++,
                t === ">" && depth > 0, depth--
            ];
            AppendTo[head, {t, depth}]
            ,
            {t, toks}
        ];
        If[term === None,
            Return[If[StringLength[s] > 2000, "a statement whose start cannot be read", <|"Kind" -> "Expr"|>], Module]
        ];
        (* a type, then the name: outside angle brackets only names, `::`, `&` and `*`, and no `::` before the name *)
        name = If[head === {}, "", head[[-1, 1]]];
        before = Select[Most[head], #[[2]] == 0 && #[[1]] =!= ">"&][[All, 1]];
        If[Length[head] < 2 || !StringMatchQ[name, RegularExpression["[A-Za-z_]\\w*"]] || MemberQ[{"const", "auto", "volatile"}, name] ||
                head[[-2, 1]] === "::" || !AllTrue[before, StringMatchQ[#, RegularExpression["[A-Za-z_]\\w*|::|&|\\*"]]&],
            (* `auto [a, b] = ...` declares names this does not see *)
            If[term === "[" && MemberQ[{"auto", "&"}, name], Return["a structured binding", Module]];
            Return[<|"Kind" -> "Expr"|>, Module]
        ];
        pos = StringPosition[b, RegularExpression["\\b" <> name <> "\\s*\\" <> term], 1];
        If[pos === {}, Return["a statement whose start cannot be read", Module]];
        <|"Kind" -> "Decl", "Name" -> name, "Ref" -> MemberQ[before, "&"], "Array" -> term === "[", "Constexpr" -> MemberQ[before, "constexpr"],
          "Const" -> MemberQ[before, "const"], "HeadEnd" -> pos[[1, 2]]|>
    ];

(* {declaration, name} of each parameter of function `name` in header `rest`; $Failed for a parameter pack or a
   parameter without a plain name (unnamed, array, function pointer). `typeNames`: template parameters of the
   function, which are types *)
functionParameters[rest_String, name_String, typeNames_List] :=
    Module[{list, parts = {}, depth = 0, start = 1, chars, names},
        list = Last @ parameterList[rest, name];
        If[StringContainsQ[list, "..."], Return[$Failed, Module]];
        If[StringTrim[list] === "", Return[{}, Module]];
        chars = Characters[list];
        Do[
            Which[
                MemberQ[{"(", "<", "[", "{"}, chars[[i]]], depth++,
                MemberQ[{")", ">", "]", "}"}, chars[[i]]], depth--,
                chars[[i]] === "," && depth == 0, AppendTo[parts, StringTake[list, {start, i - 1}]]; start = i + 1
            ]
            ,
            {i, Length[chars]}
        ];
        AppendTo[parts, StringDrop[list, start - 1]];
        (* a name follows the type after a blank, & or *; an unnamed parameter ends in its type *)
        names = Map[First[StringCases[StringTrim[#], RegularExpression["[\\s&*]([A-Za-z_]\\w*)$"] -> "$1"], $Failed]&, parts];
        If[MemberQ[names, $Failed] || IntersectingQ[names, Join[$cppTypeNames, typeNames]], $Failed, Transpose[{StringTrim /@ parts, names}]]
    ];

functionParameterNames[rest_String, name_String, typeNames_List] :=
    Replace[functionParameters[rest, name, typeNames], p_List :> p[[All, 2]]];

(* `body` of member `name` in groups: <|"StructDefinition", "Body"|>; None for a single group; a String with the
   reason if it cannot be grouped. `size`: characters per group; `p`: prefix that starts no identifier in the header. *)
groupBody[body_String, name_String, rest_String, fnTemplateParams_List, cls_String, classHead_String, structName_String, p_String, size_Integer] :=
    Catch[
        Module[{decorator = If[StringContainsQ[rest, RegularExpression["\\bKOKKOS_\\w*FUNCTION\\b|__device__"]], "KOKKOS_FUNCTION ", ""], fail, indent,
                inner, blanked, scan, ends, commas, texts, blanks, info, kinds, n, params, uses, locals = <||>, isParam,
                replicated = {}, isReplicated, hoisted, usings, flow, groups = {}, cur = {}, curSize = 0, groupOf = <||>, origin,
                closure, needs, imports, aliasQ, mutableQ, holders, source, exports, member = <||>, sources, arguments, binding, parameter, argument, call},
            fail[reason_] := Throw[reason, groupBody];
            (* statements inside a group are indented by one more level *)
            indent[t_] := StringReplace[StringJoin[t], "\n" -> "\n  "];
            inner = StringTake[body, {2, -2}];
            blanked = StringReplace[inner, s : $cppBlankRx :> StringRepeat[" ", StringLength[s]]];
            If[StringContainsQ[blanked, RegularExpression["(?m)^[ \\t]*#"]], fail["a preprocessor line in the body"]];
            scan = scanStatements[ToCharacterCode[blanked]];
            If[scan === {-1}, fail["unbalanced brackets or an unterminated statement"]];
            ends = TakeWhile[scan, # > 0&];
            commas = Drop[scan, Length[ends] + 1];
            n = Length[ends];
            If[n === 0, fail["an empty body"]];
            (* every statement with the comments in front of it; those after the last one go with it *)
            texts = StringTake[inner, Transpose[{Prepend[Most[ends] + 1, 1], ReplacePart[ends, -1 -> StringLength[inner]]}]];
            texts[[-1]] = StringReplace[texts[[-1]], RegularExpression["\\s+$"] -> ""];
            blanks = StringTake[blanked, Transpose[{Prepend[Most[ends] + 1, 1], ends}]];
            info = classifyStatement /@ blanks;
            Scan[If[StringQ[#], fail[#]]&, info];
            kinds = info[[All, "Kind"]];
            If[Last[kinds] =!= "Return" && !StringContainsQ[rest, RegularExpression["^[^(]*\\bvoid\\b"]], fail["no return statement at the end"]];
            If[AnyTrue[Most[blanks], StringContainsQ[#, RegularExpression["\\breturn\\b"]]&], fail["a return before the end of the body"]];
            usings = Range[LengthWhile[kinds, # === "Using"&]];
            If[MemberQ[Drop[kinds, Length[usings]], "Using"], fail["a using-directive after the first statement"]];
            (* a second declarator, `T a = x, b = y;` *)
            Do[
                If[kinds[[k]] === "Decl",
                    With[{start = If[k === 1, 0, ends[[k - 1]]]},
                        If[AnyTrue[commas, start + info[[k, "HeadEnd"]] < # < ends[[k]]&], fail["a declaration of several names"]]
                    ]
                ]
                ,
                {k, n}
            ];
            params = functionParameterNames[rest, name, fnTemplateParams];
            If[params === $Failed, fail["a parameter pack, or a parameter that is unnamed, an array or a function pointer"]];
            isParam = AssociationThread[params -> True];
            uses = StringCases[blanks, $cppUseRx];
            If[IntersectingQ[fnTemplateParams, DeleteDuplicates[Flatten[uses]]], fail["the body names a template parameter of the function"]];
            Do[
                If[MemberQ[{"Decl", "Alias"}, kinds[[k]]],
                    If[KeyExistsQ[locals, info[[k, "Name"]]] || KeyExistsQ[isParam, info[[k, "Name"]]], fail["a name declared twice"]];
                    locals[info[[k, "Name"]]] = k
                ]
                ,
                {k, n}
            ];
            (* only locals and parameters matter, and a statement does not read the name it declares *)
            uses = MapThread[DeleteCases[Select[DeleteDuplicates[#1], KeyExistsQ[locals, #] || KeyExistsQ[isParam, #]&], Lookup[#2, "Name", None]]&, {uses, info}];
            (* repeated where used: constexpr declarations and references initialised from parameters *)
            Do[
                If[kinds[[k]] === "Decl" && (info[[k, "Constexpr"]] || info[[k, "Ref"]]) && !info[[k, "Array"]] &&
                        AllTrue[uses[[k]], KeyExistsQ[isParam, #] || MemberQ[replicated, locals[#]]&],
                    AppendTo[replicated, k]
                ]
                ,
                {k, n}
            ];
            isReplicated = AssociationThread[replicated -> True];
            (* declared in the function: arrays without initialiser *)
            hoisted = Select[Range[n], kinds[[#]] === "Decl" && info[[#, "Array"]] && !info[[#, "Constexpr"]] &&
                StringMatchQ[StringDrop[blanks[[#]], info[[#, "HeadEnd"]]], RegularExpression["[^;{}]*\\]\\s*;\\s*"]] &&
                AllTrue[uses[[#]], Function[u, KeyExistsQ[isParam, u] || KeyExistsQ[isReplicated, locals[u]]]]&];
            flow = Complement[Range[n], usings, replicated, hoisted];
            (* consecutive statements, up to `size` characters per group *)
            Do[
                If[curSize > 0 && curSize + StringLength[texts[[k]]] > size,
                    AppendTo[groups, cur];
                    {cur, curSize} = {{}, 0}
                ];
                AppendTo[cur, k];
                curSize += StringLength[texts[[k]]]
                ,
                {k, flow}
            ];
            AppendTo[groups, cur];
            (* one group would only add a call *)
            If[Length[groups] === 1, Throw[None, groupBody]];
            Do[groupOf[k] = g, {g, Length[groups]}, {k, groups[[g]]}];
            (* an array used by one group only is declared there *)
            Module[{private = Select[hoisted, Length[Union[groupOf /@ Select[flow, Function[k, MemberQ[uses[[k]], info[[#, "Name"]]]]]]] <= 1&]},
                hoisted = Complement[hoisted, private];
                replicated = Union[replicated, private];
                isReplicated = AssociationThread[replicated -> True]
            ];
            (* origin of a name: "P" (parameter or function array), "R" (repeated) or its group *)
            origin = Association @ Join[Thread[params -> "P"],
                KeyValueMap[#1 -> Which[MemberQ[hoisted, #2], "P", KeyExistsQ[isReplicated, #2], "R", True, groupOf[#2]]&, locals]];
            (* with the repeated declarations they need *)
            closure[names_List] :=
                FixedPoint[DeleteDuplicates[Join[#, Flatten[uses[[locals /@ Select[#, origin[#] === "R"&]]]]]]&, names];
            needs = Map[closure[DeleteDuplicates[Flatten[uses[[#]]]]]&, groups];
            (* a name declared in a later group is not the local it names here, e.g. one declared in a block *)
            imports = MapIndexed[Function[{names, g}, Select[names, origin[#] === "P" || (IntegerQ[origin[#]] && origin[#] < First[g])&]], needs];
            aliasQ[u_] := origin[u] =!= "P" && kinds[[locals[u]]] === "Alias";
            (* non-const locals (accumulators): copied in, returned if a later group reads them *)
            mutableQ[u_] := origin[u] =!= "P" && kinds[[locals[u]]] === "Decl" && !info[[locals[u], "Const"]] && !info[[locals[u], "Constexpr"]];
            holders[u_] := Prepend[Select[Range[Length[groups]], MemberQ[imports[[#]], u]&], origin[u]];
            (* the group whose result holds the value of `u` that group g reads *)
            source[u_, g_] := If[mutableQ[u], Max[Select[holders[u], # < g&]], origin[u]];
            exports = Table[
                Select[SortBy[Keys[locals], locals], Function[u, origin[u] =!= "P" && origin[u] =!= "R" &&
                    (origin[u] === g || (mutableQ[u] && MemberQ[imports[[g]], u])) &&
                    AnyTrue[Range[g + 1, Length[groups]], MemberQ[imports[[#]], u] && source[u, #] === g&]]]
                ,
                {g, Length[groups]}
            ];
            If[AnyTrue[Flatten[exports], info[[locals[#], "Ref"]] || info[[locals[#], "Array"]]&],
                fail["a later group reads a reference or an array declared in the body"]];
            (* members of the returned structs: values _v0, _v1, ..., types _t0, ... *)
            Do[
                MapIndexed[(member[{g, #1}] = p <> "v" <> ToString[First[#2] - 1])&, Select[exports[[g]], !aliasQ[#]&]];
                MapIndexed[(member[{g, #1}] = p <> "t" <> ToString[First[#2] - 1])&, Select[exports[[g]], aliasQ]]
                ,
                {g, Length[groups]}
            ];
            (* the groups whose returned structs group g reads: template parameters of the group *)
            sources = Table[Union[Cases[origin /@ Select[imports[[g]], !mutableQ[#]&], _Integer]], {g, Length[groups]}];
            (* separate arguments: parameters, then function arrays and non-const locals in declaration order *)
            arguments = Map[SortBy[Select[#, origin[#] === "P" || mutableQ[#]&], If[KeyExistsQ[isParam, #], {0, First @ FirstPosition[params, #]}, {1, locals[#]}]&]&, imports];
            binding[u_] := If[aliasQ[u],
                "using " <> u <> " = typename " <> p <> "R" <> ToString[origin[u]] <> "::" <> member[{origin[u], u}] <> ";",
                "auto &" <> u <> " = " <> p <> "r" <> ToString[origin[u]] <> "." <> member[{origin[u], u}] <> ";"];
            parameter[u_, i_] := p <> "A" <> ToString[i] <> If[mutableQ[u], " ", " &"] <> u;
            argument[u_, g_] := If[origin[u] === "P", u, p <> "r" <> ToString[source[u, g]] <> "." <> member[{source[u, g], u}]];
            call[g_] := structName <> "::" <> p <> ToString[g] <> "(" <>
                StringRiffle[Join[Map[argument[#, g]&, arguments[[g]]], Map[p <> "r" <> ToString[#]&, sources[[g]]]], ", "] <> ");";
            <|
                "StructDefinition" ->
                    StringJoin[
                        classHead, "\nstruct ", cls, "::", structName, "\n{",
                        Table[
                            With[{values = Select[exports[[g]], !aliasQ[#]&], types = Select[exports[[g]], aliasQ]},
                                {
                                    If[sources[[g]] === {} && arguments[[g]] === {},
                                        "\n",
                                        {"\n  template <", StringRiffle[Join[Map["typename " <> p <> "R" <> ToString[#]&, sources[[g]]], Table["typename " <> p <> "A" <> ToString[i], {i, 0, Length[arguments[[g]]] - 1}]], ", "], ">\n"}
                                    ],
                                    "  static __attribute__((noinline)) ", decorator, "auto ", p, ToString[g], "(",
                                    StringRiffle[Join[MapIndexed[parameter[#1, First[#2] - 1]&, arguments[[g]]], Map["const " <> p <> "R" <> # <> " &" <> p <> "r" <> #&, ToString /@ sources[[g]]]], ", "], ")\n  {",
                                    indent[texts[[usings]]],
                                    Map["\n    " <> binding[#]&, SortBy[Select[imports[[g]], IntegerQ[origin[#]] && !mutableQ[#]&], locals]],
                                    indent[texts[[Sort[Select[locals /@ needs[[g]], KeyExistsQ[isReplicated, #]&]]]]],
                                    indent[texts[[groups[[g]]]]],
                                    If[exports[[g]] === {},
                                        ""
                                        ,
                                        {
                                            "\n    struct ", p, "res\n    {",
                                            Map["\n      decltype(" <> # <> ") " <> member[{g, #}] <> ";"&, values],
                                            Map["\n      using " <> member[{g, #}] <> " = " <> # <> ";"&, types],
                                            "\n    };\n    return ", p, "res{", StringRiffle[values, ", "], "};"
                                        }
                                    ],
                                    "\n  }\n"
                                }
                            ]
                            ,
                            {g, Length[groups]}
                        ],
                        "};"
                    ],
                "Body" ->
                    StringJoin[
                        "{",
                        texts[[usings]],
                        texts[[Sort[Select[locals /@ closure[DeleteDuplicates[Flatten[uses[[hoisted]]]]], KeyExistsQ[isReplicated, #]&]]]],
                        texts[[hoisted]],
                        Table[
                            "\n  " <> Which[
                                g === Length[groups] && Last[kinds] === "Return", "return " <> call[g],
                                exports[[g]] =!= {}, "auto " <> p <> "r" <> ToString[g] <> " = " <> call[g],
                                True, call[g]
                            ]
                            ,
                            {g, Length[groups]}
                        ],
                        "\n}"
                    ]
            |>
        ]
        ,
        groupBody
    ];

(* ---- sub-kernel functions ----
   FunKit emits a large kernel as shared definitions (lookups, propagators) followed by one block per sub-kernel,
   `{ ...; _acc += ...; }`. Inlined, the compiler keeps the temporaries of all blocks alive together and spills
   them; with every block a function it does not inline, only those of one block. Each block becomes a noinline
   member function template of a nested struct, called in its place, that takes what the block reads from the body
   as arguments: const locals (of any type) and const parameters of arithmetic type by value, other parameters,
   references and arrays by reference. One non-const local (the accumulator) is passed by value and returned, several (one per
   output of MakeKernelGroup) by reference. Using-directives and constexpr declarations are repeated.
   Fewer than two blocks, or a body this does not understand: unchanged. *)

(* the type of a const parameter that is passed by value *)
$cppConstArithmeticRx = RegularExpression["\\s*(?:const\\s+)?(?:(?:signed|unsigned|short|long|int|char|bool|float|double|size_t)\\b\\s*)+(?:const\\b\\s*)?&?\\s*"];

(* `body` of member `name` with its top-level blocks as functions: <|"StructDefinition", "Body"|>; None for fewer
   than two blocks or a body that does not parse; a String with the reason if a block cannot become a function.
   `p`: prefix that starts no identifier in the header. *)
outlineBlocks[body_String, name_String, rest_String, fnTemplateParams_List, cls_String, classHead_String, structName_String, p_String] :=
    Catch[
        Module[{decorator = If[StringContainsQ[rest, RegularExpression["\\bKOKKOS_\\w*FUNCTION\\b|__device__"]], "KOKKOS_FUNCTION ", ""], fail,
                indent, inner, blanked, scan, ends, commas, n, texts, blanks, info, kinds, blocks, usings, params, paramDecl, locals = <||>,
                uses, localQ, constexprQ, valueQ, mutableQ, outlined},
            fail[reason_] := Throw[reason, outlineBlocks];
            indent[t_] := StringReplace[StringJoin[t], "\n" -> "\n  "];
            inner = StringTake[body, {2, -2}];
            blanked = StringReplace[inner, s : $cppBlankRx :> StringRepeat[" ", StringLength[s]]];
            scan = scanStatements[ToCharacterCode[blanked]];
            If[scan === {-1}, Throw[None, outlineBlocks]];
            ends = TakeWhile[scan, # > 0&];
            commas = Drop[scan, Length[ends] + 1];
            n = Length[ends];
            If[n === 0, Throw[None, outlineBlocks]];
            texts = StringTake[inner, Transpose[{Prepend[Most[ends] + 1, 1], ReplacePart[ends, -1 -> StringLength[inner]]}]];
            texts[[-1]] = StringReplace[texts[[-1]], RegularExpression["\\s+$"] -> ""];
            blanks = StringTake[blanked, Transpose[{Prepend[Most[ends] + 1, 1], ends}]];
            info = classifyStatement /@ blanks;
            blocks = Select[Range[n], AssociationQ[info[[#]]] && info[[#, "Kind"]] === "Block"&];
            If[Length[blocks] < 2, Throw[None, outlineBlocks]];
            If[StringContainsQ[blanked, RegularExpression["(?m)^[ \\t]*#"]], fail["a preprocessor line in the body"]];
            Scan[If[StringQ[#], fail[#]]&, info];
            kinds = info[[All, "Kind"]];
            usings = Range[LengthWhile[kinds, # === "Using"&]];
            If[MemberQ[Drop[kinds, Length[usings]], "Using"], fail["a using-directive after the first statement"]];
            If[AnyTrue[blanks[[blocks]], StringContainsQ[#, RegularExpression["\\breturn\\b"]]&], fail["a return inside a block"]];
            (* a second declarator, `T a = x, b = y;` *)
            Do[
                If[kinds[[k]] === "Decl",
                    With[{start = If[k === 1, 0, ends[[k - 1]]]},
                        If[AnyTrue[commas, start + info[[k, "HeadEnd"]] < # < ends[[k]]&], fail["a declaration of several names"]]
                    ]
                ]
                ,
                {k, n}
            ];
            If[IntersectingQ[fnTemplateParams, Flatten[StringCases[blanks[[blocks]], $cppUseRx]]], fail["a block names a template parameter of the function"]];
            params = functionParameters[rest, name, fnTemplateParams];
            If[params === $Failed, fail["a parameter pack, or a parameter that is unnamed, an array or a function pointer"]];
            paramDecl = Association[Map[#[[2]] -> #[[1]]&, params]];
            Do[
                If[MemberQ[{"Decl", "Alias"}, kinds[[k]]],
                    If[KeyExistsQ[locals, info[[k, "Name"]]] || KeyExistsQ[paramDecl, info[[k, "Name"]]], fail["a name declared twice"]];
                    locals[info[[k, "Name"]]] = k
                ]
                ,
                {k, n}
            ];
            (* the parameters and earlier locals that statement k names *)
            uses = Table[Select[DeleteDuplicates @ StringCases[blanks[[k]], $cppUseRx], KeyExistsQ[paramDecl, #] || Lookup[locals, #, n + 1] < k&], {k, n}];
            localQ[u_] := KeyExistsQ[locals, u];
            constexprQ[u_] := localQ[u] && kinds[[locals[u]]] === "Decl" && info[[locals[u], "Constexpr"]];
            valueQ[u_] :=
                If[localQ[u],
                    info[[locals[u], "Const"]] && !info[[locals[u], "Ref"]] && !info[[locals[u], "Array"]],
                    With[{type = StringDrop[paramDecl[u], -StringLength[u]]},
                        StringMatchQ[type, $cppConstArithmeticRx] && StringContainsQ[type, RegularExpression["\\bconst\\b"]]]
                ];
            mutableQ[u_] := localQ[u] && !constexprQ[u] && !info[[locals[u], "Const"]] && !info[[locals[u], "Ref"]] && !info[[locals[u], "Array"]];
            outlined =
                Table[
                    Module[{k = blocks[[b]], reads, constexprs, passed, acc, open, types},
                        reads = uses[[k]];
                        If[AnyTrue[reads, localQ[#] && kinds[[locals[#]]] === "Alias"&], fail["a block names a type declared in the body"]];
                        (* repeated: the constexpr declarations the block reads, and those they read *)
                        constexprs = FixedPoint[Union[#, Select[Flatten[uses[[locals /@ #]]], constexprQ]]&, Select[reads, constexprQ]];
                        (* a function parameter is no constant expression, so a repeated constexpr can only read constexprs *)
                        If[!AllTrue[Flatten[uses[[locals /@ constexprs]]], constexprQ], fail["a constexpr that reads a parameter, a type or a local other than a constexpr"]];
                        (* parameters in their order, then locals in declaration order *)
                        passed = SortBy[Select[reads, !constexprQ[#]&], If[localQ[#], {1, locals[#]}, {0, First @ FirstPosition[params[[All, 2]], #]}]&];
                        acc = Select[passed, mutableQ];
                        acc = If[Length[acc] === 1, First[acc], None];
                        types = Table[p <> "A" <> ToString[i - 1], {i, Length[passed]}];
                        open = First @ First @ StringPosition[blanks[[k]], "{", 1];
                        <|
                            "Function" ->
                                {
                                    If[passed === {}, "\n", "\n  template <" <> StringRiffle[Map["typename " <> #&, types], ", "] <> ">\n"],
                                    "  static __attribute__((noinline)) ", decorator, "auto ", p, ToString[b], "(",
                                    StringRiffle[MapThread[Which[#1 === acc, #2 <> " ", valueQ[#1], "const " <> #2 <> " ", True, #2 <> " &"] <> #1&, {passed, types}], ", "],
                                    ")\n  {",
                                    indent[texts[[usings]]],
                                    indent[texts[[Sort[locals /@ constexprs]]]],
                                    indent["\n  " <> StringDrop[texts[[k]], open - 1]],
                                    If[acc === None, "", "\n    return " <> acc <> ";"],
                                    "\n  }\n"
                                },
                            "Call" ->
                                StringTake[texts[[k]], open - 1] <> If[acc === None, "", acc <> " = "] <> structName <> "::" <> p <> ToString[b] <> "(" <>
                                    StringRiffle[passed, ", "] <> ");"
                        |>
                    ]
                    ,
                    {b, Length[blocks]}
                ];
            <|
                "StructDefinition" -> StringJoin[classHead, "\nstruct ", cls, "::", structName, "\n{", outlined[[All, "Function"]], "};"],
                "Body" -> StringJoin["{", ReplacePart[texts, Thread[blocks -> outlined[[All, "Call"]]]], "\n}"]
            |>
        ]
        ,
        outlineBlocks
    ];

(* the names of the template parameters in the `template<...>` heads of a function *)
templateParameterNames[heads_String] :=
    StringCases[heads, RegularExpression["([A-Za-z_]\\w*)\\s*(?=[,>=])"] -> "$1"];

(* `member` with the body `result` of groupBody or outlineBlocks, which defines the struct `structName` that the
   class declares *)
withNestedStruct[member_Association, structName_String, result_Association] :=
    Append[member, "Split" -> Join[member["Split"], <|
        "Declaration" -> "struct " <> structName <> ";\n" <> member["Indent"] <> member["Split"]["Declaration"],
        "Definition" -> result["StructDefinition"] <> "\n\n" <> unindent[member["Split"]["DefinitionHead"], member["Indent"]] <> result["Body"]|>]];

(* the name of the struct of `member`; `count` numbers overloads *)
nestedStructName[member_Association, prefix_String, count_Integer] :=
    prefix <> "_" <> member["Split"]["Name"] <> If[count > 1, "_" <> ToString[count], ""];

(* `member` with its sub-kernel blocks as functions, or None *)
outlineMember[member_Association, cls_String, classHead_String, prefix_String, count_Integer] :=
    Module[{split = member["Split"], structName = nestedStructName[member, prefix, count], outlined},
        outlined = outlineBlocks[unindent[member["Body"], member["Indent"]], split["Name"], split["Rest"],
            templateParameterNames[split["Heads"]], cls, classHead, structName, prefix];
        If[StringQ[outlined], Message[SplitKernelHeader::nosubfunctions, split["Name"], outlined]];
        If[AssociationQ[outlined], withNestedStruct[member, structName, outlined], None]
    ];

(* group the body of `member` if `mode` is True, or Automatic above the threshold *)
groupMember[member_Association, cls_String, classHead_String, prefix_String, count_Integer, {mode_, threshold_, size_}] :=
    Module[{split = member["Split"], structName = nestedStructName[member, prefix, count], grouped},
        If[mode === False || (mode =!= True && StringLength[member["Body"]] <= threshold),
            Return[member, Module]
        ];
        grouped = groupBody[unindent[member["Body"], member["Indent"]], split["Name"], split["Rest"],
            templateParameterNames[split["Heads"]], cls, classHead, structName, prefix, size];
        If[StringQ[grouped], Message[SplitKernelHeader::nogroups, split["Name"], grouped]];
        If[AssociationQ[grouped], withNestedStruct[member, structName, grouped], member]
    ];

Options[SplitKernelHeader] = {"SubkernelFunctions" -> False, "KernelBodyGroups" -> Automatic, "KernelBodyGroupThreshold" -> 2000000, "KernelBodyGroupSize" -> 600000};

SplitKernelHeader[header_String, opts : OptionsPattern[]] :=
    Module[{spans, kinds, delta, depthAfter, depthBefore, level, classMatch, classHead, classArgs, cls, isStruct, open, close,
            d0, stack = {}, namespaces, parenBalance, functionHeaderQ, access, items = {}, record, start, mode = "scan",
            bodyOpen, members, moved, conditionalQ, impl, groupSpec, subkernelFunctions, prefix = "_kg", counts = <||>},
        spans = StringPosition[header, $cppTokenRx, Overlaps -> False];
        kinds = Replace[StringTake[header, spans], {"{" -> 1, "}" -> -1, ";" -> 0, _ -> 2}, {1}];
        delta = Replace[kinds, 2 -> 0, {1}];
        depthAfter = Accumulate[delta];
        depthBefore = depthAfter - delta;
        (* the depth a token is at; a closing brace is at the depth it returns to *)
        level = depthBefore - (1 - Unitize[kinds + 1]);
        classMatch = StringPosition[header, RegularExpression["template\\s*<[^{};]*>\\s*(?:class|struct)\\s+[A-Za-z_]\\w*"]];
        If[Length[classMatch] =!= 1,
            Return[splitFailure[header, ToString[Length[classMatch]] <> " class templates"], Module]
        ];
        {classHead, classArgs, isStruct, cls} =
            First @ StringCases[StringTake[header, First[classMatch]],
                RegularExpression["(template\\s*<([^{};]*)>)\\s*(class|struct)\\s+([A-Za-z_]\\w*)"] :> {"$1", "$2", "$3" === "struct", "$4"}];
        cls = cls <> "<" <> StringRiffle[Map[Last[StringCases[#, RegularExpression["[A-Za-z_]\\w*"]]]&, StringSplit[classArgs, ","]], ", "] <> ">";
        open = SelectFirst[Range[Length[spans]], spans[[#, 1]] > classMatch[[1, 2]] && kinds[[#]] === 1&, None];
        If[open === None, Return[splitFailure[header, "no class body"], Module]];
        d0 = depthBefore[[open]];
        close = SelectFirst[Range[open + 1, Length[spans]], kinds[[#]] === -1 && depthAfter[[#]] === d0&, None];
        If[close === None, Return[splitFailure[header, "unbalanced braces"], Module]];
        (* the namespaces around the class: the definitions go into them as well *)
        Do[
            Switch[kinds[[i]], 1, AppendTo[stack, i], -1, stack = Most[stack]],
            {i, open - 1}
        ];
        namespaces =
            Map[
                StringCases[StringTake[header, {If[# === 1, 1, spans[[# - 1, 2]] + 1], spans[[#, 1]] - 1}],
                    RegularExpression["namespace\\s+([A-Za-z_][\\w:]*)\\s*$"] -> "$1"]&
                ,
                stack
            ];
        If[!AllTrue[namespaces, Length[#] === 1&],
            Return[splitFailure[header, "the class is not at namespace scope"], Module]
        ];
        namespaces = Flatten[namespaces];
        (* the members, from the tokens at class level *)
        parenBalance[a_, b_] :=
            With[{s = StringReplace[StringTake[header, {a, b}], $cppCommentRx -> ""]},
                StringCount[s, "("] - StringCount[s, ")"]
            ];
        functionHeaderQ[a_, b_] :=
            With[{s = StringReplace[StringTake[header, {a, b}], $cppCommentRx -> ""]},
                StringContainsQ[s, "("] && StringFreeQ[stripNested[s], "="]
            ];
        access = If[isStruct, "public", "private"];
        record[kind_, a_, b_, extra_ : <||>] :=
            AppendTo[items, Join[<|"Kind" -> kind, "Span" -> {a, b}, "Access" -> access|>, extra]];
        start = spans[[open, 2]] + 1;
        Do[
            With[{a = spans[[i, 1]], b = spans[[i, 2]], k = kinds[[i]]},
                Which[
                    (* a function body ends at the first closing brace back at class level *)
                    mode === "body",
                        If[k === -1,
                            Module[{pre = StringTake[header, {start, bodyOpen - 1}], labels, h0},
                                (* access labels in front of the function stay in kernel.hh *)
                                labels = StringPosition[pre, $accessLabelRx];
                                h0 = If[labels === {}, 0, labels[[-1, 2]]];
                                If[h0 > 0, access = Last @ StringCases[StringTake[pre, h0], $accessLabelRx -> "$1"]];
                                h0 = start + h0 + StringLength[First @ StringCases[StringDrop[pre, h0], RegularExpression["^\\s*"], 1]];
                                record["Function", h0, b,
                                    <|"Header" -> StringTake[header, {h0, bodyOpen - 1}], "Body" -> StringTake[header, {bodyOpen, b}],
                                      "Indent" -> First[StringCases[StringTake[header, {Max[1, h0 - 200], h0 - 1}], RegularExpression["([ \\t]*)$"] -> "$1"], ""]|>]
                            ];
                            start = b + 1;
                            mode = "scan"
                        ]
                    ,
                    (* a brace-initialised data member ends at its semicolon *)
                    mode === "init",
                        If[k === 0 && parenBalance[start, a] === 0,
                            record["Other", start, b];
                            start = b + 1;
                            mode = "scan"
                        ]
                    ,
                    k === 2,
                        If[StringTrim[StringTake[header, {start, a - 1}]] === "",
                            record["Skip", start, b];
                            start = b + 1
                        ]
                    ,
                    k === 0 && parenBalance[start, a] === 0,
                        With[{labels = StringCases[StringTake[header, {start, b}], $accessLabelRx -> "$1"]},
                            If[labels =!= {}, access = Last[labels]]
                        ];
                        record["Other", start, b];
                        start = b + 1
                    ,
                    (* a brace inside parentheses belongs to a requires-expression in the header *)
                    k === 1 && parenBalance[start, a - 1] === 0,
                        If[functionHeaderQ[start, a - 1],
                            bodyOpen = a;
                            mode = "body"
                            ,
                            mode = "init"
                        ]
                ]
            ]
            ,
            {i, Select[Range[open + 1, close - 1], level[[#]] === d0 + 1&]}
        ];
        If[mode =!= "scan", Return[splitFailure[header, "unterminated member"], Module]];
        members = Map[If[#["Kind"] === "Function", Append[#, "Split" -> splitMember[#, cls, classHead]], #]&, items];
        groupSpec = OptionValue[{"KernelBodyGroups", "KernelBodyGroupThreshold", "KernelBodyGroupSize"}];
        subkernelFunctions = OptionValue["SubkernelFunctions"];
        If[!BooleanQ[subkernelFunctions], Message[SplitKernelHeader::badopt, "SubkernelFunctions", subkernelFunctions, "True or False"]; Abort[]];
        If[!MemberQ[{True, False, Automatic}, groupSpec[[1]]], Message[SplitKernelHeader::badopt, "KernelBodyGroups", groupSpec[[1]], "True, False or Automatic"]; Abort[]];
        If[!(NumericQ[groupSpec[[2]]] && NonNegative[groupSpec[[2]]]), Message[SplitKernelHeader::badopt, "KernelBodyGroupThreshold", groupSpec[[2]], "a non-negative number"]; Abort[]];
        If[!(IntegerQ[groupSpec[[3]]] && groupSpec[[3]] > 0), Message[SplitKernelHeader::badopt, "KernelBodyGroupSize", groupSpec[[3]], "a positive integer"]; Abort[]];
        (* the names of the groups start with a prefix that starts no identifier of the header *)
        While[StringContainsQ[header, RegularExpression["(?<!\\w)" <> prefix]], prefix = prefix <> "x"];
        members =
            Map[
                If[#["Kind"] === "Function" && #["Split"] =!= None,
                    With[{count = counts[#["Split"]["Name"]] = Lookup[counts, #["Split"]["Name"], 0] + 1},
                        (* a body whose sub-kernels became functions is not grouped as well *)
                        Replace[If[subkernelFunctions, outlineMember[#, cls, classHead, prefix, count], None],
                            None :> groupMember[#, cls, classHead, prefix, count, groupSpec]]
                    ]
                    ,
                    #
                ]&
                ,
                members
            ];
        moved = Select[members, #["Kind"] === "Function" && #["Split"] =!= None&];
        If[moved === {}, Return[{header, $kernelImplStub}, Module]];
        (* the conditionals around the definitions; other directives (#warning) stay in kernel.hh only *)
        conditionalQ[item_] :=
            item["Kind"] === "Skip" &&
                StringMatchQ[StringTake[header, item["Span"]], RegularExpression["\\s*#\\s*(?:if|ifdef|ifndef|elif|elifdef|elifndef|else|endif)\\b[\\s\\S]*"]];
        impl =
            StringRiffle[
                Flatten @ Map[
                    Which[
                        #["Kind"] === "Function" && #["Split"] =!= None, #["Split"]["Definition"],
                        conditionalQ[#], StringTrim[StringTake[header, #["Span"]]],
                        True, {}
                    ]&
                    ,
                    members
                ]
                ,
                "\n\n"
            ];
        {
            StringReplacePart[header, Map[#["Split"]["Declaration"]&, moved], Map[#["Span"]&, moved]]
            ,
            $kernelImplStub <> "\n" <> StringJoin[Map["namespace " <> # <> "\n{\n"&, namespaces]] <> impl <> "\n" <>
                StringJoin[ConstantArray["}\n", Length[namespaces]]]
        }
    ];

SplitKernelHeader[___] :=
    (
        Message[MakeKernel::Invalid];
        Abort[]
    );

(* map_points() parameters: the destination, then every argument as a PointArg *)
mapPointsParameters[returnType_String, args_List, nOut_:None] :=
    Join[
        {
            If[nOut === None,
                <|"Name" -> "dest", "Type" -> "DiFfRG::PointSpan<" <> returnType <> ">", "Const" -> True, "Reference" -> False|>
                ,
                <|"Name" -> "dest", "Type" -> "std::array<DiFfRG::PointSpan<" <> returnType <> ">, " <> ToString[nOut] <> ">", "Const" -> True, "Reference" -> True|>
            ]
        }
        ,
        Map[Merge[{#, <|"Type" -> "DiFfRG::PointArg<" <> #["Type"] <> ">", "Reference" -> True, "Const" -> True|>}, Last]&, args]
    ];

(* run-time check that a "SharedGrids" group shares one grid; in map() and map_points(), not the per-point get() *)
sharedGridCheck[groups_List, paramNames_List] :=
    Module[{names, checks},
        names = Map[Select[Map[If[Head[#] === Symbol, SymbolName[#], ToString[#]]&, #], MemberQ[paramNames, #]&]&, groups];
        checks = Map["DiFfRG::check_shared_grid(\"" <> StringRiffle[#, ", "] <> "\", " <> StringRiffle[#, ", "] <> ");\n"&,
            Select[names, Length[#] > 1&]];
        If[checks === {}, "", "#if !defined(NDEBUG) || defined(DIFFRG_CHECK_SHARED_GRIDS)\n" <> StringJoin[checks] <> "#endif\n"]
    ];

Options[MakeKernel] = {"Coordinates" -> {}, "CoordinateArguments" -> {}, "IntegrationVariables" -> {}, "KernelDefinitions" -> $StandardKernelDefinitions, "Regulator" -> "DiFfRG::PolynomialExpRegulator", "RegulatorOpts" -> {"", ""}, "KernelBody" -> "", "KernelReturnType" -> "auto", "KernelReturnTransform" -> Identity, "ConstantBody" -> "", "ConstantReturnType" -> "auto", "ConstantReturnTransform" -> Identity, "Parameters" -> {}, "Name" -> "", "d" -> -1, "Integrator" -> "", "AD" -> False, "ComputeType" -> "double", "ctype" -> Automatic, "Device" -> "TBB", "Type" -> "double", "SplitKernel" -> False, "SeparateLookups" -> False, "Decorator" -> "static KOKKOS_FUNCTION", "MatsubaraEven" -> False, "KernelTraits" -> {}, "LatticeSymmetries" -> Automatic, "MapPoints" -> False, "Get" -> True, "SharedGrids" -> {}, "SubkernelFunctions" -> True, "KernelBodyGroups" -> Automatic};

Options[MakeKernelGroup] = Options[MakeKernel];

(* abort on unknown options *)
checkKnownOptions[opts_List] :=
    Module[{unknown = Complement[ToString /@ Keys[Flatten[opts]], Keys[Options[MakeKernel]]]},
        If[unknown =!= {},
            Message[MakeKernel::UnknownOption, unknown];
            Abort[]
        ];
    ];

MakeKernelGroup[members_List, opts : OptionsPattern[]] :=
    Module[{normalized},
        checkKnownOptions[{opts}];
        normalized = Map[Replace[#, {{k_, n_String} :> {k, 0, n}, {k_, c_, n_String} :> {k, c, n}, _ :> $Failed}]&, members];
        If[Length[members] < 2 || MemberQ[normalized, $Failed] || !DuplicateFreeQ[normalized[[All, 3]]],
            Message[MakeKernelGroup::members];
            Abort[]
        ];
        makeKernel[normalized[[All, 1]], normalized[[All, 2]], normalized[[All, 3]], opts]
    ];

MakeKernelGroup[___] :=
    (
        Message[MakeKernelGroup::members];
        Abort[]
    );

MakeKernel[__] :=
    (
        Message[MakeKernel::Invalid];
        Abort[]
    );

MakeKernel[kernelExpr_, opts : OptionsPattern[]] :=
    (
        checkKnownOptions[{opts}];
        MakeKernel @@ (Join[{kernelExpr, 0}, Thread[Rule @@ {#, OptionValue[MakeKernel, #]}]& @ Keys[Options[MakeKernel]]])
    );

MakeKernel[kernelExpr_, constExpr_, opts : OptionsPattern[]] :=
    (
        checkKnownOptions[{opts}];
        makeKernel[kernelExpr, constExpr, None, opts]
    );

(* MakeKernel and MakeKernelGroup; `outputs` is None, or the output names of a group *)
makeKernel[kernelExpr_, constExpr_, outputs_, OptionsPattern[MakeKernel]] :=
    Module[{group = outputs =!= None, nOut, multiReturn, multiOpts, gridOpts, destParam, getDestType, gridCheck, sumUp, expr, const, exec, kernel, constant, kernelClass, kernelHeader, integratorHeader, integratorCpp, integratorTemplateParams, tparams = <|"Name" -> "...t", "Type" -> "auto&&", "Reference" -> False, "Const" -> False|>, kernelDefs = OptionValue["KernelDefinitions"], coordinates = OptionValue["Coordinates"], getArgs = OptionValue["CoordinateArguments"], intVariables = OptionValue["IntegrationVariables"], preArguments, regulator, params, adSpecs, explParamAD, arguments, outputPath, sources, returnType, returnTypePointer, spec, parameters, parametersKernel, kernelReturnType, kernelImpl, matsubaraEvenTrait, kernelTraits},
        spec = Association @@ Thread[Rule @@ {#, OptionValue[#]}]& @ Keys[Options[MakeKernel]];
        spec = resolveComputeType[spec];
        If[Not @ KernelSpecQ[spec],
            Message[MakeKernel::InvalidSpec];
            Abort[]
        ];
        If[group,
            Scan[
                If[#[[1]], Message[MakeKernelGroup::unsupported, #[[2]]]; Abort[]]&,
                {{TrueQ[spec["AD"]], "\"AD\" -> True"}, {TrueQ[spec["SplitKernel"]], "\"SplitKernel\""},
                 {TrueQ[spec["SeparateLookups"]], "\"SeparateLookups\""}}];
            spec["Outputs"] = Length[outputs]
        ];
        nOut = If[group, Length[outputs], None];
        (* the integrator's value type; map()/get() hand back its double counterpart *)
        multiReturn = If[group, "DiFfRG::MultiValue<" <> spec["ComputeType"] <> ", " <> ToString[nOut] <> ">", None];
        (* passed to FunKit only when used: older FunKit versions lack them *)
        multiOpts = If[group, {"MultiReturn" -> multiReturn}, {}];
        gridOpts = If[OptionValue["SharedGrids"] === {}, {}, {"SharedGrids" -> OptionValue["SharedGrids"]}];
        (* a member that is itself a list of contributions is summed, as for MakeKernel *)
        sumUp[e_] := Module[{r = e}, While[ListQ[r], r = Plus @@ r]; r];
        expr = If[group, Map[sumUp, kernelExpr], sumUp[kernelExpr]];
(* matsubara_even only if the kernel is symbolically even in the Matsubara frequency (last integration
   variable): the integrator then evaluates once and doubles. The kernel is not folded to its even part,
   which bloats rational integrands. *)
        matsubaraEvenTrait = {};
        If[TrueQ[OptionValue["MatsubaraEven"]] && Length[OptionValue["IntegrationVariables"]] > 0,
            Module[{mVar = variableName @ Last[OptionValue["IntegrationVariables"]]},
                (* a group is even only if every output is *)
                If[evenQ[expr, mVar],
                    matsubaraEvenTrait = {"static constexpr bool matsubara_even = true;"};
                    ,
                    Message[MakeKernel::notEven, OptionValue["Name"], mVar];
                ];
            ]
        ];
        const = If[group, Map[sumUp, constExpr], sumUp[constExpr]];
        intVariables = FunKit`Private`prepParam /@ intVariables;
        intVariables = Map[Append[#, "Type" -> realType[spec]]&, intVariables];
        getArgs = FunKit`Private`prepParam /@ getArgs;
        getArgs = Map[Append[#, "Type" -> realType[spec]]&, getArgs];
        (********************************************************************)
        (* First, the kernel itself *)
        (********************************************************************)
(* Interpolators are typed kernel_handle_t<Type, ctype>, what the integrator passes (a single-precision kernel
   gets the single-precision copy). Not `auto`: nvcc 12.8 fails on that abbreviated function template
   (internal error check_name_hiding_by_template_parameters). AD parameters stay `auto`. *)
        parametersKernel =
            Map[
                Which[
                    #["AD"] === True,
                        Merge[{#, <|"Type" -> "auto"|>}, Last]
                    ,
                    StringQ[#["Type"]] && StringContainsQ[#["Type"], "Interpolator"],
                        Merge[{#, <|"Type" -> "DiFfRG::kernel_handle_t<" <> #["Type"] <> ", " <> realType[spec] <> ">"|>}, Last]
                    ,
                    KeyFreeQ[#, "Type"],
                        Message[MakeKernel::MissingType, #["Name"]];
                        Merge[{#, <|"Type" -> "auto"|>}, Last]
                    ,
                    True,
                        #
                ]&
                ,
                spec["Parameters"]
            ];
(* kernel() return type in kernel.hh: concrete only where it cannot change a result. A group returns its
   MultiValue; Integrator_p2 and Integrator_fT_p2 convert to "ComputeType" anyway. Everything else keeps `auto`. *)
        kernelReturnType =
            Which[
                OptionValue["KernelReturnType"] =!= "auto", OptionValue["KernelReturnType"],
                group, multiReturn,
                MemberQ[parametersKernel, KeyValuePattern["Type" -> "auto"]], "auto",
                StringMatchQ[spec["Integrator"], RegularExpression["(DiFfRG::)?Integrator_(fT_)?p2(_1ang|_4D_2ang|_4D_3ang)?"]], spec["ComputeType"],
                True, "auto"
            ];
        kernel = withComputePrecision[spec,
            If[TrueQ[OptionValue["SplitKernel"]] || TrueQ[OptionValue["SeparateLookups"]],
                FunKit`MakeCppFunctionSplit[expr, "Name" -> "kernel", "Return" -> kernelReturnType, "Suffix" -> "", "Prefix" -> "static KOKKOS_INLINE_FUNCTION", "Decorator" -> OptionValue["Decorator"], "SeparateLookups" -> OptionValue["SeparateLookups"], "Parameters" -> Join[intVariables, getArgs, parametersKernel], "Body" -> StringTemplate["using namespace DiFfRG;using namespace DiFfRG::compute;\n`1`"][OptionValue["KernelBody"]], "ReturnTransform" -> OptionValue["KernelReturnTransform"], Sequence @@ gridOpts]
                ,
                FunKit`MakeCppFunction[expr, "Name" -> "kernel", "Return" -> kernelReturnType, "Suffix" -> "", "Prefix" -> "static KOKKOS_INLINE_FUNCTION", "Parameters" -> Join[intVariables, getArgs, parametersKernel], "Body" -> StringTemplate["using namespace DiFfRG;using namespace DiFfRG::compute;\n`1`"][OptionValue["KernelBody"]], "ReturnTransform" -> OptionValue["KernelReturnTransform"], Sequence @@ gridOpts, Sequence @@ multiOpts]
            ]];
        constant = withComputePrecision[spec, FunKit`MakeCppFunction[const, "Name" -> "constant", "Return" -> OptionValue["ConstantReturnType"], "Suffix" -> "", "Prefix" -> "static KOKKOS_INLINE_FUNCTION", "Parameters" -> Join[getArgs, parametersKernel], "Body" -> StringTemplate["using namespace DiFfRG;using namespace DiFfRG::compute;\n`1`"][OptionValue["ConstantBody"]], "ReturnTransform" -> OptionValue["ConstantReturnTransform"], Sequence @@ gridOpts, Sequence @@ multiOpts]];
        kernelTraits = Flatten[{OptionValue["KernelTraits"]}];
        If[StringContainsQ[spec["Integrator"], "IntegratorLat"] && OptionValue["LatticeSymmetries"] =!= False,
            kernelTraits = Join[kernelTraits, latticeSymmetryTraits[expr, OptionValue["IntegrationVariables"], kernelTraits]]
        ];
        kernelTraits = kernelTraitMembers[kernelTraits];
        kernelClass = FunKit`MakeCppClass["TemplateTypes" -> {"_Regulator"}, "Name" -> OptionValue["Name"] <> "_kernel", "MembersPublic" -> Join[{"using Regulator = _Regulator;"}, matsubaraEvenTrait, kernelTraits, {kernel, constant}], "MembersPrivate" -> kernelDefs];
        kernelHeader = FunKit`MakeCppHeader["Includes" -> Join[{"DiFfRG/physics/interpolation.hh", "DiFfRG/physics/physics.hh"}, If[group, {"DiFfRG/common/multi_value.hh"}, {}]], "Body" -> {"namespace DiFfRG {", kernelClass, StringTemplate["} using DiFfRG::`1`_kernel;"][spec["Name"]]}];
        {kernelHeader, kernelImpl} = SplitKernelHeader[kernelHeader, "SubkernelFunctions" -> OptionValue["SubkernelFunctions"], "KernelBodyGroups" -> OptionValue["KernelBodyGroups"]];
        (********************************************************************)
        (* Next, the corresponding class holding the map and get functions *)
        (********************************************************************)
        (* parameters of map/get, with and without AD *)
        parameters = spec["Parameters"];
        params = FunKit`Private`prepParam /@ parameters;
        params = First @ processParameters[params, $ADReplacements];
        arguments = StringRiffle[Map[#["Name"]&, params], ", "];
        getArgs = FunKit`Private`prepParam /@ getArgs;
        getArgs = Map[Append[#, "Type" -> "double"]&, getArgs];
        getArgs = First @ processParameters[getArgs, $ADReplacements];
        preArguments = StringRiffle[Map[#["Name"]&, getArgs], ", "];
        If[preArguments =!= "",
            preArguments = preArguments <> ", "
        ];
        (* execution space; default TBB, as a GPU integrator's get() must not be called from several threads *)
        exec =
            If[KeyFreeQ[spec, "Device"] || FreeQ[{"GPU", "Threads"}, spec["Device"]],
                "DiFfRG::TBB_exec"
                ,
                DeviceExecSpace[spec["Device"]]
            ];
        integratorTemplateParams = TemplateParameterGeneration[spec];
        integratorTemplateParams = StringRiffle[integratorTemplateParams, ", "];
        returnType = resultType[spec];
        returnTypePointer = StringTemplate["`1`*"][returnType];
        (* map() writes one array per output of a group, get() a MultiValue *)
        destParam =
            If[group,
                <|"Name" -> "dest", "Type" -> "std::array<" <> returnTypePointer <> ", " <> ToString[nOut] <> ">", "Const" -> True, "Reference" -> True|>
                ,
                <|"Name" -> "dest", "Type" -> returnTypePointer, "Const" -> False, "Reference" -> False|>
            ];
        getDestType = If[group, "DiFfRG::MultiValue<" <> returnType <> ", " <> ToString[nOut] <> ">", returnType];
        gridCheck = sharedGridCheck[OptionValue["SharedGrids"], Map[#["Name"]&, params]];
        adSpecs =
            If[spec["AD"],
                Map[Merge[{#, <|"IntegratorTemplateParams" -> StringRiffle[TemplateParameterGeneration[spec, #["Replacements"]], ", "], "ReturnType" -> resultType[spec] /. #["Replacements"], "Params" -> Last @ processParameters[params, #["Replacements"]]|>}, Last]&, $ADSpecializations]
                ,
                {}
            ];
        (* header with the integrator class and its map/get methods *)
        integratorHeader =
            FunKit`MakeCppHeader[
(* kernel.hh, not a forward declaration: the integrator's trait detectors read false on an incomplete kernel
   type, so translation units would instantiate different integrators (ODR violation, wrong results). *)
                "Includes" -> {"DiFfRG/physics/integration.hh", "DiFfRG/physics/physics.hh", "DiFfRG/physics/interpolation.hh", "kernel.hh"}
                ,
                "Body" ->
                    {
                        "namespace DiFfRG {\n"
                        ,
                        FunKit`MakeCppClass[
                            "Name" -> StringTemplate["`Name`_integrator"][spec]
                            ,
                            "MembersPublic" ->
                                Join[
                                    {FunKit`MakeCppFunction["Name" -> StringTemplate["`Name`_integrator"][spec], "Parameters" -> {<|"Type" -> "DiFfRG::QuadratureProvider", "Reference" -> True, "Const" -> False, "Name" -> "quadrature_provider"|>, <|"Type" -> "DiFfRG::ConfigTree", "Reference" -> True, "Const" -> True, "Name" -> "config"|>}, "Body" -> None, "Return" -> ""], getRegulator[OptionValue["Regulator"], OptionValue["RegulatorOpts"]], StringTemplate["`1`<`2`> integrator;"][spec["Integrator"], integratorTemplateParams]}
                                    ,
                                    Map[StringTemplate["`1`<`2`> integrator_`3`;"][spec["Integrator"], #["IntegratorTemplateParams"], #["Suffix"]]&, adSpecs]
                                    ,
                                    Map[FunKit`MakeCppFunction["Name" -> "map", "Return" -> exec, "Body" -> None, "Parameters" -> Join[{destParam, <|"Name" -> "coordinates", "Reference" -> True, "Type" -> #, "Const" -> True|>}, params]]&, coordinates]
                                    ,
                                    If[Length[coordinates] > 0,
                                            #
                                            ,
                                            {}
                                        ]& @ {If[group,
                                                FunKit`MakeCppFunction["Name" -> "map", "Return" -> exec, "Body" -> "return device::apply([&](const auto...t){return map(dest, coordinates, t...);}, args);", "Parameters" -> Join[{destParam, <|"Name" -> "coordinates", "Reference" -> True, "Type" -> "C", "Const" -> True|>, <|"Name" -> "args", "Type" -> "device::tuple<T...>", "Reference" -> True, "Const" -> True|>}], "Templates" -> {"C", "...T"}]
                                                ,
                                                FunKit`MakeCppFunction["Name" -> "map", "Return" -> exec, "Body" -> "return device::apply([&](const auto...t){return map(dest, coordinates, t...);}, args);", "Parameters" -> Join[{<|"Name" -> "dest", "Type" -> "IT*", "Reference" -> False, "Const" -> False|>, <|"Name" -> "coordinates", "Reference" -> True, "Type" -> "C", "Const" -> True|>, <|"Name" -> "args", "Type" -> "device::tuple<T...>", "Reference" -> True, "Const" -> True|>}], "Templates" -> {"IT", "C", "...T"}]
                                            ]}
                                    ,
                                    Flatten[
                                        Map[
                                            With[{ad = #},
                                                Map[FunKit`MakeCppFunction["Name" -> "map", "Return" -> exec, "Body" -> None, "Parameters" -> Join[{<|"Name" -> "dest", "Type" -> StringTemplate["`1`*"][ad["ReturnType"]], "Const" -> False, "Reference" -> False|>, <|"Name" -> "coordinates", "Reference" -> True, "Type" -> #, "Const" -> True|>}, ad["Params"]]]&, coordinates]
                                            ]&
                                            ,
                                            adSpecs
                                        ]
                                    ]
                                    ,
                                    If[spec["Get"], {FunKit`MakeCppFunction["Name" -> "get", "Return" -> "void", "Body" -> None, "Parameters" -> Join[{<|"Name" -> "dest", "Type" -> getDestType, "Reference" -> True, "Const" -> False|>}, getArgs, params]], FunKit`MakeCppFunction["Name" -> "get", "Return" -> "void", "Body" -> "device::apply([&](const auto...t){get(dest, " <> preArguments <> "t...);}, args);", "Parameters" -> Join[{<|"Name" -> "dest", "Type" -> "IT", "Reference" -> True, "Const" -> False|>}, getArgs, {<|"Name" -> "args", "Type" -> "device::tuple<T...>", "Reference" -> True, "Const" -> True|>}], "Templates" -> {"IT", "...T"}]}, {}]
                                    ,
                                    If[spec["Get"], Map[FunKit`MakeCppFunction["Name" -> "get", "Return" -> "void", "Body" -> None, "Parameters" -> Join[{<|"Name" -> "dest", "Type" -> #["ReturnType"], "Reference" -> True, "Const" -> False|>}, getArgs, #["Params"]]]&, adSpecs], {}]
                                    ,
                                    If[TrueQ[spec["MapPoints"]],
                                        Join[
                                            {FunKit`MakeCppFunction["Name" -> "map_points", "Return" -> "void", "Body" -> None, "Parameters" -> mapPointsParameters[returnType, Join[getArgs, params], nOut]]}
                                            ,
                                            Map[FunKit`MakeCppFunction["Name" -> "map_points", "Return" -> "void", "Body" -> None, "Parameters" -> mapPointsParameters[#["ReturnType"], Join[getArgs, #["Params"]]]]&, adSpecs]
                                        ]
                                        ,
                                        {}
                                    ]
                                    ,
                                    If[group,
                                        {"static constexpr std::array<const char*, " <> ToString[nOut] <> "> output_names{{" <> StringRiffle[Map["\"" <> # <> "\""&, outputs], ", "] <> "}};"}
                                        ,
                                        {}
                                    ]
                                ]
                            ,
                            "MembersPrivate" -> {"DiFfRG::QuadratureProvider& quadrature_provider;"}
                        ]
                        ,
                        "}\nusing DiFfRG::" <> spec["Name"] <> "_integrator;"
                    }
            ];
        (* the methods of the class, one source file each *)
        integratorCpp["Constructor"] =
            FunKit`MakeCppBlock[
                "Includes" -> {"../kernel.hh"}
                ,
                "Body" ->
                    {
                        StringTemplate["#include \"../`Name`.hh\"\n"][spec]
                        ,
                        FunKit`MakeCppFunction[
                            "Name" -> StringTemplate["`Name`_integrator"][spec]
                            ,
                            "Class" -> StringTemplate["`Name`_integrator"][spec]
                            ,
                            "Suffix" ->
                                If[Length[adSpecs] > 0,
                                    ": integrator(quadrature_provider, config), " <> StringRiffle[Map[StringTemplate["integrator_`1`(quadrature_provider, config)"][#["Suffix"]]&, adSpecs], ", "] <> ", quadrature_provider(quadrature_provider)"
                                    ,
                                    ": integrator(quadrature_provider, config), quadrature_provider(quadrature_provider)"
                                ]
                            ,
                            "Body" -> ""
                            ,
                            "Parameters" -> {<|"Type" -> "DiFfRG::QuadratureProvider", "Reference" -> True, "Const" -> False, "Name" -> "quadrature_provider"|>, <|"Type" -> "DiFfRG::ConfigTree", "Reference" -> True, "Const" -> True, "Name" -> "config"|>}
                            ,
                            "Return" -> ""
                        ]
                    }
            ];
        integratorCpp["CT", "get"] = FunKit`MakeCppBlock["Includes" -> {"../kernel_impl.hh"}, "Body" -> {StringTemplate["#include \"../`Name`.hh\"\n"][spec], FunKit`MakeCppFunction["Name" -> "get", "Class" -> StringTemplate["`Name`_integrator"][spec], "Body" -> StringTemplate["integrator.get(dest, `1` `2`);"][preArguments, arguments], "Parameters" -> Join[{<|"Name" -> "dest", "Type" -> getDestType, "Reference" -> True, "Const" -> False|>}, getArgs, params], "Return" -> "void"]}];
        integratorCpp["AD", "get"] = FunKit`MakeCppBlock["Includes" -> {"../kernel_impl.hh"}, "Body" -> Join[{StringTemplate["#include \"../`Name`.hh\"\n"][spec]}, Map[FunKit`MakeCppFunction["Name" -> "get", "Class" -> StringTemplate["`Name`_integrator"][spec], "Body" -> StringTemplate["integrator_`1`.get(dest, `2` `3`);"][#["Suffix"], preArguments, arguments], "Parameters" -> Join[{<|"Name" -> "dest", "Type" -> #["ReturnType"], "Reference" -> True, "Const" -> False|>}, getArgs, #["Params"]], "Return" -> "void"]&, adSpecs]]];
        integratorCpp["CT", "map_points"] = FunKit`MakeCppBlock["Includes" -> {"../kernel_impl.hh"}, "Body" -> {StringTemplate["#include \"../`Name`.hh\"\n"][spec], FunKit`MakeCppFunction["Name" -> "map_points", "Class" -> StringTemplate["`Name`_integrator"][spec], "Body" -> gridCheck <> StringTemplate["integrator.map_points(dest, `1` `2`);"][preArguments, arguments], "Parameters" -> mapPointsParameters[returnType, Join[getArgs, params], nOut], "Return" -> "void"]}];
        integratorCpp["AD", "map_points"] = FunKit`MakeCppBlock["Includes" -> {"../kernel_impl.hh"}, "Body" -> Join[{StringTemplate["#include \"../`Name`.hh\"\n"][spec]}, Map[FunKit`MakeCppFunction["Name" -> "map_points", "Class" -> StringTemplate["`Name`_integrator"][spec], "Body" -> StringTemplate["integrator_`1`.map_points(dest, `2` `3`);"][#["Suffix"], preArguments, arguments], "Parameters" -> mapPointsParameters[#["ReturnType"], Join[getArgs, #["Params"]]], "Return" -> "void"]&, adSpecs]]];
        integratorCpp["CT", "map"] = Map[FunKit`MakeCppBlock["Includes" -> {"../kernel_impl.hh"}, "Body" -> {StringTemplate["#include \"../`Name`.hh\"\n"][spec], FunKit`MakeCppFunction["Name" -> "map", "Return" -> exec, "Class" -> StringTemplate["`Name`_integrator"][spec], "Body" -> gridCheck <> StringTemplate["return integrator.map(dest, coordinates, `1`);"][arguments], "Parameters" -> Join[{destParam, <|"Name" -> "coordinates", "Reference" -> True, "Type" -> #, "Const" -> True|>}, params]]}]&, coordinates];
        integratorCpp["AD", "map"] =
            Map[
                With[{coordinate = #},
                    FunKit`MakeCppBlock["Includes" -> {"../kernel_impl.hh"}, "Body" -> Join[{StringTemplate["#include \"../`Name`.hh\"\n"][spec]}, Map[FunKit`MakeCppFunction["Name" -> "map", "Return" -> exec, "Class" -> spec["Name"] <> "_integrator", "Body" -> StringTemplate["return integrator_`1`.map(dest, coordinates, `2`);"][#["Suffix"], arguments], "Parameters" -> Join[{<|"Name" -> "dest", "Type" -> StringTemplate["`1`*"][#["ReturnType"]], "Const" -> False, "Reference" -> False|>, <|"Name" -> "coordinates", "Reference" -> True, "Type" -> coordinate, "Const" -> True|>}, #["Params"]]]&, adSpecs]]]
                ]&
                ,
                coordinates
            ];
        outputPath = FileNameJoin[{flowDir, spec["Name"]}];
        ExportCode[FileNameJoin[{outputPath, spec["Name"] <> ".hh"}], integratorHeader];
        (* kernel_impl.hh first: an interrupted export never leaves the new class with the old bodies *)
        ExportCode[FileNameJoin[{outputPath, "kernel_impl.hh"}], kernelImpl];
        ExportCode[FileNameJoin[{outputPath, "kernel.hh"}], kernelHeader];
        sources = {FileNameJoin[{outputPath, "src", "constructor.cc"}]};
        ExportCode[sources[[-1]], integratorCpp["Constructor"]];
        If[spec["Get"],
            AppendTo[sources, FileNameJoin[{outputPath, "src", "CT_get.cc"}]];
            ExportCode[sources[[-1]], integratorCpp["CT", "get"]]
        ];
        Do[
            AppendTo[sources, FileNameJoin[{outputPath, "src", StringTemplate["CT_map_`1`.cc"][i]}]];
            ExportCode[sources[[-1]], integratorCpp["CT", "map"][[i]]]
            ,
            {i, 1, Length[coordinates]}
        ];
        If[TrueQ[spec["MapPoints"]],
            AppendTo[sources, FileNameJoin[{outputPath, "src", "CT_map_points.cc"}]];
            ExportCode[sources[[-1]], integratorCpp["CT", "map_points"]];
            If[spec["AD"],
                AppendTo[sources, FileNameJoin[{outputPath, "src", "AD_map_points.cc"}]];
                ExportCode[sources[[-1]], integratorCpp["AD", "map_points"]]
            ]
        ];
        If[spec["AD"],
            If[spec["Get"],
                AppendTo[sources, FileNameJoin[{outputPath, "src", "AD_get.cc"}]];
                ExportCode[sources[[-1]], integratorCpp["AD", "get"]]
            ];
            Do[
                AppendTo[sources, FileNameJoin[{outputPath, "src", StringTemplate["AD_map_`1`.cc"][i]}]];
                ExportCode[sources[[-1]], integratorCpp["AD", "map"][[i]]]
                ,
                {i, 1, Length[coordinates]}
            ];
        ];
        sources = Map[StringReplace[#, outputPath -> StringTemplate["${CMAKE_CURRENT_SOURCE_DIR}/`Name`"][spec]]&, sources];
        If[Export[FileNameJoin[{outputPath, "sources.m"}], sources] === $Failed,
            Message[MakeKernel::exportFailed, FileNameJoin[{outputPath, "sources.m"}]];
            Abort[]
        ];
        Print["Please run UpdateFlows[] to export an up-to-date CMakeLists.txt"];
    ];

End[]

EndPackage[]
