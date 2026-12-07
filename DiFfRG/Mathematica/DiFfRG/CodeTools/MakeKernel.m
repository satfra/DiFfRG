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
The option \"MapPoints\" (default False) additionally emits map_points(dest, args...), which evaluates the integral at dest.size() points in one launch (dest is a DiFfRG::PointSpan); every argument is a DiFfRG::PointArg, i.e. a single value or one value per point (a DiFfRG::PointSpan or std::vector). A model's evaluate_batch calls this. Supported by the vacuum and finite-temperature integrators, not by the lattice ones.
The option \"Get\" (default True) emits get(dest, args...), the integral at one point. Set it to False for a flow that is only ever mapped: get() is compiled in a translation unit of its own, with its own copy of the whole kernel, so on a large GPU flow it costs as much compile time and memory as map() does.
The lattice integrator \"Integrator\" -> \"DiFfRG::IntegratorLat\" with \"d\" -> 1..4 sums over the momenta of a periodic lattice; its \"IntegrationVariables\" are the momentum components {q0, ..., q(d-1)}, and the kernel must be even in every spatial component (and in q0 if q0_symmetric is set). It reads /integration/lattice/{N_t, N_s, a_t, a_s} and the optional q0_symmetric (default false) from the parameter file; d = 1 reads only N_t and a_t.
The option \"SharedGrids\" lists groups of interpolator parameters that live on one coordinate grid, e.g. \"SharedGrids\" -> {{ZA, ZA3, ZA4}}. Lookups of a group with identical arguments then share the coordinate transform (one index(), then at() per interpolator). map() and map_points() check at run time that the group really shares one grid, in builds without NDEBUG or with DIFFRG_CHECK_SHARED_GRIDS.
The option \"KernelTraits\" declares integrator traits on the emitted kernel class, as a list of names or name -> Boolean rules, e.g. \"KernelTraits\" -> {\"matsubara_finite_extent\"} or {\"matsubara_split\" -> True}. Each becomes a `static constexpr bool <name> = <value>;` member. \"MatsubaraEven\" stays a separate option because it carries a symbolic evenness check that a generic mechanism cannot.
The kernel class goes to kernel.hh, which declares kernel(), and the body of kernel() to kernel_impl.hh, which only the sources that evaluate the kernel (src/CT_*.cc, src/AD_*.cc) include; see SplitKernelHeader.";

MakeKernelGroup::usage = "MakeKernelGroup[{{kernelExpr1, constExpr1, \"output1\"}, {kernelExpr2, constExpr2, \"output2\"}, ...}, opts]
Make one kernel that computes several integrals of the same loop at once, e.g. several projections of one diagram onto different tensor structures. The outputs share everything that is common to their integrands (lookups, propagators, subexpressions), which makes the group substantially cheaper than separate kernels. A member may also be given as {kernelExpr, \"output\"} (no constant).
Takes the options of MakeKernel; all outputs share the parameters, integrator, coordinates and \"ComputeType\". \"KernelReturnTransform\" and \"ConstantReturnTransform\" may also be lists with one function per output.
The generated <Name>_integrator returns a DiFfRG::MultiValue: map() takes one destination per output, e.g. flows.<Name>.map({&res[i], &res[j]}, coordinates, args...), get() a DiFfRG::MultiValue<double, N>&, and map_points() an array of PointSpans. The member output_names lists the outputs in order.
Not available with \"AD\" -> True, the lattice integrators, \"SplitKernel\" or \"SeparateLookups\".";

MakeKernelGroup::members = "MakeKernelGroup expects a list of at least two members {kernelExpr, constExpr, \"name\"} or {kernelExpr, \"name\"}, with distinct names.";

MakeKernelGroup::unsupported = "MakeKernelGroup does not support `1`.";

MakeKernel::Invalid = "The given arguments are invalid. See MakeKernel::usage";

MakeKernel::InvalidSpec = "The given kernel specification is invalid.";

MakeKernel::InvalidSpec = "The parameters given to MakeKernel are not valid.";

MakeKernel::MissingKey = "The key \"`1`\" is missing.";

MakeKernel::MissingType = "Parameter \"`1`\" has no Type specified, defaulting to double.";

MakeKernel::InvalidKey = "The key \"`1`\" is invalid: `2`";

MakeKernel::exportFailed = "Export of sources.m to `1` failed.";

MakeKernel::noMapPoints = "\"MapPoints\" -> True is not available for the lattice integrator `1`: it has no map_points().";

MakeKernel::notEven = "MatsubaraEven requested for kernel \"`1`\" but it is not even in \"`2`\"; emitting the standard kernel (the integrator keeps the explicit kernel(+f0)+kernel(-f0) form). This is expected when the loop contains fermionic dressings evaluated at f0-shifted arguments.";

MakeKernel::ctypedeprecated = "The option \"ctype\" is deprecated; use \"ComputeType\" -> `1` instead.";

MakeKernel::InvalidTrait = "KernelTraits entry `1` is not a C++ identifier optionally followed by -> True|False.";

MakeKernel::UnknownOption = "Unknown option(s) `1`; Keys[Options[MakeKernel]] lists the known ones. A DiFfRG Mathematica package older than the C++ library does not know the library's newer options.";

SplitKernelHeader::usage = "SplitKernelHeader[header] splits the text of a kernel header, a class template whose member functions are all defined in the class, into {kernelHeader, kernelImpl}, the texts of kernel.hh and kernel_impl.hh.
kernel.hh keeps the complete class, with its traits, constant() and its private members, and only declares the other public static member functions. kernel_impl.hh includes kernel.hh and defines those out of the class. The flow's <Name>.hh and src/constructor.cc include kernel.hh only; the sources that evaluate the kernel (src/CT_*.cc, src/AD_*.cc) include kernel_impl.hh, so the kernel bodies are compiled only there.
MakeKernel writes this layout. A generator that overwrites a flow's kernel.hh with its own class must write it in the same two files.";

SplitKernelHeader::fallback = "Cannot split the kernel header (`1`); kernel.hh keeps every body and kernel_impl.hh only includes it.";

Begin["`Private`"]

Needs["DiFfRG`CodeTools`Utils`"]

Needs["DiFfRG`CodeTools`Directory`"]

Needs["DiFfRG`CodeTools`Export`"]

Needs["DiFfRG`CodeTools`TemplateParameterGeneration`"]

Needs["DiFfRG`CodeTools`Regulator`"]

(* "float" is the integrator value type of a single-precision kernel ("ComputeType" -> "float"); its AD
   integrators differentiate in single precision as well. *)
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

(* "ctype" is the old name of "ComputeType"; an explicit ctype still wins so old scripts keep working. *)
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

(* map()/get() hand results back in double even when the integrator runs in float, so the
   caller's double state vectors need no staging. *)
resultType[spec_Association] :=
    StringReplace[spec["ComputeType"], "float" -> "double"];

(* Print the kernel's literals as float (0.5f, complex<float>) in single precision; a double
   literal would silently promote the whole expression back to double. *)
SetAttributes[withComputePrecision, HoldRest];

withComputePrecision[spec_Association, body_] :=
    Block[{FunKit`Private`$codePrecision = If[singlePrecisionQ[spec], "single", FunKit`Private`$codePrecision]},
        body
    ];

(* Emit arbitrary integrator traits as class members. The traits are what the finite-T
   integrator branches on (matsubara_even, matsubara_finite_extent, matsubara_split), and a
   `requires { requires K::trait; }` detector reads FALSE for anything it cannot see -- a
   substitution failure, not an error. So a mistyped name is silently a disabled trait and a
   wrong right-hand side with no diagnostic; validate the name here instead. *)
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
                        If[Not[StringQ[name]] || Not[StringMatchQ[name, RegularExpression["[A-Za-z_][A-Za-z0-9_]*"]]] || Not[BooleanQ[value]],
                            Message[MakeKernel::InvalidTrait, t];
                            Abort[]
                        ];
                        "static constexpr bool " <> name <> " = " <> If[TrueQ[value], "true", "false"] <> ";"
                    ]
                ]
                ,
                list
            ];
        DeleteDuplicates[entries]
    ];

(* Internal functions added here with Internal`*::usage *)

(* ---- kernel.hh / kernel_impl.hh -----------------------------------------------------------------
   kernel.hh is included by every translation unit that includes <Name>.hh, and it must stay the
   COMPLETE class there (see the kernel.hh include of <Name>.hh). What is large are the bodies of the
   functions the integrator calls, and only the sources that evaluate the kernel need them, so they move
   to kernel_impl.hh as out-of-class definitions.

   The split works on the text of the generated header. Comments, preprocessor lines and string and
   character literals are single tokens; otherwise only braces and semicolons are, so a body, however
   large, is skipped by its brace depth. *)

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

(* A function defined in the class is implicitly inline; its out-of-class definition must say so
   unless a decorator does, or the compiler's inlining heuristics change. *)
inlineQ[header_String] :=
    StringContainsQ[header, RegularExpression["\\binline\\b|KOKKOS_INLINE_FUNCTION|KOKKOS_FORCEINLINE_FUNCTION|__forceinline__"]];

(* <|"Declaration", "Definition"|> of member function `fn` of the class template `cls` (with its
   arguments, e.g. V_kernel<_Regulator>) whose template head is `classHead`; None if it stays in the
   class. Staying are constant(), whose deduced return type the integrators' provides_constant reads,
   the private helpers (regulator wrappers), constexpr functions, which traits may evaluate, and anything
   whose out-of-class form would need more than a qualified name: default arguments, requires clauses,
   attributes, preprocessor lines in the header. *)
splitMember[fn_Association, cls_String, classHead_String] :=
    Module[{header, heads, rest, name, namePos, open, specifiers, def},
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
        namePos = First @ First @ StringPosition[rest, RegularExpression["\\b" <> name <> "\\s*\\("], 1];
        open = namePos - 1 + First @ First @ StringPosition[StringDrop[rest, namePos - 1], "(", 1];
        (* a default argument *)
        If[StringContainsQ[stripNested[StringTake[rest, {open + 1, matchingBracket[rest, open, {"(", ")"}] - 1}]], "="],
            Return[None, Module]
        ];
        specifiers = StringTrim[StringReplace[StringTake[rest, namePos - 1], RegularExpression["\\bstatic\\b\\s*"] -> "", 1]];
        def = classHead <> "\n" <> heads <> If[inlineQ[rest], "", "inline "] <> specifiers <> " " <> cls <> "::" <> StringDrop[rest, namePos - 1] <> "\n" <> fn["Body"];
        <|
            (* comments in the header, e.g. a closing `// clang-format on`, stay in kernel.hh after the declaration *)
            "Declaration" -> StringReplace[heads, "\n" -> "\n" <> fn["Indent"]] <> If[inlineQ[rest], rest, StringReplace[rest, RegularExpression["\\bstatic\\b"] -> "static inline", 1]] <> ";" <>
                StringJoin[Map["\n" <> fn["Indent"] <> #&, StringCases[fn["Header"], $cppCommentRx]]],
            (* without the class's indentation *)
            "Definition" -> If[fn["Indent"] === "", def, StringReplace[def, "\n" <> fn["Indent"] -> "\n"]]
        |>
    ];

splitFailure[header_String, reason_String] :=
    (
        Message[SplitKernelHeader::fallback, reason];
        {header, $kernelImplStub}
    );

SplitKernelHeader[header_String] :=
    Module[{spans, kinds, delta, depthAfter, depthBefore, level, classMatch, classHead, classArgs, cls, isStruct, open, close,
            d0, stack = {}, namespaces, parenBalance, functionHeaderQ, access, items = {}, record, start, mode = "scan",
            bodyOpen, members, moved, conditionalQ, impl},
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

(* Parameters of a map_points() method: the destination array, then every argument as a PointArg,
   so the caller decides per call which arguments vary between points. *)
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

(* The run-time check that a "SharedGrids" group really shares one grid, for the bodies of map() and
   map_points(); not get(), which is often called per point. Only the groups' members that are parameters
   of this kernel count. *)
sharedGridCheck[groups_List, paramNames_List] :=
    Module[{names, checks},
        names = Map[Select[Map[If[Head[#] === Symbol, SymbolName[#], ToString[#]]&, #], MemberQ[paramNames, #]&]&, groups];
        checks = Map["DiFfRG::check_shared_grid(\"" <> StringRiffle[#, ", "] <> "\", " <> StringRiffle[#, ", "] <> ");\n"&,
            Select[names, Length[#] > 1&]];
        If[checks === {}, "", "#if !defined(NDEBUG) || defined(DIFFRG_CHECK_SHARED_GRIDS)\n" <> StringJoin[checks] <> "#endif\n"]
    ];

Options[MakeKernel] = {"Coordinates" -> {}, "CoordinateArguments" -> {}, "IntegrationVariables" -> {}, "KernelDefinitions" -> $StandardKernelDefinitions, "Regulator" -> "DiFfRG::PolynomialExpRegulator", "RegulatorOpts" -> {"", ""}, "KernelBody" -> "", "KernelReturnType" -> "auto", "KernelReturnTransform" -> Identity, "ConstantBody" -> "", "ConstantReturnType" -> "auto", "ConstantReturnTransform" -> Identity, "Parameters" -> {}, "Name" -> "", "d" -> -1, "Integrator" -> "", "AD" -> False, "ComputeType" -> "double", "ctype" -> Automatic, "Device" -> "TBB", "Type" -> "double", "SplitKernel" -> False, "SeparateLookups" -> False, "Decorator" -> "static KOKKOS_FUNCTION", "MatsubaraEven" -> False, "KernelTraits" -> {}, "MapPoints" -> False, "Get" -> True, "SharedGrids" -> {}};

Options[MakeKernelGroup] = Options[MakeKernel];

(* Abort on an option MakeKernel does not know, instead of generating without it. *)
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

(* The body of MakeKernel and MakeKernelGroup. `outputs` is None for a single integral, otherwise the
   output names of a group, with kernelExpr and constExpr lists of one expression per output. *)
makeKernel[kernelExpr_, constExpr_, outputs_, OptionsPattern[MakeKernel]] :=
    Module[{group = outputs =!= None, nOut, multiReturn, multiOpts, gridOpts, destParam, getDestType, gridCheck, sumUp, expr, const, exec, kernel, constant, kernelClass, kernelHeader, integratorHeader, integratorCpp, integratorTemplateParams, tparams = <|"Name" -> "...t", "Type" -> "auto&&", "Reference" -> False, "Const" -> False|>, kernelDefs = OptionValue["KernelDefinitions"], coordinates = OptionValue["Coordinates"], getArgs = OptionValue["CoordinateArguments"], intVariables = OptionValue["IntegrationVariables"], preArguments, regulator, params, adSpecs, explParamAD, arguments, outputPath, sources, returnType, returnTypePointer, spec, parameters, parametersKernel, kernelReturnType, kernelImpl, matsubaraEvenTrait, kernelTraits},
        spec = Association @@ Thread[Rule @@ {#, OptionValue[#]}]& @ Keys[Options[MakeKernel]];
        spec = resolveComputeType[spec];
        If[Not @ KernelSpecQ[spec],
            Message[MakeKernel::InvalidSpec];
            Abort[]
        ];
        If[TrueQ[spec["MapPoints"]] && StringContainsQ[spec["Integrator"], "IntegratorLat"],
            Message[MakeKernel::noMapPoints, spec["Integrator"]];
            Abort[]
        ];
        If[group,
            Scan[
                If[#[[1]], Message[MakeKernelGroup::unsupported, #[[2]]]; Abort[]]&,
                {{TrueQ[spec["AD"]], "\"AD\" -> True"}, {StringContainsQ[spec["Integrator"], "IntegratorLat"], "the lattice integrators"},
                 {TrueQ[spec["SplitKernel"]], "\"SplitKernel\""}, {TrueQ[spec["SeparateLookups"]], "\"SeparateLookups\""}}];
            spec["Outputs"] = Length[outputs]
        ];
        nOut = If[group, Length[outputs], None];
        (* the integrator's value type; map()/get() hand back its double counterpart *)
        multiReturn = If[group, "DiFfRG::MultiValue<" <> spec["ComputeType"] <> ", " <> ToString[nOut] <> ">", None];
        (* passed to FunKit only when used, so that MakeKernel keeps working with a FunKit that predates them *)
        multiOpts = If[group, {"MultiReturn" -> multiReturn}, {}];
        gridOpts = If[OptionValue["SharedGrids"] === {}, {}, {"SharedGrids" -> OptionValue["SharedGrids"]}];
        (* a member that is itself a list of contributions is summed, as for MakeKernel *)
        sumUp[e_] := Module[{r = e}, While[ListQ[r], r = Plus @@ r]; r];
        expr = If[group, Map[sumUp, kernelExpr], sumUp[kernelExpr]];
(* Matsubara evenness: the finite-T integrator sums kernel(+xt)+kernel(-xt) over
   the Matsubara frequency (the last integration variable). If the kernel is
   GENUINELY even in that variable (kernel(+f0) == kernel(-f0)), the integrator
   can evaluate it ONCE and double the result -- a real saving, with NO change to
   the kernel body. We do NOT symbolically fold to the even part: for rational
   integrands the even part is a ratio-of-products that BLOATS the kernel 2-4x.
   Instead we leave the kernel untouched and only set the `matsubara_even` trait
   when evenness is verified symbolically. Note: fermionic dressings evaluated at
   f0-shifted arguments (e.g. ZQ[f0+p0, ...]) generally BREAK evenness, so most
   finite-T kernels are NOT even and keep the explicit two-call form. *)
        matsubaraEvenTrait = {};
        If[TrueQ[OptionValue["MatsubaraEven"]] && Length[OptionValue["IntegrationVariables"]] > 0,
            Module[{mVar, diff, isEven},
                mVar = Last[OptionValue["IntegrationVariables"]];
                mVar =
                    If[StringQ[mVar],
                        mVar
                        ,
                        mVar["Name"]
                    ];
                diff = expr - (expr /. s_Symbol /; SymbolName[s] === mVar :> -s);
                (* a group is even only if every output is *)
                isEven = AllTrue[Flatten[{diff}], TrueQ[Quiet @ TimeConstrained[PossibleZeroQ[Simplify[#]], 180, False]]&];
                If[isEven,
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
(* Interpolators are named as kernel_handle_t<Type, ctype> in kernel() and constant(): the integrators
   pass a kernel their compact handles in its own precision (has_kernel_handle in
   DiFfRG/physics/interpolation/interpolator_handle.hh), so a single-precision kernel reads the
   single-precision copy of a double interpolator. kernel_handle_t is by definition the type
   to_kernel_handle<ctype> returns -- the handle where there is one and the argument itself where there
   is not -- so this names exactly what the integrator passes, for every parameter type.
   `auto` would do the same by deduction, but it makes each kernel an abbreviated function template,
   and nvcc 12.8 hits an internal error (check_name_hiding_by_template_parameters) on one of those in a
   generated translation unit. The AD parameters below stay `auto`: they are genuinely generic and do
   not trigger it. *)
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
(* The return type of kernel() in kernel.hh, which does not see the body: concrete only where that cannot
   change a result. A group returns the MultiValue its body constructs. The Integrator_p2 and Integrator_fT_p2
   families convert the value to their value type at once (`const NT result = KERNEL::kernel(...)`), so
   returning "ComputeType" only moves that conversion. IntegratorLat and Integrator_fT use the value as
   returned, and a body that evaluates in another precision (a double k in a float kernel) would round
   differently. Those keep `auto`, as do kernels with `auto` parameters (AD, untyped parameters); only the
   sources that call kernel() need the deduced type, and they include kernel_impl.hh. *)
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
        kernelTraits = kernelTraitMembers[OptionValue["KernelTraits"]];
        kernelClass = FunKit`MakeCppClass["TemplateTypes" -> {"_Regulator"}, "Name" -> OptionValue["Name"] <> "_kernel", "MembersPublic" -> Join[{"using Regulator = _Regulator;"}, matsubaraEvenTrait, kernelTraits, {kernel, constant}], "MembersPrivate" -> kernelDefs];
        kernelHeader = FunKit`MakeCppHeader["Includes" -> Join[{"DiFfRG/physics/interpolation.hh", "DiFfRG/physics/physics.hh"}, If[group, {"DiFfRG/common/multi_value.hh"}, {}]], "Body" -> {"namespace DiFfRG {", kernelClass, StringTemplate["} using DiFfRG::`1`_kernel;"][spec["Name"]]}];
        {kernelHeader, kernelImpl} = SplitKernelHeader[kernelHeader];
        (********************************************************************)
        (* Next, the corresponding class holding the map and get functions *)
        (********************************************************************)
        (*We set up lists of parameters for the map/get functions, depending on their AD setting*)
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
        (* Choose the execution space. Default is TBB: the per-point get() of a GPU integrator must not be called
           from several threads at once, as the assemblers' per-point callbacks are. map_points() runs on any. *)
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
        (* Now, we create the header which holds the class with the integrators and the map/get methods *)
        integratorHeader =
            FunKit`MakeCppHeader[
(* kernel.hh, NOT a forward declaration of <Name>_kernel. The integrator member below is
   Integrator_*<..., <Name>_kernel<Regulator>, ...>, and completing that type evaluates the
   integrator's kernel-trait detectors (`requires { requires K::matsubara_even; }` and friends). On
   an INCOMPLETE K every such detector is a substitution failure, i.e. silently false -- so a TU
   that had not seen kernel.hh built a DIFFERENT integrator class than one that had. That is an ODR
   violation, and it is not benign: flows.cc instantiates set_T() -> refresh_matsubara() with the
   traits off while the CT_*.cc TUs instantiate map() with them on, and the two disagree about
   which Matsubara rule is on the axis. It produced a wrong RHS (a factor ~2 in dtZA), not a
   diagnostic. The kernel bodies are not in kernel.hh but in kernel_impl.hh (SplitKernelHeader), which
   only the sources that evaluate the kernel include. *)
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
        (* Finally, the code fo rall methods of the class. we will save them to different files, so they can all be compiled in separate units.*)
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
