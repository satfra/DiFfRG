(* init.m — Test initialization for DiFfRG Mathematica tests *)

(* Test this tree, not an installed DiFfRG: the paclet contexts resolve via PacletDirectoryLoad, the
   subcontexts via $Path (prepend the parent of DiFfRG/). *)
$diffrGPackageDir = DirectoryName[DirectoryName[$InputFileName]];
$diffrGPackageParent = ParentDirectory[$diffrGPackageDir];
PacletDirectoryLoad[$diffrGPackageParent];
$Path = Prepend[DeleteCases[$Path, $diffrGPackageParent | $diffrGPackageDir], $diffrGPackageParent];

(* Load the DiFfRG CodeTools package *)
Block[{Print},
    Needs["DiFfRG`CodeTools`"];
];

(* Report the directory actually resolved, not the one we hoped for. *)
$diffrGResolvedFile = FindFile["DiFfRG`CodeTools`"];
$diffrGResolvedDir =
    If[StringQ[$diffrGResolvedFile],
        DirectoryName[$diffrGResolvedFile]
        ,
        "<unresolved>"
    ];
Print["  DiFfRG CodeTools loaded from: " <> $diffrGResolvedDir];
If[StringQ[$diffrGResolvedFile] && !StringStartsQ[ExpandFileName[$diffrGResolvedFile], ExpandFileName[$diffrGPackageDir]],
    Print["  WARNING: tests are running against a DiFfRG package OUTSIDE this repository!"];
    Print["           expected under: " <> $diffrGPackageDir];
];
