#pragma once

// DiFfRG
#include <DiFfRG/discretization/FEM/assembler/cg.hh>
#include <DiFfRG/discretization/FEM/assembler/dg.hh>
#include <DiFfRG/discretization/FEM/cg.hh>
#include <DiFfRG/discretization/FEM/dg.hh>
#include <DiFfRG/discretization/FV/assembler/KurganovTadmor.hh>
#include <DiFfRG/discretization/FV/discretization.hh>

namespace DiFfRG
{
  namespace MultiMesh
  {
    /// The default assembler of a discretization: CG::Assembler, DG::Assembler, FV::KurganovTadmor::Assembler.
    template <typename Discretization> struct AssemblerOf;
    template <typename... T> struct AssemblerOf<CG::Discretization<T...>> {
      using type = CG::Assembler<CG::Discretization<T...>>;
    };
    template <typename... T> struct AssemblerOf<DG::Discretization<T...>> {
      using type = DG::Assembler<DG::Discretization<T...>>;
    };
    template <typename... T> struct AssemblerOf<FV::Discretization<T...>> {
      using type = FV::KurganovTadmor::Assembler<FV::Discretization<T...>>;
    };
  } // namespace MultiMesh
} // namespace DiFfRG
