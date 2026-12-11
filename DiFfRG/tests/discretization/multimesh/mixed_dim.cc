#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>

#include <discretization/FEM/cg_test_model.hh>

#include <DiFfRG/common/init.hh>
#include <DiFfRG/discretization/data/output_path.hh>
#include <DiFfRG/discretization/data/output_session.hh>
#include <DiFfRG/discretization/multimesh/composite.hh>

#include <hdf5lib/hdf5.hh>

using namespace dealii;
using namespace DiFfRG;
using namespace cg_test;

TEST_CASE("A composite of a 1D and a 2D grid assembles and writes each grid in its dimension", "[multimesh]")
{
  DiFfRG::Init();
  using Model1 = ModelRich<1, false, false, false>;
  using Model2 = ModelRich<2, false, false, false>;
  using Discretization1 = CG::Discretization<Model1, RectangularMeshSerial<1>>;
  using Discretization2 = CG::Discretization<Model2, RectangularMeshSerial<2>>;

  auto config = make_config(1, 1, "0:0.125:1");
  config().as_object()["discretization"].as_object()["grids"] =
      json::value({{"plane", {{"grid", {{"x_grid", "0:0.25:1"}, {"y_grid", "0:0.5:1"}}}}}});
  config().as_object()["output"].as_object()["hdf5"] = true;
  config().as_object()["output"].as_object()["vtk"] = false;
  const auto config_1 = MultiMesh::grid_config(config, "line"), config_2 = MultiMesh::grid_config(config, "plane");
  Model1 model_1;
  Model2 model_2;
  RectangularMeshSerial<1> mesh_1{Config::ConfigurationMesh<1>(config_1)};
  RectangularMeshSerial<2> mesh_2{Config::ConfigurationMesh<2>(config_2)};
  Discretization1 discretization_1(mesh_1, config_1);
  Discretization2 discretization_2(mesh_2, config_2);
  Composite::Assembler assembler(config, Composite::part(discretization_1, model_1, "line"),
                                 Composite::part(discretization_2, model_2, "plane"));
  MultiMesh::FlowingVariables state(assembler);
  state.interpolate();
  const auto &u = state.spatial_data();
  const size_t n_1 = discretization_1.get_dof_handler().n_dofs(), n_2 = discretization_2.get_dof_handler().n_dofs();
  REQUIRE(assembler.n_dofs() == n_1 + n_2);

  // The 2D block is the 2D grid's own residual.
  CG::Assembler<Discretization2> alone(discretization_2, model_2, config_2);
  Vector<double> u_2(n_2), r_2(n_2), r(u.size());
  for (size_t i = 0; i < n_2; ++i)
    u_2[i] = u[n_1 + i];
  alone.residual(r_2, u_2, 1., u_2, 0.);
  assembler.residual(r, u, 1., u, 0.);
  REQUIRE(max_abs(r_2) > 0.);
  for (size_t i = 0; i < n_2; ++i)
    REQUIRE(r_2[i] == r[n_1 + i]);

  const auto path = OutputPath::temporary(TemporaryRetention::remove_on_destruction, "mixed_dim", "mixed_dim");
  {
    OutputSession<decltype(assembler)> data_out(path, config);
    data_out.write_frame(0., [&](auto &frame) { assembler.attach_data_output(frame, u, Vector<double>()); });
    data_out.finish();
  }
  auto file = DiFfRG::hdf5::File::open(path.run_file(".h5").string(), DiFfRG::hdf5::Access::ReadOnly);
  auto root = file.root();
  for (const auto &[series, dim] : {std::pair<std::string, hsize_t>("FE", 1), std::pair<std::string, hsize_t>("plane", 2)}) {
    INFO("series " << series);
    auto frame = root.open_group(series).open_group("000000");
    const auto extents = frame.open_dataset("nodes").dataspace().extents();
    REQUIRE(extents.size() == 2);
    REQUIRE(extents[1] == dim);
    REQUIRE(frame.has_dataset("u"));
    REQUIRE(frame.has_dataset("v"));
  }
}
