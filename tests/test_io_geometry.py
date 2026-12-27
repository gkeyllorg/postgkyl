"""Gkeyll geometry file conventions and coordinate decoding."""
import numpy as np
import pytest
from postgkyl.io import geometry as file_geometry


def test_geometry_components_support_cartesian_and_rz_layouts():
  mapc2p = {"geometry_type": file_geometry._MAPC2P_IDX}
  values = np.array([[[3.0, 4.0, 2.0], [0.0, 2.0, 5.0]]])
  major_r, vert_z, phi = file_geometry.geometry_components(
      values, mapc2p, "map.gkyl")
  np.testing.assert_allclose(major_r, [[5.0, 2.0]])
  np.testing.assert_allclose(vert_z, [[2.0, 5.0]])
  assert phi.shape == (1, 2)

  rz = {"geometry_type": 1}
  values_3d = np.ones((2, 2, 2, 3))
  major_r, vert_z, phi = file_geometry.geometry_components(
      values_3d, rz, "rz.gkyl")
  assert major_r.shape == vert_z.shape == phi.shape == (2, 2, 2)
  # A third R/Z component is phi on any grid, as Gkeyll's 2-D runs write it.
  values_2d = np.array([[[2.0, -1.0, 0.5], [3.0, 1.0, -0.5]]])
  major_r, vert_z, phi = file_geometry.geometry_components(
      values_2d, rz, "rz.gkyl")
  np.testing.assert_array_equal(phi, [[0.5, -0.5]])
  assert file_geometry.geometry_components(values_2d[..., :2], rz,
                                           "rz.gkyl")[2] is None


@pytest.mark.parametrize(("ctx", "values", "message"), [
    ({
        "geometry_type": file_geometry._MAPC2P_IDX
    }, np.ones((2, 2, 2)), "at least 3 Cartesian"),
    ({
        "geometry_type": 1
    }, np.ones(2), "at least 2 R/Z"),
])
def test_geometry_components_reject_short_layouts(ctx, values, message):
  with pytest.raises(ValueError, match=message):
    file_geometry.geometry_components(values, ctx, "bad.gkyl")


@pytest.mark.parametrize("prefix", ["sim-b2_", "sim_b2-"])
@pytest.mark.parametrize("kind", ["nodes", "mapc2p"])
def test_resolve_multiblock_companion_files(tmp_path, prefix, kind):
  source = tmp_path / (prefix + "elc_M0_0.gkyl")
  interior = tmp_path / (prefix + f"geo_int_{kind}.gkyl")
  corner = tmp_path / (prefix + "geo_corn_nodes.gkyl")
  interior.touch()
  corner.touch()
  tangents = tmp_path / (prefix + "geo_int_dxdz.gkyl")
  face = tmp_path / (prefix + "geo_surf0_nodes.gkyl")
  tangents.touch()
  face.touch()
  # Unrelated single-block geometry must not be chosen.
  (tmp_path / "sim-geo_int_nodes.gkyl").touch()
  found = file_geometry.resolve_geometry_files(str(source))
  assert (found.interior, found.kind, found.corner) == (str(interior), kind,
                                                        str(corner))
  assert found.tangents == str(tangents)
  assert found.faces == {0: str(face)}
  explicit = tmp_path / "custom_2.gkyl"
  explicit.touch()
  found = file_geometry.resolve_geometry_files(str(source),
                                               nodes_file=str(tmp_path /
                                                              "custom_*.gkyl"))
  assert found.interior == str(explicit)
