"""Explicit R-Z mapping and Gkeyll geometry compositions."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import warnings

import numpy as np
import pytest
from click.testing import CliRunner

import postgkyl as pg
from postgkyl import gpython
from postgkyl import operations as mapping
from postgkyl.cli.state import DataSpace
from postgkyl.numerics.rz import binormal_fraction
from postgkyl.operations._flux_surfaces import poloidal_rz
from postgkyl.operations.geometry import resolve_geometry

from generate_test_data import TWISTED_SPANS, twisted_fields

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "test_data")
F1D = os.path.join(
    DATA, "rt_gk_tcv_iwl_adapt_source_1x2v_p1",
    "rt_gk_tcv_iwl_adapt_source_1x2v_p1-ion_HamiltonianMoments_250.gkyl")
F2D = os.path.join(DATA, "gk_ltx_iwl_2x2v_p1",
                   "gk_ltx_iwl_2x2v_p1-elc_M2par_10.gkyl")
F2D_GEO = os.path.join(DATA, "gk_ltx_iwl_2x2v_p1",
                       "gk_ltx_iwl_2x2v_p1-geo_int_mapc2p.gkyl")
# TCV turbulence frame; nodes, corners and tangents from the TCV regression
# input rerun on its x-z grid.
F3D = os.path.join(DATA, "rt_gk_tcv_nt_iwl_3x2v_p1",
                   "rt_gk_tcv_nt_iwl_3x2v_p1-elc_M0_5.gkyl")
# ASDEX frame on open field lines, with modal geometry, corners and tangents.
F3D_OPEN = os.path.join(DATA, "gk_bgk_im_asdex_33292_high3_3x2v_p1",
                        "gk_bgk_im_asdex_33292_high3_3x2v_p1-elc_M0_1.gkyl")
GENERATED = Path(DATA) / "generated"

needs_gkeyll = pytest.mark.skipif(
    not gpython.available(), reason="no compiled Gkeyll (libg0core.so) found")


@needs_gkeyll
def test_2d_mapping_reference_grid_and_values():
  # nz_interp=1 samples the interpolation centers: the interpolated field.
  data = pg.load(F2D)
  mapped = pg.map_to_torus_rz(data, nz_interp=1)
  assert [axis.shape for axis in mapped.grid] == [(33, 33), (33, 33)]
  assert mapped.values.shape == (32, 32, 1)
  np.testing.assert_allclose(mapped.values,
                             data.interpolate().values,
                             rtol=1e-13)
  np.testing.assert_allclose(mapped.values.flat[:5], [
      3.12774618e30, 3.15719364e30, 3.23307916e30, 3.18034806e30, 3.15422838e30
  ],
                             rtol=2e-9)
  # nz_interp=2 halves each sample cell along z; p1 is linear within a cell,
  # so each pair of samples averages to the coarse one.
  refined = pg.map_to_torus_rz(data, nz_interp=2)
  assert [axis.shape for axis in refined.grid] == [(33, 65), (33, 65)]
  np.testing.assert_allclose(
      0.5 * (refined.values[:, 0::2] + refined.values[:, 1::2]),
      mapped.values,
      rtol=1e-13)


@needs_gkeyll
def test_3d_mapping_shapes_and_angle_dependence():
  data = pg.load(F3D)
  geometry = resolve_geometry(data.file_name)
  projection = mapping.resolve_rz_projection(data, geometry, nz_interp=2)
  at_zero = data.map_to_torus_rz(projection=projection, phi_tor=0.0)
  at_quarter = mapping.map_to_torus_rz(data,
                                       projection=projection,
                                       phi_tor=np.pi / 2)
  assert [axis.shape for axis in at_zero.grid] == [(97, 65), (97, 65)]
  assert at_zero.values.shape == (96, 64, 1)
  assert not np.allclose(at_zero.values, at_quarter.values)


@needs_gkeyll
def test_3d_mapping_reads_each_interpolation_point_at_its_own_angle():
  # With nz_interp=1 the slice samples the interpolated x and z centers. The
  # geometry puts binormal center y_k at phi_lo + (y_k - y_lo) / Ly * span,
  # so that angle must return the interpolated value at y_k exactly.
  data = pg.load(F3D)
  projection = mapping.resolve_rz_projection(data,
                                             resolve_geometry(data.file_name),
                                             nz_interp=1)
  values = data.interpolate().values[..., 0]
  y_lo, y_hi = data.grid[1][0], data.grid[1][-1]
  y_edges = np.linspace(y_lo, y_hi, values.shape[1] + 1)
  y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
  for ix, iz, k in ((0, 0, 3), (20, 10, 1), (60, 5, 30), (95, 31, 62)):
    angle = (projection.phi_lo[ix, iz] + (y_centers[k] - y_lo) /
             (y_hi - y_lo) * projection.span[ix, iz])
    mapped = data.map_to_torus_rz(projection=projection, phi_tor=angle)
    np.testing.assert_allclose(mapped.values[ix, iz, 0],
                               values[ix, k, iz],
                               rtol=1e-12)


@needs_gkeyll
@pytest.mark.parametrize("prefix", TWISTED_SPANS)
def test_3d_mapping_locates_every_angle_along_the_binormal_coordinate(prefix):
  # Exact p1 polynomials on a twisted geometry whose binormal domain fills
  # 1/4.19 of the torus, for either orientation of y. Geometry is known only
  # at interior Gauss nodes, like Gkeyll's, so every edge value extrapolates.
  data = pg.load(str(GENERATED / f"{prefix}-field_0.gkyl"))
  geometry = pg.resolve_geometry(data.file_name)
  projection = pg.resolve_rz_projection(data, geometry, nz_interp=4)
  zf = projection.zf
  # Samples within half a cell of the parallel ends, past the geometry nodes.
  assert np.count_nonzero(zf < geometry.coords[2][0]) == 2
  assert np.count_nonzero(zf > geometry.coords[2][-1]) == 2
  # p1 samples two subcell centers per radial cell.
  xs = (-1.0 + 0.5 * (np.arange(6) + 0.5))[:, None]

  for angle in (0.0, 0.9, -2.3):
    expected = twisted_fields(xs, zf, angle, TWISTED_SPANS[prefix])
    for comp in (0, 1):
      mapped = data.map_to_torus_rz(projection=projection,
                                    phi_tor=angle,
                                    comp=comp)
      np.testing.assert_allclose(mapped.values[..., 0],
                                 expected[comp],
                                 rtol=1e-13,
                                 atol=0)
      np.testing.assert_allclose(data.map_to_torus_rz(projection=projection,
                                                      phi_tor=angle + 2 * np.pi,
                                                      comp=comp).values,
                                 mapped.values,
                                 rtol=1e-13,
                                 atol=0)


@needs_gkeyll
def test_3d_mapping_pairs_a_geometry_written_on_another_grid_cell_by_cell():
  # This field spans y in +-0.0970 but its geometry file was written on
  # y in +-0.1076 by another run. The geometry's grid defines the mapping, so
  # geometry point k pairs with field point k: the angle the file gives
  # there, atan2(Y, X), is read at y point k; unpaired, edge points move ~3
  # cells. Inner rows (small turn between Gauss points) agree within 0.15.
  data = pg.load(F3D)
  geometry = resolve_geometry(data.file_name)
  np.testing.assert_allclose(geometry.domain[1], (-0.10763, 0.10763), atol=1e-5)
  xyz = pg.load(F3D.replace("elc_M0_5", "geo_int_mapc2p")).interpolate().values
  projection = mapping.resolve_rz_projection(data, geometry, nz_interp=1)
  num_y = xyz.shape[1]
  for ix, k, iz in ((0, 3, 0), (10, 60, 20), (23, 5, 31), (16, 58, 9)):
    angle = np.arctan2(xyz[ix, k, iz, 1], xyz[ix, k, iz, 0])
    read = num_y * binormal_fraction(angle, projection.phi_lo[ix, iz],
                                     projection.span[ix, iz]) - 0.5
    assert abs(read - k) < 0.15, (ix, k, iz, read)


@needs_gkeyll
def test_a_geometry_maps_the_same_on_any_computational_range():
  # Re-expressing the twisted geometry on other ranges (its own grid) must
  # place the data identically: the projection pairs the two grids.
  data = pg.load(str(GENERATED / "twisted_pos_3d_p1-field_0.gkyl"))
  geometry = pg.resolve_geometry(data.file_name)
  ranges = ((0.0, 1.0), (-1.0, 1.0), (10.0, 30.0))
  moved = replace(
      geometry,
      coords=[
          new_lo + (axis - lo) / (hi - lo) * (new_hi - new_lo)
          for axis, (lo, hi), (
              new_lo, new_hi) in zip(geometry.coords, geometry.domain, ranges)
      ],
      domain=ranges)
  expected = pg.resolve_rz_projection(data, geometry, nz_interp=2)
  actual = pg.resolve_rz_projection(data, moved, nz_interp=2)
  for name in ("r", "z", "phi_lo", "span"):
    np.testing.assert_allclose(getattr(actual, name),
                               getattr(expected, name),
                               rtol=1e-12,
                               atol=1e-12)
  with pytest.raises(ValueError, match="increasing"):
    pg.resolve_rz_projection(data, replace(geometry, domain=ranges[:2]))


@needs_gkeyll
def test_missing_toroidal_geometry_and_incompatible_projection_fail_clearly():
  data = pg.load(F3D)
  coords = [np.array([0.0, 1.0])] * 3
  values = np.ones((2, 2, 2))
  no_phi = mapping.Geometry(coords=coords,
                            major_r=values,
                            vert_z=values,
                            phi=None,
                            corner=None)
  with pytest.raises(ValueError, match="no toroidal-angle component"):
    mapping.resolve_rz_projection(data, no_phi)

  geometry = resolve_geometry(data.file_name)
  projection = mapping.resolve_rz_projection(data, geometry, nz_interp=2)
  shifted = data.clone()
  shifted.grid[0] = shifted.grid[0] + 0.01
  with pytest.raises(ValueError, match="computational grid does not match"):
    mapping.map_to_torus_rz(shifted, projection=projection)


@needs_gkeyll
def test_3d_projection_rejects_zero_span_geometry():
  data = pg.load(F3D)
  geometry = resolve_geometry(data.file_name)
  zero_span = replace(geometry,
                      phi=np.zeros_like(geometry.phi),
                      derivatives=None)
  with pytest.raises(ValueError, match="zero or non-finite"):
    mapping.resolve_rz_projection(data, zero_span)


@needs_gkeyll
def test_3d_projection_uses_corner_geometry_when_available():
  data = pg.load(F3D)
  geometry = resolve_geometry(data.file_name)
  corner_coords = [np.array(axis, copy=True) for axis in geometry.coords]
  dz = geometry.coords[2][-1] - geometry.coords[2][0]
  corner_coords[2] = np.array(
      [geometry.coords[2][0] - dz, geometry.coords[2][-1] + dz])
  corner_r = np.stack([geometry.major_r[..., 0], geometry.major_r[..., -1]],
                      axis=-1)
  corner_z = np.stack([geometry.vert_z[..., 0], geometry.vert_z[..., -1]],
                      axis=-1)
  with_corner = replace(geometry, corner=(corner_coords, corner_r, corner_z))
  projection = mapping.resolve_rz_projection(data, with_corner, nz_interp=2)
  assert projection.r.shape == projection.z.shape == (97, 65)


def _cubic_shape(x, z):
  """Flux surfaces cubic along z and linear across, x."""
  return (3.0 + x - 0.05 * z**3 + 0.1 * x * z**2, z - 0.02 * z**3 + 0.3 * x * z)


def _cubic_slope(x, z):
  return ((1.0 + 0.1 * z**2, -0.15 * z**2 + 0.2 * x * z),
          (0.3 * z, 1.0 - 0.06 * z**2 + 0.3 * x))


def _shaped_surfaces(x, z):
  """Triangular, elongated flux surfaces of minor radius 0.5 + 0.2 * x."""
  minor = 0.5 + 0.2 * x
  return 2.0 + minor * np.cos(z + 0.3 * np.sin(z)), 1.4 * minor * np.sin(z)


def _shaped_slope(x, z):
  minor, angle = 0.5 + 0.2 * x, z + 0.3 * np.sin(z)
  return ((0.2 * np.cos(angle),
           -minor * np.sin(angle) * (1.0 + 0.3 * np.cos(z))),
          (0.28 * np.sin(z), 1.4 * minor * np.cos(z)))


@needs_gkeyll
@pytest.mark.parametrize("num_dims", [2, 3])
def test_spline_reproduces_geometry_cubic_along_flux_surfaces(
    gkeyll_like_geometry, num_dims):
  # Hermite pieces reproduce a shape cubic along z, linear in x, exactly.
  field, geometry = gkeyll_like_geometry(_cubic_shape,
                                         3,
                                         5,
                                         num_dims=num_dims,
                                         slope=_cubic_slope)
  projection = pg.resolve_rz_projection(field,
                                        geometry,
                                        z_axis=0.4,
                                        nz_interp=3)
  z = np.linspace(-np.pi, np.pi, 16)
  r, vert_z = _cubic_shape(*np.meshgrid(field.grid[0], z, indexing="ij"))
  # Roundoff on values of order ten.
  np.testing.assert_allclose(projection.r, r, rtol=0, atol=1e-12)
  np.testing.assert_allclose(projection.z, vert_z + 0.4, rtol=0, atol=1e-12)
  if num_dims == 3:
    # phi = pi * y + 0.3 * z, so its lower binormal edge (y = 0) gives 0.3 z.
    np.testing.assert_allclose(projection.phi_lo,
                               np.broadcast_to(0.3 * projection.zf,
                                               projection.phi_lo.shape),
                               rtol=0,
                               atol=1e-13)
    np.testing.assert_allclose(projection.span, np.pi, rtol=0, atol=1e-13)


def _widening_circles(x, z):
  """Circles of radius 0.4 exp(1.5 x): curved across x."""
  minor = 0.4 * np.exp(1.5 * x)
  return 3.0 + minor * np.cos(z), minor * np.sin(z)


def _widening_slope(x, z):
  minor = 0.4 * np.exp(1.5 * x)
  return ((1.5 * minor * np.cos(z), -minor * np.sin(z)),
          (1.5 * minor * np.sin(z), minor * np.cos(z)))


@needs_gkeyll
@pytest.mark.parametrize("spline", [True, False])
def test_face_and_corner_points_lie_on_the_curves(gkeyll_like_geometry, spline):
  _, geometry = gkeyll_like_geometry(_widening_circles, 3, 6, faces=True)
  (x_face, *_), (z_face, *_) = geometry.faces
  corner = geometry.corner[0]
  for x, z in ((x_face[0], x_face[-1]), (z_face[0], z_face[-1]), (corner[0],
                                                                  corner[-1])):
    r, vert_z = poloidal_rz(geometry, x, z, spline=spline)
    expected = _widening_circles(*np.meshgrid(x, z, indexing="ij"))
    np.testing.assert_allclose(r, expected[0], rtol=0, atol=1e-13)
    np.testing.assert_allclose(vert_z, expected[1], rtol=0, atol=1e-13)


@needs_gkeyll
def test_neighbouring_blocks_meet_on_their_shared_faces(gkeyll_like_geometry):
  # Blocks on x in [0, 1] and [1, 2] share the surface x = 1. With faces,
  # both draw it with one spline through its exact points; without, each
  # extrapolates its own interior points.
  def seam(faces):
    _, inner = gkeyll_like_geometry(_widening_circles,
                                    2,
                                    6,
                                    faces=faces,
                                    slope=_widening_slope)
    _, outer = gkeyll_like_geometry(
        lambda x, z: _widening_circles(x + 1, z),
        2,
        6,
        faces=faces,
        slope=lambda x, z: _widening_slope(x + 1, z))
    z = np.linspace(-np.pi, np.pi, 97)
    inside = poloidal_rz(inner, np.array([1.0]), z, spline=True)
    outside = poloidal_rz(outer, np.array([0.0]), z, spline=True)
    return np.hypot(*(np.subtract(inside, outside))).max()

  assert seam(True) < 1e-13
  assert seam(False) > 1e-2


def _bicubic(x, z):
  return (3.0 + x**3 - 0.4 * x * z**2 + 0.02 * z**3,
          x + 0.5 * x**2 * z - 0.03 * z**3)


@needs_gkeyll
def test_face_spline_reproduces_geometry_cubic_in_x_and_z_without_tangents(
    gkeyll_like_geometry):
  # Not-a-knot splines through the exact points are exact for cubics, also
  # beyond the outer points.
  _, geometry = gkeyll_like_geometry(_bicubic, 2, 3, faces=True)
  x, z = np.linspace(-0.1, 1.1, 9), np.linspace(-3.5, 3.5, 11)
  r, vert_z = poloidal_rz(geometry, x, z, spline=True)
  expected = _bicubic(*np.meshgrid(x, z, indexing="ij"))
  np.testing.assert_allclose(r, expected[0], rtol=0, atol=1e-12)
  np.testing.assert_allclose(vert_z, expected[1], rtol=0, atol=1e-12)


@needs_gkeyll
def test_gkeyll_face_nodes_lie_on_the_curves():
  # ASDEX ships geo_surf nodes, so its x edges pass through them; TCV does
  # not, and maps as before.
  geometry = pg.resolve_geometry(F3D_OPEN)
  surf0 = np.asarray(
      pg.load(F3D_OPEN.replace("elc_M0_1", "geo_surf0_nodes")).values)[:, 0]
  r, vert_z = poloidal_rz(geometry,
                          geometry.corner[0][0],
                          geometry.coords[2],
                          spline=True)
  np.testing.assert_allclose(r, surf0[..., 0], rtol=0, atol=1e-13)
  np.testing.assert_allclose(vert_z, surf0[..., 1], rtol=0, atol=1e-13)
  assert pg.resolve_geometry(F3D).faces is None


@needs_gkeyll
@pytest.mark.parametrize("num_dims", [2, 3])
def test_spline_follows_the_radial_derivatives_too(gkeyll_like_geometry,
                                                   num_dims):
  # Cubic across x as well as along z: the radial derivatives make the
  # Hermite pieces exact where straight lines across x miss.
  def shape(x, z):
    return (3.0 + x + 0.4 * x**3 - 0.05 * z**3 + 0.1 * x**2 * z**2,
            z - 0.02 * z**3 + 0.3 * x**2 * z)

  def slope(x, z):
    return ((1.0 + 1.2 * x**2 + 0.2 * x * z**2, -0.15 * z**2 + 0.2 * x**2 * z),
            (0.6 * x * z, 1.0 - 0.06 * z**2 + 0.3 * x**2))

  field, geometry = gkeyll_like_geometry(shape,
                                         3,
                                         5,
                                         num_dims=num_dims,
                                         corner=False,
                                         slope=slope)
  z = np.linspace(-np.pi, np.pi, 16)
  r, vert_z = shape(*np.meshgrid(field.grid[0], z, indexing="ij"))
  splined = pg.resolve_rz_projection(field, geometry, nz_interp=3)
  np.testing.assert_allclose(splined.r, r, rtol=0, atol=1e-12)
  np.testing.assert_allclose(splined.z, vert_z, rtol=0, atol=1e-12)
  straight = pg.resolve_rz_projection(field,
                                      geometry,
                                      nz_interp=3,
                                      no_spline=True)
  assert np.abs(straight.r - r).max() > 1e-3


@needs_gkeyll
@pytest.mark.parametrize("no_spline, order", [(True, 2.0), (False, 4.0)])
def test_curved_geometry_converges_at_its_order_and_closes_each_surface(
    gkeyll_like_geometry, no_spline, order):
  # Straight lines converge at second order, Hermite pieces at fourth.

  def errors(nz, corner):
    field, geometry = gkeyll_like_geometry(_shaped_surfaces,
                                           4,
                                           nz,
                                           corner=corner,
                                           slope=_shaped_slope)
    projection = pg.resolve_rz_projection(field,
                                          geometry,
                                          nz_interp=4,
                                          no_spline=no_spline)
    r, vert_z = _shaped_surfaces(*np.meshgrid(
        field.grid[0], np.linspace(-np.pi, np.pi, 4 * nz + 1), indexing="ij"))
    seam = np.hypot(projection.r[:, 0] - projection.r[:, -1],
                    projection.z[:, 0] - projection.z[:, -1]).max()
    return np.hypot(projection.r - r, projection.z - vert_z).max(), seam

  (coarse, seam), (fine, _) = errors(24, True), errors(48, True)
  assert abs(np.log2(coarse / fine) - order) < 0.3
  # Corners close each surface; without them the ends leave a gap.
  assert seam < 1e-14
  assert errors(24, False)[1] > 1e-6


@needs_gkeyll
@pytest.mark.parametrize("no_spline", [False, True])
def test_toroidal_angle_follows_windings_beyond_half_a_turn(
    gkeyll_like_geometry, no_spline):
  # phi = pi y + 9 z, stored wrapped, turns up to 1.3 times between Gauss
  # points; dphi/dz restores each turn.
  field, geometry = gkeyll_like_geometry(_cubic_shape,
                                         3,
                                         4,
                                         slope=_cubic_slope,
                                         twist=9.0)
  projection = pg.resolve_rz_projection(field,
                                        geometry,
                                        nz_interp=5,
                                        no_spline=no_spline)
  offset = np.angle(np.exp(1j * (projection.phi_lo - 9.0 * projection.zf)))
  np.testing.assert_allclose(offset, 0.0, rtol=0, atol=1e-12)
  np.testing.assert_allclose(projection.span, np.pi, rtol=0, atol=1e-12)


@needs_gkeyll
def test_tangents_rescale_with_the_geometry_placed_on_another_z_range(
    gkeyll_like_geometry):
  # Same geometry on z in [0, 4]: z derivatives must rescale.
  field, geometry = gkeyll_like_geometry(_cubic_shape, 3, 6, slope=_cubic_slope)
  stretch = 4.0 / (2.0 * np.pi)
  coords = list(geometry.coords)
  coords[2] = (coords[2] + np.pi) * stretch
  moved = replace(geometry,
                  coords=coords,
                  domain=((0.0, 1.0), (0.0, 1.0), (0.0, 4.0)),
                  corner=None,
                  derivatives=tuple(
                      (*s[:2], s[2] / stretch) for s in geometry.derivatives))
  expected = pg.resolve_rz_projection(field,
                                      replace(geometry, corner=None),
                                      nz_interp=3)
  actual = pg.resolve_rz_projection(field, moved, nz_interp=3)
  for name in ("r", "z", "phi_lo", "span"):
    np.testing.assert_allclose(getattr(actual, name),
                               getattr(expected, name),
                               rtol=0,
                               atol=1e-13)


@needs_gkeyll
@pytest.mark.parametrize("field, option, other", [
    (F3D_OPEN, "nodes_file", F3D.replace("elc_M0_5", "geo_int_nodes")),
    (F3D, "mapc2p", F3D_OPEN.replace("elc_M0_1", "geo_int_mapc2p")),
])
def test_explicit_geometry_from_another_run_brings_its_own_files(
    field, option, other):
  # A Gkeyll-named geometry file brings its own run's corners and tangents.
  borrowed = pg.resolve_geometry(field, **{option: other})
  own = pg.resolve_geometry(other, **{option: other})
  for name in ("major_r", "vert_z", "phi"):
    np.testing.assert_array_equal(getattr(borrowed, name), getattr(own, name))
  for actual, expected in zip(borrowed.derivatives, own.derivatives):
    for a, e in zip(actual, expected):
      np.testing.assert_array_equal(a, e)
  np.testing.assert_array_equal(borrowed.corner[1], own.corner[1])
  with warnings.catch_warnings():
    warnings.simplefilter("error", UserWarning)
    pg.map_to_torus_rz(pg.load(field), **{option: other})


@needs_gkeyll
def test_tangents_on_another_grid_are_unusable_not_fatal(tmp_path):
  # Tangents on another grid: fall back with a notice; no_spline is silent.
  for name in ("elc_M0_1", "geo_int_mapc2p"):
    (tmp_path / f"run-{name}.gkyl").write_bytes(
        Path(F3D_OPEN.replace("elc_M0_1", name)).read_bytes())
  (tmp_path / "run-geo_int_dxdz.gkyl").write_bytes(
      Path(F3D.replace("elc_M0_5", "geo_int_dxdz")).read_bytes())
  data = pg.load(str(tmp_path / "run-elc_M0_1.gkyl"))
  assert pg.resolve_geometry(data.file_name).derivatives is None
  with pytest.warns(UserWarning, match="Geometry tangents unavailable"):
    pg.map_to_torus_rz(data)
  with warnings.catch_warnings():
    warnings.simplefilter("error", UserWarning)
    pg.map_to_torus_rz(data, no_spline=True)


@needs_gkeyll
def test_missing_tangents_fall_back_to_straight_lines_and_say_so(
    gkeyll_like_geometry):
  field, geometry = gkeyll_like_geometry(_cubic_shape, 3, 5)
  with pytest.warns(UserWarning, match="Geometry tangents unavailable"):
    fallback = pg.resolve_rz_projection(field, geometry)
  straight = pg.resolve_rz_projection(field, geometry, no_spline=True)
  np.testing.assert_array_equal(fallback.r, straight.r)
  np.testing.assert_array_equal(fallback.phi_lo, straight.phi_lo)
  # The torus decides once, so it says so once.
  with pytest.warns(UserWarning, match="geo_int_dxdz") as notices:
    pg.resolve_torus_projection(field, geometry, x_idx=(0, -1), nphi=2)
  assert len(notices) == 1
  with pytest.warns(UserWarning, match="geo_int_dxdz"):
    pg.map_to_torus_rz(pg.load(F2D))


@needs_gkeyll
def test_tangents_follow_the_analytic_miller_surfaces(tcv_miller):
  geometry = pg.resolve_geometry(F3D)
  x, _, z = np.meshgrid(*geometry.coords, indexing="ij")
  major_r, vert_z, *slopes = tcv_miller(x, z)
  np.testing.assert_allclose(geometry.major_r, major_r, rtol=0, atol=1e-14)
  np.testing.assert_allclose(geometry.vert_z, vert_z, rtol=0, atol=1e-14)
  # Gkeyll's tangents are finite differences: ~1e-4 in dR/dz at 16 cells,
  # ~3e-5 in dR/dx at 48; Z is linear in x, so dZ/dx is exact.
  d_r, d_z, d_phi = geometry.derivatives
  for actual, expected, atol in zip((d_r[0], d_z[0], d_r[2], d_z[2]), slopes,
                                    (5e-5, 1e-10, 2e-4, 2e-6)):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
  # R and Z do not vary along y; phi grows uniformly with it.
  np.testing.assert_allclose((d_r[1], d_z[1]), 0.0, rtol=0, atol=1e-12)
  np.testing.assert_allclose(d_phi[1], d_phi[1].flat[0], rtol=1e-12)


@needs_gkeyll
def test_2d_tangents_skip_the_ignorable_y_direction():
  # (X, Y, Z) = (3 + x, y, z) at y = 0: Gkeyll writes tangents along x, y
  # and z; a 2-D grid takes those along x and z.
  geometry = pg.resolve_geometry(str(GENERATED / "mapped_2d_b1-fluid_0.gkyl"))
  d_r, d_z, d_phi = geometry.derivatives
  for actual, expected in zip((*d_r, *d_z, *d_phi), (1, 0, 0, 1, 0, 0)):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


@needs_gkeyll
def test_modal_geometry_is_read_at_the_nodes_and_maps_alike():
  # geo_int_mapc2p is exact at the Gauss points geo_int_nodes stores, so the
  # added 4-y-cell nodes map this field like its shipped modal map.
  data = pg.load(F3D)
  nodes = pg.resolve_geometry(F3D)
  modal = pg.resolve_geometry(F3D, mapc2p="")
  assert (nodes.coords[1].size, modal.coords[1].size) == (8, 64)
  for axis in (0, 2):
    np.testing.assert_array_equal(modal.coords[axis], nodes.coords[axis])
  # R and Z do not vary along y.
  for name in ("major_r", "vert_z"):
    np.testing.assert_allclose(getattr(modal, name),
                               np.broadcast_to(
                                   getattr(nodes, name)[:, :1],
                                   getattr(modal, name).shape),
                               rtol=0,
                               atol=1e-14)
  for no_spline in (True, False):
    expected = pg.resolve_rz_projection(data, modal, no_spline=no_spline)
    actual = pg.resolve_rz_projection(data, nodes, no_spline=no_spline)
    for name in ("r", "z", "phi_lo", "span"):
      # Splines follow Gkeyll's dphi/dy, 1e-5 off the exact linear slope.
      angle = name in ("phi_lo", "span") and not no_spline
      np.testing.assert_allclose(getattr(actual, name),
                                 getattr(expected, name),
                                 rtol=0,
                                 atol=1e-5 if angle else 1e-12)


@needs_gkeyll
def test_cli_no_spline_flag_matches_the_api():
  from postgkyl.cli.app import COMMANDS

  data = pg.load(F3D_OPEN)
  expected = pg.map_to_torus_rz(data, nz_interp=2, no_spline=True)
  command = next(c for c in COMMANDS if c.name == "map_to_torus_rz")
  space = DataSpace(datasets=[data])
  result = CliRunner().invoke(command, ["--no_spline", "--nz_interp", "2"],
                              obj=space)
  assert result.exit_code == 0, result.output
  for actual, reference in zip(space.datasets[0].grid, expected.grid):
    np.testing.assert_array_equal(actual, reference)
  np.testing.assert_array_equal(space.datasets[0].values, expected.values)
  # Following the tangents is the default and places the plane differently.
  curved = pg.map_to_torus_rz(data, nz_interp=2)
  assert not np.allclose(curved.grid[0], expected.grid[0])


@needs_gkeyll
def test_cli_says_in_one_line_when_tangents_are_missing(monkeypatch):
  from postgkyl.cli import app

  # pytest records the notice, so check the CLI's format directly.
  python_format = warnings.formatwarning
  entered = []
  one_line = app._one_line_warnings

  def spy():
    entered.append(True)
    return one_line()

  monkeypatch.setattr(app, "_one_line_warnings", spy)
  with pytest.warns(UserWarning,
                    match="Geometry tangents unavailable") as notices:
    result = CliRunner().invoke(app.cli, [F2D, "map_to_torus_rz"])
  assert result.exit_code == 0, result.output
  assert entered and warnings.formatwarning is python_format
  notice = notices[0]
  with one_line() as format_warning:
    assert format_warning(notice.message, notice.category, notice.filename,
                          notice.lineno) == f"Warning: {notice.message}\n"
    # Other warnings keep Python's format.
    assert "elsewhere.py:3" in format_warning("x", UserWarning, "/elsewhere.py",
                                              3)
  assert warnings.formatwarning is python_format


@needs_gkeyll
def test_reusable_rz_projection_validates_every_shape_contract():
  data_2d = pg.load(F2D)
  geometry_2d = resolve_geometry(data_2d.file_name)
  projection_2d = mapping.resolve_rz_projection(data_2d, geometry_2d)

  invalid_2d = [
      (replace(projection_2d, num_dims=4), "invalid dimensionality"),
      (replace(projection_2d, num_dims=3), "dimensionality does not match"),
      (replace(projection_2d,
               z=projection_2d.z[:, :-1]), "matching 2-D arrays"),
      (replace(projection_2d, r=projection_2d.r[:-1],
               z=projection_2d.z[:-1]), "expected grid shape"),
  ]
  for projection, message in invalid_2d:
    with pytest.raises(ValueError, match=message):
      mapping.map_to_torus_rz(data_2d, projection=projection)

  data_3d = pg.load(F3D)
  geometry_3d = resolve_geometry(data_3d.file_name)
  projection_3d = mapping.resolve_rz_projection(data_3d,
                                                geometry_3d,
                                                nz_interp=2)
  invalid_3d = [
      (replace(projection_3d, phi_lo=None), "metadata is incomplete"),
      (replace(projection_3d, span=np.zeros_like(projection_3d.span)),
       "span must be finite and nonzero"),
      (replace(projection_3d, phi_lo=projection_3d.phi_lo[:-1]),
       "projection and data grid shapes differ"),
  ]
  for projection, message in invalid_3d:
    with pytest.raises(ValueError, match=message):
      mapping.map_to_torus_rz(data_3d, projection=projection)


@needs_gkeyll
def test_state_propagation_projection_reuse_and_public_surfaces():

  class DerivedData(pg.GData):
    pass

  source = DerivedData(F2D, tag="source", label="original")
  original = source.values.copy()
  geometry = resolve_geometry(source.file_name)
  projection = mapping.resolve_rz_projection(source, geometry, nz_interp=2)
  first = mapping.map_to_torus_rz(source,
                                  projection=projection,
                                  tag="rz",
                                  label="mapped")
  second = mapping.map_to_torus_rz(source.clone(), projection=projection)
  assert isinstance(first, DerivedData)
  assert first is not source
  assert first.file_name == source.file_name
  assert (first.tag, first.label, first.ctx["interpolated"]) == ("rz", "mapped",
                                                                 True)
  np.testing.assert_array_equal(source.values, original)
  np.testing.assert_allclose(first.values, second.values)

  fluent = source.map_to_torus_rz(projection=projection)
  functional = pg.map_to_torus_rz(source, mapc2p=F2D_GEO, nz_interp=2)
  np.testing.assert_allclose(fluent.values, functional.values)
  assert pg.map_to_torus_rz is mapping.map_to_torus_rz is pg.GData.map_to_torus_rz
  assert not hasattr(pg, "gk_rz")
  assert not hasattr(pg.GData, "gk_rz")

  inplace = source.clone()
  result = pg.map_to_torus_rz(inplace,
                              mapc2p=F2D_GEO,
                              nz_interp=2,
                              inplace=True)
  assert result is inplace and result.ctx["interpolated"] is True


@needs_gkeyll
def test_comp_selects_an_explicit_physical_field():
  source = pg.load(F2D)
  multi = pg.GData(ctx={
      key: value
      for key, value in source.ctx.items() if key != "num_comps"
  })
  multi.push([axis.copy() for axis in source.grid],
             np.concatenate([source.values, 2.0 * source.values], axis=-1))
  multi._file_name = source.file_name
  first = pg.map_to_torus_rz(multi, comp=0, nz_interp=2)
  second = pg.map_to_torus_rz(multi, comp=1, nz_interp=2)
  np.testing.assert_allclose(second.values, 2.0 * first.values)


@needs_gkeyll
@pytest.mark.parametrize("num_dims", [2, 3])
def test_mapping_accepts_filename_free_fields_and_explicit_geometry(num_dims):
  axes = [np.linspace(0.0, 1.0, 5) for _ in range(num_dims)]
  data = pg.GData(ctx={
      "basis_type": "serendipity",
      "poly_order": 0,
      "value_form": "modal"
  })
  # The normalized p0 basis is 2**(-ndim/2); these coefficients represent 7.
  data.push(axes, np.full((4, ) * num_dims + (1, ), 7.0 * 2**(num_dims / 2)))
  mesh = np.meshgrid(*axes, indexing="ij")
  geometry = pg.Geometry(coords=axes,
                         major_r=2.0 + mesh[0],
                         vert_z=mesh[-1],
                         phi=2 * np.pi * mesh[1] if num_dims == 3 else None,
                         corner=None)
  projection = pg.resolve_rz_projection(data, geometry, nz_interp=2)
  mapped = data.map_to_torus_rz(projection=projection, phi_tor=0.37)
  assert not data.file_name and not mapped.file_name
  assert mapped.backend == "numpy" and mapped.is_interpolated
  assert mapped.values.shape == (4, 8, 1)
  np.testing.assert_allclose(mapped.values, 7.0)
  np.testing.assert_allclose(mapped.grid[0][:, 0], 2.0 + axes[0])
  np.testing.assert_allclose(mapped.grid[1][0],
                             np.linspace(0, 1, mapped.values.shape[1] + 1))
  if num_dims == 3:
    surface = pg.resolve_phitheta_projection(data,
                                             geometry,
                                             nphi=5,
                                             nz_interp=2)
    result = data.map_to_torus_phitheta(projection=surface)
    assert result.values.shape == (5, 8, 1)
    np.testing.assert_allclose(result.values, 7.0)


# ------------------------------------------------- selecting on R-Z axes
@needs_gkeyll
@pytest.mark.parametrize("path, geometry", [(F2D, F2D_GEO), (F3D, None)])
def test_map_to_torus_rz_records_the_logical_coordinates_of_its_axes(
    path, geometry):
  """The R-Z points sit on the computational grid: radial x edges (the
  source's own x extent) and poloidal z edges, one array per axis."""
  data = pg.load(path)
  rz = data.map_to_torus_rz(mapc2p=geometry, nz_interp=2)
  x, z = rz.ctx["logical_grid"]
  assert (x.size, z.size) == rz.grid[0].shape
  np.testing.assert_allclose(x[[0, -1]], data.grid[0][[0, -1]])
  np.testing.assert_allclose(z[[0, -1]], data.grid[-1][[0, -1]])
  assert np.all(np.diff(x) > 0) and np.all(np.diff(z) > 0)


@needs_gkeyll
def test_selecting_rz_axes_takes_minor_radius_and_poloidal_angle():
  """Selecting a coordinate on an R-Z axis is selecting the matching
  logical cell of the unmapped field, here at constant x then constant z."""
  data = pg.load(F2D)
  rz = data.map_to_torus_rz(mapc2p=F2D_GEO, nz_interp=2)
  x, z = rz.ctx["logical_grid"]
  i = 7
  profile = rz.select(z0=float(0.5 * (x[i] + x[i + 1])))
  np.testing.assert_array_equal(profile.values[0], rz.values[i])
  np.testing.assert_array_equal(profile.grid[0], x[i:i + 2])
  np.testing.assert_array_equal(profile.grid[1], z)
  assert profile.ctx["mapped_axes"] == {}
  j = 3
  radial = rz.select(z1=float(0.5 * (z[j] + z[j + 1])))
  np.testing.assert_array_equal(radial.values[:, 0], rz.values[:, j])
  np.testing.assert_array_equal(radial.grid[0], x)


def _polar_map(nx=4, nt=6):
  """A synthetic R-Z map: R = x cos(theta), Z = x sin(theta) on logical
  edges x in [1, 2], theta in [-pi, pi]; the field is
  f = x_c + 10 theta_c at cell centres, so each cell is identifiable."""
  x = np.linspace(1.0, 2.0, nx + 1)
  theta = np.linspace(-np.pi, np.pi, nt + 1)
  xx, tt = np.meshgrid(x, theta, indexing="ij")
  xc, tc = 0.5 * (x[1:] + x[:-1]), 0.5 * (theta[1:] + theta[:-1])
  values = (xc[:, None] + 10.0 * tc[None, :])[..., None]
  data = pg.GData(
      ctx={
          "grid_type": "mapped",
          "mapped_axes": {
              0: 0,
              1: 0
          },
          "logical_grid": [x, theta]
      })
  data.push([xx * np.cos(tt), xx * np.sin(tt)], values)
  return data, x, theta, xc, tc


class TestLogicalSelection:

  def test_constant_minor_radius_gives_a_poloidal_profile(self):
    data, x, theta, xc, tc = _polar_map()
    out = data.select(z0=1.6)  # Nearest centre: x_c = 1.625 (cell 2).
    np.testing.assert_allclose(out.values[0, :, 0], xc[2] + 10.0 * tc)
    np.testing.assert_array_equal(out.grid[0], x[2:4])
    np.testing.assert_array_equal(out.grid[1], theta)
    assert out.ctx["mapped_axes"] == {}
    assert out.ctx["logical_grid"] is None
    assert out.get_grid_type() == "uniform"

  def test_constant_poloidal_angle_gives_a_radial_profile(self):
    data, x, theta, xc, tc = _polar_map()
    out = data.select(z1=0.5)  # Nearest centre: theta_c = pi/6 (cell 3).
    np.testing.assert_allclose(out.values[:, 0, 0], xc + 10.0 * tc[3])
    np.testing.assert_array_equal(out.grid[0], x)
    np.testing.assert_array_equal(out.grid[1], theta[3:5])

  def test_a_range_keeps_the_map_and_narrows_its_coordinates(self):
    data, x, theta, xc, tc = _polar_map()
    # Ends snap to the nearest centres (1.375, 1.875); the stop is exclusive,
    # as on any axis, leaving the cells centred at 1.375 and 1.625.
    band = data.select(z0="1.3:1.9")
    assert band.values.shape == (2, 6, 1)
    assert band.ctx["mapped_axes"] == {0: 0, 1: 0}
    np.testing.assert_array_equal(band.ctx["logical_grid"][0], x[1:4])
    np.testing.assert_array_equal(band.grid[0], data.grid[0][1:4])
    out = band.select(z1=-2.0)  # Nearest centre: theta_c = -pi/2 (cell 1).
    np.testing.assert_allclose(out.values[:, 0, 0], xc[1:3] + 10.0 * tc[1])
    np.testing.assert_array_equal(out.grid[0], x[1:4])

  def test_integer_indices_still_select_cells(self):
    data, x, theta, xc, tc = _polar_map()
    out = data.select(z0=3)
    np.testing.assert_allclose(out.values[0, :, 0], xc[3] + 10.0 * tc)
    np.testing.assert_array_equal(out.grid[1], theta)

  def test_profiles_collect_into_a_space_time_map(self):
    data, x, theta, xc, tc = _polar_map()
    frames = []
    for t in (0.0, 1.0):
      frame = data.select(z0=1.1)
      frame.ctx["time"] = t
      frames.append(frame)
    stacked = pg.collect(frames)
    assert stacked.values.shape == (2, 1, 6, 1)
    np.testing.assert_array_equal(stacked.grid[0], [0.0, 1.0])

  def test_stale_logical_coordinates_are_ignored(self):
    """A record of the wrong length (e.g. after a reducing operation) must
    not be trusted: coordinates fall back to the curvilinear search."""
    data, *_ = _polar_map()
    data.ctx["logical_grid"] = [np.linspace(0, 1, 3), np.linspace(0, 1, 3)]
    with pytest.raises(ValueError, match="varies along another axis"):
      data.select(z0=1.6)
