"""Map modal fields onto a physical R-Z slice, with reusable projections."""
from __future__ import annotations

from typing import Annotated
from postgkyl.cli_spec import CliHidden

from dataclasses import dataclass
from functools import partial
import numpy as np

from postgkyl.dg import eval_at_points
from postgkyl.gdatastate.gdatastate import GDataState
from postgkyl.numerics.rz import binormal_fraction
from .geometry import (Geometry, on_data_grid, resolve_geometry,
                       _validate_geometry)
from ._flux_surfaces import follows_tangents, poloidal_rz, toroidal_angle
from ._mapping import (
    DEFAULT_NZ_INTERP,
    _component_coefficients,
    _interpolation_grid,
    validate_mapping_grid,
    _validate_component,
    _validate_modal_data,
    _validate_positive_int,
    mappings_by_geometry,
    mapping_for,
)


@dataclass(frozen=True)
class RzProjection:
  """Precomputed R-Z mapping reusable by fields on one computational grid.

  ``r`` and ``z`` hold the plane's cell corners. Each radial interpolation
  center is sampled at parallel positions ``zf``. A 3-D projection also
  records where the binormal domain lies there: its toroidal angle ``phi_lo``
  at the lower y edge and its angular ``span`` across y. ``rz_axes`` are the
  computational x and z of the corners: ``r[i, j] = R(rz_axes[0][i],
  rz_axes[1][j])``.
  """

  num_dims: int
  r: np.ndarray
  z: np.ndarray
  zf: np.ndarray
  computational_grid: tuple[np.ndarray, ...]
  rz_axes: tuple[np.ndarray, np.ndarray]
  phi_lo: np.ndarray | None = None
  span: np.ndarray | None = None


def resolve_rz_projection(first: "GDataState",
                          geo: Geometry,
                          *,
                          z_axis: float = 0.0,
                          nz_interp: int = DEFAULT_NZ_INTERP,
                          no_spline: bool = False) -> RzProjection:
  """Build an R-Z projection for ``first``'s grid and ``geo``.

  Only the computational grid and DG metadata are read from ``first``;
  projection construction never evaluates or selects its field values.
  ``z_axis`` is a vertical geometry offset in meters. A geometry read from
  file maps on its own grid, onto which ``first``'s grid is placed. Flux
  surfaces follow the geometry's tangents unless ``no_spline``.
  """
  return _rz_projection(first,
                        geo,
                        z_axis=z_axis,
                        nz_interp=nz_interp,
                        spline=follows_tangents(geo, no_spline))


def _rz_projection(first: "GDataState", geo: Geometry, *, z_axis: float,
                   nz_interp: int, spline: bool) -> RzProjection:
  """Build the R-Z projection, following the tangents if ``spline``."""
  _validate_modal_data(first, "map_to_torus_rz", (2, 3))
  nz_interp = _validate_positive_int(nz_interp, "nz_interp")
  _validate_geometry(geo, first.num_dims)
  geo = on_data_grid(geo, first.grid)
  edges, centers = _interpolation_grid(first)
  zn = edges[-1]
  zf_edges = np.linspace(zn[0], zn[-1], nz_interp * (zn.size - 1) + 1)
  zf = 0.5 * (zf_edges[:-1] + zf_edges[1:])
  r, z = poloidal_rz(geo, edges[0], zf_edges, z_axis=z_axis, spline=spline)
  grid = tuple(np.array(axis, copy=True) for axis in edges)
  rz_axes = (np.array(edges[0], copy=True), zf_edges)
  if first.num_dims == 2:
    return RzProjection(num_dims=2,
                        r=r,
                        z=z,
                        zf=zf,
                        computational_grid=grid,
                        rz_axes=rz_axes)

  if geo.phi is None:
    raise ValueError(
        "The geometry has no toroidal-angle component; 3-D toroidal mapping "
        "requires one.")
  # The angle is linear in y, so its values on both binormal edges locate
  # every angle along y.
  ends = toroidal_angle(geo, centers[0], edges[1][[0, -1]], zf, spline=spline)
  phi_lo = ends[:, 0, :]
  span = ends[:, 1, :] - phi_lo
  if not np.all(np.isfinite(span)) or np.any(np.isclose(span, 0.0)):
    raise ValueError(
        "Toroidal geometry has a zero or non-finite binormal angular span.")

  return RzProjection(num_dims=3,
                      r=r,
                      z=z,
                      zf=zf,
                      phi_lo=phi_lo,
                      span=span,
                      computational_grid=grid,
                      rz_axes=rz_axes)


def _validate_projection(data: "GDataState", projection: RzProjection) -> None:
  if projection.num_dims not in (2, 3):
    raise ValueError(
        f"R-Z projection has invalid dimensionality {projection.num_dims}; expected 2 or 3."
    )
  if data.num_dims != projection.num_dims:
    raise ValueError(
        "Incompatible R-Z projection: projection dimensionality does not match the data."
    )
  edges = validate_mapping_grid(data, projection.computational_grid)
  if projection.r.shape != projection.z.shape or projection.r.ndim != 2:
    raise ValueError(
        "Incompatible R-Z projection: R and Z grids must be matching 2-D arrays."
    )

  expected = (edges[0].size, projection.zf.size + 1)
  if projection.r.shape != expected:
    raise ValueError(
        f"Incompatible R-Z projection: expected grid shape {expected}, "
        f"got {projection.r.shape}.")
  if projection.num_dims == 2:
    return

  if projection.phi_lo is None or projection.span is None:
    raise ValueError(
        "Incompatible R-Z projection: 3-D projection metadata is incomplete.")
  if not np.all(np.isfinite(projection.span)) or np.any(
      np.isclose(projection.span, 0.0)):
    raise ValueError(
        "Incompatible R-Z projection: toroidal angular span must be finite and nonzero."
    )
  samples = (edges[0].size - 1, projection.zf.size)
  if projection.phi_lo.shape != samples or projection.span.shape != samples:
    raise ValueError(
        "Incompatible R-Z projection: projection and data grid shapes differ.")


def _field_samples(data: "GDataState",
                   comp: int,
                   projection: RzProjection,
                   rows,
                   phi_tor: float | np.ndarray = 0.0) -> np.ndarray:
  """Evaluate a field component on projection ``rows`` at positions ``zf``.

  Each sample evaluates the DG expansion at its radial center and parallel
  position; in 3-D, also at the binormal position of ``phi_tor`` there, which
  broadcasts against ``(rows, zf)``.
  """
  xn = projection.computational_grid[0]
  axes = [0.5 * (xn[:-1] + xn[1:])[rows, np.newaxis]]
  if projection.num_dims == 3:
    y_lo, y_hi = data.grid[1][0], data.grid[1][-1]
    axes.append(y_lo + (y_hi - y_lo) * binormal_fraction(
        phi_tor, projection.phi_lo[rows], projection.span[rows]))
  points = np.stack(np.broadcast_arrays(*axes, projection.zf), axis=-1)
  return eval_at_points(_component_coefficients(data, comp),
                        [axis[0] for axis in data.grid],
                        [axis[-1] for axis in data.grid],
                        [axis.size - 1 for axis in data.grid],
                        points,
                        basis_type=data.ctx["basis_type"],
                        poly_order=int(data.ctx["poly_order"]))


def map_to_torus_rz(
    data: "GDataState",
    *,
    projection: Annotated[
        RzProjection | None,
        CliHidden("reuse a projection through the Python API")] = None,
    mapc2p: str | None = None,
    nodes_file: str | None = None,
    z_axis: float = 0.0,
    phi_tor: float = 0.0,
    nz_interp: int = DEFAULT_NZ_INTERP,
    no_spline: bool = False,
    comp: int = 0,
    inplace: bool = False,
    tag: str | None = None,
    label: str | None = None) -> "GDataState":
  """Map a modal field component onto a physical R-Z slice.

  Every sample evaluates the DG field exactly, ``nz_interp`` times per
  interpolation cell along z. Three-dimensional input is sliced at toroidal
  angle ``phi_tor``: each sample lies where the geometry places that angle
  along y. Angles that the
  simulated binormal domain covers are exact. Elsewhere the periodic domain
  repeats; unless it spans a whole fraction of the torus, its copies meet
  along field lines with a jump. A geometry file's own grid defines the
  mapping, even when written by another run on a different computational
  range: the data's grid is placed on it cell for cell. Flux surfaces follow
  Gkeyll's tangents between geometry points unless ``no_spline``. Geometry
  is shared by all equation systems.

  Args:
    data: Un-interpolated 2-D or 3-D modal DG field.
    projection: Reusable Python projection built with resolve_rz_projection;
      its computational grid must match data. Omit to load geometry.
    mapc2p: Explicit modal geometry path, or '' for the inferred modal file.
    nodes_file: Explicit interior-node geometry path; excludes mapc2p.
      When both paths are omitted, infer geometry from data.file_name,
      preferring geo_int_nodes over geo_int_mapc2p. '*' selects the block.
    z_axis: Vertical offset in meters, added to geometry Z.
    phi_tor: Toroidal angle in radians for a 3-D slice.
    nz_interp: Positive parallel-direction up-sampling factor.
    no_spline: Join geometry points with straight lines instead of following
      Gkeyll's tangents (geo_int_dxdz; without it, straight lines are used).
    comp: Zero-based physical field component to map.
    inplace: Mutate and return data instead of creating a dataset.
    tag: Optional result tag.
    label: Optional result label.

  Returns:
    The caller's concrete data class with NumPy point values and a 2-D grid.
    ``ctx["logical_grid"]`` holds the computational coordinates of that
    grid's axes, radial ``x`` then poloidal ``z``, so ``select`` can slice
    at a constant minor radius or poloidal angle.
    Projection geometry and sampling options cannot accompany a reusable
    projection; set them when building that projection instead.
  """
  _validate_modal_data(data, "map_to_torus_rz", (2, 3))
  _validate_component(data, comp)
  if projection is None:
    nz_interp = _validate_positive_int(nz_interp, "nz_interp")
    geometry = resolve_geometry(data.file_name,
                                mapc2p=mapc2p,
                                nodes_file=nodes_file)
    projection = resolve_rz_projection(data,
                                       geometry,
                                       z_axis=z_axis,
                                       nz_interp=nz_interp,
                                       no_spline=no_spline)
  elif (mapc2p is not None or nodes_file is not None or z_axis != 0.0
        or nz_interp != DEFAULT_NZ_INTERP or no_spline):
    raise ValueError(
        "projection cannot be combined with geometry or sampling options; "
        "set them in resolve_rz_projection instead.")
  _validate_projection(data, projection)
  out = _field_samples(data, comp, projection, slice(None), float(phi_tor))

  return data._result(
      [projection.r, projection.z],
      out[..., np.newaxis],
      inplace=inplace,
      tag=tag,
      label=label,
      interpolated=True,
      grid_type="mapped",
      mapped_axes={
          0: 0,
          1: 0
      },
      logical_grid=[np.array(axis, copy=True) for axis in projection.rz_axes])


def rz_projections(datasets,
                   *,
                   mapc2p: str | None = None,
                   nodes_file: str | None = None,
                   z_axis: float = 0.0,
                   nz_interp: int = DEFAULT_NZ_INTERP,
                   no_spline: bool = False) -> dict[str | None, RzProjection]:
  """Build one reusable R-Z projection per block across fields or frames."""
  return mappings_by_geometry(datasets,
                              partial(resolve_rz_projection,
                                      z_axis=z_axis,
                                      nz_interp=nz_interp,
                                      no_spline=no_spline),
                              mapc2p=mapc2p,
                              nodes_file=nodes_file)


projection_for = mapping_for
