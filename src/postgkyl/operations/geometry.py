"""In-memory cylindrical geometry and its assembly from Gkeyll output.

I/O owns filenames and on-disk layouts. This module evaluates modal geometry
and assembles point coordinates for equation-agnostic mapping operations.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from postgkyl.dg import eval_at_points, num_basis
from postgkyl.gdatastate.gdatastate import GDataState
from postgkyl.io.geometry import (
    resolve_geometry_files,
    tangent_components,
    geometry_components,
    geometry_coordinates,
)
from postgkyl.numerics import gauss_points
from postgkyl.numerics.resample import resample_grid


@dataclass(frozen=True)
class Geometry:
  """Physical ``(R, Z[, phi])`` geometry on its own point grid.

  ``corner`` is optional cell-corner R-Z geometry; it closes the parallel
  (``theta = +/-pi``) ends.
  ``domain`` holds the ``(lower, upper)`` computational range of each axis
  of the grid a geometry file was written on. That grid defines the mapping:
  data, possibly from another run, is placed on it by normalized position.
  Without a domain, ``coords`` are already the data's coordinates.
  ``derivatives`` optionally holds dR, dZ and dphi (None without phi), each
  along every axis, at ``coords``. ``faces`` optionally holds ``(coords, R,
  Z)`` on the x faces and on the parallel faces; with ``corner``, they give
  exact positions on every cell edge.
  """

  coords: list[np.ndarray]
  major_r: np.ndarray
  vert_z: np.ndarray
  phi: np.ndarray | None
  corner: tuple[list[np.ndarray], np.ndarray, np.ndarray] | None
  domain: tuple[tuple[float, float], ...] | None = None
  derivatives: tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...],
                     tuple[np.ndarray, ...] | None] | None = None
  faces: tuple[tuple[list[np.ndarray], np.ndarray, np.ndarray],
               tuple[list[np.ndarray], np.ndarray, np.ndarray]] | None = None


def _validate_geometry(geometry: Geometry, num_dims: int) -> None:
  """Validate geometry tensor shapes for a data grid of ``num_dims``."""
  if len(geometry.coords) != num_dims:
    raise ValueError(
        f"Geometry has {len(geometry.coords)} dimensions but the data is "
        f"{num_dims}-D.")
  if any(
      np.asarray(axis).ndim != 1 or np.asarray(axis).size < 2
      for axis in geometry.coords):
    raise ValueError(
        "Geometry coordinates must be one-dimensional arrays with at least two points."
    )
  if any(not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))
         for axis in geometry.coords):
    raise ValueError("Geometry coordinate arrays must be strictly monotonic.")
  shape = tuple(np.asarray(axis).size for axis in geometry.coords)
  if geometry.major_r.shape != shape or geometry.vert_z.shape != shape:
    raise ValueError(
        "Geometry coordinate and R/Z array shapes are incompatible: "
        f"expected {shape}, got R{geometry.major_r.shape} and Z{geometry.vert_z.shape}."
    )
  if geometry.phi is not None and geometry.phi.shape != shape:
    raise ValueError(
        f"Geometry toroidal-angle shape {geometry.phi.shape} does not match {shape}."
    )
  if geometry.domain is not None and (len(geometry.domain) != num_dims or any(
      not lower < upper for lower, upper in geometry.domain)):
    raise ValueError(
        f"Geometry domain must give an increasing (lower, upper) range for "
        f"each of the {num_dims} dimensions.")
  if geometry.corner is not None:
    corner_coords, corner_r, corner_z = geometry.corner
    if len(corner_coords) != num_dims:
      raise ValueError(
          f"Corner geometry has {len(corner_coords)} dimensions; expected {num_dims}."
      )
    corner_shape = tuple(np.asarray(axis).size for axis in corner_coords)
    if (any(
        np.asarray(axis).ndim != 1 or np.asarray(axis).size < 2
        for axis in corner_coords) or corner_r.shape != corner_shape
        or corner_z.shape != corner_shape):
      raise ValueError(
          "Corner geometry coordinate and R/Z array shapes are incompatible.")
  if geometry.derivatives is not None and any(
      (slopes is None) != (values is None) or slopes is not None and
      (len(slopes) != num_dims or any(s.shape != shape for s in slopes))
      for slopes, values in zip(geometry.derivatives, (
          geometry.major_r, geometry.vert_z, geometry.phi))):
    raise ValueError(
        "Geometry derivatives must match R, Z and phi along each axis.")
  if geometry.faces is not None and (geometry.corner is None or any(
      len(coords) != num_dims or r.shape != z.shape or r.shape != tuple(
          np.asarray(axis).size for axis in coords)
      for coords, r, z in geometry.faces)):
    raise ValueError(
        "Geometry faces need corners and R, Z matching their coordinates.")


def on_data_grid(geometry: Geometry, grid: list[np.ndarray]) -> Geometry:
  """``geometry`` in the computational coordinates of the data ``grid``.

  Each axis of the geometry's domain is mapped linearly onto the data's
  range, so the geometry grid pairs with the data cell for cell; derivatives
  scale accordingly.
  """
  if geometry.domain is None:
    return geometry

  def place(axes):
    return [
        grid[d][0] + (np.asarray(axis) - lower) / (upper - lower) *
        (grid[d][-1] - grid[d][0])
        for d, (axis, (lower, upper)) in enumerate(zip(axes, geometry.domain))
    ]

  corner = geometry.corner
  if corner is not None:
    corner = (place(corner[0]), corner[1], corner[2])
  faces = geometry.faces
  if faces is not None:
    faces = tuple((place(coords), r, z) for coords, r, z in faces)
  derivatives = geometry.derivatives
  if derivatives is not None:
    scales = [(upper - lower) / (axis[-1] - axis[0])
              for (lower, upper), axis in zip(geometry.domain, grid)]
    derivatives = tuple(None if slopes is None else tuple(
        s * scale for s, scale in zip(slopes, scales))
                        for slopes in derivatives)
  return replace(geometry,
                 coords=place(geometry.coords),
                 corner=corner,
                 domain=None,
                 derivatives=derivatives,
                 faces=faces)


def _domain(grid) -> tuple[tuple[float, float], ...]:
  return tuple((float(axis[0]), float(axis[-1])) for axis in grid)


def _pointwise_file(
    path: str) -> tuple[list[np.ndarray], np.ndarray, GDataState]:
  """Load a geometry point file without evaluating its stored coordinates."""
  data = GDataState(path)
  return [np.squeeze(axis) for axis in data.grid], np.squeeze(data.values), data


def _read_nodes_geometry(path: str):
  grid, values, data = _pointwise_file(path)
  coords = geometry_coordinates(grid, values, path)
  return coords, _domain(grid), *geometry_components(values, data.ctx, path)


def _num_components(data: GDataState) -> int:
  count = num_basis(data.num_dims, int(data.ctx["poly_order"]),
                    data.ctx["basis_type"])
  return np.asarray(data.values).shape[-1] // count


def _gauss_coords(data: GDataState) -> list[np.ndarray]:
  """Each axis's Gauss points, where Gkeyll's modal geometry is exact."""
  return [
      gauss_points(np.asarray(axis),
                   int(data.ctx["poly_order"]) + 1) for axis in data.grid
  ]


def _modal_values(data: GDataState, coords: list[np.ndarray],
                  components) -> np.ndarray:
  """``components`` of a modal file on the tensor grid ``coords``."""
  basis_type, poly_order = data.ctx["basis_type"], int(data.ctx["poly_order"])
  count = num_basis(data.num_dims, poly_order, basis_type)
  coefficients = np.asarray(data.values)
  points = np.stack(np.meshgrid(*coords, indexing="ij"), axis=-1)
  return np.stack([
      eval_at_points(coefficients[..., k * count:(k + 1) * count],
                     [axis[0]
                      for axis in data.grid], [axis[-1] for axis in data.grid],
                     [axis.size - 1 for axis in data.grid],
                     points,
                     basis_type=basis_type,
                     poly_order=poly_order) for k in components
  ],
                  axis=-1)


def _read_mapc2p_geometry(path: str):
  data = GDataState(path)
  coords = _gauss_coords(data)
  values = _modal_values(data, coords, range(_num_components(data)))
  return coords, _domain(
      data.grid), *geometry_components(values, data.ctx, path)


def _read_derivatives(path: str, coords: list[np.ndarray], major_r: np.ndarray,
                      phi: np.ndarray):
  """dR, dZ and dphi along each axis at ``coords`` from Gkeyll's tangents.

  They do not vary along y, so one y layer is read. None if the file's x or
  z points differ from the geometry's.
  """
  data = GDataState(path)
  plane = _gauss_coords(data)
  if len(plane) != len(coords) or any(
      plane[d].shape != coords[d].shape or not np.allclose(plane[d], coords[d])
      for d in (0, len(coords) - 1)):
    return None
  if len(plane) == 3:
    plane[1] = plane[1][:1]
    phi = np.unwrap(phi, axis=1)
  r_plane, phi_plane = (resample_grid(a, coords, plane) for a in (major_r, phi))
  cos, sin = np.cos(phi_plane), np.sin(phi_plane)

  def cylindrical(components):
    t_x, t_y, t_z = np.moveaxis(_modal_values(data, plane, components), -1, 0)
    return t_x * cos + t_y * sin, t_z, (t_y * cos - t_x * sin) / r_plane

  along = [
      cylindrical(c)
      for c in tangent_components(_num_components(data), len(plane))
  ]
  return tuple(
      tuple(np.broadcast_to(s, major_r.shape) for s in slopes)
      for slopes in zip(*along))


def _read_corner_rz(path: str):
  grid, values, data = _pointwise_file(path)
  coords = geometry_coordinates(grid,
                                values,
                                path,
                                edge_axes=tuple(range(len(grid))))
  major_r, vert_z, _ = geometry_components(values, data.ctx, path)
  return coords, major_r, vert_z


def _read_faces(files: dict[int, str], coords: list[np.ndarray], corner):
  """R, Z on the x and parallel faces, or None unless both match the grid."""
  axes = (0, len(coords) - 1)
  if corner is None or any(axis not in files for axis in axes):
    return None
  faces = []
  for axis in axes:
    grid, values, data = _pointwise_file(files[axis])
    face = geometry_coordinates(grid, values, files[axis], edge_axes=(axis, ))
    expected = [
        corner[0][d] if d == axis else coords[d] for d in range(len(coords))
    ]
    if any(f.shape != e.shape or not np.allclose(f, e)
           for f, e in zip(face, expected)):
      return None
    major_r, vert_z, _ = geometry_components(values, data.ctx, files[axis])
    faces.append((face, major_r, vert_z))
  return tuple(faces)


def resolve_geometry(file_name: str | None,
                     *,
                     mapc2p: str | None = None,
                     nodes_file: str | None = None) -> Geometry:
  """Load cylindrical geometry for any Gkeyll simulation output.

  Prefer ``<prefix>-geo_int_nodes.gkyl``, falling back to the modal
  ``<prefix>-geo_int_mapc2p.gkyl`` (read at its Gauss points). Optional
  ``geo_corn_nodes`` close the poloidal boundary; optional ``geo_int_dxdz``
  gives the tangents; optional ``geo_surf<d>_nodes`` give the faces. Filenames and coordinate layouts are owned by I/O.
  ``mapc2p`` and ``nodes_file`` are mutually exclusive overrides; an empty
  ``mapc2p`` requests the inferred modal filename. '*' selects the source
  block.
  """
  files = resolve_geometry_files(file_name,
                                 mapc2p=mapc2p,
                                 nodes_file=nodes_file)
  coords, domain, major_r, vert_z, phi = (_read_nodes_geometry(files.interior)
                                          if files.kind == "nodes" else
                                          _read_mapc2p_geometry(files.interior))
  corner = _read_corner_rz(files.corner) if files.corner is not None else None
  faces = _read_faces(files.faces, coords, corner)
  derivatives = (_read_derivatives(files.tangents, coords, major_r, phi)
                 if files.tangents is not None and phi is not None else None)
  geometry = Geometry(coords,
                      major_r,
                      vert_z,
                      phi,
                      corner,
                      domain,
                      derivatives=derivatives,
                      faces=faces)
  _validate_geometry(geometry, len(coords))
  return geometry


__all__ = ["Geometry", "resolve_geometry"]
