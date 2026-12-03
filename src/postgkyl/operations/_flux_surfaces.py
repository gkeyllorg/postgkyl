"""R, Z and toroidal angle between a geometry's points.

Straight lines, or Hermite pieces following the geometry's derivatives along
every axis.
"""
from __future__ import annotations

import warnings
import numpy as np

from postgkyl.numerics.resample import (complete_slopes, cubic_end_slope,
                                        hermite_grid, resample_grid)
from postgkyl.numerics.rz import unwrap_along
from .geometry import Geometry


def _plane(values: np.ndarray) -> np.ndarray:
  """The ``(x, z)`` plane of R or Z, which do not vary along y."""
  return values[:, 0, :] if values.ndim == 3 else values


def _closed_axis(interior: np.ndarray,
                 corner: np.ndarray) -> tuple[np.ndarray, slice]:
  """Interior coordinates extended by the corner ends beyond them.

  Also returns the interior's slice.
  """
  direction = np.sign(interior[-1] - interior[0])
  before = int(direction * (interior[0] - corner[0]) > 0)
  after = int(direction * (corner[-1] - interior[-1]) > 0)
  extended = np.concatenate(
      [corner[:before], interior, corner[corner.size - after:]])
  return extended, slice(before, before + interior.size)


def _chord_slope(values: np.ndarray, edges: np.ndarray,
                 points: np.ndarray) -> np.ndarray:
  """Slope at ``points`` of ``values`` on ``edges`` joined by straight lines."""
  if edges[0] > edges[-1]:
    edges, values = edges[::-1], values[::-1]
  cell = np.clip(np.searchsorted(edges, points) - 1, 0, edges.size - 2)
  return (np.diff(values) / np.diff(edges))[cell]


def follows_tangents(geometry: Geometry | None, no_spline: bool) -> bool:
  """Whether to follow the tangents: unless ``no_spline``; warns if missing."""
  if no_spline:
    return False
  if geometry is None or geometry.derivatives is None:
    warnings.warn(
        "Geometry tangents unavailable (geometry or geo_int_dxdz missing or "
        "unusable): using straight lines.",
        stacklevel=3)
    return False
  return True


def _derivatives(geometry: Geometry):
  """dR, dZ and dphi along each axis, which ``spline`` needs."""
  if geometry.derivatives is None:
    raise ValueError("spline needs the geometry's tangents (geo_int_dxdz).")
  return geometry.derivatives


def poloidal_rz(geometry: Geometry,
                x: np.ndarray,
                z: np.ndarray,
                *,
                z_axis: float = 0.0,
                spline: bool = False) -> tuple[np.ndarray, np.ndarray]:
  """R and Z of ``geometry`` on the tensor grid ``x``, ``z``.

  Straight lines, or Hermite pieces with ``spline``; no periodicity is
  assumed. Corner points close the parallel ends; with faces, the curves
  pass through every face and corner point, so neighbouring blocks meet.
  ``z_axis`` is added to Z.
  """
  if geometry.faces is None:
    major_r, vert_z = _interior_rz(geometry, x, z, spline=spline)
  else:
    knots, planes = _knot_grid(geometry)
    if spline:
      major_r, vert_z = (hermite_grid(
          v, s, knots,
          [x, z
           ]) for v, s in zip(planes, _knot_slopes(geometry, knots, planes)))
    else:
      major_r, vert_z = (resample_grid(v, knots, [x, z]) for v in planes)
  return major_r, vert_z + float(z_axis)


def _knot_slopes(geometry: Geometry, knots, planes):
  """Slopes along x and z: Gkeyll's tangents at interior points; at face
  and corner points, from the exact points along each line."""
  at_gauss = np.ix_(*(np.searchsorted(k, np.asarray(geometry.coords[d]))
                      for k, d in zip(knots, (0, -1))))
  slopes = []
  for plane, along in zip(planes, _derivatives(geometry)[:2]):
    per_axis = []
    for axis, tangent in enumerate((along[0], along[-1])):
      known = np.full_like(plane, np.nan)
      known[at_gauss] = _plane(tangent)
      per_axis.append(complete_slopes(plane, known, knots[axis], axis))
    slopes.append(per_axis)
  return slopes


def _knot_grid(geometry: Geometry):
  """Exact R and Z on the Gauss points and cell edges along x and z."""
  (_, x_r, x_z), (_, z_r, z_z) = geometry.faces
  corner_coords, corner_r, corner_z = geometry.corner
  gauss = [np.asarray(geometry.coords[0]), np.asarray(geometry.coords[-1])]
  edges = [np.asarray(corner_coords[0]), np.asarray(corner_coords[-1])]
  knots = [np.union1d(g, e) for g, e in zip(gauss, edges)]
  at_gauss, at_edge = ([np.searchsorted(k, p) for k, p in zip(knots, points)]
                       for points in (gauss, edges))
  planes = []
  for interior, x_face, z_face, corner in ((geometry.major_r, x_r, z_r,
                                            corner_r), (geometry.vert_z, x_z,
                                                        z_z, corner_z)):
    plane = np.empty((knots[0].size, knots[1].size))
    plane[np.ix_(at_gauss[0], at_gauss[1])] = _plane(interior)
    plane[np.ix_(at_edge[0], at_gauss[1])] = _plane(x_face)
    plane[np.ix_(at_gauss[0], at_edge[1])] = _plane(z_face)
    plane[np.ix_(at_edge[0], at_edge[1])] = _plane(corner)
    planes.append(plane)
  return knots, planes


def _interior_rz(geometry: Geometry, x: np.ndarray, z: np.ndarray, *,
                 spline: bool) -> tuple[np.ndarray, np.ndarray]:
  """R and Z from the interior points, closed by the corners along z."""
  coords = [np.asarray(geometry.coords[0]), np.asarray(geometry.coords[-1])]
  planes = [_plane(geometry.major_r), _plane(geometry.vert_z)]
  slopes = ([[_plane(s[0]), _plane(s[-1])]
             for s in _derivatives(geometry)[:2]] if spline else None)
  if geometry.corner is not None:
    corner_coords, corner_r, corner_z = geometry.corner
    corner_coords = [corner_coords[0], corner_coords[-1]]
    closed_z, inside = _closed_axis(coords[1], np.asarray(corner_coords[1]))
    ends = [(0, 1)] if inside.start else []
    ends += [(-1, -2)] if inside.stop < closed_z.size else []

    def close(interior, corner):
      out = resample_grid(_plane(corner), corner_coords, [coords[0], closed_z])
      out[:, inside] = interior
      return out

    def close_slopes(values, corner, interior):
      """Corner slopes: straight across x like their values, cubic along z."""
      along_x, along_z = (np.empty_like(values) for _ in range(2))
      along_x[:, inside], along_z[:, inside] = interior
      for end, near in ends:
        along_x[:, end] = _chord_slope(
            _plane(corner)[:, end], np.asarray(corner_coords[0]), coords[0])
        along_z[:, end] = cubic_end_slope(closed_z, values, along_z[:, near],
                                          end)
      return [along_x, along_z]

    planes = [close(planes[0], corner_r), close(planes[1], corner_z)]
    if spline:
      slopes = [
          close_slopes(v, c, s)
          for v, c, s in zip(planes, (corner_r, corner_z), slopes)
      ]
    coords = [coords[0], closed_z]
  if spline:
    return tuple(
        hermite_grid(values, slope, coords, [x, z])
        for values, slope in zip(planes, slopes))
  return tuple(resample_grid(values, coords, [x, z]) for values in planes)


def surfaces_close(geometry: Geometry,
                   x: np.ndarray,
                   z_ends: np.ndarray,
                   *,
                   spline: bool = False) -> bool:
  """Whether the flux surfaces at ``x`` end where they start along z.

  Closed field lines do; open ones end on separate plates. The ends must meet
  within 1% of the cross-section's size.
  """
  r, z = poloidal_rz(geometry, x, z_ends, spline=spline)
  gap = np.hypot(r[:, -1] - r[:, 0], z[:, -1] - z[:, 0])
  size = max(np.ptp(geometry.major_r), np.ptp(geometry.vert_z))
  return bool(np.all(gap < 0.01 * size))


def toroidal_angle(geometry: Geometry,
                   x: np.ndarray,
                   y: np.ndarray,
                   z: np.ndarray,
                   *,
                   spline: bool = False) -> np.ndarray:
  """Unwrapped toroidal angle on the tensor grid ``x``, ``y``, ``z``.

  Interpolated as R and Z. With derivatives, turns between points follow
  dphi, even beyond half a turn.
  """
  slopes = None if geometry.derivatives is None else geometry.derivatives[2]
  phi = geometry.phi
  for axis in (2, 1, 0):
    phi = (np.unwrap(phi, axis=axis) if slopes is None else unwrap_along(
        phi, slopes[axis], geometry.coords[axis], axis))
  if not spline:
    return resample_grid(phi, geometry.coords, [x, y, z])
  return hermite_grid(phi,
                      _derivatives(geometry)[2], geometry.coords, [x, y, z])
