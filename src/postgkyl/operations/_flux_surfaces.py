"""R, Z and toroidal angle between a geometry's points.

Straight lines, or Hermite pieces following the geometry's tangents.
"""
from __future__ import annotations

import warnings
import numpy as np

from postgkyl.numerics.resample import (cubic_end_slope, hermite_resample,
                                        resample_grid)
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


def follows_tangents(geometry: Geometry, no_spline: bool) -> bool:
  """Whether to follow the tangents: unless ``no_spline``; warns if missing."""
  if no_spline:
    return False
  if geometry.parallel_derivatives is None:
    warnings.warn(
        "Geometry tangents unavailable (geo_int_dxdz missing or unusable): "
        "using straight lines, as with no_spline.",
        stacklevel=3)
    return False
  return True


def _parallel_derivatives(
    geometry: Geometry) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
  """The geometry's derivatives along z, needed by ``spline``."""
  if geometry.parallel_derivatives is None:
    raise ValueError("spline needs the geometry's tangents (geo_int_dxdz).")
  return geometry.parallel_derivatives


def poloidal_rz(geometry: Geometry,
                x: np.ndarray,
                z: np.ndarray,
                *,
                z_axis: float = 0.0,
                spline: bool = False) -> tuple[np.ndarray, np.ndarray]:
  """R and Z of ``geometry`` on the tensor grid ``x``, ``z``.

  Along z: straight lines, or Hermite pieces with ``spline``; no periodicity
  is assumed. Corner points close the parallel ends. Linear along x.
  ``z_axis`` is added to Z.
  """
  coords = [np.asarray(geometry.coords[0]), np.asarray(geometry.coords[-1])]
  planes = [_plane(geometry.major_r), _plane(geometry.vert_z)]
  slopes = ([_plane(d)
             for d in _parallel_derivatives(geometry)[:2]] if spline else None)
  if geometry.corner is not None:
    corner_coords, corner_r, corner_z = geometry.corner
    corner_coords = [corner_coords[0], corner_coords[-1]]
    closed_z, inside = _closed_axis(coords[1], np.asarray(corner_coords[1]))

    def close(interior, corner):
      out = resample_grid(_plane(corner), corner_coords, [coords[0], closed_z])
      out[:, inside] = interior
      return out

    def close_slopes(values, interior):
      out = np.empty_like(values)
      out[:, inside] = interior
      if inside.start == 1:
        out[:, 0] = cubic_end_slope(closed_z, values, out[:, 1], 0)
      if inside.stop == closed_z.size - 1:
        out[:, -1] = cubic_end_slope(closed_z, values, out[:, -2], -1)
      return out

    planes = [close(planes[0], corner_r), close(planes[1], corner_z)]
    if spline:
      slopes = [close_slopes(v, s) for v, s in zip(planes, slopes)]
    coords = [coords[0], closed_z]
  if spline:
    along_z = [
        hermite_resample(values, slope, coords[1], z, axis=1)
        for values, slope in zip(planes, slopes)
    ]
    major_r, vert_z = (resample_grid(values, coords[:1], [x])
                       for values in along_z)
  else:
    major_r, vert_z = (resample_grid(values, coords, [x, z])
                       for values in planes)
  return major_r, vert_z + float(z_axis)


def toroidal_angle(geometry: Geometry,
                   x: np.ndarray,
                   y: np.ndarray,
                   z: np.ndarray,
                   *,
                   spline: bool = False) -> np.ndarray:
  """Unwrapped toroidal angle on the tensor grid ``x``, ``y``, ``z``.

  Along z as R and Z; linear along x and y.
  """
  phi = np.unwrap(np.unwrap(np.unwrap(geometry.phi, axis=2), axis=1), axis=0)
  if not spline:
    return resample_grid(phi, geometry.coords, [x, y, z])
  along_z = hermite_resample(phi,
                             _parallel_derivatives(geometry)[2],
                             geometry.coords[2],
                             z,
                             axis=2)
  return resample_grid(along_z, geometry.coords[:2], [x, y])
