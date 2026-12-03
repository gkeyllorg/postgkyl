"""Resample point values between grids: linear or cubic Hermite tensor grids."""
from itertools import combinations

import numpy as np
from scipy.interpolate import CubicHermiteSpline, RegularGridInterpolator


def resample_grid(values: np.ndarray, src_coords: list[np.ndarray],
                  dst_coords: list[np.ndarray]) -> np.ndarray:
  """Linearly resample ``values`` between tensor grids.

  Trailing axes of ``values`` are carried along.
  """
  mesh = np.meshgrid(*dst_coords, indexing="ij")
  return RegularGridInterpolator(tuple(src_coords),
                                 values,
                                 bounds_error=False,
                                 fill_value=None)(tuple(mesh))


def cubic_end_slope(src: np.ndarray, values: np.ndarray, slope_near: np.ndarray,
                    end: int) -> np.ndarray:
  """Slope at end ``end`` (0 or -1) of ``src``, along the last axis.

  Taken from the cubic through the end value, its neighbour's value and slope,
  and the next value.
  """
  step = 1 if end == 0 else -1
  near, far = end + step, end + 2 * step
  z_e, z_n, z_f = src[end], src[near], src[far]
  v_e, v_n, v_f = values[..., end], values[..., near], values[..., far]
  first = (v_n - v_e) / (z_n - z_e)
  second_e = (slope_near - first) / (z_n - z_e)
  second_f = ((v_f - v_n) / (z_f - z_n) - slope_near) / (z_f - z_n)
  third = (second_f - second_e) / (z_f - z_e)
  return first + second_e * (z_e - z_n) + third * (z_e - z_n)**2


def hermite_resample(values: np.ndarray, slopes: np.ndarray, src: np.ndarray,
                     dst: np.ndarray, axis: int) -> np.ndarray:
  """Resample along ``axis`` with cubic Hermite pieces matching ``slopes``."""
  src = np.asarray(src, dtype=float)
  if src[0] > src[-1]:
    src = src[::-1]
    values, slopes = np.flip(values, axis=axis), np.flip(slopes, axis=axis)
  return CubicHermiteSpline(src, values, slopes, axis=axis)(np.asarray(dst))


def complete_slopes(values: np.ndarray, slopes: np.ndarray, coords: np.ndarray,
                    axis: int) -> np.ndarray:
  """Fill the NaN ``slopes`` of ``values`` sampled at ``coords`` along ``axis``.

  Each unknown slope keeps the second derivative of the cubic pieces
  continuous there, or at an unknown end the third (not-a-knot). Known slopes
  stay; cubics are reproduced exactly.
  """
  values, slopes = (np.moveaxis(a, axis, -1) for a in (values, slopes))
  h, d = np.diff(coords), np.diff(values, axis=-1)
  n = h.size + 1
  matrix, rhs = np.zeros((n, n)), np.zeros(values.shape)
  for k in range(1, n - 1):
    matrix[k, k - 1:k + 2] = (1 / h[k - 1], 2 / h[k - 1] + 2 / h[k], 1 / h[k])
    rhs[..., k] = 3 * (d[..., k - 1] / h[k - 1]**2 + d[..., k] / h[k]**2)
  for k, i in ((0, 0), (n - 1, n - 3)):
    matrix[k, i:i + 3] = (1 / h[i]**2, 1 / h[i]**2 - 1 / h[i + 1]**2,
                          -1 / h[i + 1]**2)
    rhs[..., k] = 2 * d[..., i] / h[i]**3 - 2 * d[..., i + 1] / h[i + 1]**3
  out = slopes.reshape(-1, n).copy()
  rhs = rhs.reshape(-1, n)
  unknown = np.isnan(out)
  for pattern in np.unique(unknown, axis=0):
    if pattern.any():
      lines = np.all(unknown == pattern, axis=1)
      known = out[lines][:, ~pattern] @ matrix[np.ix_(pattern, ~pattern)].T
      solved = np.linalg.solve(matrix[np.ix_(pattern, pattern)],
                               (rhs[lines][:, pattern] - known).T).T
      block = out[lines]
      block[:, pattern] = solved
      out[lines] = block
  return np.moveaxis(out.reshape(slopes.shape), -1, axis)


def hermite_grid(values: np.ndarray, slopes: list[np.ndarray],
                 src_coords: list[np.ndarray],
                 dst_coords: list[np.ndarray]) -> np.ndarray:
  """Resample ``values`` between tensor grids with cubic Hermite pieces.

  ``slopes[d]`` is the derivative along axis d at ``src_coords``. Mixed
  derivatives are second-order finite differences of the slope along their
  last axis. Trailing axes of ``values`` are carried along.
  """
  axes = range(len(src_coords))

  def derivative(subset):
    if not subset:
      return values
    out = slopes[subset[-1]]
    for axis in subset[:-1]:
      src = src_coords[axis]
      out = np.gradient(out, src, axis=axis, edge_order=min(2, len(src) - 1))
    return out

  fields = {
      subset: derivative(subset)
      for size in range(len(axes) + 1)
      for subset in combinations(axes, size)
  }
  for axis in reversed(axes):
    fields = {
        subset:
        hermite_resample(fields[subset], fields[subset + (axis, )],
                         src_coords[axis], dst_coords[axis], axis)
        for subset in fields if axis not in subset
    }
  return fields[()]
