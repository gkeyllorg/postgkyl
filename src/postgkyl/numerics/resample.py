"""Resample point values between grids: linear tensor grids and Hermite axes."""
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
