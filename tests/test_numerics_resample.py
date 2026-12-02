"""Grid resampling: linear tensor grids and cubic Hermite axes."""

from __future__ import annotations

import numpy as np

from postgkyl.numerics.resample import (cubic_end_slope, hermite_resample,
                                        resample_grid)


def test_linear_resampling_reproduces_bilinear_values_and_carries_trailing_axes(
):
  # Bilinear values are exact, also when extrapolated; trailing axes ride along.
  x, z = np.array([0.0, 0.5, 2.0]), np.array([-1.0, 1.0, 1.5, 3.0])
  targets = [np.array([-0.4, 1.0, 2.5]), np.array([-2.0, 0.0, 3.5])]

  def f(x, z):
    return 1.0 + 2.0 * x - 0.5 * z + 0.25 * x * z

  values = f(*np.meshgrid(x, z, indexing="ij"))
  expected = f(*np.meshgrid(*targets, indexing="ij"))
  np.testing.assert_allclose(resample_grid(values, [x, z], targets),
                             expected,
                             rtol=0,
                             atol=1e-14)
  stacked = np.stack([values, 3.0 * values], axis=-1)
  along_x = f(*np.meshgrid(targets[0], z, indexing="ij"))
  np.testing.assert_allclose(resample_grid(stacked, [x], targets[:1]),
                             np.stack([along_x, 3.0 * along_x], axis=-1),
                             rtol=0,
                             atol=1e-14)


def test_hermite_resampling_reproduces_cubics_from_values_and_slopes():
  # Cubics are exact, on uneven and decreasing points.
  z = np.array([2.0, 1.1, 0.3, -0.4])
  rows = np.array([1.0, -2.0])[:, None]

  def f(z):
    return rows * (1.0 + 2.0 * z - z**2 + 0.5 * z**3)

  def slope(z):
    return rows * (2.0 - 2.0 * z + 1.5 * z**2)

  targets = np.linspace(-1.0, 2.5, 8)
  np.testing.assert_allclose(hermite_resample(f(z), slope(z), z, targets, 1),
                             f(targets),
                             rtol=0,
                             atol=1e-13)


def test_cubic_end_slope_is_exact_for_cubics_at_either_end():
  z = np.array([0.0, 0.3, 1.1, 2.0])
  rows = np.array([1.0, -3.0])[:, None]

  def f(z):
    return rows * (1.0 + 2.0 * z - z**2 + 0.5 * z**3)

  def slope(z):
    return rows * (2.0 - 2.0 * z + 1.5 * z**2)

  for end, near in ((0, 1), (-1, -2)):
    np.testing.assert_allclose(cubic_end_slope(z, f(z),
                                               slope(z)[:, near], end),
                               slope(z)[:, end],
                               rtol=0,
                               atol=1e-13)


def test_hermite_resampling_converges_at_fourth_order():
  # Error bound h^4 / 384 max|f''''|: fourth order.
  dense = np.linspace(0.0, 2.0, 801)

  def max_error(n):
    z = np.linspace(0.0, 2.0, n)
    result = hermite_resample(np.sin(2.0 * z), 2.0 * np.cos(2.0 * z), z, dense,
                              0)
    return np.abs(result - np.sin(2.0 * dense)).max()

  coarse, fine = max_error(9), max_error(17)
  assert coarse <= (2.0 / 8)**4 / 384 * 16
  assert 3.7 < np.log2(coarse / fine) < 4.3
