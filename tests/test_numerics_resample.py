"""Grid resampling: linear tensor grids and cubic Hermite axes."""

from __future__ import annotations

import numpy as np

from postgkyl.numerics.resample import (cubic_end_slope, hermite_grid,
                                        hermite_resample, resample_grid,
                                        spline_grid)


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


def test_hermite_grid_reproduces_polynomials_cubic_in_each_axis():
  # Exact when the mixed derivatives, differentiated from the last axis's
  # slope, are at most quadratic across the others: here in x and y.
  x = np.array([0.0, 0.3, 0.5, 1.2, 1.6])
  y = np.array([1.0, 0.6, -0.2])
  z = np.array([-1.0, -0.4, 0.1, 0.9, 1.3, 2.0])

  def f(x, y, z):
    return (1.0 + x**3 - 2.0 * z**3 + 0.5 * x**2 * z**3 + x * y * z**2 - y**3 +
            0.7 * y**2 * z)

  def slopes(x, y, z):
    return (3 * x**2 + x * z**3 + y * z**2, x * z**2 - 3 * y**2 + 1.4 * y * z,
            -6 * z**2 + 1.5 * x**2 * z**2 + 2 * x * y * z + 0.7 * y**2)

  targets = [
      np.linspace(-0.2, 1.8, 7),
      np.array([0.8, 0.1]),
      np.linspace(-1.2, 2.1, 9)
  ]
  mesh = np.meshgrid(x, y, z, indexing="ij")
  expected = f(*np.meshgrid(*targets, indexing="ij"))
  np.testing.assert_allclose(hermite_grid(f(*mesh), list(slopes(*mesh)),
                                          [x, y, z], targets),
                             expected,
                             rtol=0,
                             atol=1e-12)
  # Two axes, with a trailing axis carried along.
  plane = np.stack([f(*mesh)[:, 0], 2 * f(*mesh)[:, 0]], axis=-1)
  plane_slopes = [
      np.stack([s[:, 0], 2 * s[:, 0]], axis=-1)
      for s in (slopes(*mesh)[0], slopes(*mesh)[2])
  ]
  expected = f(*np.meshgrid(targets[0], y[:1], targets[2], indexing="ij"))[:, 0]
  np.testing.assert_allclose(hermite_grid(plane, plane_slopes, [x, z],
                                          [targets[0], targets[2]]),
                             np.stack([expected, 2 * expected], axis=-1),
                             rtol=0,
                             atol=1e-12)


def test_hermite_grid_converges_at_fourth_order():
  # sin x cos z: mixed derivatives are second-order estimates, so the
  # tensor Hermite error still falls as h^4.
  dense = [np.linspace(0.0, 2.0, 41), np.linspace(-1.0, 1.5, 51)]

  def max_error(n):
    x, z = np.linspace(0.0, 2.0, n), np.linspace(-1.0, 1.5, n)
    mx, mz = np.meshgrid(x, z, indexing="ij")
    result = hermite_grid(
        np.sin(mx) * np.cos(mz),
        [np.cos(mx) * np.cos(mz), -np.sin(mx) * np.sin(mz)], [x, z], dense)
    exact = np.sin(dense[0])[:, None] * np.cos(dense[1])[None, :]
    return np.abs(result - exact).max()

  assert 3.6 < np.log2(max_error(9) / max_error(17)) < 4.4


def test_spline_grid_reproduces_polynomials_cubic_in_each_axis():
  # Not-a-knot splines are exact for cubics, inside and beyond the points.
  x = np.array([0.0, 0.2, 0.5, 1.1, 1.6])
  z = np.array([-1.0, -0.3, 0.4, 1.2])

  def f(x, z):
    return 1.0 + x**3 - 2.0 * z**3 + 0.5 * x**2 * z**3 + x * z

  targets = [np.linspace(-0.2, 1.8, 7), np.linspace(-1.2, 1.5, 6)]
  values = f(*np.meshgrid(x, z, indexing="ij"))
  expected = f(*np.meshgrid(*targets, indexing="ij"))
  np.testing.assert_allclose(spline_grid(np.stack([values, -values], -1),
                                         [x, z], targets),
                             np.stack([expected, -expected], -1),
                             rtol=0,
                             atol=1e-12)
