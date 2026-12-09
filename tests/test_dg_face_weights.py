"""Tests for :func:`postgkyl.dg.face_weights`: a face's mean of a cell's
expansion, against the closed-form face means of the orthonormal serendipity
p = 1 basis and of polynomials projected onto p = 2 and 3D bases.

Run: PYTHONPATH=src pytest tests/test_dg_face_weights.py -v
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from postgkyl import dg, gpython

needs_gkeyll = pytest.mark.skipif(
    not gpython.available(), reason="no compiled Gkeyll (libg0core.so) found")


def project(f, basis_type, ndim, poly_order):
  """Coefficients of ``f`` on one reference cell by Gauss-Legendre
  projection (exact for the polynomials used here): the orthonormal basis's
  coefficients are int f b_k over [-1, 1]^ndim."""
  x, w = np.polynomial.legendre.leggauss(poly_order + 2)
  pts = np.array(list(itertools.product(x, repeat=ndim)))
  wts = np.prod(list(itertools.product(w, repeat=ndim)), axis=1)
  b = dg.basis_matrix(basis_type, ndim, poly_order, pts)
  return (wts * f(*pts.T)) @ b


@needs_gkeyll
class TestFaceWeights:

  @pytest.mark.parametrize("side", [-1, 1])
  def test_serendipity_p1_closed_form(self, side):
    # The face y = side mean of 1/2, sqrt(3) x / 2, sqrt(3) y / 2, 3 x y / 2.
    w = dg.face_weights("serendipity", 2, 1, 1, side)
    np.testing.assert_allclose(w, [0.5, 0.0, side * np.sqrt(3) / 2, 0.0],
                               rtol=0,
                               atol=1e-15)

  @pytest.mark.parametrize("basis_type", ["serendipity", "tensor"])
  def test_p2_polynomial_face_means(self, basis_type):
    # f = 1 + x + 2 y + 3 x^2 + x y^2 + y^2: over x at y = +1 its mean is
    # 1 + 2 + 1 + 1 = 5, at y = -1 it is 1 - 2 + 1 + 1 = 1; over y at
    # x = +1, 1 + 1 + 3 + 1/3 + 1/3 = 17/3, at x = -1, 1 - 1 + 3 - 1/3 + 1/3.
    def f(x, y):
      return 1 + x + 2 * y + 3 * x**2 + x * y**2 + y**2

    c = project(f, basis_type, 2, 2)
    for direction, side, mean in ((1, 1, 5.0), (1, -1, 1.0), (0, 1, 17 / 3),
                                  (0, -1, 3.0)):
      w = dg.face_weights(basis_type, 2, 2, direction, side)
      assert c @ w == pytest.approx(mean, abs=1e-13)

  def test_3d_face_means(self):
    # f = 2 + x + y z + 4 z on [-1, 1]^3: its mean over the face z = +1 is 6,
    # over x = -1 it is 1 (y z and z average out).
    def f(x, y, z):
      return 2 + x + y * z + 4 * z

    c = project(f, "serendipity", 3, 1)
    assert c @ dg.face_weights("serendipity", 3, 1, 2, 1) == pytest.approx(
        6.0, abs=1e-13)
    assert c @ dg.face_weights("serendipity", 3, 1, 0, -1) == pytest.approx(
        1.0, abs=1e-13)
