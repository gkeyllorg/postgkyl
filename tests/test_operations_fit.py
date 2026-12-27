"""Tests for the ``fit`` verb -- model fitting on a dataset's grid."""

from __future__ import annotations

from importlib import import_module
import os
import re

import numpy as np
import pytest

import postgkyl as pg
from postgkyl import gpython, operations
from postgkyl.gdatastate.gdatastate import GDataState

needs_gkeyll = pytest.mark.skipif(
    not gpython.available(), reason="no compiled Gkeyll (libg0core.so) found")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tests", "test_data")
F1 = os.path.join(
    DATA, "rt_gk_tcv_iwl_adapt_source_1x2v_p1",
    "rt_gk_tcv_iwl_adapt_source_1x2v_p1-ion_HamiltonianMoments_250.gkyl")


def _make(grid, values, **ctx):
  d = GDataState(ctx=ctx or None)
  d.push(list(grid), values)
  return d


def _linear_dataset(a=2.0, b=1.0, n=20):
  edges = np.linspace(0.0, 1.0, n + 1)
  centers = 0.5 * (edges[:-1] + edges[1:])
  y = a * centers + b
  return _make([edges], y[:, np.newaxis]), centers


def _growth_series(a=1.0, b=0.5, n=60):
  edges = np.linspace(0.0, 1.0, n + 1)
  centers = 0.5 * (edges[:-1] + edges[1:])
  y = a * np.exp(2.0 * b * centers)
  return _make([edges], y[:, np.newaxis]), centers


def test_linear_fit_recovers_parameters():
  d, _ = _linear_dataset(a=2.0, b=1.0)
  out = operations.fit(d, "linear")
  params = out.ctx["fit_params"][0]
  np.testing.assert_allclose(params, [2.0, 1.0], atol=1e-8)
  assert out.ctx["fit_R2"][0] > 0.999


def test_fitted_curve_matches_evaluated_model():
  d, centers = _linear_dataset(a=3.0, b=-2.0)
  out = operations.fit(d, "linear")
  expected = 3.0 * centers - 2.0
  np.testing.assert_allclose(out.get_values().flatten(), expected, atol=1e-8)


def test_explicit_guess_is_used():
  d, _ = _linear_dataset(a=2.0, b=1.0)
  out = operations.fit(d, "linear", guess="1.5,0.5")
  np.testing.assert_allclose(out.ctx["fit_params"][0], [2.0, 1.0], atol=1e-6)


def test_explicit_guess_formats_recover_linear_parameters():
  d, _ = _linear_dataset(a=2.0, b=1.0)
  out_str = operations.fit(d, "linear", guess="1.0,0.0")
  out_seq = operations.fit(d, "linear", guess=[1.0, 0.0])
  for out in (out_str, out_seq):
    np.testing.assert_allclose(out.ctx["fit_params"][0], [2., 1.],
                               rtol=1e-9,
                               atol=1e-9)


def test_gaussian_fit_rpn_and_multi_component():
  edges = np.linspace(-5.0, 5.0, 51)
  centers = 0.5 * (edges[:-1] + edges[1:])
  y0 = 3.0 * np.exp(-0.5 * (centers / 1.0)**2)
  y1 = 5.0 * np.exp(-0.5 * ((centers - 1.0) / 2.0)**2)
  d = _make([edges], np.stack([y0, y1], axis=-1))
  out = operations.fit(d, "gaussian")
  params = np.array(out.ctx["fit_params"])
  # sigma and -sigma describe the same Gaussian, so either fit is valid.
  params[:, 2] = np.abs(params[:, 2])
  np.testing.assert_allclose(params, [[3., 0., 1.], [5., 1., 2.]],
                             rtol=1e-7,
                             atol=1e-7)
  np.testing.assert_allclose(out.values,
                             np.stack([y0, y1], axis=-1),
                             rtol=1e-7,
                             atol=1e-9)


def test_wrong_dimensionality_raises():
  d, _ = _linear_dataset()
  with pytest.raises(ValueError, match="requires"):
    operations.fit(d, "plane")  # plane needs 2 spatial dims, data has 1


def test_unknown_fit_type_raises():
  d, _ = _linear_dataset()
  with pytest.raises(ValueError):
    operations.fit(d, "not_a_real_model_@@")


def test_drops_collapsed_axes():
  # A 2nd axis collapsed to a single cell (e.g. after select/integrate).
  edges0 = np.linspace(0.0, 1.0, 6)
  edges1 = np.linspace(0.0, 1.0, 2)  # single cell
  centers0 = 0.5 * (edges0[:-1] + edges0[1:])
  y = (2.0 * centers0 + 1.0)[:, np.newaxis, np.newaxis]
  d = _make([edges0, edges1], y)
  out = operations.fit(d, "linear")
  np.testing.assert_allclose(out.ctx["fit_params"][0], [2.0, 1.0], atol=1e-8)
  assert out.get_values().ndim == 2  # the collapsed axis was dropped


def test_grid_already_cell_centered_needs_no_conversion():
  centers = np.linspace(0.0, 1.0, 20)  # matches value count -- not +1
  y = 2.0 * centers + 1.0
  d = _make([centers], y[:, np.newaxis])
  out = operations.fit(d, "linear")
  np.testing.assert_allclose(out.ctx["fit_params"][0], [2.0, 1.0], atol=1e-8)


def test_plane_fit_2d():
  e0, e1 = np.linspace(0.0, 1.0, 6), np.linspace(0.0, 1.0, 5)
  c0, c1 = 0.5 * (e0[:-1] + e0[1:]), 0.5 * (e1[:-1] + e1[1:])
  X, Y = np.meshgrid(c0, c1, indexing="ij")
  z = 2.0 * X + 3.0 * Y + 1.0
  d = _make([e0, e1], z[..., np.newaxis])
  out = operations.fit(d, "plane")
  np.testing.assert_allclose(out.ctx["fit_params"][0], [2.0, 3.0, 1.0],
                             atol=1e-6)


def test_inplace_and_tag_label():
  d, _ = _linear_dataset()
  out = operations.fit(d, "linear", tag="t", label="l", inplace=True)
  assert out is d
  assert d.get_tag() == "t"
  assert d.get_label() == "l"


def test_printed_statistics_match_known_linear_residuals(capsys):
  x = np.arange(-2.0, 3.0)
  # Orthogonal to both the constant and linear terms: the fit remains 2*x+3.
  residual = np.array([1.0, -2.0, 2.0, -2.0, 1.0])
  d = _make([x],
            np.stack([2 * x + 3 + residual, 2 * x + 3 + 2 * residual], axis=-1))
  operations.fit(d, "linear", print_coeffs=True)
  components = capsys.readouterr().out.split("  component ")[1:]
  assert len(components) == 2
  for comp, output in enumerate(components):
    rss = 14 * (comp + 1)**2
    stats = dict(re.findall(r"^    ([^=]+) = (\S+)", output, re.MULTILINE))
    assert float(stats["R^2"]) == pytest.approx(40 / (40 + rss))
    assert float(stats["RSS"]) == pytest.approx(rss)
    assert float(stats["RMSE"]) == pytest.approx(np.sqrt(rss / 5))
    assert float(stats["Residual standard error"]) == pytest.approx(
        np.sqrt(rss / 3))
    assert "Samples = 5" in output
    assert "Parameters = 2; residual degrees of freedom = 3" in output
    assert "x range = [-2, 2]" in output
    errors = re.findall(r"\+/- (\S+) \(1-sigma\)", output)
    np.testing.assert_allclose([float(error) for error in errors],
                               np.sqrt([rss / 30, rss / 15]),
                               rtol=1e-6)


def test_printed_window_statistics_exclude_unfitted_tail(capsys):
  x = np.arange(8.0)
  y = np.array([3., 5., 7., 9., 11., 400., -30., 600.])
  d = _make([x], y[:, None])
  out = operations.fit(d, "linear", window=True, min_n=5, print_coeffs=True)
  output = capsys.readouterr().out
  assert "Samples = 5 of 8 (leading window)" in output
  assert "x range = [0, 4]" in output
  stats = dict(re.findall(r"^    ([^=]+) = (\S+)", output, re.MULTILINE))
  assert float(stats["R^2"]) == pytest.approx(1.0)
  assert float(stats["RMSE"]) == pytest.approx(0.0, abs=1e-8)
  assert out.values.shape == d.values.shape


def test_printed_statistics_explain_undefined_estimates(capsys):
  d = _make([np.array([0., 1.])], np.array([[3.], [3.]]))
  operations.fit(d, "linear", guess=[0., 3.], print_coeffs=True)
  output = capsys.readouterr().out
  assert "R^2 = undefined (constant fitted data)" in output
  assert "Residual standard error = undefined" in output
  assert "no residual degrees of freedom" in output
  assert "1-sigma uncertainty unavailable" in output


@needs_gkeyll
def test_rejects_modal_data():
  d = pg.load(F1)
  with pytest.raises(ValueError, match=r"\.interpolate\(\)"):
    operations.fit(d, "linear")


# ── window=True -- growth-rate-style leading-window fits ─────────────────────


def test_window_recovers_growth_rate():
  d, _ = _growth_series(a=1.0, b=1.5)
  out = operations.fit(d, "exp2", window=True)
  assert out.ctx["fit_params"][0][1] == pytest.approx(1.5, abs=1e-3)


def test_window_output_shape_matches_full_grid():
  d, centers = _growth_series()
  out = operations.fit(d, "exp2", window=True)
  assert out.get_values().shape[0] == len(centers)


def test_window_guess_formats_recover_exponential_parameters():
  d, _ = _growth_series(a=1.0, b=0.8)
  out_str = operations.fit(d, "exp2", window=True, guess="1,1")
  out_seq = operations.fit(d, "exp2", window=True, guess=(1.0, 1.0))
  for out in (out_str, out_seq):
    np.testing.assert_allclose(out.ctx["fit_params"][0], [1., 0.8],
                               rtol=1e-7,
                               atol=1e-9)


def test_window_min_n_controls_minimum_window():
  d, _ = _growth_series(a=1.0, b=1.0, n=100)
  out = operations.fit(d, "exp2", window=True, min_n=5)
  assert out.ctx["fit_params"][0][1] == pytest.approx(1.0, abs=1e-2)


def test_window_inplace_and_tag_label():
  d, _ = _growth_series()
  out = operations.fit(d,
                       "exp2",
                       window=True,
                       tag="g",
                       label="growth-fit",
                       inplace=True)
  assert out is d
  assert d.get_tag() == "g"
  assert d.get_label() == "growth-fit"


def test_window_rejects_multi_dim_data():
  e0, e1 = np.linspace(0.0, 1.0, 6), np.linspace(0.0, 1.0, 5)
  c0, c1 = 0.5 * (e0[:-1] + e0[1:]), 0.5 * (e1[:-1] + e1[1:])
  X, Y = np.meshgrid(c0, c1, indexing="ij")
  d = _make([e0, e1], (X + Y)[..., np.newaxis])
  with pytest.raises(ValueError, match="window=True is only supported"):
    operations.fit(d, "plane", window=True)


@needs_gkeyll
def test_window_rejects_modal_data():
  d = pg.load(F1)
  with pytest.raises(ValueError, match=r"\.interpolate\(\)"):
    operations.fit(d, "exp2", window=True)


def test_growth_is_the_declared_leading_window_composition(monkeypatch):
  growth_module = import_module("postgkyl.operations.growth")
  calls = []

  def fake_fit(*args, **kwargs):
    calls.append((args, kwargs))
    return "result"

  monkeypatch.setattr(growth_module, "fit", fake_fit)
  data = object()
  result = growth_module.growth(data,
                                guess="1,2",
                                min_n=7,
                                inplace=True,
                                tag="fit",
                                label="growth")
  assert result == "result"
  assert calls == [((data, "exp2"), {
      "guess": "1,2",
      "window": True,
      "min_n": 7,
      "inplace": True,
      "tag": "fit",
      "label": "growth",
  })]


@pytest.mark.parametrize("window", [False, True])
def test_offset_plateau_returns_original_grid_and_physical_rate(window, capsys):
  samples = np.load(os.path.join(DATA, "generated", "offset_plateau.npz"))
  x, y = samples["x"], samples["y"]
  d = _make([x], np.stack([y, 2. * y], axis=-1))
  out = operations.fit(d,
                       "exp_plateau",
                       window=window,
                       min_n=30,
                       print_coeffs=True)
  np.testing.assert_array_equal(out.grid[0], x)
  # Nonlinear least-squares tolerance, including extrapolation from a window.
  np.testing.assert_allclose(out.values, d.values, rtol=1e-8, atol=1e-10)
  np.testing.assert_allclose(np.array(out.ctx["fit_params"])[:, 1],
                             samples["rate"],
                             rtol=1e-7,
                             atol=1e-7)
  np.testing.assert_allclose(np.array(out.ctx["fit_params"])[:, 2], [1.1, 2.2],
                             rtol=1e-8,
                             atol=1e-10)
  assert np.all(np.isfinite(np.array(out.ctx["fit_std"])[:, 1:]))
  assert "outside floating-point range at x=0" in capsys.readouterr().out
  for comp, model in enumerate(out.ctx["fit_models"]):
    np.testing.assert_allclose(import_module("postgkyl.numerics").fit_evaluate(
        x, "exp_plateau", model),
                               d.values[:, comp],
                               rtol=1e-8,
                               atol=1e-10)
