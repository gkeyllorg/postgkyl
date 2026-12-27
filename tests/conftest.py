"""Shared pytest configuration for the postgkyl test suite.

No-GUI guarantee
-----------------
This test session must never put a window or a browser tab on the desktop --
doing so can crash/hang the sandboxed environment this suite runs in. Two
independent guards enforce that, both applied before any test module (or its
imports) can run:

- ``matplotlib.use("Agg")`` is forced at import time, below, before anything
  else gets a chance to trigger Matplotlib's own backend auto-detection
  (which, given a display, could pick an interactive GUI backend). Agg is a
  pure-raster, no-window backend, so ``plt.show()`` is always a no-op under it.
- ``_block_gui_popups`` (autouse, session-scoped) monkeypatches
  ``webbrowser.open`` -- the mechanism ``render.plotly``'s ``open_preview``
  (default-off; see its docstring) uses to show a Plotly figure -- and, if
  PyVista is installed, ``pyvista.Plotter.show`` -- the analogous mechanism
  for a PyVista render window (see ``render.pyvista.pyvista``'s ``no_show``
  parameter). Plotly defaults ``show`` to ``False``; interactive-by-default
  PyVista calls in tests pass ``no_show=True``. This fixture is the backstop
  for any call that forgets to select its renderer's headless setting.

Test data generation
--------------------
``pytest_configure`` writes synthetic .gkyl files to
``tests/test_data/generated/`` (gitignored -- every test that reads from
that directory depends on this running first). It is a hook, not a
session-scoped autouse fixture, so the controller generates the files before
xdist workers start or macOS CI's --forked forks test processes. Workers skip
generation because they share the controller's files. A clean checkout
therefore needs no separate ``python tests/generate_test_data.py`` step.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

from generate_test_data import generate_all

GEN_DIR = Path(__file__).parent / "test_data" / "generated"
_COMPATIBILITY_TEST_FILES = frozenset({
    "test_cli_generator.py",
    "test_diagnostics_discovery.py",
    "test_io_mapping.py",
})


def _env_enabled(name: str) -> bool:
  """Read a CI feature switch without treating ``"0"`` as truthy."""
  value = os.environ.get(name, "").strip().lower()
  if not value:
    return False
  if value in {"1", "true", "yes", "on"}:
    return True
  if value in {"0", "false", "no", "off"}:
    return False
  raise pytest.UsageError(
      f"{name} must be one of 1/0, true/false, yes/no, or on/off; got "
      f"{os.environ[name]!r}")


def _require_gkeyll_when_requested() -> None:
  """Turn a missing native capability into a CI failure, not mass skips."""
  if not _env_enabled("POSTGKYL_REQUIRE_GKEYLL"):
    return

  from postgkyl import gpython
  if not gpython.available():
    pytest.exit(
        "POSTGKYL_REQUIRE_GKEYLL is enabled, but the compiled Gkeyll/gpython "
        "capability is unavailable. Native tests would otherwise be silently "
        "skipped.",
        returncode=2)


# macOS-only escape hatch: ``postgkyl``'s facade (__init__.py -> render ->
# render.pyvista) unconditionally imports PyVista's VTK bindings, so every
# test process here loads the full native VTK stack regardless of whether
# any PyVista test runs. On macOS CI (observed on Python 3.10, 3.11, and
# 3.12 alike -- not Python-version-specific, so not the intermittent
# matplotlib font-rendering issue tracked elsewhere in this suite) VTK's own
# C++ global/static destructors reproducibly SIGSEGV during CPython's
# interpreter finalization, always *after* pytest has already run every
# test and printed its full (passing) summary. Nothing of value happens in
# that teardown window, so once pytest has reported its result, exit the
# process immediately via ``os._exit`` -- bypassing the interpreter
# finalization that walks into VTK's broken destructors -- instead of
# letting a native-library crash overwrite an already-successful result
# with a misleading CI failure.
_exit_status: list[int] = []


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
  _exit_status.append(int(exitstatus))


def pytest_unconfigure(config: pytest.Config) -> None:
  if sys.platform == "darwin" and _exit_status:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_exit_status[0])


@pytest.fixture(scope="session", autouse=True)
def _block_gui_popups():
  """Backstop: no test may open a browser tab or a native render window."""
  import webbrowser

  def _no_browser(*_args, **_kwargs):
    raise AssertionError(
        "webbrowser.open() was called during tests -- a figure/preview would "
        "have popped up on the desktop. Pass show=False for render.plotly or "
        "no_show=True for render.pyvista, or mock the call being tested.")

  webbrowser.open = _no_browser
  webbrowser.open_new = _no_browser
  webbrowser.open_new_tab = _no_browser

  try:
    import pyvista

    def _no_plotter_show(*_args, **_kwargs):
      raise AssertionError(
          "pyvista.Plotter.show() was called during tests -- a render window "
          "would have popped up on the desktop. Pass no_show=True or mock "
          "the call being tested.")

    pyvista.Plotter.show = _no_plotter_show
  except ImportError:
    pass


@pytest.fixture
def gkeyll_like_geometry():
  """Build ``(field, geometry)`` with R, Z = ``shape(x, z)`` at Gauss points.

  Optional cell corners and x and parallel faces; ``slope(x, z)`` gives
  ((dR/dx, dR/dz), (dZ/dx, dZ/dz)). In 3-D, phi = pi * y + twist * z,
  wrapped as Gkeyll's atan2.
  """
  import numpy as np
  import postgkyl as pg

  def gauss_points(edges):
    centers = 0.5 * (edges[:-1] + edges[1:])
    offsets = np.diff(edges) / (2.0 * np.sqrt(3.0))
    return np.ravel(np.column_stack([centers - offsets, centers + offsets]))

  def build(shape,
            nx,
            nz,
            *,
            num_dims=3,
            corner=True,
            faces=False,
            slope=None,
            twist=0.3):
    edges = [np.linspace(0.0, 1.0, nx + 1)]
    edges += [np.linspace(0.0, 1.0, 3)] if num_dims == 3 else []
    edges += [np.linspace(-np.pi, np.pi, nz + 1)]
    field = pg.GData(ctx={
        "basis_type": "serendipity",
        "poly_order": 0,
        "value_form": "modal"
    })
    field.push(edges, np.ones([axis.size - 1 for axis in edges] + [1]))

    def sampled(axes):
      mesh = np.meshgrid(*axes, indexing="ij")
      major_r, vert_z = shape(mesh[0], mesh[-1])
      phi = (np.angle(np.exp(1j * (np.pi * mesh[1] + twist * mesh[2])))
             if num_dims == 3 else None)
      return major_r, vert_z, phi

    points = [gauss_points(axis) for axis in edges]
    major_r, vert_z, phi = sampled(points)
    corner_r, corner_z, _ = sampled(edges)

    def face(normal):
      axes = [edges[d] if d == normal else points[d] for d in range(num_dims)]
      return (axes, *sampled(axes)[:2])

    derivatives = None
    if slope is not None:
      mesh = np.meshgrid(*points, indexing="ij")
      (r_x, r_z), (z_x, z_z) = slope(mesh[0], mesh[-1])
      zero = np.zeros_like(major_r)
      derivatives = (((r_x, zero, r_z), (z_x, zero, z_z),
                      (zero, zero + np.pi, zero + twist)) if num_dims == 3 else
                     ((r_x, r_z), (z_x, z_z), None))
    return field, pg.Geometry(coords=points,
                              major_r=major_r,
                              vert_z=vert_z,
                              phi=phi,
                              corner=(edges, corner_r,
                                      corner_z) if corner else None,
                              derivatives=derivatives,
                              faces=(face(0),
                                     face(num_dims - 1)) if faces else None)

  return build


@pytest.fixture
def tcv_miller():
  """Analytic Miller map of the TCV regression input.

  ``(x, z) -> (R, Z, dR/dx, dZ/dx, dR/dz, dZ/dz)`` with
  R = R_axis - a_shift r^2 / (2 R_axis) + r cos(z + asin(delta) sin z),
  Z = kappa r sin z, r = x + a_mid - x_inner.
  """
  import numpy as np

  a_shift, r_axis, r_lcfs, x_inner, kappa, delta = (0.5, 0.8867856264,
                                                    1.0870056099999, 0.04, 1.4,
                                                    -0.38)
  a_mid = r_axis / a_shift - np.sqrt(
      r_axis * (r_axis - 2 * a_shift * r_lcfs + 2 * a_shift * r_axis)) / a_shift
  eta = np.arcsin(delta)

  def surfaces(x, z):
    minor, angle = x + a_mid - x_inner, z + eta * np.sin(z)
    return (r_axis - a_shift * minor**2 / (2 * r_axis) + minor * np.cos(angle),
            kappa * minor * np.sin(z),
            -a_shift * minor / r_axis + np.cos(angle), kappa * np.sin(z),
            -minor * np.sin(angle) * (1.0 + eta * np.cos(z)),
            kappa * minor * np.cos(z))

  return surfaces


@pytest.fixture(autouse=True)
def _close_matplotlib_figures():
  """Release every pyplot-managed figure after each test."""
  yield

  import matplotlib.pyplot as plt
  plt.close("all")


def pytest_configure(config: pytest.Config) -> None:
  _require_gkeyll_when_requested()

  # Generate shared files before xdist starts workers; concurrent writes from
  # workers could corrupt them. Keep this in a hook: under --forked, a session
  # fixture runs in each test's child and cannot cache setup in the parent.
  if not hasattr(config, "workerinput"):
    generate_all(GEN_DIR)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
  """Attach capability categories from their authoritative test metadata.

  Native tests already declare a skip condition whose reason names the
  compiled Gkeyll capability.  Deriving ``native`` from that marker avoids a
  second hand-maintained inventory.  The compatibility inventory names only
  modules proven to pass with the extension absent; all numerics modules are
  included mechanically because that layer has no internal imports. Render
  modules have one job, so their filename is likewise the single category
  rule; external-tool and slow markers stay explicit on the individual tests
  that actually cross a process boundary or take appreciable time.
  """
  for item in items:
    file_name = Path(str(item.path)).name
    if (file_name.startswith("test_numerics_")
        or file_name in _COMPATIBILITY_TEST_FILES):
      item.add_marker("compatibility")

    if file_name.startswith("test_render_"):
      item.add_marker("render")

    for marker in item.iter_markers(name="skipif"):
      reason = str(marker.kwargs.get("reason", "")).lower()
      if "compiled gkeyll" in reason:
        item.add_marker("native")
        break
