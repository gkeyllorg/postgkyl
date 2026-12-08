"""Tests for ``postgkyl.diagnostics.gk.tokamak_grid``.

The run is ``gk_tokamak_fixture``'s three-block half domain on circles about
(R0, 0): core block 0 (r 0.5-1, theta 0-pi) under SOL block 1 (r 1-1.5,
theta 0-pi), and leg block 2 (r 1-1.5, theta pi-5pi/4) whose theta-upper
face is the lower inner target. Theta 0 and pi lie on Z = 0, the reflecting
midplane. Every expected line below is the fixture's own node row or column
(``gk_tokamak_fixture.nodes``), not the picture's.
"""

from __future__ import annotations

import importlib

import matplotlib.pyplot as plt
import numpy as np
import pytest
from click.testing import CliRunner

import gk_tokamak_fixture as fx
from postgkyl.cli.app import cli

tg = importlib.import_module("postgkyl.diagnostics.gk.tokamak_grid")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
  return str(fx.write_run(tmp_path_factory.mktemp("tok")))


@pytest.fixture(autouse=True)
def _close_figures():
  yield
  plt.close("all")


def _collection(fig, label):
  (ax, ) = fig.axes
  found = [c for c in ax.collections if c.get_label() == label]
  assert len(found) == 1, label
  return found[0]


def _same_lines(segments, expected):
  """The two sets of polylines agree point for point (in any order)."""
  key = lambda line: tuple(np.round(np.asarray(line), 12).ravel())
  assert sorted(map(key, segments)) == sorted(map(key, expected))


def _rows(block, rows):
  return [fx.nodes(block)[i] for i in rows]


def _cols(block, cols):
  return [fx.nodes(block)[:, j] for j in cols]


class TestStridedLines:

  def test_counted_from_anchor_with_both_edges(self):
    # every 4th of 0..10 counted from 10 (a core block's separatrix row)
    assert tg.strided_lines(10, 4, 10) == (0, 2, 6, 10)
    # counted from 0 (a SOL block's)
    assert tg.strided_lines(10, 4, 0) == (0, 4, 8, 10)
    # an anchor inside the block counts both ways
    assert tg.strided_lines(10, 4, 5) == (0, 1, 5, 9, 10)

  def test_stride_one_is_every_line(self):
    assert tg.strided_lines(5, 1, 3) == (0, 1, 2, 3, 4, 5)

  @pytest.mark.parametrize("stride", (0, -2))
  def test_refuses_stride_below_one(self, stride):
    with pytest.raises(ValueError, match="at least 1"):
      tg.strided_lines(5, stride, 0)


class TestTokamakGrid:

  def test_every_cell_edge_in_its_region(self, run):
    fig = tg.tokamak_grid(fx.NAME, path=run, no_show=True)
    # core block 0: 2 x 4 cells; its middle row and columns are grid lines,
    # its outer rows and columns its edges
    _same_lines(
        _collection(fig, "b0 core grid lines").get_segments(),
        _rows(0, [1]) + _cols(0, [1, 2, 3]))
    _same_lines(
        _collection(fig, "b0 core edges").get_segments(),
        _rows(0, [0, 2]) + _cols(0, [0, 4]))
    _same_lines(
        _collection(fig, "b2 sol grid lines").get_segments(),
        _rows(2, [1]) + _cols(2, [1]))
    for b, region in ((0, "core"), (1, "sol"), (2, "sol")):
      for what in ("grid lines", "edges"):
        np.testing.assert_allclose(
            _collection(fig, f"b{b} {region} {what}").get_colors()[0],
            plt.matplotlib.colors.to_rgba(tg.REGION_COLORS[region]))

  def test_stride_keeps_every_nth_line_and_the_edges(self, run):
    fig = tg.tokamak_grid(fx.NAME, path=run, stride=(2, 2), no_show=True)
    # rows 0..2 every 2nd: the edges only; theta 0..4 every 2nd: column 2
    _same_lines(
        _collection(fig, "b0 core grid lines").get_segments(), _cols(0, [2]))
    _same_lines(
        _collection(fig, "b1 sol grid lines").get_segments(), _cols(1, [2]))
    # the leg's 2 theta cells: its edges only
    assert len(_collection(fig, "b2 sol grid lines").get_segments()) == 0
    _same_lines(
        _collection(fig, "b2 sol edges").get_segments(),
        _rows(2, [0, 2]) + _cols(2, [0, 2]))

  def test_separatrix_plate_and_midplane(self, run):
    fig = tg.tokamak_grid(fx.NAME, path=run, no_show=True)
    # the SOL block's face on the core block (r = 1, theta 0..pi)
    _same_lines(_collection(fig, "separatrix").get_segments(), _rows(1, [0]))
    # the leg's theta-upper face (theta = 5 pi / 4, r 1..1.5)
    _same_lines(_collection(fig, "target plate").get_segments(), _cols(2, [-1]))
    # the theta faces on Z = 0: both of the core's and the SOL's lower one
    mirror = _collection(fig, "reflecting midplane").get_segments()
    _same_lines(mirror, _cols(0, [0, -1]) + _cols(1, [0]))
    for line in mirror:
      np.testing.assert_allclose(line[:, 1], 0.0, atol=1e-12)

  def test_labels_lie_in_their_blocks(self, run):
    fig = tg.tokamak_grid(fx.NAME, path=run, no_show=True)
    (ax, ) = fig.axes
    labels = {t.get_text(): t.get_position() for t in ax.texts}
    assert set(labels) == {"b0", "b1", "b2"}
    for b in range(3):
      (r0, r1), (t0, t1), *_ = fx.BLOCKS[b]
      R, Z = labels[f"b{b}"]
      r = np.hypot(R - fx.R0, Z)
      th = np.arctan2(Z, R - fx.R0) % (2 * np.pi)  # 0..2 pi, as BLOCKS
      assert r0 < r < r1 and t0 < th < t1, (b, r, th)

  def test_legends_and_title(self, run):
    fig = tg.tokamak_grid(fx.NAME,
                          path=run,
                          title="the fixture",
                          stride=(3, 1),
                          no_show=True)
    key, blocks = fig.legends
    assert [t.get_text() for t in key.get_texts()] == [
        "core", "SOL", "separatrix", "target plate", "reflecting midplane"
    ]
    assert "every 3rd flux surface" in key.get_title().get_text()
    assert [t.get_text() for t in blocks.get_texts()] == [
        "b0  core  2 × 4", "b1  main SOL  2 × 4",
        "b2  SOL, lower inner leg  2 × 2"
    ]
    (ax, ) = fig.axes
    # 2 x 4 + 2 x 4 + 2 x 2 cells
    assert ax.get_title() == ("the fixture\n3 blocks · 20 cells · half domain")

  def test_zoom_labels_only_blocks_in_view(self, run):
    # Z < 0 holds only the leg (theta pi..5pi/4); blocks 0 and 1 have Z >= 0
    fig = tg.tokamak_grid(fx.NAME,
                          path=run,
                          xlim=(1.3, 2.5),
                          ylim=(-1.2, -0.05),
                          no_show=True)
    (ax, ) = fig.axes
    assert [t.get_text() for t in ax.texts] == ["b2"]
    assert ax.get_xlim() == (1.3, 2.5) and ax.get_ylim() == (-1.2, -0.05)

  def test_refuses_a_stride_without_two_entries(self, run):
    with pytest.raises(ValueError, match="psi, theta"):
      tg.tokamak_grid(fx.NAME, path=run, stride=(2, ), no_show=True)


def test_cli_saves_the_picture(run, tmp_path):
  out = tmp_path / "grid.png"
  result = CliRunner().invoke(cli, [
      "gk_tokamak_grid", "--name", fx.NAME, "--path", run, "--stride", "2", "1",
      "--no_show", "--saveas",
      str(out)
  ])
  assert result.exit_code == 0, result.output
  assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
