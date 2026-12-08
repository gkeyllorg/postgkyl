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
    note = " ".join(key.get_title().get_text().split())  # unwrapped
    assert "every 3rd flux surface from the separatrix" in note
    assert [t.get_text() for t in blocks.get_texts()] == [
        "b0  core  2 × 4", "b1  main SOL  2 × 4",
        "b2  SOL, lower inner leg  2 × 2"
    ]
    # 2 x 4 + 2 x 4 + 2 x 2 cells
    assert fig.get_suptitle() == (
        "the fixture\n3 blocks · 20 cells · half domain")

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

  @pytest.mark.parametrize("options", ({
      "fontsize": 0
  }, {
      "figsize": (6.2, 0)
  }, {
      "figsize": (6.2, )
  }))
  def test_refuses_sizes_that_are_not_positive(self, run, options):
    with pytest.raises(ValueError, match="positive"):
      tg.tokamak_grid(fx.NAME, path=run, no_show=True, **options)


def _inches(fig, artist):
  renderer = fig.canvas.get_renderer()
  return artist.get_tightbbox(renderer).transformed(
      fig.dpi_scale_trans.inverted())


def _view_span(ax):
  return np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim())


class TestLayout:
  """The picture laid out for where it is shown: its room, its text."""

  @pytest.mark.parametrize("figsize", ((12.0, 6.8), (6.2, 6.8), (4.0, 6.0)))
  def test_slide_fits_its_room_without_overlaps(self, run, figsize):
    fig = tg.tokamak_grid(fx.NAME,
                          path=run,
                          title="a title long enough to need a second line "
                          "on half a slide",
                          figsize=figsize,
                          fontsize=16,
                          no_show=True)
    assert tuple(fig.get_size_inches()) == pytest.approx(figsize)
    (ax, ) = fig.axes
    parts = [_inches(fig, ax), _inches(fig, fig._suptitle)]
    parts += [_inches(fig, legend) for legend in fig.legends]
    for part in parts:  # inside the figure, its margin kept
      assert part.x0 >= tg._MARGIN - 1e-9 and part.y0 >= tg._MARGIN - 1e-9
      assert part.x1 <= figsize[0] - tg._MARGIN + 1e-9
      assert part.y1 <= figsize[1] - tg._MARGIN + 1e-9
    for i, a in enumerate(parts):
      for b in parts[i + 1:]:
        assert not a.overlaps(b), (a, b)
    texts = [t for t in fig.findobj(plt.Text) if t.get_text().strip()]
    assert min(t.get_fontsize() for t in texts) >= 16

  @pytest.mark.parametrize("figsize", (None, (6.2, 6.8)))
  def test_plane_is_to_scale(self, run, figsize):
    fig = tg.tokamak_grid(fx.NAME,
                          path=run,
                          figsize=figsize,
                          fontsize=16 if figsize else 10,
                          no_show=True)
    (ax, ) = fig.axes
    box = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    dr, dz = _view_span(ax)
    assert box.width / box.height == pytest.approx(dr / dz, rel=1e-6)

  def test_page_plane_has_its_longer_side_at_page_inches(self, run):
    # the fixture's view is wider than tall: its width is the longer side
    fig = tg.tokamak_grid(fx.NAME, path=run, no_show=True)
    (ax, ) = fig.axes
    box = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    assert _view_span(ax)[0] > _view_span(ax)[1]
    assert box.width == pytest.approx(tg._PAGE_INCHES)
    assert len(fig.legends) == 2  # the page keeps the block list

  def test_lines_thicken_with_the_text(self, run):
    fig = tg.tokamak_grid(fx.NAME, path=run, fontsize=25, no_show=True)
    k = 25 / tg._FONT_SIZE
    for label, width in (("separatrix", 1.4), ("target plate", 3.5),
                         ("reflecting midplane", 2.0), ("b0 core edges", 1.3),
                         ("b0 core grid lines", 0.45)):
      assert _collection(fig,
                         label).get_linewidths()[0] == pytest.approx(width * k)

  def test_no_room_for_the_key_is_refused(self, run):
    with pytest.raises(ValueError, match="no room"):
      tg.tokamak_grid(fx.NAME,
                      path=run,
                      figsize=(1.0, 1.0),
                      fontsize=16,
                      no_show=True)


class TestPlan:
  """``_plan``'s arithmetic, worked by hand: the plane at the largest scale
  (inches per metre) that fits beside or under the legends."""

  DECO = (0.5, 0.4, 0.1, 0.1)  # left, bottom, right, top

  def plan(self, side, stacked, sizes, room, cap=np.inf):
    return tg._plan(side,
                    stacked, ("legend", ) * len(sizes),
                    sizes,
                    span=(1.0, 2.0),
                    room=room,
                    deco=self.DECO,
                    gap=0.25,
                    cap=cap)

  def test_beside(self):
    p = self.plan("right", True, [(2.0, 3.0)], (10.0, 6.0))
    # width: 10 - 0.5 - 0.1 - 0.25 - 2 = 7.15 m-worth; height: 6 - 0.4 - 0.1
    # = 5.5 over 2 m: 2.75 in/m, the height binds
    assert p.scale == pytest.approx(2.75)
    assert p.size == pytest.approx((0.5 + 2.75 + 0.1 + 0.25 + 2.0, 6.0))

  def test_under_side_by_side(self):
    p = self.plan("below", False, [(2.0, 1.0), (3.0, 1.5)], (10.0, 6.0))
    # under: 6 - 0.5 - 0.25 - 1.5 (the taller legend) = 3.75 over 2 m
    assert p.scale == pytest.approx(1.875)
    assert p.size == pytest.approx(
        (2.0 + 0.25 + 3.0, 0.1 + 3.75 + 0.4 + 0.25 + 1.5))

  def test_stacked_legends_add_their_heights(self):
    # 3 + 0.25 + 3 = 6.25 tall: over the 6 - 0.1 the column has
    assert self.plan("right", True, [(2.0, 3.0)] * 2, (10.0, 6.0)) is None
    p = self.plan("right", False, [(2.0, 3.0)] * 2, (10.0, 6.0))
    # side by side, 4.25 wide: 10 - 0.6 - 0.25 - 4.25 = 4.9 wide, 5.5 tall
    assert p.scale == pytest.approx(2.75)

  def test_no_limit_takes_the_cap(self):
    p = self.plan("right", True, [(2.0, 3.0)], (np.inf, np.inf), cap=3.0)
    assert p.scale == 3.0
    assert p.size == pytest.approx((0.5 + 3.0 + 0.1 + 0.25 + 2.0, 6.5))

  @staticmethod
  def _plans(alone, listed):

    def plan(scale, n):
      return tg._Plan("right", True, ("legend", ) * n, ((1.0, 1.0), ) * n,
                      scale, (1.0, 1.0))

    return plan(alone, 1), plan(listed, 2)

  def test_block_list_kept_at_seven_tenths_of_the_plane(self):
    alone, listed = self._plans(2.0, 1.4)
    assert tg._choose([alone, listed]) is listed
    alone, listed = self._plans(2.0, 1.39)
    assert tg._choose([alone, listed]) is alone

  def test_largest_plane_then_the_first(self):
    first, second = self._plans(1.0, 1.0)
    bigger = tg._Plan("below", True, ("legend", ) * 2, ((1.0, 1.0), ) * 2, 1.2,
                      (1.0, 1.0))
    assert tg._choose([None, second, bigger]) is bigger
    same = tg._Plan("below", True, ("legend", ) * 2, ((1.0, 1.0), ) * 2, 0.995,
                    (1.0, 1.0))
    assert tg._choose([first, second, same]) is second

  def test_nothing_fits(self):
    with pytest.raises(ValueError, match="no room"):
      tg._choose([None, None])


def _in_block(block, point):
  (r0, r1), (t0, t1), *_ = fx.BLOCKS[block]
  r = np.hypot(point[0] - fx.R0, point[1])
  th = np.arctan2(point[1], point[0] - fx.R0) % (2 * np.pi)
  return r0 < r < r1 and t0 < th < t1


@pytest.mark.parametrize("em", (0.05, 0.5, 1.0))
def test_labels_clear_each_other_or_point_at_their_block(run, em):
  """With text small to large on the plane (em in metres): a label on its
  block, or one clear of every other label with a leader to its block."""
  layout = tg.multib_layout(fx.NAME, path=run)
  extent = (0.0, 6.0, -2.5, 3.0)
  placed = tg._place_labels(layout, extent, em)
  assert set(placed) == {0, 1, 2}
  for b, (at, points_at) in placed.items():
    half = tg._label_box(b, em) / 2
    assert extent[0] + half[0] <= at[0] <= extent[1] - half[0]
    assert extent[2] + half[1] <= at[1] <= extent[3] - half[1]
    if points_at is None:
      assert _in_block(b, at)
    else:
      assert _in_block(b, points_at)
      for c, (other, _) in placed.items():
        if c != b:
          gap = (tg._label_box(b, em) + tg._label_box(c, em)) / 2
          assert np.any(np.abs(at - other) >= gap - 1e-12)
  leaders = [b for b, (_, points_at) in placed.items() if points_at is not None]
  # small text: every label on its block; text a metre to the em crowds the
  # two upper blocks' labels (a SOL band 0.5 m wide), and one moves off
  assert leaders == [] if em == 0.05 else len(leaders) <= 2
  if em == 1.0:
    assert leaders


def test_cli_saves_the_picture(run, tmp_path):
  out = tmp_path / "grid.png"
  result = CliRunner().invoke(cli, [
      "gk_tokamak_grid", "--name", fx.NAME, "--path", run, "--stride", "2", "1",
      "--no_show", "--saveas",
      str(out)
  ])
  assert result.exit_code == 0, result.output
  assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_saves_a_slide_within_its_size(run, tmp_path):
  out = tmp_path / "grid.png"
  result = CliRunner().invoke(cli, [
      "gk_tokamak_grid", "--name", fx.NAME, "--path", run, "--figsize", "6.2",
      "6.8", "--fontsize", "16", "--no_show", "--saveas",
      str(out)
  ])
  assert result.exit_code == 0, result.output
  png = out.read_bytes()
  width, height = (int.from_bytes(png[i:i + 4], "big") for i in (16, 20))
  # trimmed to what it holds, at 300 dpi: within the room asked for
  assert width <= 6.2 * 300 and height <= 6.8 * 300
