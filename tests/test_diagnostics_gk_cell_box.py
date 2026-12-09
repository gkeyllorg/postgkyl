"""Tests for ``postgkyl.diagnostics.gk.cell_box``.

On the synthetic three-block run of ``gk_tokamak_fixture``: block 0 (core,
2 x 4 cells) under block 1 (SOL, 2 x 4), block 1's theta-upper face joined
to block 2 (leg, 2 x 2, no block under it). Its nodes lie on circles about
(R0, 0) on radial lines, so a cell's centre (the mean of its corners) is
``rbar cos(d / 2)`` along its middle angle, ``rbar`` the cell's middle
radius and ``d`` its angular width, and a theta face's middle is ``rbar``
along its angle: a row's path through them runs ``rbar sin(d / 2)`` from a
face to the next centre and on. The fields are bilinear in the logical
coordinates, so a cell's average is the polynomial at the cell centre, its
face means the polynomial at the face's coordinate, and a cell's volume
``(1 + x) hx hy`` (``J = 1 + x``) at its centre, exactly. The density is
``a + b x`` in each block, its own ``a`` and ``b``: it jumps at the
separatrix.

Run: PYTHONPATH=src pytest tests/test_diagnostics_gk_cell_box.py -v
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

import gk_tokamak_fixture as fx

box_mod = importlib.import_module("postgkyl.diagnostics.gk.cell_box")
from postgkyl.diagnostics.gk.cell_values import CellValues  # noqa: E402
from postgkyl.diagnostics.gk.multib_layout import (  # noqa: E402
    MultibLayout, ThetaChain, multib_layout)

CellBox = box_mod.CellBox


@pytest.fixture
def run(tmp_path):
  return str(fx.write_run(tmp_path / "run"))


@pytest.fixture
def layout(run):
  return multib_layout(fx.NAME, path=run)


def x_centres(block: int) -> np.ndarray:
  xe, _ = fx.cell_edges(block)
  return 0.5 * (xe[1:] + xe[:-1])


def y_centres(block: int) -> np.ndarray:
  _, ye = fx.cell_edges(block)
  return 0.5 * (ye[1:] + ye[:-1])


def sizes(block: int) -> float:
  xe, ye = fx.cell_edges(block)
  return float(np.diff(xe)[0] * np.diff(ye)[0])


def density(block: int, frame: int, at=x_centres) -> np.ndarray:
  """The electron density of a block's rows ``(nr,)`` at ``at(block)``'s x:
  their cell averages (it has no y term)."""
  a, b, c, e = fx.density(block, frame)
  assert c == e == 0.0
  return a + b * at(block)


def density_edges(block: int, frame: int) -> np.ndarray:
  """Its rows' inner and outer psi edge values ``(nr, 2)``."""
  xe, _ = fx.cell_edges(block)
  a, b, _, _ = fx.density(block, frame)
  return a + b * np.stack([xe[:-1], xe[1:]], -1)


class TestLayoutBox:

  def test_inside_one_block(self, layout):
    box = box_mod.layout_box(layout, (1, 1, 3), (1, 0, 1))
    assert box == CellBox(((1, ), ), ((0, 2), ), ((1, 4), ))
    assert box.shape == (2, 3)

  def test_one_cell_without_an_opposite_corner(self, layout):
    box = box_mod.layout_box(layout, (2, 1, 0))
    assert box == CellBox(((2, ), ), ((1, 2), ), ((0, 1), ))

  @pytest.mark.parametrize("a, b", [((0, 1, 2), (1, 0, 2)),
                                    ((1, 0, 2), (0, 1, 2))])
  def test_across_the_separatrix_either_way(self, layout, a, b):
    box = box_mod.layout_box(layout, a, b)
    assert box == CellBox(((0, ), (1, )), ((1, 2), (0, 1)), ((2, 3), ))
    assert box.row_starts == (0, 1)

  def test_along_theta_into_the_leg(self, layout):
    box = box_mod.layout_box(layout, (2, 0, 1), (1, 1, 3))
    assert box == CellBox(((1, 2), ), ((0, 2), ), ((3, 4), (0, 2)))
    assert box.shape == (2, 3) and box.col_starts == (0, 1)
    assert box.cells() == [(1, 0, 3), (2, 0, 0), (2, 0, 1), (1, 1, 3),
                           (2, 1, 0), (2, 1, 1)]

  def test_blocks_making_no_rectangle_are_refused(self, layout):
    # the core's theta faces are physical; the leg has no block under it
    with pytest.raises(ValueError, match="no box of cells joins block 0"):
      box_mod.layout_box(layout, (0, 0, 3), (2, 1, 0))

  @pytest.mark.parametrize("cell, match", [((3, 0, 0), "blocks 0 to 2"),
                                           ((1, 2, 0), r"i = 0\.\.1"),
                                           ((2, 0, 2), r"j = 0\.\.1")])
  def test_cells_outside_the_run_are_refused(self, layout, cell, match):
    with pytest.raises(ValueError, match=match):
      box_mod.layout_box(layout, (1, 0, 0), cell)


def ring_layout() -> MultibLayout:
  """Two core blocks closing on each other in theta (4 and 6 theta cells,
  one row): block 0's upper face meets block 1's lower, block 1's upper
  block 0's lower."""
  phys = (0, 0, fx.PHYSICAL)
  conn = np.array([[[phys, phys], [(1, 1, fx.UPPER_POS), (1, 1, fx.LOWER_POS)]],
                   [[phys, phys], [(0, 1, fx.UPPER_POS),
                                   (0, 1, fx.LOWER_POS)]]])
  nodes = tuple(np.zeros((2, nt + 1, 2)) for nt in (4, 6))
  return MultibLayout(name="ring",
                      path="./",
                      single_block=False,
                      nodes=nodes,
                      reversed=(False, False),
                      connections=conn,
                      region=("core", "core"),
                      under=(None, None),
                      lcfs_row=(None, None),
                      chains=(ThetaChain((0, 1), True, "ring", "ring"), ),
                      targets=(),
                      stacks={},
                      half_domain=False)


class TestLines:

  def test_a_psi_line_crosses_the_separatrix(self, layout):
    box = box_mod.layout_box(layout, (1, 0, 2), line="psi")
    assert box == CellBox(((0, ), (1, )), ((0, 2), (0, 2)), ((2, 3), ))

  def test_a_theta_line_runs_along_the_chain(self, layout):
    box = box_mod.layout_box(layout, (2, 1, 0), line="theta")
    assert box == CellBox(((1, 2), ), ((1, 2), ), ((0, 4), (0, 2)))

  def test_a_line_stops_at_physical_faces(self, layout):
    # the core's theta faces are a half domain's reflecting midplane
    box = box_mod.layout_box(layout, (0, 1, 3), line="theta")
    assert box == CellBox(((0, ), ), ((1, 2), ), ((0, 4), ))
    box = box_mod.layout_box(layout, (2, 0, 1), line="psi")
    assert box == CellBox(((2, ), ), ((0, 2), ), ((1, 2), ))

  @pytest.mark.parametrize("block", [0, 1])
  def test_round_a_closed_core_once_in_its_chain_order(self, block):
    box = box_mod.layout_box(ring_layout(), (block, 0, 1), line="theta")
    assert box == CellBox(((0, 1), ), ((0, 1), ), ((0, 4), (0, 6)))

  def test_an_opposite_corner_and_a_line_are_refused(self, layout):
    with pytest.raises(ValueError, match="not both"):
      box_mod.layout_box(layout, (1, 0, 0), (1, 1, 1), line="psi")


class TestAroundAClosedCore:

  def test_the_way_holding_fewer_cells(self):
    # 0's last cell to 1's first: 2 cells across 0's upper face, not 10
    box = box_mod.layout_box(ring_layout(), (0, 0, 3), (1, 0, 0))
    assert box == CellBox(((0, 1), ), ((0, 1), ), ((3, 4), (0, 1)))

  def test_the_other_way(self):
    box = box_mod.layout_box(ring_layout(), (0, 0, 0), (1, 0, 5))
    assert box == CellBox(((1, 0), ), ((0, 1), ), ((5, 6), (0, 1)))

  def test_a_block_never_twice(self):
    # within block 0, never around the ring back into it
    box = box_mod.layout_box(ring_layout(), (0, 0, 0), (0, 0, 3))
    assert box == CellBox(((0, ), ), ((0, 1), ), ((0, 4), ))


class TestColumnDistances:

  @pytest.mark.parametrize("block, row, want", [
      (1, 0, (0.125, 0.375)),
      (0, 2, (-0.375, -0.125)),
      (1, 1, (-0.125, 0.125)),
  ])
  def test_radial_columns(self, block, row, want):
    # on a radial line the path is straight: (r - r_row) cos(d / 2), r a
    # centre's middle radius or a face's radius
    _, (t0, t1), (_, nt), _, _ = fx.BLOCKS[block]
    cells, faces = box_mod.column_distances(fx.nodes(block), row)
    assert cells.shape == (2, nt) and faces.shape == (3, nt)
    c = np.cos((t1 - t0) / nt / 2)
    np.testing.assert_allclose(cells,
                               np.outer(want, np.ones(nt)) * c,
                               rtol=1e-14,
                               atol=1e-15)
    # the faces 0.25 apart, the first half a cell under the first centre
    face_r = want[0] - 0.125 + np.array([0.0, 0.25, 0.5])
    np.testing.assert_allclose(faces,
                               np.outer(face_r, np.ones(nt)) * c,
                               rtol=1e-14,
                               atol=1e-15)

  def test_separatrix_rows(self, layout):
    assert [box_mod.separatrix_row(layout, b) for b in range(3)] == [2, 0, 0]


class TestBoxProfiles:

  def test_a_line_across_the_separatrix(self, run):
    got = box_mod.box_profiles(["M0"],
                               fx.NAME, (0, 0, 2),
                               species=["elc"],
                               opposite=(1, 1, 2),
                               path=run)
    assert got.box == CellBox(((0, ), (1, )), ((0, 2), (0, 2)), ((2, 3), ))
    np.testing.assert_array_equal(got.frames, [0, 1, 2])
    np.testing.assert_array_equal(got.time, fx.FRAME_TIMES)
    c = np.cos(np.pi / 8)
    np.testing.assert_allclose(got.distance,
                               np.array([-0.375, -0.125, 0.125, 0.375]) * c,
                               rtol=1e-14,
                               atol=1e-15)
    np.testing.assert_allclose(
        got.distance_edges,
        np.array([[-0.5, -0.25], [-0.25, 0.0], [0.0, 0.25], [0.25, 0.5]]) * c,
        rtol=1e-14,
        atol=1e-15)
    # one theta cell (width pi / 4); the rows' middle radii average 1
    s = np.sin(np.pi / 8)
    np.testing.assert_allclose(got.length, [s], rtol=1e-14)
    np.testing.assert_allclose(got.length_edges, [[0.0, 2 * s]],
                               rtol=1e-14,
                               atol=1e-15)
    x = np.concatenate([x_centres(0), x_centres(1)])
    vol = (1 + x) * np.array([sizes(0)] * 2 + [sizes(1)] * 2)
    for k in range(3):
      line = np.concatenate([density(0, k), density(1, k)])
      # one theta cell: the rows are the line's own cell averages and faces
      np.testing.assert_allclose(got.along_psi[k], line, rtol=1e-15, atol=0)
      edges = np.concatenate([density_edges(0, k), density_edges(1, k)])
      np.testing.assert_allclose(got.psi_edges[k], edges, rtol=1e-14, atol=0)
      # the jump at the separatrix: the core's outer edge to the SOL's inner
      assert got.psi_edges[k, 2, 0] - got.psi_edges[k, 1,
                                                    1] == pytest.approx(1.25)
      mean = np.sum(line * vol) / np.sum(vol)
      np.testing.assert_allclose(got.along_theta[k], [mean], rtol=1e-14, atol=0)
      # no y term: its theta faces' means are its cells' averages
      np.testing.assert_allclose(got.theta_edges[k], [[mean, mean]],
                                 rtol=1e-14,
                                 atol=0)

  def test_a_box_into_the_leg_weighs_each_cell_by_its_volume(self, run):
    # J = 1 + x + y / 4 in blocks 1 and 2: the volumes differ along theta
    jac = (1.0, 1.0, 0.25, 0.0)
    for b in (1, 2):
      fx._field(
          Path(run) / f"{fx.NAME}_b{b}-geo_int_jacobgeo.gkyl", b,
          fx.bilinear_coefficients(b, jac))
    got = box_mod.box_profiles(["M0"],
                               fx.NAME, (1, 0, 2),
                               "1",
                               species=["elc"],
                               opposite=(2, 1, 1),
                               path=run)
    assert got.box == CellBox(((1, 2), ), ((0, 2), ), ((2, 4), (0, 2)))
    # the cells (rows x theta cells), block 1's theta cells 2, 3 then block 2's
    x = x_centres(1)[:, None]  # (both blocks' rows have the same x)
    y = np.concatenate([y_centres(1)[2:], y_centres(2)])[None]
    q = np.concatenate([
        np.repeat(density(1, 1)[:, None], 2, 1),
        np.repeat(density(2, 1)[:, None], 2, 1)
    ],
                       axis=1)
    vol = (1 + x + y / 4) * np.array([sizes(1)] * 2 + [sizes(2)] * 2)[None]
    np.testing.assert_allclose(got.along_psi[0],
                               np.sum(q * vol, 1) / np.sum(vol, 1),
                               rtol=1e-14,
                               atol=0)
    np.testing.assert_allclose(got.along_theta[0],
                               np.sum(q * vol, 0) / np.sum(vol, 0),
                               rtol=1e-14,
                               atol=0)
    psi = np.concatenate([
        np.repeat(density_edges(1, 1)[:, None], 2, 1),
        np.repeat(density_edges(2, 1)[:, None], 2, 1)
    ],
                         axis=1)  # (rows, theta cells, inner / outer)
    np.testing.assert_allclose(got.psi_edges[0],
                               np.sum(psi * vol[..., None], 1) /
                               np.sum(vol, 1)[:, None],
                               rtol=1e-14,
                               atol=0)
    np.testing.assert_allclose(got.theta_edges[0],
                               np.repeat(got.along_theta[0][:, None], 2, 1),
                               rtol=1e-14,
                               atol=0)
    # each cell 2 rbar sin(d / 2) along its row, d = pi / 4 in block 1 and
    # pi / 8 in block 2; the two rows' middle radii average 1.25
    s1, s2 = 1.25 * np.sin(np.pi / 8), 1.25 * np.sin(np.pi / 16)
    faces = np.array([0, 2 * s1, 4 * s1, 4 * s1 + 2 * s2, 4 * s1 + 4 * s2])
    np.testing.assert_allclose(got.length_edges,
                               np.stack([faces[:-1], faces[1:]], -1),
                               rtol=1e-13,
                               atol=1e-15)
    np.testing.assert_allclose(got.length,
                               0.5 * (faces[:-1] + faces[1:]),
                               rtol=1e-13,
                               atol=1e-15)
    # SOL rows: their distance from the separatrix (row 0) on each block's
    # radial lines, the mean over the two blocks' angular widths
    c = 0.5 * (np.cos(np.pi / 8) + np.cos(np.pi / 16))
    np.testing.assert_allclose(got.distance, [0.125 * c, 0.375 * c],
                               rtol=1e-14,
                               atol=0)

  def test_cells_without_a_finite_value_are_left_out(self, layout):
    box = box_mod.layout_box(layout, (1, 0, 0), (1, 1, 1))
    v = np.arange(8.0).reshape(1, 2, 4)
    v[0, 0, 1] = np.nan
    v[0, 1, :] = np.nan
    faces = np.repeat(np.repeat(v[..., None, None], 2, -2), 2, -1)
    cells = CellValues(fx.NAME,
                       layout.path, ("M0", ), ("elc", ), (1, ),
                       np.array([0]),
                       np.array([0.0]), (v, ),
                       faces=(faces, ))
    got = box_mod.layout_box_profiles(layout, box, cells)
    # row 0: only cell (0, 0) is finite; row 1: none; theta cell 1: none
    np.testing.assert_allclose(got.along_psi[0], [0.0, np.nan])
    np.testing.assert_allclose(got.along_theta[0], [0.0, np.nan])
    np.testing.assert_allclose(got.psi_edges[0], [[0.0, 0.0], [np.nan] * 2])
    np.testing.assert_allclose(got.theta_edges[0], [[0.0, 0.0], [np.nan] * 2])

  def test_cells_without_face_means_are_refused(self, layout):
    box = box_mod.layout_box(layout, (1, 0, 0))
    cells = CellValues(fx.NAME, layout.path, ("M0", ), ("elc", ), (1, ),
                       np.array([0]), np.array([0.0]), (np.zeros((1, 2, 4)), ))
    with pytest.raises(ValueError, match="hold no face means"):
      box_mod.layout_box_profiles(layout, box, cells)

  def test_one_cell_is_its_average(self, run):
    got = box_mod.box_profiles(["M0"],
                               fx.NAME, (2, 1, 0),
                               "0",
                               species=["elc"],
                               path=run)
    want = density(2, 0)[1]
    np.testing.assert_allclose(got.along_psi, [[want]], rtol=1e-15, atol=0)
    np.testing.assert_allclose(got.along_theta, [[want]], rtol=1e-15, atol=0)
    np.testing.assert_allclose(got.psi_edges, [density_edges(2, 0)[1:]],
                               rtol=1e-15,
                               atol=0)
    text = str(got)
    assert "box of 1 x 1 cells" in text and "outer edge" in text


class TestRecords:

  @pytest.mark.parametrize("kw, match", [
      (dict(blocks=((1, ), ), rows=((0, 2),
                                    (0, 1)), cols=((0, 1), )), "one band"),
      (dict(blocks=((1, 1), ), rows=((0, 2), ),
            cols=((0, 1), (1, 2))), "appears twice"),
      (dict(blocks=((1, ), ), rows=((2, 2), ), cols=((0, 1), )), "start < "),
  ])
  def test_invalid_boxes_are_refused(self, kw, match):
    with pytest.raises(ValueError, match=match):
      CellBox(**kw)

  def test_profiles_must_match_the_box(self):
    box = CellBox(((1, ), ), ((0, 2), ), ((0, 3), ))
    kw = dict(name="n",
              path=".",
              quantity=("M0", ),
              species=None,
              box=box,
              frames=np.array([0]),
              time=np.array([0.0]),
              distance=np.zeros(2),
              distance_edges=np.zeros((2, 2)),
              length=np.zeros(3),
              length_edges=np.zeros((3, 2)),
              along_psi=np.zeros((1, 2)),
              along_theta=np.zeros((1, 3)),
              psi_edges=np.zeros((1, 2, 2)),
              theta_edges=np.zeros((1, 3, 2)))
    got = box_mod.BoxProfiles(**kw)
    assert not got.along_psi.flags.writeable
    with pytest.raises(ValueError, match="along_theta must be"):
      box_mod.BoxProfiles(**dict(kw, along_theta=np.zeros((1, 2))))
    with pytest.raises(ValueError, match="psi_edges must be"):
      box_mod.BoxProfiles(**dict(kw, psi_edges=np.zeros((1, 2))))
