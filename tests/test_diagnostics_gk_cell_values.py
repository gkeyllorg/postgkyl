"""Tests for ``postgkyl.diagnostics.gk.cell_values``.

On the synthetic three-block run of ``gk_tokamak_fixture`` (with its plate
files), whose fields are bilinear ``a + b x + c y + e x y`` in each block's
logical coordinates: a cell's average is the polynomial at the cell centre,
exactly. The density has no y term, the heat flux on the leg a y term whose
value differs between the leg's two theta cells. A face's mean of ``a + b x
+ c y + e x y`` is the polynomial at the face's coordinate and the cell's
centre in the other direction, exactly.

Run: PYTHONPATH=src pytest tests/test_diagnostics_gk_cell_values.py -v
"""

from __future__ import annotations

import dataclasses
import importlib
from pathlib import Path

import numpy as np
import pytest

import gk_tokamak_fixture as fx
from postgkyl.diagnostics.gk.multib_layout import multib_layout

# The package exports the function under the module's name.
cv = importlib.import_module("postgkyl.diagnostics.gk.cell_values")


@pytest.fixture
def run(tmp_path):
  return str(fx.write_plate_files(fx.write_run(tmp_path / "run")))


def centres(block: int) -> tuple[np.ndarray, np.ndarray]:
  """The block's cell centres ``(nr, 1)`` in x and ``(1, nt)`` in y."""
  xe, ye = fx.cell_edges(block)
  return (0.5 * (xe[1:] + xe[:-1]))[:, None], (0.5 * (ye[1:] + ye[:-1]))[None]


def density_cells(block: int, frame: int) -> np.ndarray:
  """The density's cell averages ``(nr, nt)``: ``a + b x`` at the centres."""
  a, b, c, e = fx.density(block, frame)
  assert c == e == 0.0
  x, y = centres(block)
  return np.broadcast_to(a + b * x, (len(x), y.shape[1]))


class TestCellValues:

  def test_every_block_and_frame_summed_over_species(self, run):
    got = cv.cell_values(["M0"], fx.NAME, species=["elc", "ion"], path=run)
    assert (got.name, got.quantity, got.species) == (fx.NAME, ("M0", ), ("elc",
                                                                         "ion"))
    assert got.blocks == (0, 1, 2)
    np.testing.assert_array_equal(got.frames, [0, 1, 2])
    np.testing.assert_array_equal(got.time, fx.FRAME_TIMES)
    for b in got.blocks:
      want = np.stack([2 * density_cells(b, k) for k in range(3)])
      assert got.block(b).shape == want.shape
      np.testing.assert_allclose(got.block(b), want, rtol=1e-14, atol=0)
    # Block 2 at frame 2 holds a negative density: kept as it is.
    assert got.block(2)[2, 0, 0] < 0

  def test_quantities_and_species_sum_in_each_cell(self, run):
    got = cv.cell_values(["qpar", "qperp"],
                         fx.NAME,
                         "0,2",
                         species=["elc", "ion"],
                         path=run,
                         blocks=[fx.LEG])
    assert got.blocks == (fx.LEG, )
    np.testing.assert_array_equal(got.frames, [0, 2])
    x, y = centres(fx.LEG)
    for i, k in enumerate((0, 2)):
      h0, h1 = fx.HEAT_FLUX[k]
      want = h0 + h1 * x + fx.HEAT_FLUX_Y * (y - fx.Y_PLATE)
      np.testing.assert_allclose(got.block(fx.LEG)[i], want, rtol=1e-14, atol=0)

  def test_species_independent_quantity(self, run):
    got = cv.cell_values(["field"], fx.NAME, 1, path=run, blocks=[2, 0])
    assert got.blocks == (2, 0) and got.species is None
    np.testing.assert_array_equal(got.frames, [1])
    for v in got.values:
      np.testing.assert_array_equal(v, 0.0)

  def test_one_component_of_a_vector(self, run):
    """E x B with b = (0, 1, 0), J B = 2 and phi = (k + 1)(1 + 2x + 3y +
    4xy) at frame k: v^x = b_y d_y phi / (J B) = (k + 1)(3 + 4x) / 2 and
    v^z = -b_y d_x phi / (J B) = -(k + 1)(2 + 4y) / 2, linear in each cell,
    so a cell's average is the value at its centre, exactly (roundoff)."""
    for b in range(len(fx.BLOCKS)):
      pre = Path(run) / f"{fx.NAME}_b{b}"

      def const(c, b=b):
        return fx.bilinear_coefficients(b, (c, 0.0, 0.0, 0.0))

      fx._field(Path(f"{pre}-geo_int_b_i.gkyl"), b,
                np.concatenate(
                    [const(0.0), const(1.0), const(0.0)], -1))
      fx._field(Path(f"{pre}-geo_int_bmag.gkyl"), b, const(2.0))
      fx._field(Path(f"{pre}-geo_int_jacobtot_inv.gkyl"), b, const(0.5))
      for k, t in enumerate(fx.FRAME_TIMES):
        fx._field(Path(f"{pre}-field_{k}.gkyl"),
                  b,
                  fx.bilinear_coefficients(b, (k + 1.0, 2.0 * (k + 1), 3.0 *
                                               (k + 1), 4.0 * (k + 1))),
                  time=t,
                  frame=k)
    want = {
        0: lambda k, x, y: (k + 1) * (3 + 4 * x) / 2 + 0 * y,
        2: lambda k, x, y: -(k + 1) * (2 + 4 * y) / 2 + 0 * x
    }
    for direction, at in want.items():
      got = cv.cell_values(["ExB_vel"],
                           fx.NAME,
                           direction=direction,
                           rep="contra",
                           path=run)
      assert (got.direction, got.rep) == (direction, "contra")
      assert f"component {direction} (contra)" in str(got)
      np.testing.assert_array_equal(got.frames, [0, 1, 2])
      np.testing.assert_array_equal(got.time, fx.FRAME_TIMES)
      for b in got.blocks:
        x, y = centres(b)
        np.testing.assert_allclose(got.block(b),
                                   np.stack([at(k, x, y) for k in range(3)]),
                                   rtol=1e-13,
                                   atol=1e-13)
    with pytest.raises(ValueError, match="direction="):
      cv.cell_values(["ExB_vel"], fx.NAME, path=run)

  def test_blocks_holding_different_frames_are_refused(self, run):
    for s in ("elc", "ion"):
      (Path(run) / f"{fx.NAME}_b1-{s}_M0_2.gkyl").unlink()
    with pytest.raises(ValueError, match="blocks 0 and 1 hold different"):
      cv.cell_values(["M0"], fx.NAME, species=["elc", "ion"], path=run)
    got = cv.cell_values(["M0"],
                         fx.NAME,
                         species=["elc", "ion"],
                         path=run,
                         blocks=[1])
    np.testing.assert_array_equal(got.frames, [0, 1])

  @pytest.mark.parametrize("blocks,match", [([3], "not \\[3\\]"),
                                            ([-1], "not \\[-1\\]"),
                                            ([], "at least one block")])
  def test_unknown_blocks_are_refused(self, run, blocks, match):
    with pytest.raises(ValueError, match=match):
      cv.cell_values(["field"], fx.NAME, path=run, blocks=blocks)

  def test_bare_strings_are_refused_before_reading(self):
    with pytest.raises(TypeError, match=r"\['M0'\]"):
      cv.cell_values("M0", "no-such-run")
    with pytest.raises(ValueError, match="at least one name"):
      cv.cell_values([], "no-such-run")


class TestFaces:
  POLY = (1.0, 2.0, 3.0, 4.0)  # a + b x + c y + e x y in block 1, every frame

  @staticmethod
  def poly(x, y):
    a, b, c, e = TestFaces.POLY
    return a + b * x + c * y + e * x * y

  def write(self, run):
    for k, t in enumerate(fx.FRAME_TIMES):
      fx._field(Path(run) / f"{fx.NAME}_b1-elc_M0_{k}.gkyl",
                1,
                fx.bilinear_coefficients(1, self.POLY),
                time=t,
                frame=k,
                mass=fx.MASS["elc"],
                charge=fx.CHARGE["elc"])

  def test_the_four_faces_of_every_cell(self, run):
    self.write(run)
    layout = multib_layout(fx.NAME, path=run)
    got = cv.layout_cell_values(layout, ["M0"],
                                species=["elc"],
                                blocks=[1],
                                faces=True)
    xe, ye = fx.cell_edges(1)
    x, y = centres(1)
    want = np.empty(x.shape[:1] + y.shape[1:] + (2, 2))
    want[..., 0, 0], want[..., 0, 1] = self.poly(xe[:-1, None],
                                                 y), self.poly(xe[1:, None], y)
    want[..., 1,
         0], want[..., 1,
                  1] = self.poly(x, ye[None, :-1]), self.poly(x, ye[None, 1:])
    assert got.block_faces(1).shape == (3, ) + want.shape
    for k in range(3):
      np.testing.assert_allclose(got.block_faces(1)[k],
                                 want,
                                 rtol=1e-14,
                                 atol=1e-14)
    # the cell's mean is the mean of either pair of opposite faces' (p = 1)
    np.testing.assert_allclose(got.block_faces(1).mean(axis=-1),
                               np.repeat(got.block(1)[..., None], 2, -1),
                               rtol=1e-14)

  def test_reversed_rows_swap_the_psi_faces(self, run):
    layout = multib_layout(fx.NAME, path=run)
    flipped = dataclasses.replace(layout, reversed=(False, True, False))
    coeffs = fx.bilinear_coefficients(1, self.POLY)
    kept = cv._face_means(layout, 1, coeffs, "serendipity", 1)
    got = cv._face_means(flipped, 1, coeffs, "serendipity", 1)
    np.testing.assert_array_equal(got[..., 0, :], kept[::-1, :, 0, ::-1])
    np.testing.assert_array_equal(got[..., 1, :], kept[::-1, :, 1, :])

  def test_only_when_asked(self, run):
    got = cv.cell_values(["M0"], fx.NAME, species=["elc"], path=run)
    assert got.faces is None
    with pytest.raises(ValueError, match="hold no face means"):
      got.block_faces(0)


class TestRecord:

  @staticmethod
  def record(**kw):
    fields = dict(name="run",
                  path=".",
                  quantity=("M0", ),
                  species=("elc", ),
                  blocks=(0, 3),
                  frames=np.array([4, 6]),
                  time=np.array([1.0, 2.0]),
                  values=(np.zeros((2, 2, 3)), np.ones((2, 1, 2))))
    return cv.CellValues(**{**fields, **kw})

  def test_read_only_copies_and_block_lookup(self):
    values = (np.zeros((2, 2, 3)), np.ones((2, 1, 2)))
    r = self.record(values=values)
    values[0][0, 0, 0] = 5.0
    assert r.block(0)[0, 0, 0] == 0.0
    np.testing.assert_array_equal(r.block(3), 1.0)
    for a in (r.frames, r.time, r.block(0)):
      with pytest.raises(ValueError):
        a[0] = 0
    with pytest.raises(ValueError, match="not 1"):
      r.block(1)
    assert "2 frames (4 to 6)" in str(r) and "2x3" in str(r)

  @pytest.mark.parametrize("kw", [
      dict(values=(np.zeros((2, 2, 3)), )),
      dict(values=(np.zeros((2, 2, 3)), np.ones((3, 1, 2)))),
      dict(values=(np.zeros((2, 2)), np.ones((2, 1, 2)))),
  ])
  def test_values_must_be_one_frames_rows_cells_array_per_block(self, kw):
    with pytest.raises(ValueError, match="one \\(frames = 2"):
      self.record(**kw)

  def test_faces_must_sit_beside_the_values(self):
    faces = (np.zeros((2, 2, 3, 2, 2)), np.zeros((2, 1, 2, 2, 2)))
    r = self.record(faces=faces)
    assert r.block_faces(3).shape == (2, 1, 2, 2, 2)
    with pytest.raises(ValueError):
      r.block_faces(3)[0, 0, 0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="faces must hold"):
      self.record(faces=faces[:1])
    with pytest.raises(ValueError, match="faces must hold"):
      self.record(faces=(faces[0], np.zeros((2, 1, 2, 2))))

  @pytest.mark.parametrize("kw", [
      dict(time=np.array([1.0])),
      dict(frames=np.array([], int),
           time=np.array([]),
           values=(np.zeros((0, 2, 3)), np.ones((0, 1, 2)))),
  ])
  def test_frames_and_time_one_per_frame(self, kw):
    with pytest.raises(ValueError, match="one value per frame"):
      self.record(**kw)
