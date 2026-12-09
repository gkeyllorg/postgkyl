"""Analytic tests for ``postgkyl.diagnostics.gk.sheath``.

The sheath terms against drifting Maxwellian moments with known
n, u and T, the floating drop against the zero-current flux balance it
solves, and the Mach number against a flow set to a known multiple of c_s.
:func:`sheath.sheath_entrance` is checked over frames on the synthetic run of
``gk_tokamak_fixture``, whose plate moments are those of drifting Maxwellians.

Run: PYTHONPATH=src pytest tests/test_diagnostics_gk_sheath.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

import gk_tokamak_fixture as fx
from postgkyl import gpython
from postgkyl.diagnostics.gk import sheath

needs_gkeyll = pytest.mark.skipif(
    not gpython.available(), reason="no compiled Gkeyll (libg0core.so) found")

ME, MI, E = 9.10938215e-31, 3.34358348e-27, 1.602176487e-19  # electron, D


def maxwellian_moments(n, u, temp, mass):
  """Gyrokinetic M0, M1, M2 of a drifting Maxwellian: M2 = int (v_par^2 +
  2 mu B / m) f = n u^2 + n T / m (parallel) + 2 n T / m (perpendicular)."""
  n, u, temp = (np.asarray(v, float) for v in (n, u, temp))
  return n, n * u, n * u**2 + 3 * n * temp / mass


class TestTemperature:

  def test_recovers_a_drifting_maxwellian(self):
    n, u, temp = [1e19, 3e18], [2e4, -5e4], [40 * E, 250 * E]
    np.testing.assert_allclose(sheath.temperature(
        *maxwellian_moments(n, u, temp, MI), MI),
                               temp,
                               rtol=1e-14)


class TestSheathTerms:

  def setup_method(self):
    self.te = np.array([5.0, 20.0, 80.0]) * E
    self.ti = np.array([5.0, 40.0, 30.0]) * E
    self.n = np.array([2e18, 1e19, 4e19])
    self.cs = np.sqrt((self.te + self.ti) / MI)

  def terms(self, vcut_sq, mach, toward):
    elc = maxwellian_moments(self.n, 0.0, self.te, ME)
    ion = maxwellian_moments(self.n, toward * mach * self.cs, self.ti, MI)
    return sheath.sheath_terms(vcut_sq,
                               elc,
                               ion,
                               elc_mass=ME,
                               ion_mass=MI,
                               elementary_charge=E,
                               toward=toward)

  @pytest.mark.parametrize("toward", [-1, 1])
  def test_known_drop_mach_and_temperatures(self, toward):
    drop = np.array([1.0, 2.5, 3.2])
    vcut_sq = 2 * drop * self.te / ME  # m_e v_cut^2 / 2 = drop T_e
    mach = np.array([0.9, 1.0, 1.3])
    got_drop, _, got_mach, te, ti = self.terms(vcut_sq, mach, toward)
    np.testing.assert_allclose(got_drop, drop, rtol=1e-14)
    np.testing.assert_allclose(got_mach, mach, rtol=1e-12)
    np.testing.assert_allclose(te, [5.0, 20.0, 80.0], rtol=1e-12)
    np.testing.assert_allclose(ti, [5.0, 40.0, 30.0], rtol=1e-12)

  def test_floating_drop_balances_the_currents(self):
    # Zero current at the wall: the electron flux n v_e / 4 exp(-e dphi / T_e)
    # (v_e = sqrt(8 T_e / (pi m_e)), the mean speed) equals the ion's Bohm
    # flux n c_s.
    _, floating, _, _, _ = self.terms(np.zeros(3), np.ones(3), 1)
    v_e = np.sqrt(8 * self.te / (np.pi * ME))
    np.testing.assert_allclose(self.n * v_e / 4 * np.exp(-floating),
                               self.n * self.cs,
                               rtol=1e-13)
    # Deuterium, T_i = T_e: the familiar ~2.8.
    assert floating[0] == pytest.approx(2.84, abs=0.01)

  def test_empty_rows_are_not_finite_and_silent(self):
    elc = maxwellian_moments(self.n, 0.0, self.te, ME)
    ion = maxwellian_moments(self.n, 0.0, self.ti, MI)
    elc = tuple(np.where([True, False, True], v, 0.0) for v in elc)
    with np.errstate(all="raise"):
      drop, floating, mach, te, _ = sheath.sheath_terms(np.ones(3),
                                                        elc,
                                                        ion,
                                                        elc_mass=ME,
                                                        ion_mass=MI,
                                                        elementary_charge=E,
                                                        toward=1)
    np.testing.assert_array_equal(np.isfinite(drop), [True, False, True])
    assert not np.isfinite(te[1])


def floating(te, ti, elc_mass, ion_mass):
  """The drop at which the electrons' flux n v_e / 4 exp(-drop), v_e =
  sqrt(8 T_e / (pi m_e)), equals the ions' Bohm flux n c_s."""
  v_e = np.sqrt(8 * te / (np.pi * elc_mass))
  return np.log(v_e / (4 * np.sqrt((te + ti) / ion_mass)))


@pytest.fixture
def run(tmp_path):
  return str(fx.write_plate_files(fx.write_run(tmp_path / "run")))


@needs_gkeyll
class TestSheathEntrance:
  """The fixture run writes its sheath files at frames 0 and 2 only."""

  def test_sheath_frames(self, run):
    assert sheath.sheath_frames(fx.NAME, path=run) == fx.SHEATH_FRAMES

  def test_every_sheath_frame(self, run):
    got = sheath.sheath_entrance(fx.NAME, ":", path=run)
    np.testing.assert_array_equal(got.frames, fx.SHEATH_FRAMES)
    np.testing.assert_array_equal(got.time, np.array(fx.FRAME_TIMES)[[0, 2]])
    (p, ) = got.targets
    assert (p.target, p.block, p.psi_n) == ("lower inner target", fx.LEG, None)
    np.testing.assert_array_equal(p.rows, [0, 1])
    for i, k in enumerate(fx.SHEATH_FRAMES):
      ones = np.ones(2)
      np.testing.assert_allclose(p.drop[i], fx.DROP[k], rtol=1e-13, atol=0)
      np.testing.assert_allclose(p.te[i], fx.TE_EV[k] * ones, rtol=1e-13)
      np.testing.assert_allclose(p.ti[i], fx.TI_EV[k] * ones, rtol=1e-13)
      np.testing.assert_allclose(p.mach[i], fx.MACH[k] * ones, rtol=1e-13)
      te, ti = (fx.temperature(s, k) for s in ("elc", "ion"))
      np.testing.assert_allclose(
          p.floating[i],
          floating(te, ti, fx.MASS["elc"], fx.MASS["ion"]) * ones,
          rtol=1e-13)
    assert "2 frames (0 to 2)" in str(got)

  @pytest.mark.parametrize("frame,want", [("0,1,2", [0, 2]), ("1:3", [2]),
                                          ([0], [0])])
  def test_frames_without_sheath_files_are_skipped(self, run, frame, want):
    got = sheath.sheath_entrance(fx.NAME, frame, path=run)
    np.testing.assert_array_equal(got.frames, want)
    np.testing.assert_allclose(got.targets[0].drop, [fx.DROP[k] for k in want],
                               rtol=1e-13)

  def test_a_frame_without_them_is_refused(self, run):
    with pytest.raises(ValueError, match="no 'elc' sheath files at frame 1"):
      sheath.sheath_entrance(fx.NAME, 1, path=run)


class TestRecords:

  def test_profile_values_share_frames_by_rows(self):
    good = np.ones((2, 3))
    with pytest.raises(ValueError, match=r"\(frames, 3 rows\)"):
      sheath.SheathProfile("t", 0, np.arange(3), None, good, good, good, good,
                           np.ones((2, 2)))
    with pytest.raises(ValueError, match=r"\(frames, 3 rows\)"):
      sheath.SheathProfile("t", 0, np.arange(3), np.ones(2), good, good, good,
                           good, good)

  def test_entrance_covers_its_frames(self):
    p = sheath.SheathProfile("t", 0, np.arange(3), None,
                             *(np.ones((2, 3)), ) * 5)
    with pytest.raises(ValueError, match="cover the 3 frames"):
      sheath.SheathEntrance("run", ".", np.arange(3), np.zeros(3), "elc", "ion",
                            (p, ))
