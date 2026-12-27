"""Tests for postgkyl.diagnostics.discovery -- the equation-blind
output-stem/frame discovery shared by every equation loader.

No dedicated ``find_output_stems``/``.outputs()`` tests exist in
``tests_bak`` (``tests_bak/test_loader.py`` tests the ``pg.load``
callable/namespace instead -- see ``test_diagnostics_gk_load.py``'s
``TestResolveFrames`` for the pieces of that file that do belong to this
layer), so this is a fresh corpus targeting ``find_output_stems`` and the new
``available_frames`` helper directly.
"""

from __future__ import annotations

from postgkyl.diagnostics import discovery


def _touch(tmp_path, *names):
  for name in names:
    (tmp_path / name).touch()


class TestFindOutputStems:

  def test_single_extension_single_stem(self, tmp_path):
    _touch(tmp_path, "elc_M0_0.gkyl", "elc_M0_1.gkyl", "elc_M0_2.gkyl")
    out = discovery.find_output_stems("gkyl", str(tmp_path))
    assert out == {"gkyl": ["elc_M0"]}

  def test_multiple_stems_sorted(self, tmp_path):
    _touch(tmp_path, "ion_M0_0.gkyl", "elc_M0_0.gkyl", "field_0.gkyl")
    out = discovery.find_output_stems("gkyl", str(tmp_path))
    assert out["gkyl"] == ["elc_M0", "field", "ion_M0"]

  def test_multiple_extensions(self, tmp_path):
    _touch(tmp_path, "elc_M0_0.gkyl", "elc_M0_0.h5")
    out = discovery.find_output_stems("h5,gkyl", str(tmp_path))
    assert out == {"h5": ["elc_M0"], "gkyl": ["elc_M0"]}

  def test_strips_restart_suffix(self, tmp_path):
    _touch(tmp_path, "elc_M0_0_restart.gkyl")
    out = discovery.find_output_stems("gkyl", str(tmp_path))
    assert out["gkyl"] == ["elc_M0"]

  def test_no_frame_number_kept_as_is(self, tmp_path):
    _touch(tmp_path, "geo_int_jacobtot_inv.gkyl")
    out = discovery.find_output_stems("gkyl", str(tmp_path))
    assert out["gkyl"] == ["geo_int_jacobtot_inv"]

  def test_empty_directory(self, tmp_path):
    out = discovery.find_output_stems("gkyl", str(tmp_path))
    assert out == {"gkyl": []}

  def test_default_extensions_and_path(self, tmp_path, monkeypatch):
    _touch(tmp_path, "a_0.gkyl")
    monkeypatch.chdir(tmp_path)
    out = discovery.find_output_stems()
    assert out == {"gkyl": ["a"]}


class TestAvailableFrames:

  def test_discovers_all_frames(self, tmp_path):
    stem = str(tmp_path / "sim-ion_M0_")
    _touch(tmp_path, "sim-ion_M0_0.gkyl", "sim-ion_M0_1.gkyl",
           "sim-ion_M0_5.gkyl")
    assert discovery.available_frames(stem) == {0, 1, 5}

  def test_restricted_to_candidate_frames(self, tmp_path):
    stem = str(tmp_path / "sim-ion_M0_")
    _touch(tmp_path, "sim-ion_M0_0.gkyl", "sim-ion_M0_1.gkyl",
           "sim-ion_M0_5.gkyl")
    assert discovery.available_frames(stem, frames=[0, 5, 99]) == {0, 5}

  def test_no_matching_files(self, tmp_path):
    stem = str(tmp_path / "sim-ion_M0_")
    assert discovery.available_frames(stem) == set()

  def test_non_numeric_suffix_ignored(self, tmp_path):
    stem = str(tmp_path / "sim-ion_M0_")
    _touch(tmp_path, "sim-ion_M0_0.gkyl", "sim-ion_M0_restart.gkyl")
    assert discovery.available_frames(stem) == {0}


class TestAvailFiles:

  def test_contiguous_frames(self, tmp_path):
    _touch(tmp_path, "sim-ion_M0_0.gkyl", "sim-ion_M0_1.gkyl",
           "sim-ion_M0_2.gkyl", "sim-ion_M0_3.gkyl")
    out = discovery.avail_files(str(tmp_path))
    assert out == {
        "sim-ion_M0": discovery.DiagnosticFrames(frames=(0, 1, 2, 3))
    }

  def test_noncontiguous_frames(self, tmp_path):
    _touch(tmp_path, "sim-ion_M0_0.gkyl", "sim-ion_M0_1.gkyl",
           "sim-ion_M0_5.gkyl")
    out = discovery.avail_files(str(tmp_path))
    assert out["sim-ion_M0"].frames == (0, 1, 5)
    assert out["sim-ion_M0"].count == 3
    assert not out["sim-ion_M0"].frameless

  def test_frameless_diagnostic(self, tmp_path):
    _touch(tmp_path, "name-geo_int_B3.gkyl")
    out = discovery.avail_files(str(tmp_path))
    assert out == {
        "name-geo_int_B3": discovery.DiagnosticFrames(frames=(), frameless=True)
    }
    assert out["name-geo_int_B3"].count == 1

  def test_multiple_stems(self, tmp_path):
    _touch(tmp_path, "elc_M0_0.gkyl", "elc_M0_1.gkyl", "field_0.gkyl",
           "geo_int_jacobtot_inv.gkyl")
    out = discovery.avail_files(str(tmp_path))
    assert list(out) == ["elc_M0", "field", "geo_int_jacobtot_inv"]
    assert out["elc_M0"].frames == (0, 1)
    assert out["field"].frames == (0, )
    assert out["geo_int_jacobtot_inv"].frameless

  def test_empty_directory(self, tmp_path):
    assert discovery.avail_files(str(tmp_path)) == {}
    assert repr(discovery.avail_files(
        str(tmp_path))) == "(no .gkyl or .json diagnostics found)"

  def test_restart_only_stem_reports_zero_frames(self, tmp_path):
    _touch(tmp_path, "elc_M0_0_restart.gkyl")
    out = discovery.avail_files(str(tmp_path))
    assert out == {"elc_M0": discovery.DiagnosticFrames(frames=())}

  def test_default_path(self, tmp_path, monkeypatch):
    _touch(tmp_path, "a_0.gkyl")
    monkeypatch.chdir(tmp_path)
    out = discovery.avail_files()
    assert out == {"a": discovery.DiagnosticFrames(frames=(0, ))}

  def test_repr_contiguous_and_single_frame(self, tmp_path):
    _touch(tmp_path, "a_0.gkyl", "a_1.gkyl", "a_2.gkyl", "b_5.gkyl")
    text = repr(discovery.avail_files(str(tmp_path)))
    assert "a" in text and "0-2" in text
    assert "b" in text and "5" in text and "5-5" not in text

  def test_sim_name_filter(self, tmp_path):
    _touch(tmp_path, "sim1-elc_M0_0.gkyl", "sim2-elc_M0_0.gkyl")
    out = discovery.avail_files(str(tmp_path), sim_name="sim1")
    assert list(out) == ["sim1-elc_M0"]

  def test_substr_filter(self, tmp_path):
    _touch(tmp_path, "elc_M0_0.gkyl", "ion_M0_0.gkyl", "field_0.gkyl")
    out = discovery.avail_files(str(tmp_path), substr="M0")
    assert list(out) == ["elc_M0", "ion_M0"]

  def test_sim_name_and_substr_combined(self, tmp_path):
    _touch(tmp_path, "sim1-elc_M0_0.gkyl", "sim1-ion_M0_0.gkyl",
           "sim2-elc_M0_0.gkyl")
    out = discovery.avail_files(str(tmp_path), sim_name="sim1", substr="elc")
    assert list(out) == ["sim1-elc_M0"]


class TestAvailJsonFiles:

  def test_json_files_keep_extension_and_numeric_suffixes(self, tmp_path):
    _touch(tmp_path, "sim-geometry_xpoints.json", "sim-diagnostic_000.json",
           "sim-diagnostic_1.json", "sim-diagnostic_restart.json")
    out = discovery.avail_files(str(tmp_path))
    assert list(out) == [
        "sim-diagnostic_000.json", "sim-diagnostic_1.json",
        "sim-diagnostic_restart.json", "sim-geometry_xpoints.json"
    ]
    assert all(summary == discovery.DiagnosticFrames(frames=(), frameless=True)
               for summary in out.values())
    assert "sim-diagnostic_000.json  " in repr(out)
    assert "1 file" in repr(out)

  def test_mixed_formats_with_same_stem_remain_distinct(self, tmp_path):
    _touch(tmp_path, "sim-field_0.gkyl", "sim-field_1.gkyl", "sim-field.json")
    out = discovery.avail_files(str(tmp_path))
    assert out == {
        "sim-field": discovery.DiagnosticFrames(frames=(0, 1)),
        "sim-field.json": discovery.DiagnosticFrames(frames=(), frameless=True)
    }

  def test_filters_apply_to_json_and_gkyl(self, tmp_path):
    _touch(tmp_path, "sim-geometry_xpoints.json",
           "sim-b0_geometry_metrics_rank0.json", "sim-geometry_nodes.gkyl",
           "sim2-geometry_xpoints.json", "sim-stats.json")
    out = discovery.avail_files(str(tmp_path),
                                sim_name="sim",
                                substr="geometry")
    assert list(out) == [
        "sim-b0_geometry_metrics_rank0.json", "sim-geometry_nodes",
        "sim-geometry_xpoints.json"
    ]

  def test_directories_and_unrelated_extensions_are_ignored(self, tmp_path):
    (tmp_path / "sim-folder.json").mkdir()
    (tmp_path / "sim-folder.gkyl").mkdir()
    _touch(tmp_path, "sim-log.txt", "sim-equilibrium.geqdsk")
    assert discovery.avail_files(str(tmp_path)) == {}

  def test_cli_lists_json_without_parsing_payload(self, tmp_path):
    from click.testing import CliRunner
    from postgkyl.cli.app import cli

    (tmp_path / "sim-geometry_metrics_rank0.json").write_text("not valid JSON")
    result = CliRunner().invoke(cli, [
        "avail_files", "--path",
        str(tmp_path), "--sim_name", "sim", "--substr", "metrics"
    ])
    assert result.exit_code == 0, result.output
    assert "sim-geometry_metrics_rank0.json" in result.output
    assert "1 file" in result.output


class TestMultiblockPrefixes:

  def test_current_preferred_and_legacy_fallback(self, tmp_path):
    name = str(tmp_path / "sim")
    assert discovery.resolve_output_prefix(name, "*") == name + "-b*_"
    (tmp_path / "sim_b2-elc_0.gkyl").touch()
    assert discovery.resolve_output_prefix(name, "*") == name + "_b*-"
    (tmp_path / "sim-b2_elc_0.gkyl").touch()
    assert discovery.resolve_output_prefix(name, "*") == name + "-b*_"
    assert discovery.resolve_output_prefix(name, 2) == name + "-b2_"
    assert discovery.resolve_output_prefix(name) == name + "-"

  def test_name_glob_characters_are_literal(self, tmp_path):
    name = str(tmp_path / "sim[1]")
    (tmp_path / "sim1-b2_elc_0.gkyl").touch()
    (tmp_path / "sim[1]_b2-elc_0.gkyl").touch()
    assert discovery.resolve_output_prefix(name, "*") == name + "_b*-"

  def test_discovery_keeps_current_stems_and_frames(self, tmp_path):
    _touch(tmp_path, "sim-b2_elc_M0_0.gkyl", "sim-b2_elc_M0_3.gkyl",
           "sim-b10_geo_int_B3.gkyl")
    found = discovery.avail_files(str(tmp_path), sim_name="sim")
    assert found["sim-b2_elc_M0"].frames == (0, 3)
    assert found["sim-b10_geo_int_B3"].frameless
