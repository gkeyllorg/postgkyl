"""Integration tests for the uniformly generated chained CLI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from click.testing import CliRunner
import numpy as np
import pytest

import postgkyl as pg

from postgkyl.cli.app import (
    COMMAND_ALIASES,
    COMMANDS,
    COMMAND_SECTIONS,
    MODELS,
    cli,
)

ROOT = Path(__file__).parents[1]
DATA = ROOT / "tests" / "test_data"
FIELD = DATA / "rt_gk_tcv_iwl_adapt_source_1x2v_p1" / "rt_gk_tcv_iwl_adapt_source_1x2v_p1-ion_HamiltonianMoments_250.gkyl"
DISTF = DATA / "generated" / "distf_p2_0.gkyl"
ENERGY = DATA / "generated" / "energy_dynvec.gkyl"
FIELD_3D = DATA / "generated" / "3d_ms_p1.gkyl"


def _run(*args):
  return CliRunner().invoke(cli, [str(arg) for arg in args])


def _ok(*args):
  result = _run(*args)
  assert result.exit_code == 0, result.output
  return result


def test_every_registered_subcommand_is_generated():
  assert len(COMMANDS) == len(MODELS)
  assert {command.name
          for command in COMMANDS} == {model.name
                                       for model in MODELS}
  assert set(cli.commands) == {model.name for model in MODELS}


def test_help_groups_the_generated_inventory():
  result = _ok("--help")
  for section, names in COMMAND_SECTIONS.items():
    assert f"{section}:" in result.output
    assert names
  assert "mom_rotations_bparrotate" in result.output
  assert "local_poly" in result.output


def test_removed_manual_commands_and_legacy_spellings_are_rejected():
  for spelling in (
      "bparrotate",
      "euler",
      "tenmoment",
      "status",
      "dg_local_poly",
      "gk-load-quantity",
      "extractinput",
      "plotly-animate",
  ):
    assert _run(spelling).exit_code != 0


def test_aliases_only_add_spellings():
  assert dict(COMMAND_ALIASES) == {
      "pl": "plot",
      "ev": "evaluate",
      "avail_files": "discovery_avail_files",
  }
  assert cli.get_command(None, "pl") is cli.get_command(None, "plot")
  assert cli.get_command(None, "ev") is cli.get_command(None, "evaluate")
  assert cli.get_command(None, "avail_files") is cli.get_command(
      None, "discovery_avail_files")


@pytest.mark.skipif(not pg.gpython.available(), reason="requires native Gkeyll")
def test_evaluate_modal_sqrt_cli():
  result = _ok(DATA / "generated" / "fsimple.gkyl", "ev", "f0 sqrt", "pr")
  coefficients = np.fromstring(result.output.strip().strip("[]"), sep=" ")
  np.testing.assert_allclose(coefficients, [2 * np.sqrt(2), 0], atol=1e-14)
  assert "DG: serendipity p1 (modal)" in _ok(
      DATA / "generated" / "fsimple.gkyl", "ev", "f0 sqrt", "info").output


def test_print_values_preserves_precision_and_pipeline():
  options = np.get_printoptions()
  expected = np.array2string(pg.load(ENERGY).values.squeeze(), precision=16)
  result = _ok(ENERGY, "print", "info")
  assert result.output == expected + "\n" + _ok(ENERGY, "info").output
  assert np.get_printoptions() == options
  assert "print" in COMMAND_SECTIONS["Utility"]


@pytest.mark.parametrize("flag", ["--grid", "-g", "--grid=True"])
def test_print_grid_axes(flag):
  data = pg.load(DISTF)
  expected = "".join(
      np.array2string(axis, precision=16) + "\n" for axis in data.grid)
  assert _ok(DISTF, "print", flag).output == expected


@pytest.mark.parametrize("tag_option", ["-t", "--tag"])
def test_boolean_normalization_respects_later_commands(tag_option):
  field = DATA / "generated" / "1d_ms_p1.gkyl"
  result = _ok(field, "interpolate", "plot", "--no_show", "load", "--file_name",
               field, tag_option, "other", "info")
  assert "other" in result.output


def test_boolean_spelling_inside_a_string_option_is_not_normalized():
  result = _ok(ENERGY, "--tag", "--grid", "print")
  assert result.output == _ok(ENERGY, "print").output


def test_print_tag_selection_and_explicit_false():
  result = _ok(ENERGY, "--tag", "energy", DISTF, "--tag", "distribution",
               "print", "--use", "energy", "--grid", "False")
  assert result.output == _ok(ENERGY, "print").output
  assert _ok(ENERGY, "print", "--use", "missing").output == ""
  assert _ok(ENERGY, ENERGY, "print").output == 2 * _ok(ENERGY, "print").output


def test_print_modal_coefficients_and_interpolated_values():
  for pipeline in ((), ("interpolate", )):
    data = pg.load(DISTF)
    if pipeline:
      data = data.interpolate()
    expected = np.array2string(data.values.squeeze(), precision=16) + "\n"
    assert _ok(DISTF, *pipeline, "print").output == expected


def test_bare_filename_is_a_spelling_for_canonical_load():
  bare = _ok(FIELD, "info")
  explicit = _ok("load", "--file_name", FIELD, "info")
  assert bare.output == explicit.output


def test_fluent_chain_uses_api_command_and_option_names():
  result = _ok(FIELD, "interpolate", "select", "--z0", "0", "--comp", "0",
               "info")
  assert "Number of components: 1" in result.output


@pytest.mark.parametrize("to, num_quad", [("modal", None), ("nodal", None),
                                          ("quad", None), ("quad", 4)])
@pytest.mark.parametrize("option", ["--to", "-t"])
def test_represent_matches_fluent_api(to, num_quad, option):
  data = pg.load(DISTF).represent(to=to, num_quad=num_quad)
  options = [] if num_quad is None else ["--num_quad", num_quad]
  result = _ok(DISTF, "represent", option, to, *options, "print")
  assert result.output == np.array2string(data.values.squeeze(),
                                          precision=16) + "\n"
  model = next(model for model in MODELS if model.name == "represent")
  assert model.callable is pg.GData.represent


def test_select_prioritizes_the_first_option_for_each_initial():
  select = next(command for command in COMMANDS if command.name == "select")
  options = {option.name: option.opts for option in select.params}
  assert options == {
      "comp": ["--comp", "-c"],
      "field": ["--field", "-f"],
      "z0": ["--z0", "-z"],
      "z1": ["--z1"],
      "z2": ["--z2"],
      "z3": ["--z3"],
      "z4": ["--z4"],
      "z5": ["--z5"],
      "inplace": ["--inplace", "-i"],
      "tag": ["--tag", "-t"],
      "label": ["--label", "-l"],
  }
  result = _ok(FIELD, "interpolate", "select", "-c", "0", "-z", "0", "-t",
               "chosen", "info")
  assert result.output.startswith(f"{FIELD.name} (chosen#0)")


def test_api_underscores_are_the_only_cli_spellings():
  assert _run(DISTF, "local-poly").exit_code != 0
  assert _run("load", "--file-name", FIELD, "info").exit_code != 0
  _ok(DISTF, "local_poly", "--npoints", "3", "info")


def test_boolean_options_accept_an_optional_explicit_value():
  _ok(DISTF, "interpolate", "fft", "--psd", "info")
  _ok(DISTF, "interpolate", "fft", "--psd", "True", "info")
  _ok(DISTF, "interpolate", "fft", "--psd", "False", "info")


def test_declared_cli_arguments_are_positional():
  _ok(ENERGY, "ev", "f0 2 *", "info")
  assert _run(ENERGY, "evaluate", "--chain", "f 2 *").exit_code != 0

  _ok(FIELD_3D, "integrate", "2", "info")
  assert _run(FIELD_3D, "integrate", "--axis", "2").exit_code != 0
  assert _run(FIELD_3D, "integrate_axis", "2").exit_code != 0


def test_map_accepts_a_positional_mapping_filename():
  field = DATA / "generated" / "2d_ms_p1.gkyl"
  mapping = DATA / "generated" / "2d_c2p_stretch_ms_p1.gkyl"
  mapped = pg.load(field).interpolate().map(str(mapping))
  expected = "".join(
      np.array2string(axis, precision=16) + "\n" for axis in mapped.grid)

  result = _ok(field, "interpolate", "map", mapping, "print", "--grid")
  assert result.output == expected
  assert "MAPPING" in _ok("map", "--help").output
  assert _run(field, "interpolate", "map").exit_code != 0


def test_generated_save_options_match_python_parameter_names(tmp_path):
  output = tmp_path / "field"
  _ok(DISTF, "save", "--out_name", output, "--extension", "npy")
  assert _run(DISTF, "save", "--out-name", output).exit_code != 0
  assert output.with_suffix(".npy").is_file()
  assert _run(DISTF, "save", "--out", output).exit_code != 0


@pytest.mark.parametrize("aspect", [1.0, 1.6, 10.0])
def test_contour_aspect_after_selection(aspect):
  import matplotlib.pyplot as plt

  plt.close("all")
  try:
    _ok(FIELD_3D, "sel", "--z1", "0.0", "pl", "-c", "--clevels", "0.0",
        "--aspect", aspect, "--no_show")
    fig = plt.gcf()
    fig.canvas.draw()
    ax = fig.axes[0]
    origin, x_unit, y_unit = ax.transData.transform([(0, 0), (1, 0), (0, 1)])
    unit_ratio = (y_unit[1] - origin[1]) / (x_unit[0] - origin[0])
    assert unit_ratio == pytest.approx(aspect)
  finally:
    plt.close("all")


def test_plot_uses_generated_render_options(tmp_path):
  output = tmp_path / "field.png"
  _ok(FIELD, "interpolate", "select", "--comp", "0", "plot", "--no_show",
      "--grid_indices", "True", "--saveas", output)
  assert output.is_file()


@pytest.mark.parametrize("labels", [
    ["--legend_labels", "new result", "--legend_labels", "old result"],
    ["--legend_labels", '["new result", "old result"]'],
])
def test_plot_legend_labels(labels):
  import matplotlib.pyplot as plt

  plt.close("all")
  try:
    field = DATA / "generated" / "1d_ms_p1.gkyl"
    _ok(field, field, "interp", "pl", "-f0", "--no_show", *labels)
    for ax in plt.figure(0).axes:
      assert [text.get_text() for text in ax.get_legend().get_texts()
              ] == ["new result", "old result"]
  finally:
    plt.close("all")


@pytest.mark.parametrize("dims", [1, 2])
@pytest.mark.parametrize("custom_labels", [False, True])
def test_plot_uses_load_labels_after_interpolation(dims, custom_labels):
  import matplotlib.pyplot as plt

  plt.close("all")
  try:
    field = DATA / "generated" / f"{dims}d_ms_p1.gkyl"
    args = ([field, "-l", "o", field, "-l", "n"]
            if custom_labels else [field, field])
    _ok(*args, "interp", "pl", "-f0", "--num_axes", "2", "--no_show")
    expected = ["o_c0", "n_c0"] if custom_labels else [f"{field.name}_c0"] * 2
    axes = plt.figure(0).axes
    if dims == 1:
      assert [
          text.get_text() for ax in axes
          for text in ax.get_legend().get_texts()
      ] == expected
    else:
      assert [text.get_text() for ax in axes for text in ax.texts] == expected
  finally:
    plt.close("all")


@pytest.mark.parametrize("custom_labels", [False, True])
@pytest.mark.parametrize("no_legend", [False, True])
def test_plot_load_labels_in_separate_2d_figures(custom_labels, no_legend):
  import matplotlib.pyplot as plt

  plt.close("all")
  try:
    field = DATA / "generated" / "2d_ms_p1.gkyl"
    args = ([field, "-l", "hllc", field, "-l", "Roe"]
            if custom_labels else [field, field])
    options = ["--no_legend"] if no_legend else []
    _ok(*args, "sel", "-c0", "pl", "--fixaspect", "--no_show", *options)
    figures = [plt.figure(number) for number in plt.get_fignums()]
    assert len(figures) == 2
    expected = ["hllc_c0", "Roe_c0"] if custom_labels else ["c0", "c0"]
    for figure, label in zip(figures, expected):
      ax = figure.axes[0]
      assert [text.get_text()
              for text in ax.texts] == ([] if no_legend else [label])
      assert ax.get_aspect() == 1.0
  finally:
    plt.close("all")


@pytest.mark.parametrize("interpolate", [False, True])
def test_ev_expression_labels_both_backends(interpolate):
  import matplotlib.pyplot as plt

  plt.close("all")
  try:
    field = DATA / "generated" / "2d_ms_p1.gkyl"
    options = ["interpolate"] if interpolate else []
    _ok(field, "-l", "input", *options, "ev", "f 2 *", "sel", "-c0", "pl",
        "--no_show")
    assert [text.get_text() for text in plt.gcf().axes[0].texts] == ["f 2 *_c0"]
  finally:
    plt.close("all")


def test_manual_session_render_options_are_not_registered():
  assert _run("--batch_mode", FIELD, "info").exit_code != 0
  assert _run("--saveframes-prefix", "frame", FIELD, "info").exit_code != 0


def test_version_and_unknown_command_edges():
  version = _ok("--version")
  assert "postgkyl" in version.output
  assert _run("definitely-not-a-command").exit_code != 0


def test_plot_modal_coefficients_with_short_alias(tmp_path):
  output = tmp_path / "coefficients.png"
  _ok(DATA / "generated" / "1d_ms_p1.gkyl", "pl", "--no_show", "--saveas",
      output)
  assert output.is_file()


def test_animation_plot_options_reach_saved_frames(tmp_path):
  prefix = tmp_path / "animation"
  _ok(FIELD, "interpolate", "select", "--z1", "0", "animate", "--saveframes",
      prefix, "--no_show", "--scatter", "--color", "red", "--ylim", "-100",
      "100", "--figsize", "3", "2", "--notitle", "--dpi", "40")
  assert (tmp_path / "animation_0.png").is_file()


def test_plotly_explicit_isosurface_cli(tmp_path):
  output = tmp_path / "isosurface.html"
  _ok(FIELD_3D, "plotly", "--clevels", "0.0", "--saveas", output)
  html = output.read_text()
  assert '"type":"isosurface"' in html
  assert '"isomin":0.0' in html
  assert '"isomax":0.0' in html


@pytest.mark.parametrize("options",
                         [[], ["--no_normalize"], ["--no_normalize", "False"]])
def test_pyvista_explicit_isosurface_cli(monkeypatch, options):
  import pyvista as pv

  plotter = MagicMock()
  monkeypatch.setattr(pv, "Plotter", lambda **kwargs: plotter)
  _ok(FIELD_3D, "pyvista", "--clevels", "0.0", "--no_show", "--no_spin",
      "--hide_axes", *options)
  mesh = plotter.add_mesh.call_args.args[0]
  assert mesh.n_points > 0
  np.testing.assert_allclose(mesh["f_plot"], 0.0, rtol=0, atol=1e-7)


@pytest.mark.parametrize("opacity, expected", [("0", 0.0), ("1", 1.0),
                                               ("0.5", 0.5),
                                               ("sigmoid_4", "sigmoid_4")])
@pytest.mark.parametrize("volume", [False, True])
def test_pyvista_opacity_cli(monkeypatch, opacity, expected, volume):
  import pyvista as pv

  plotter = MagicMock()
  monkeypatch.setattr(pv, "Plotter", lambda **kwargs: plotter)
  options = ["--volume"] if volume else []
  _ok(FIELD_3D, "pyvista", "-o", opacity, "--no_show", "--no_spin",
      "--hide_axes", *options)
  render = plotter.add_volume if volume else plotter.add_mesh
  assert render.call_args.kwargs["opacity"] == expected
