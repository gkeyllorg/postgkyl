"""Type-4 I/O, reporting, generated command, and schematic geometry contracts."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import struct

from click.testing import CliRunner
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import msgpack
import numpy as np
import pytest

import postgkyl as pg
from postgkyl.cli.app import cli
from postgkyl.gdatastate.topology import topology_interfaces
from postgkyl.io.topology import BlockTopology, topology_from_metadata
from postgkyl.numerics.topology import face_port, layout_blocks

GENERATED = Path(__file__).parent / "test_data/generated"
ASDEX = GENERATED / "topology_asdex-block_topo.gkyl"
FIELD = GENERATED / "1d_ms_p1.gkyl"


def write_topology(path, metadata, *, version=1, extra=b"", size=None):
  payload = msgpack.packb(metadata, use_bin_type=True)
  path.write_bytes(b"gkyl0" +
                   struct.pack("=QQQ", version, 4,
                               len(payload) if size is None else size) +
                   payload + extra)
  return path


def physical(ndim=2, count=2):
  return [[[[b, d, 5] for _ in range(2)] for d in range(ndim)]
          for b in range(count)]


def metadata(connections):
  return dict(ndim=len(connections[0]),
              num_blocks=len(connections),
              connections=np.asarray(connections).ravel().tolist())


def chain(ndim=2, reverse=False):
  connections = physical(ndim)
  connections[0][0][1] = [1, 0, 2 if reverse else 1]
  connections[1][0][0] = [0, 0, 4 if reverse else 3]
  return connections


def test_load_and_metadata_are_not_a_field():
  data = pg.load(ASDEX)
  assert isinstance(data.topology, BlockTopology)
  assert (data.topology.ndim, data.topology.num_blocks) == (2, 6)
  assert data.topology.connections[0][0][1] == (1, 0, 1)
  assert len(topology_interfaces(data.topology)) == 7
  assert data.grid is None
  assert "cells" not in data.ctx and "basis_type" not in data.ctx
  assert "topology" in repr(data)
  assert data.clone().topology == data.topology
  assert len(data.ctx["_load_metadata"]["file_metadata"]["connections"]) == 72
  with pytest.raises(FrozenInstanceError):
    data.topology.ndim = 3
  with pytest.raises(TypeError):
    data.topology.connections[0][0][0][0] = 2
  for operation in (lambda: data.values, lambda: data + 1,
                    lambda: data.plot(no_show=True)):
    with pytest.raises(ValueError, match="[Tt]opology"):
      operation()
  with pytest.raises(ValueError, match="basis_type"):
    data.interpolate()
  with pytest.raises(ValueError, match="at least one axis"):
    data.integrate()


def test_no_field_output_is_created(tmp_path):
  target = tmp_path / "field.gkyl"
  with pytest.raises(ValueError, match="[Tt]opology"):
    pg.save(pg.load(ASDEX), out_name=str(target))
  assert not target.exists()


def test_reload_clears_topology_and_is_atomic(tmp_path):
  data = pg.load(ASDEX)
  data.load(str(FIELD))
  assert data.topology is None
  assert data.values is not None
  data.load(str(ASDEX))
  original = data.topology
  broken = tmp_path / "broken.gkyl"
  broken.write_bytes(ASDEX.read_bytes()[:-1])
  with pytest.raises(ValueError):
    data.load(str(broken))
  assert data.topology == original


@pytest.mark.parametrize("options", [
    dict(comp=0),
    dict(axes=(0, None)),
    dict(basis_type="serendipity"),
    dict(poly_order=1),
    dict(value_form="modal")
])
def test_topology_rejects_field_load_options(options):
  with pytest.raises(ValueError, match="no field axes"):
    pg.GData(str(ASDEX), **options)


@pytest.mark.parametrize("arguments", [[], ["info"], ["info", "--all"]])
def test_bare_load_and_info_cli(arguments):
  result = CliRunner().invoke(cli, [str(ASDEX), *arguments])
  assert result.exit_code == 0, result.output
  if arguments:
    assert "Blocks: 6" in result.output
    if "--all" in arguments:
      assert "File metadata (verbatim keys)" in result.output


@pytest.mark.parametrize("command", ["pr", "print"])
def test_field_print_commands_reject_topology(command):
  result = CliRunner().invoke(cli, [str(ASDEX), command])
  assert result.exit_code == 2
  assert "Field operations do not apply to block topology" in result.output
  assert "multib_topo" in result.output


def test_text_and_command_paths(capsys, tmp_path):
  assert pg.multib_topo(path=str(ASDEX)) is None
  text = capsys.readouterr().out
  assert "Blocks: 6" in text and "physical boundary" in text
  assert "Dimensions: 2 (z_0, z_1)" in text
  rows = text.splitlines()
  header = next(row for row in rows
                if row.startswith("Block ") and "Target block" in row)
  connection = next(row for row in rows
                    if row.split() == ["0", "z_0up", "1", "z_0lo", "positive"])
  assert header == "Block   Face       Target block  Target face  Orientation"
  assert connection == "    0  z_0up                  1        z_0lo     positive"
  assert "    0  z_0lo  physical boundary" in rows
  result = CliRunner().invoke(cli, [
      "multib_topo", "--path",
      str(ASDEX.parent), "--sim_name", "topology_asdex"
  ])
  assert result.exit_code == 0, result.output
  assert result.output == text
  result = CliRunner().invoke(cli, [
      "multib_topo", "--path",
      str(ASDEX), "--print", "--plot", "--no_show", "--saveas",
      str(tmp_path / "cli.pdf")
  ])
  assert result.exit_code == 0, result.output
  assert "Blocks: 6" in result.output and (tmp_path / "cli.pdf").exists()
  help_text = CliRunner().invoke(cli, ["multib_topo", "--help"]).output
  assert "--sim_name" in help_text and "--plot" in help_text
  plt.close("all")


@pytest.mark.parametrize(
    "kwargs, message", [(dict(path="."), "sim_name"),
                        (dict(path=str(ASDEX), sim_name="other"), "directory"),
                        (dict(path=str(ASDEX), saveas="x.png"), "plot"),
                        (dict(path=str(FIELD)), "type-4"),
                        (dict(path="/no/such/topology.gkyl"), "No such file")])
def test_command_errors(kwargs, message):
  with pytest.raises((ValueError, OSError), match=message):
    pg.multib_topo(**kwargs)


def cases():
  rotated = physical()
  rotated[0][0][1] = [1, 1, 1]
  rotated[1][1][0] = [0, 0, 3]
  periodic = physical(count=1)
  periodic[0][1] = [[0, 1, 4], [0, 1, 2]]
  loop = physical(count=1)
  loop[0][1][1] = [0, 1, 3]
  three = chain(3)
  three[0][1] = [[0, 1, 3], [0, 1, 1]]
  # K5 is nonplanar: each block uses its four faces once. Crossings are allowed.
  graph = physical(count=5)
  used = [0] * 5
  for a in range(5):
    for b in range(a + 1, 5):
      da, sa = divmod(used[a], 2)
      db, sb = divmod(used[b], 2)
      graph[a][da][sa] = [b, db, 2 * sb + 1]
      graph[b][db][sb] = [a, da, 2 * sa + 1]
      used[a] += 1
      used[b] += 1
  return [
      chain(1),
      chain(),
      chain(reverse=True), rotated, periodic, loop, three,
      physical(count=3), graph
  ]


@pytest.mark.parametrize("connections", cases())
def test_plots_are_deterministic_and_avoid_rectangles(connections, tmp_path,
                                                      capsys):
  source = write_topology(tmp_path / "case.gkyl", metadata(connections))
  data = pg.load(source)
  dirs = (0, 2) if data.topology.ndim > 2 else None
  expected_axes = {
      1: ("x", ),
      2: ("x", "z"),
      3: ("x", None, "z")
  }[data.topology.ndim]
  figure = pg.multib_topo(path=str(source),
                          dirs=dirs,
                          plot=True,
                          no_show=True,
                          saveas=str(tmp_path / "plot.svg"))
  assert capsys.readouterr().out == ""
  ax = figure.axes[0]
  boxes = [p for p in ax.patches if (p.get_gid() or "").startswith("block-")]
  curves = [
      p for p in ax.patches if (p.get_gid() or "").startswith("interface-")
  ]
  visible = [
      edge for edge in topology_interfaces(data.topology)
      if expected_axes[edge[0][1]] is not None
      and expected_axes[edge[1][1]] is not None
  ]
  assert len(boxes) == data.topology.num_blocks
  assert len(curves) == len(visible)
  assert (tmp_path / "plot.svg").stat().st_size > 0
  rectangles = layout_blocks(data.topology.connections, expected_axes)
  for i, a in enumerate(rectangles):
    for b in rectangles[i + 1:]:
      assert max(a[0], b[0]) >= min(a[2], b[2]) or max(a[1], b[1]) >= min(
          a[3], b[3])
  for curve, (source_face, target_face, _) in zip(curves, visible):
    path = curve.get_path()
    assert np.isfinite(path.vertices).all()
    for rectangle in rectangles:
      x0, y0, x1, y1 = rectangle
      assert not path.intersects_bbox(Bbox.from_extents(x0 + 1e-8, y0 + 1e-8,
                                                        x1 - 1e-8, y1 - 1e-8),
                                      filled=False)
    if source_face != target_face:
      for face, point in [(source_face, path.vertices[0]),
                          (target_face, path.vertices[-1])]:
        block, direction, side = face
        expected, _ = face_port(rectangles[block], expected_axes[direction],
                                side)
        np.testing.assert_array_equal(point, expected)
  other = pg.multib_topo(path=str(source), dirs=dirs, plot=True, no_show=True)
  other_curves = [
      p for p in other.axes[0].patches
      if (p.get_gid() or "").startswith("interface-")
  ]
  for a, b in zip(curves, other_curves):
    np.testing.assert_array_equal(a.get_path().vertices, b.get_path().vertices)
  plt.close(figure)
  plt.close(other)


def test_asdex_plot(tmp_path):
  fig = pg.multib_topo(path=str(ASDEX),
                       plot=True,
                       no_show=True,
                       saveas=str(tmp_path / "asdex.png"))
  ax = fig.axes[0]
  assert len(ax.patches) == 13
  assert ax.get_title() == "topology_asdex block topology"
  assert ax.get_xlabel() == ax.get_ylabel() == ""
  labels = {text.get_text() for text in ax.texts}
  assert {"$z_{0lo}$", "$z_{0up}$", "$z_{1lo}$", "$z_{1up}$"} <= labels
  assert not {"x-", "x+", "z-", "z+"} & labels
  plt.close(fig)


def test_print_is_complete_and_3d_plot_requires_dirs(tmp_path, capsys):
  connections = physical(3)
  connections[0][1][1] = [1, 1, 1]
  connections[1][1][0] = [0, 1, 3]
  path = write_topology(tmp_path / "y.gkyl", metadata(connections))
  pg.multib_topo(path=str(path), print=True)
  assert "z_1up" in capsys.readouterr().out
  with pytest.raises(ValueError, match="require dirs"):
    pg.multib_topo(path=str(path), plot=True, no_show=True)


@pytest.mark.parametrize("change,message",
                         [(dict(ndim=4), "dimensions"),
                          (dict(num_blocks=0), "dimensions"),
                          (dict(connections=[]), "num_blocks"),
                          (dict(ndim=True), "dimensions")])
def test_invalid_shape(change, message):
  value = metadata(chain())
  value.update(change)
  with pytest.raises(ValueError, match=message):
    topology_from_metadata(value)


@pytest.mark.parametrize("target,message", [([2, 0, 1], "invalid target"),
                                            ([1, 2, 1], "invalid target"),
                                            ([1, 0, 0], "edge code"),
                                            ([1, 0, 6], "edge code"),
                                            ([1, 0, 3], "nonreciprocal"),
                                            ([1, 0, 1.0], "integer")])
def test_invalid_connections(target, message):
  value = chain()
  value[0][0][1] = target
  with pytest.raises(ValueError, match=message):
    topology_from_metadata(metadata(value))


@pytest.mark.parametrize(
    "options",
    [dict(version=2),
     dict(extra=b"extra"),
     dict(size=1),
     dict(size=2**64 - 1)])
def test_malformed_files(tmp_path, options):
  path = write_topology(tmp_path / "bad.gkyl", metadata(chain()), **options)
  with pytest.raises(ValueError):
    pg.load(path)


def test_missing_metadata_and_truncated_header(tmp_path):
  with pytest.raises(ValueError, match="missing"):
    pg.load(write_topology(tmp_path / "bad.gkyl", {}))
  path = tmp_path / "truncated.gkyl"
  path.write_bytes(b"gkyl0" + struct.pack("=QQ", 1, 4))
  with pytest.raises(ValueError, match="truncated"):
    pg.load(path)


def test_reversed_orientation_is_reported_and_dashed(tmp_path, capsys):
  source = write_topology(tmp_path / "reverse.gkyl",
                          metadata(chain(reverse=True)))
  figure = pg.multib_topo(path=str(source), print=True, plot=True, no_show=True)
  assert "reversed" in capsys.readouterr().out
  curve = next(p for p in figure.axes[0].patches
               if p.get_gid() == "interface-0")
  assert curve.get_linestyle() == "--"
  plt.close(figure)


def test_direct_python_reader_supports_topology():
  ctx = {}
  reader = pg.io.GkylReader(str(ASDEX), ctx=ctx)
  reader.preload()
  assert reader.file_type == 4
  assert reader.load() == (None, None)
  assert ctx["_topology"].num_blocks == 6


@pytest.mark.parametrize("dirs", [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2),
                                  (2, 1)])
def test_selected_directions_define_ports_and_visible_connections(
    dirs, tmp_path):
  connections = physical(3)
  for direction in range(3):
    connections[0][direction][1] = [1, direction, 1]
    connections[1][direction][0] = [0, direction, 3]
  source = write_topology(tmp_path / "selected-block_topo.gkyl",
                          metadata(connections))
  fig = pg.multib_topo(path=str(source), plot=True, dirs=dirs, no_show=True)
  ax = fig.axes[0]
  boxes = [p for p in ax.patches if p.get_gid().startswith("block-")]
  curves = [p for p in ax.patches if p.get_gid().startswith("interface-")]
  assert len(boxes) == 2 and len(curves) == 2
  for direction, curve in zip(sorted(dirs), curves):
    first, last = curve.get_path().vertices[[0, -1]]
    horizontal = direction == dirs[0]
    a, b = boxes
    if horizontal:
      expected_first = (a.get_x() + a.get_width(),
                        a.get_y() + a.get_height() / 2)
      expected_last = (b.get_x(), b.get_y() + b.get_height() / 2)
    else:
      expected_first = (a.get_x() + a.get_width() / 2,
                        a.get_y() + a.get_height())
      expected_last = (b.get_x() + b.get_width() / 2, b.get_y())
    np.testing.assert_array_equal(first, expected_first)
    np.testing.assert_array_equal(last, expected_last)
  labels = {text.get_text() for text in ax.texts}
  for direction in range(3):
    assert (f"$z_{{{direction}lo}}$" in labels) == (direction in dirs)
  plt.close(fig)
  result = CliRunner().invoke(cli, [
      "multib_topo", "--path",
      str(source), "--plot", "--dirs", *map(str, dirs), "--no_show"
  ])
  assert result.exit_code == 0, result.output


@pytest.mark.parametrize("dirs", [(0, 0), (-1, 1), (0, 3), (0, ), (0, 1, 2),
                                  (True, 2)])
def test_invalid_plot_directions(dirs, tmp_path):
  source = write_topology(tmp_path / "three.gkyl", metadata(physical(3)))
  with pytest.raises(ValueError, match="two distinct direction indices"):
    pg.multib_topo(path=str(source), plot=True, dirs=dirs, no_show=True)


def test_rotated_interface_with_omitted_endpoint_is_hidden(tmp_path):
  connections = physical(3)
  connections[0][0][1] = [1, 2, 1]
  connections[1][2][0] = [0, 0, 3]
  source = write_topology(tmp_path / "rotated.gkyl", metadata(connections))
  fig = pg.multib_topo(path=str(source), plot=True, dirs=(0, 1), no_show=True)
  assert len(fig.axes[0].patches) == 2
  plt.close(fig)
  fig = pg.multib_topo(path=str(source), plot=True, dirs=(2, 0), no_show=True)
  assert len(fig.axes[0].patches) == 3
  plt.close(fig)


@pytest.mark.parametrize("option", ["--saveas", "--save_as"])
def test_headless_save_option_spellings(option, tmp_path):
  target = tmp_path / "topology.pdf"
  result = CliRunner().invoke(cli, [
      "multib_topo", "--path",
      str(ASDEX), "--plot", "--no_show", option,
      str(target)
  ])
  assert result.exit_code == 0, result.output
  assert target.read_bytes().startswith(b"%PDF")


def test_save_as_python_and_conflicting_paths(tmp_path):
  target = tmp_path / "topology.svg"
  fig = pg.multib_topo(path=str(ASDEX),
                       plot=True,
                       no_show=True,
                       save_as=str(target))
  assert target.is_file()
  plt.close(fig)
  with pytest.raises(ValueError, match="same output file"):
    pg.multib_topo(path=str(ASDEX),
                   plot=True,
                   no_show=True,
                   saveas=str(target),
                   save_as=str(tmp_path / "other.svg"))


def test_1d_blocks_and_interfaces_run_horizontally(tmp_path):
  source = write_topology(tmp_path / "sheath-block_topo.gkyl",
                          metadata(chain(1)))
  fig = pg.multib_topo(path=str(source), plot=True, no_show=True)
  ax = fig.axes[0]
  boxes = [p for p in ax.patches if p.get_gid().startswith("block-")]
  curve = next(p for p in ax.patches if p.get_gid().startswith("interface-"))
  left, right = boxes
  assert left.get_y() == right.get_y()
  assert left.get_x() + left.get_width() < right.get_x()
  first, last = curve.get_path().vertices[[0, -1]]
  np.testing.assert_array_equal(
      first,
      [left.get_x() + left.get_width(),
       left.get_y() + left.get_height() / 2])
  np.testing.assert_array_equal(
      last,
      [right.get_x(), right.get_y() + right.get_height() / 2])
  plt.close(fig)


@pytest.mark.parametrize("changes,message", [
    ({
        "ndim": 0
    }, "ndim must be an integer"),
    ({
        "ndim": 4
    }, "ndim must be an integer"),
    ({
        "ndim": True
    }, "ndim must be an integer"),
    ({
        "ndim": 1.0
    }, "ndim must be an integer"),
    ({
        "num_blocks": 0
    }, "num_blocks must be a positive integer"),
    ({
        "num_blocks": True
    }, "num_blocks must be a positive integer"),
    ({
        "num_blocks": 1.0
    }, "num_blocks must be a positive integer"),
    ({
        "connections": []
    }, "do not match num_blocks"),
    ({
        "connections": ()
    }, "do not match num_blocks"),
    ({
        "connections": ([], )
    }, "do not match ndim"),
    ({
        "connections": ((), )
    }, "do not match ndim"),
    ({
        "connections": (([], ), )
    }, "lower and upper faces"),
    ({
        "connections": ((((0, 0, 5), ), ), )
    }, "lower and upper faces"),
    ({
        "connections": ((([0, 0, 5], (0, 0, 5)), ), )
    }, "three integer target values"),
    ({
        "connections": ((((0, 5), (0, 0, 5)), ), )
    }, "three integer target values"),
    ({
        "connections": ((((0, 0, True), (0, 0, 5)), ), )
    }, "three integer target values"),
])
def test_topology_constructor_rejects_unchecked_shapes(changes, message):
  # One isolated 1-D block has two physical boundary faces.
  kwargs = dict(ndim=1,
                num_blocks=1,
                connections=((((0, 0, 5), (0, 0, 5)), ), ))
  kwargs.update(changes)
  with pytest.raises(ValueError, match=message):
    BlockTopology(**kwargs)


@pytest.mark.parametrize("value", [None, [], 1])
def test_topology_metadata_requires_map(value):
  with pytest.raises(ValueError, match="metadata must be a map"):
    topology_from_metadata(value)


def test_topology_reader_load_has_no_field_payload():
  from postgkyl.io.topology import GkylTopologyReader

  reader = GkylTopologyReader(str(ASDEX))
  reader.preload()
  assert reader.ctx["_topology"].num_blocks == 6
  assert reader.load() == (None, None)


@pytest.mark.parametrize("header", [
    b"gkyl0",
    b"wrong" + struct.pack("=QQ", 1, 4),
    b"gkyl0" + struct.pack("=QQ", 1, 1),
])
def test_topology_reader_declines_incompatible_header(tmp_path, header):
  from postgkyl.io.topology import GkylTopologyReader

  source = tmp_path / "not_topology.gkyl"
  source.write_bytes(header)
  assert not GkylTopologyReader(source).is_compatible()


def test_topology_reader_preload_rejects_invalid_magic(tmp_path):
  from postgkyl.io.topology import GkylTopologyReader

  source = tmp_path / "bad_magic.gkyl"
  source.write_bytes(b"wrong" + struct.pack("=QQQ", 1, 4, 0))
  with pytest.raises(ValueError, match="truncated Gkeyll topology header"):
    GkylTopologyReader(source).preload()


@pytest.mark.parametrize("payload", [b"\xc1", b"\x81\x91\x01\x00"])
def test_topology_reader_rejects_invalid_messagepack(tmp_path, payload):
  from postgkyl.io.topology import GkylTopologyReader

  # 0xc1 is reserved; the second payload is a map with an unhashable list key.
  source = tmp_path / "bad_metadata.gkyl"
  source.write_bytes(b"gkyl0" + struct.pack("=QQQ", 1, 4, len(payload)) +
                     payload)
  reader = GkylTopologyReader(source, ctx={"retained": "before failure"})
  with pytest.raises(ValueError, match="invalid topology MessagePack"):
    reader.preload()
  assert reader.ctx == {"retained": "before failure"}


def test_topology_reader_rejects_short_payload_read(tmp_path, monkeypatch):
  from io import BytesIO
  from postgkyl.io import topology as topology_io

  source = write_topology(tmp_path / "short_read.gkyl", metadata(chain()))
  contents = source.read_bytes()

  class ShortPayloadRead(BytesIO):
    """Simulate a file shortened between the size check and payload read."""

    def read(self, size=-1):
      if self.tell() == 29:
        size -= 1
      return super().read(size)

  monkeypatch.setattr(topology_io,
                      "open",
                      lambda *args, **kwargs: ShortPayloadRead(contents),
                      raising=False)
  reader = topology_io.GkylTopologyReader(source, ctx={"retained": True})
  with pytest.raises(ValueError,
                     match="metadata length does not match file size"):
    reader.preload()
  assert reader.ctx == {"retained": True}


def test_routing_rejects_endpoint_inside_closed_obstacle_ring():
  from postgkyl.numerics.topology import route_interfaces

  # Four walls enclose (1,5)x(1,5). The start stub lies outside the right
  # wall; the target stub lies inside. No route can connect them without
  # entering a wall. Exhausting the exterior lattice must raise clearly.
  rectangles = ((0., 0., 6., 1.), (0., 5., 6., 6.), (0., 1., 1., 5.), (5., 1.,
                                                                       6., 5.))
  ports = ((((6., 3.), (1., 0.)), ((1., 3.), (1., 0.))), )
  with pytest.raises(ValueError, match="could not route topology interface"):
    route_interfaces(rectangles, ports)


def test_routing_collapses_zero_length_approach_stubs():
  from postgkyl.numerics.topology import route_interfaces

  # With no approach offset and no obstacles, the path is the straight
  # segment. The endpoints must not be repeated in the simplified route.
  ports = ((((0., 0.), (0., 0.)), ((2., 0.), (0., 0.))), )
  assert route_interfaces((), ports) == (((0., 0.), (2., 0.)), )


def test_routing_with_no_interfaces_returns_no_routes():
  from postgkyl.numerics.topology import route_interfaces

  assert route_interfaces(((-1., -.6, 1., .6), ), ()) == ()


def test_plot_topology_rejects_non_topology_before_creating_figure():
  from postgkyl.render.multib_topo import plot_topology

  before = plt.get_fignums()
  with pytest.raises(ValueError, match="requires a type-4 block topology file"):
    plot_topology(pg.GData())
  assert plt.get_fignums() == before


def test_plot_topology_shows_populated_figure_by_default(tmp_path, monkeypatch):
  from postgkyl.render.multib_topo import plot_topology

  source = write_topology(tmp_path / "isolated.gkyl",
                          metadata(physical(count=1)))
  shown = []
  monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
  figure = plot_topology(pg.load(source), title="Isolated block")
  try:
    assert shown == [figure]
    assert figure.axes[0].get_title() == "Isolated block"
    assert len(figure.axes[0].patches) == 1
  finally:
    plt.close(figure)
