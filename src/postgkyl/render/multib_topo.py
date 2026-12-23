"""Matplotlib schematic of block faces and their reciprocal interfaces."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
import numpy as np

from postgkyl.gdatastate.gdatastate import GDataState
from postgkyl.gdatastate.topology import topology_face, topology_interfaces
from postgkyl.numerics.topology import face_port, layout_blocks, route_interfaces


def _rounded_path(points):
  """Round route corners inside the obstacle-clearance corridor."""
  vertices, codes = [points[0]], [Path.MOVETO]
  for before, corner, after in zip(points, points[1:], points[2:]):
    before, corner, after = map(lambda p: np.asarray(p, dtype=float),
                                (before, corner, after))
    incoming, outgoing = corner - before, after - corner
    radius = min(.1, np.linalg.norm(incoming) / 3, np.linalg.norm(outgoing) / 3)
    entry = corner - radius * incoming / np.linalg.norm(incoming)
    exit = corner + radius * outgoing / np.linalg.norm(outgoing)
    vertices.extend((entry, corner, exit))
    codes.extend((Path.LINETO, Path.CURVE3, Path.CURVE3))
  vertices.append(points[-1])
  codes.append(Path.LINETO)
  return Path(vertices, codes)


def plot_topology(data: GDataState,
                  *,
                  dirs: tuple[int, int] | None = None,
                  title: str | None = None,
                  no_show: bool = False,
                  saveas: str | None = None) -> plt.Figure:
  """Draw selected horizontal/vertical directions; return the populated figure."""
  topology = data.topology
  if topology is None:
    raise ValueError("multib_topo requires a type-4 block topology file")
  if dirs is None:
    if topology.ndim > 2:
      raise ValueError("plots above 2D require dirs (--dirs 0 2, for example)")
    axes = ("x", ) if topology.ndim == 1 else ("x", "z")
  else:
    if (len(dirs) != 2
        or any(type(d) is not int or not 0 <= d < topology.ndim for d in dirs)
        or dirs[0] == dirs[1]):
      raise ValueError(
          "dirs must contain two distinct direction indices within the topology dimensions"
      )
    axes = tuple("x" if d == dirs[0] else "z" if d == dirs[1] else None
                 for d in range(topology.ndim))
  interfaces = topology_interfaces(topology)
  visible = [(source, target, reverse) for source, target, reverse in interfaces
             if axes[source[1]] is not None and axes[target[1]] is not None]
  rectangles = layout_blocks(topology.connections, axes)
  ports = [(face_port(rectangles[s[0]], axes[s[1]],
                      s[2]), face_port(rectangles[t[0]], axes[t[1]], t[2]))
           for s, t, _ in visible]
  routes = route_interfaces(rectangles, ports) if ports else ()
  xmin = min(box[0] for box in rectangles)
  xmax = max(box[2] for box in rectangles)
  ymin = min(box[1] for box in rectangles)
  ymax = max(box[3] for box in rectangles)
  figure, ax = plt.subplots(figsize=(min(18, max(6, (xmax - xmin) * .7)),
                                     min(14, max(5, (ymax - ymin) * .7))))
  for block, box in enumerate(rectangles):
    x0, y0, x1, y1 = box
    rectangle = Rectangle((x0, y0),
                          x1 - x0,
                          y1 - y0,
                          facecolor="white",
                          edgecolor="#263238",
                          zorder=3)
    rectangle.set_gid(f"block-{block}")
    ax.add_patch(rectangle)
    ax.text((x0 + x1) / 2, (y0 + y1) / 2,
            f"b{block}",
            ha="center",
            va="center",
            weight="bold",
            zorder=4)
    for direction, faces in enumerate(topology.connections[block]):
      axis = axes[direction]
      if axis is None:
        continue
      for side, (_, _, edge) in enumerate(faces):
        port, normal = face_port(box, axis, side)
        ax.text(port[0] - .15 * normal[0],
                port[1] - .15 * normal[1],
                topology_face(direction, side, mathtext=True),
                fontsize=10,
                ha="center",
                va="center",
                zorder=4)
        if edge == 5:
          tangent = (-normal[1] * .28, normal[0] * .28)
          ax.plot([port[0] - tangent[0], port[0] + tangent[0]],
                  [port[1] - tangent[1], port[1] + tangent[1]],
                  color="#d55e00",
                  lw=3,
                  zorder=4)
  palette = plt.get_cmap("tab20")
  for index, (route, (_, _, reverse)) in enumerate(zip(routes, visible)):
    patch = PathPatch(_rounded_path(route),
                      fill=False,
                      color=palette(index % 20),
                      lw=1.8,
                      linestyle="--" if reverse else "-",
                      zorder=2)
    patch.set_gid(f"interface-{index}")
    ax.add_patch(patch)
    middle = route[len(route) // 2]
    ax.text(*middle,
            f"I{index}",
            fontsize=7,
            color=palette(index % 20),
            bbox=dict(facecolor="white", edgecolor="none", pad=.4),
            zorder=5)
  all_points = [point for route in routes for point in route]
  if all_points:
    xmin, xmax = min(xmin, min(p[0] for p in all_points)), max(
        xmax, max(p[0] for p in all_points))
    ymin, ymax = min(ymin, min(p[1] for p in all_points)), max(
        ymax, max(p[1] for p in all_points))
  ax.set(xlim=(xmin - 1, xmax + 1),
         ylim=(ymin - 1, ymax + 1),
         title=title if title is not None else
         f"{data.ctx.get('sim', '')} block topology".strip())
  omitted = [f"$z_{{{d}}}$" for d, axis in enumerate(axes) if axis is None]
  if omitted:
    ax.text(.5,
            1.01,
            "Omitted directions: " + ", ".join(omitted),
            transform=ax.transAxes,
            ha="center",
            fontsize=8)
  ax.set_aspect("equal")
  ax.set_xticks([])
  ax.set_yticks([])
  ax.legend(handles=[
      Line2D([], [], color="#263238", label="Positive orientation"),
      Line2D([], [], color="#263238", ls="--", label="Reversed orientation"),
      Line2D([], [], color="#d55e00", lw=3, label="Physical boundary")
  ],
            loc="best",
            fontsize=8)
  figure.tight_layout()
  if saveas:
    figure.savefig(saveas)
  if not no_show:
    plt.show()
  return figure
