"""A labelled picture of a tokamak run's grid, each block in its region's colour.

What the picture shows comes from :func:`multib_layout`, nothing typed in:
each block's region (core, scrape-off layer, private flux; a block holding
closed and open field lines is split at its LCFS row), the separatrix (the
faces between a SOL block and the core or private-flux block under it, and
any LCFS row), the target plates and a half domain's reflecting midplane.
Cell edges are chords between corner nodes.

A dense grid can be thinned with ``stride``: every n-th flux surface counted
from the block's separatrix row (so the cells next to the separatrix keep
their width in the picture), every m-th theta line counted from the block's
theta-lower face; a block's own edges are always drawn.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from postgkyl import io

from .multib_layout import MultibLayout, multib_layout

# The reference categorical palette's first three slots, in this fixed order:
# all three pairs stay apart under every colour-vision deficiency. Orange and
# aqua are below 3:1 contrast on white, so every region is also named in the
# legend and every block labelled.
REGION_COLORS = {"core": "#257de0", "sol": "#f47230", "pf": "#00b894"}
REGION_NAMES = {"core": "core", "sol": "SOL", "pf": "private flux"}
_INK = "#1f1f1f"  # text, separatrix, plates, midplane
_WALL = "#8c8c8c"
_FILL_ALPHA = 0.12
_LINE_WIDTH = 0.45  # grid lines (pt)
_EDGE_WIDTH = 1.3  # block edges


def strided_lines(n: int, stride: int, anchor: int) -> tuple[int, ...]:
  """The node lines of ``0..n`` drawn at a stride: every ``stride``-th line
  counted from ``anchor`` (both ways), and the edges ``0`` and ``n``."""
  if stride < 1:
    raise ValueError(f"stride must be at least 1, not {stride}.")
  return tuple(
      sorted({i
              for i in range(n + 1) if (i - anchor) % stride == 0} | {0, n}))


def separatrix_row(layout: MultibLayout, block: int) -> int:
  """The block's node row on the separatrix, which ``stride`` counts from:
  its LCFS row where it holds closed and open field lines, else the inner
  face of a SOL block and the outer face of a core or private-flux block
  (rows run inside out)."""
  lcfs = layout.lcfs_row[block]
  if lcfs is not None:
    return lcfs
  return 0 if layout.region[block] == "sol" else layout.nodes[block].shape[0] - 1


def block_title(layout: MultibLayout, block: int) -> str:
  """What the block is: its region, and where it lies (its SOL chain's name
  for it, the target a private-flux block sits under, the side of the one
  midplane a core block lies under)."""
  region = REGION_NAMES[layout.region[block]]
  where = ""
  for chain in layout.chains:
    if block in chain.blocks and chain.labels:
      where = chain.labels[chain.blocks.index(block)]
  for target in layout.targets:
    if target.pf == block:
      where = f"{target.updown} {target.side}"
  sides = [s.side for s in layout.stacks.values() if s.core == block]
  if len(sides) == 1:  # a core block under both midplanes needs no side
    where = sides[0]
  if not where:
    return region
  return where if region in where else f"{region}, {where}"


def _region_parts(layout: MultibLayout, block: int):
  """``(region, first node row, last node row)`` of each region the block
  holds."""
  for region in REGION_COLORS:
    rows = layout.region_rows(block, region)
    if rows.stop > rows.start:
      yield region, rows.start, rows.stop


def _plates(layout: MultibLayout) -> list[np.ndarray]:
  """Each target plate's faces: its leg's open rows, and the private-flux
  block under the leg (aligned with it, so its plate is the same theta
  end)."""
  out = []
  for target in layout.targets:
    out.append(layout.nodes[target.leg][target.open_row:, target.theta_end])
    if target.pf is not None:
      out.append(layout.nodes[target.pf][:, target.theta_end])
  return out


def _mirrors(layout: MultibLayout) -> list[np.ndarray]:
  """The theta faces on a half domain's reflecting midplane."""
  out = []
  for chain in layout.chains:
    if chain.start == "mirror":
      out.append(layout.nodes[chain.blocks[0]][:, 0])
    if chain.end == "mirror":
      out.append(layout.nodes[chain.blocks[-1]][:, -1])
  return out


def _separatrix(layout: MultibLayout) -> list[np.ndarray]:
  """The separatrix: each SOL block's face on the core or private-flux block
  under it, and each LCFS row."""
  out = []
  for b, nodes in enumerate(layout.nodes):
    under = layout.under[b]
    if (layout.region[b] == "sol" and under is not None
        and layout.region[under] in ("core", "pf")):
      out.append(nodes[0])
    if layout.lcfs_row[b] is not None:
      out.append(nodes[layout.lcfs_row[b]])
  return out


def _nth(n: int) -> str:
  """'every', 'every 2nd', 'every 3rd', 'every 10th', ..."""
  if n == 1:
    return "every"
  suffix = "th" if n % 100 in (11, 12, 13) else {
      1: "st",
      2: "nd",
      3: "rd"
  }.get(n % 10, "th")
  return f"every {n}{suffix}"


_PLANE_INCHES = 7.5  # the plane's longer side
_LEGEND_INCHES = 3.9  # the legends' column
_LABEL_GAP_INCHES = 0.32  # the closest two block labels may be


def _plane_size(extent: tuple[float, float, float, float]):
  """The plane's (width, height) in inches, to scale, its longer side
  _PLANE_INCHES (the shorter at least 2.5 in wide or 4.5 in tall)."""
  r0, r1, z0, z1 = extent
  dr, dz = r1 - r0, z1 - z0
  if dz >= dr:
    return max(2.5, _PLANE_INCHES * dr / dz), _PLANE_INCHES
  return _PLANE_INCHES, max(4.5, _PLANE_INCHES * dz / dr)


def _cell_centres(nodes: np.ndarray) -> np.ndarray:
  """The centres (mean corner) of a block's cells, ``(nr, nt, 2)``."""
  return 0.25 * (nodes[:-1, :-1] + nodes[1:, :-1] + nodes[:-1, 1:] +
                 nodes[1:, 1:])


def _label_spots(nodes: np.ndarray) -> list[np.ndarray]:
  """Where a block's label may go, in order of preference: the centres of
  its middle cell row's cells at 1/2, 3/10, 7/10, 3/20 and 17/20 of its theta
  cells."""
  centres = _cell_centres(nodes)
  nr, nt = centres.shape[:2]
  i = nr // 2
  spots, seen = [], set()
  for f in (0.5, 0.3, 0.7, 0.15, 0.85):
    j = min(int(f * nt), nt - 1)
    if j not in seen:
      seen.add(j)
      spots.append(centres[i, j])
  return spots


def _place_labels(layout: MultibLayout, extent, gap: float) -> dict:
  """Block -> (R, Z) of its label. Candidates: the block's _label_spots
  inside the view (kept 4 % of its size from its edges), else its cells in
  the view, nearest their middle first. In block order, the first candidate
  at least ``gap`` (m) from every label placed before, else the candidate
  farthest from them; no label for a block with no cell in view."""
  r0, r1, z0, z1 = extent
  mr, mz = 0.04 * (r1 - r0), 0.04 * (z1 - z0)

  def inside(points):
    return [
        p for p in points
        if r0 + mr <= p[0] <= r1 - mr and z0 + mz <= p[1] <= z1 - mz
    ]

  placed: dict[int, np.ndarray] = {}
  for b, nodes in enumerate(layout.nodes):
    spots = inside(_label_spots(nodes))
    if not spots:
      cells = inside(_cell_centres(nodes).reshape(-1, 2))
      if cells:
        middle = np.mean(cells, axis=0)
        spots = sorted(cells, key=lambda p: np.hypot(*(p - middle)))[:50]
    if not spots:
      continue
    clear = [
        min((np.hypot(*(p - q)) for q in placed.values()), default=np.inf)
        for p in spots
    ]
    first = next((k for k, c in enumerate(clear) if c >= gap), None)
    placed[b] = spots[first if first is not None else int(np.argmax(clear))]
  return placed


def tokamak_grid(
    name: str,
    *,
    path: str = "./",
    geqdsk: str | None = None,
    stride: tuple[int, int] = (1, 1),
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    title: str | None = None,
    no_show: bool = False,
    saveas: str | None = None,
) -> plt.Figure:
  """Draw a tokamak run's grid in the poloidal plane, each block in its
  region's colour and labelled.

  Each block is filled lightly and its cell edges drawn in its region's
  colour (core, SOL, private flux), its own edges heavier. The separatrix is
  dashed, the target plates heavy, a half domain's reflecting midplane
  dotted, all in ink. Each block is labelled ``b<k>`` at its middle node; a
  legend names the regions and lines, a second one each block, what it is
  and its psi x theta cells.

  Args:
    name: The run's file prefix (without ``_b<k>``).
    path: Directory holding the run's output (its ``geo_corn_nodes`` files
      and block topology).
    geqdsk: The run's equilibrium file: its limiter is drawn as the wall,
      and its magnetic axis tells inboard from outboard.
    stride: ``(psi, theta)``: draw every n-th flux surface of each block,
      counted from its separatrix row, and every m-th theta line, counted
      from its theta-lower face; a block's edges are always drawn. ``(1, 1)``
      draws every cell edge.
    xlim: R limits (m); default: the grid's extent.
    ylim: Z limits (m); default: the grid's extent.
    title: Figure title; default: ``name``.
    no_show: Return without opening a plot window.
    saveas: If given, save the figure to this path (raster formats at 300
      dpi), trimmed to what it holds.

  Returns:
    The Figure.
  """
  if len(stride) != 2:
    raise ValueError(f"stride takes (psi, theta), not {stride}.")
  layout = multib_layout(name, path=path, geqdsk=geqdsk)
  every = np.concatenate([nd.reshape(-1, 2) for nd in layout.nodes])
  pad = 0.03 * max(np.ptp(every[:, 0]), np.ptp(every[:, 1]))
  rlim = xlim or (every[:, 0].min() - pad, every[:, 0].max() + pad)
  zlim = ylim or (every[:, 1].min() - pad, every[:, 1].max() + pad)

  extent = (*rlim, *zlim)
  width, height = _plane_size(extent)
  fig, ax = plt.subplots(figsize=(width + 1.0 + _LEGEND_INCHES, height + 1.4),
                         layout="constrained")
  for b, nodes in enumerate(layout.nodes):
    nr, nt = nodes.shape[0] - 1, nodes.shape[1] - 1
    rows = strided_lines(nr, stride[0], separatrix_row(layout, b))
    cols = strided_lines(nt, stride[1], 0)
    for region, r0, r1 in _region_parts(layout, b):
      color = REGION_COLORS[region]
      part = nodes[r0:r1 + 1]
      outline = np.concatenate(
          [part[0], part[1:, -1], part[-1, ::-1], part[::-1, 0]])
      ax.fill(outline[:, 0],
              outline[:, 1],
              color=color,
              alpha=_FILL_ALPHA,
              linewidth=0,
              zorder=1)
      inner = [nodes[i] for i in rows if r0 < i < r1 and 0 < i < nr]
      inner += [part[:, j] for j in cols if 0 < j < nt]
      edges = [nodes[i] for i in (r0, r1) if i in (0, nr)]
      edges += [part[:, 0], part[:, -1]]
      ax.add_collection(
          LineCollection(inner,
                         colors=color,
                         linewidths=_LINE_WIDTH,
                         zorder=2,
                         label=f"b{b} {region} grid lines"))
      ax.add_collection(
          LineCollection(edges,
                         colors=color,
                         linewidths=_EDGE_WIDTH,
                         zorder=3,
                         label=f"b{b} {region} edges"))
  gap = _LABEL_GAP_INCHES * (extent[3] - extent[2]) / height
  for b, (r, z) in _place_labels(layout, extent, gap).items():
    ax.text(r,
            z,
            f"b{b}",
            color=_INK,
            fontsize=9,
            ha="center",
            va="center",
            clip_on=True,
            zorder=6,
            path_effects=[
                patheffects.withStroke(linewidth=2.5, foreground="white")
            ])

  key = [
      Patch(facecolor=REGION_COLORS[r],
            edgecolor=REGION_COLORS[r],
            alpha=0.6,
            label=REGION_NAMES[r]) for r in REGION_COLORS
      if any(r == region for b in range(layout.num_blocks)
             for region, _, _ in _region_parts(layout, b))
  ]
  lines = (("separatrix", _separatrix(layout),
            dict(linestyle=(0, (5, 2)),
                 linewidth=1.4)), ("target plate", _plates(layout),
                                   dict(linewidth=3.5)), ("reflecting midplane",
                                                          _mirrors(layout),
                                                          dict(linestyle=":",
                                                               linewidth=2.0)))
  for label, faces, style in lines:
    if faces:
      ax.add_collection(
          LineCollection(faces, colors=_INK, zorder=5, label=label, **style))
      key.append(Line2D([], [], color=_INK, label=label, **style))
  wall = io.read_geqdsk_limiter(geqdsk) if geqdsk else None
  if wall is not None:
    ax.plot(wall[:, 0], wall[:, 1], color=_WALL, linewidth=1.0, zorder=0)
    key.append(Line2D([], [], color=_WALL, linewidth=1.0, label="wall"))

  blocks = [
      Patch(facecolor=REGION_COLORS[layout.region[b]],
            edgecolor=REGION_COLORS[layout.region[b]],
            alpha=0.6,
            label=f"b{b}  {block_title(layout, b)}  "
            f"{nd.shape[0] - 1} × {nd.shape[1] - 1}")
      for b, nd in enumerate(layout.nodes)
  ]
  shown = ("every cell edge" if tuple(stride) == (1, 1) else
           f"{_nth(stride[0])} flux surface from the separatrix, "
           f"{_nth(stride[1])} θ line; block edges always")
  fig.legend(handles=key,
             loc="outside right upper",
             frameon=False,
             title=textwrap.fill(f"lines drawn: {shown}", 38),
             alignment="left")
  fig.legend(handles=blocks,
             loc="outside right lower",
             frameon=False,
             title="blocks: ψ × θ cells",
             alignment="left")
  ncells = sum((nd.shape[0] - 1) * (nd.shape[1] - 1) for nd in layout.nodes)
  domain = "half domain" if layout.half_domain else "full domain"
  # the title over the plane only (the legends' column starts at the top),
  # wrapped to its width at about 0.6 em per character
  chars = max(24, int(width * 72 / (0.6 * 12)))
  ax.set_title(textwrap.fill(title or name, chars) +
               f"\n{layout.num_blocks} blocks · {ncells:,} cells · {domain}",
               fontsize=12,
               color=_INK)
  ax.set_xlim(*rlim)
  ax.set_ylim(*zlim)
  ax.set_aspect("equal", adjustable="box")
  ax.set_xlabel("R (m)")
  ax.set_ylabel("Z (m)")

  if saveas:
    fig.savefig(saveas, dpi=300, bbox_inches="tight", pad_inches=0.15)
  if not no_show:
    plt.show()
  return fig
