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

The picture is laid out for where it will be shown. ``fontsize`` sets its
text, and its lines thicken in proportion; ``figsize`` is the room it has (a
slide's, say). The legends are measured and go beside the plane or under it,
in one or two columns, wherever the plane comes out largest; the list of
blocks is left out when it would cost the plane more than ``_KEEP_BLOCKS`` of
its size (each block keeps its label on the plane).
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass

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

# Line widths (pt) with text at _FONT_SIZE; drawn x fontsize / _FONT_SIZE.
_FONT_SIZE = 10.0
_WIDTHS = {
    "grid": 0.45,
    "edge": 1.3,
    "separatrix": 1.4,
    "plate": 3.5,
    "midplane": 2.0,
    "wall": 1.0,
    "axes": 0.8,
    "halo": 2.5,  # the white stroke around a block's label
    "leader": 0.6,  # from a label moved off its block to the block
}

# Layout. Lengths in em scale with the text; inches do not.
_PAGE_INCHES = 7.5  # without figsize: the plane's longer side
_MARGIN = 0.1  # inches, around the picture
_GAP_EM = 1.8  # between the plane's axes and a legend, and between legends
_CHAR_EM = 0.6  # a character's width, for wrapping
_KEEP_BLOCKS = 0.7  # the block list stays if the plane keeps this of its size
# A raster file's resolution; text is measured at it too (its glyphs' widths
# vary a little with resolution: a layout measured on the screen's can
# overflow a saved file).
_DPI = 300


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


def _label_box(block: int, em: float) -> np.ndarray:
  """The (width, height) a block's label ``b<k>`` takes with its halo, for
  text whose em is ``em`` (m on the plane)."""
  return np.array([(_CHAR_EM * len(f"b{block}") + 0.5) * em, 1.3 * em])


def _place_labels(layout: MultibLayout, extent, em: float) -> dict:
  """Block -> ``(label, points_at)``: where its label goes, and the point on
  the block a leader line from the label points to (None: the label is on
  the block). ``em``: the labels' text size in metres on the plane; two
  labels clash when their _label_box overlap.

  The blocks are labelled fewest cells in view first (the small ones have
  the fewest places). Candidates, inside the view (kept 4 % of its size,
  and half the label's box, from its edges): the block's _label_spots, then
  all its cells, nearest
  the middle of those in view first; the first that clashes with no label
  placed before. If every one clashes, the label moves off the block to the
  nearest clear point (on rings 2, 3, ... 8 em from its first candidate,
  every 30 degrees; on the nearest ring, the point farthest from other
  labels), pointing back at it; if no point is clear, it stays on the
  candidate farthest from the other labels. No label for a block with no
  cell in view."""
  r0, r1, z0, z1 = extent

  def inside(points, b):
    mr, mz = np.maximum([0.04 * (r1 - r0), 0.04 * (z1 - z0)],
                        _label_box(b, em) / 2)
    return [
        p for p in points
        if r0 + mr <= p[0] <= r1 - mr and z0 + mz <= p[1] <= z1 - mz
    ]

  placed: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}

  def clear(p, b):
    return all(
        np.any(np.abs(p - q) >= (_label_box(b, em) + _label_box(c, em)) / 2)
        for c, (q, _) in placed.items())

  def distance(p):
    return min((np.hypot(*(p - q)) for q, _ in placed.values()), default=np.inf)

  cells = {
      b: inside(_cell_centres(nodes).reshape(-1, 2), b)
      for b, nodes in enumerate(layout.nodes)
  }
  angles = np.radians(np.arange(0, 360, 30))
  rays = np.column_stack([np.cos(angles), np.sin(angles)])
  for b in sorted((b for b in cells if cells[b]), key=lambda b: len(cells[b])):
    middle = np.mean(cells[b], axis=0)
    spots = inside(_label_spots(layout.nodes[b]), b) + sorted(
        cells[b], key=lambda p: np.hypot(*(p - middle)))
    first = next((p for p in spots if clear(p, b)), None)
    if first is not None:
      placed[b] = (first, None)
      continue
    for ring in np.arange(2.0, 8.5, 1.0) * em:
      free = [p for p in inside(spots[0] + ring * rays, b) if clear(p, b)]
      if free:
        placed[b] = (max(free, key=distance), spots[0])
        break
    else:
      placed[b] = (max(spots, key=distance), None)
  return dict(sorted(placed.items()))


def _draw_grid(ax, layout: MultibLayout, stride, scale: float) -> None:
  """Each block's fill, grid lines and edges in its region's colour."""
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
                         linewidths=_WIDTHS["grid"] * scale,
                         zorder=2,
                         label=f"b{b} {region} grid lines"))
      ax.add_collection(
          LineCollection(edges,
                         colors=color,
                         linewidths=_WIDTHS["edge"] * scale,
                         zorder=3,
                         label=f"b{b} {region} edges"))


def _draw_lines(ax, layout: MultibLayout, geqdsk: str | None,
                scale: float) -> list:
  """The separatrix, target plates, reflecting midplane and wall; returns the
  key's handles (the regions shown, then these lines)."""
  key = [
      Patch(facecolor=REGION_COLORS[r],
            edgecolor=REGION_COLORS[r],
            alpha=0.6,
            label=REGION_NAMES[r]) for r in REGION_COLORS
      if any(r == region for b in range(layout.num_blocks)
             for region, _, _ in _region_parts(layout, b))
  ]
  lines = (
      ("separatrix", _separatrix(layout),
       dict(linestyle=(0, (5, 2)), linewidth=_WIDTHS["separatrix"] * scale)),
      ("target plate", _plates(layout),
       dict(linewidth=_WIDTHS["plate"] * scale)),
      ("reflecting midplane", _mirrors(layout),
       dict(linestyle=":", linewidth=_WIDTHS["midplane"] * scale)),
  )
  for label, faces, style in lines:
    if faces:
      ax.add_collection(
          LineCollection(faces, colors=_INK, zorder=5, label=label, **style))
      key.append(Line2D([], [], color=_INK, label=label, **style))
  wall = io.read_geqdsk_limiter(geqdsk) if geqdsk else None
  if wall is not None:
    width = _WIDTHS["wall"] * scale
    ax.plot(wall[:, 0], wall[:, 1], color=_WALL, linewidth=width, zorder=0)
    key.append(Line2D([], [], color=_WALL, linewidth=width, label="wall"))
  return key


@dataclass(frozen=True)
class _Legend:
  """A legend as drawn: its entries, its title and its columns."""
  handles: tuple
  title: str
  ncols: int


@dataclass(frozen=True)
class _Plan:
  """Where the legends go around the plane, and the plane's size there.

  side: "right" of the plane or "below" it; stacked: the legends one over
  the other (else side by side); scale: the plane's inches per metre; size:
  the plane, its axes' labels and the legends together, (width, height) in
  inches; legends: in the order they are laid out, the key first.
  """
  side: str
  stacked: bool
  legends: tuple[_Legend, ...]
  sizes: tuple[tuple[float, float], ...]
  scale: float
  size: tuple[float, float]


def _plan(side: str, stacked: bool, legends, sizes, *, span, room, deco,
          gap: float, cap: float) -> _Plan | None:
  """The plane at the largest scale (at most ``cap`` inches per metre) at
  which it, its axes' labels and the legends fit ``room`` (width, height in
  inches; ``inf``: no limit), the legends on ``side`` and ``stacked`` or not;
  None if they do not fit. ``span``: the view's (R, Z) extent in metres;
  ``deco``: what the axes' ticks and labels take around the plane (left,
  bottom, right, top inches); ``gap``: inches between the axes' labels and
  the legends, and between legends."""
  left, bottom, right, top = deco
  between = gap * (len(sizes) - 1)
  if stacked:
    lw, lh = max(w for w, _ in sizes), sum(h for _, h in sizes) + between
  else:
    lw, lh = sum(w for w, _ in sizes) + between, max(h for _, h in sizes)
  if side == "right":
    pw = room[0] - left - right - gap - lw
    ph = room[1] - top - bottom
    fits = lh <= room[1] - top
  else:
    pw = room[0] - left - right
    ph = room[1] - top - bottom - gap - lh
    fits = lw <= room[0]
  if not fits or pw <= 0 or ph <= 0:
    return None
  scale = min(pw / span[0], ph / span[1], cap)
  pw, ph = scale * span[0], scale * span[1]
  if side == "right":
    size = (left + pw + right + gap + lw, top + max(ph + bottom, lh))
  else:
    size = (max(left + pw + right, lw), top + ph + bottom + gap + lh)
  return _Plan(side, stacked, tuple(legends), tuple(sizes), scale, size)


def _choose(plans) -> _Plan:
  """The plan with the largest plane, the block list kept (a plan with two
  legends) if its plane keeps _KEEP_BLOCKS of the size the plane has with
  the key alone; the first of the planes within 1 % of the largest.

  Raises:
    ValueError: No plan (nothing fits).
  """
  plans = [p for p in plans if p is not None]
  if not plans:
    raise ValueError("The figure size leaves no room for the plane and its "
                     "key at this font size.")
  alone = max((p.scale for p in plans if len(p.legends) == 1), default=0.0)
  pool = [
      p
      for p in plans if len(p.legends) == 2 and p.scale >= _KEEP_BLOCKS * alone
  ] or plans
  best = max(p.scale for p in pool)
  return next(p for p in pool if p.scale >= 0.99 * best)


def _positions(plan: _Plan, deco, span, gap: float):
  """Where ``plan`` puts the plane and the legends, in inches from the
  picture's top left: the plane's axes ``(left, top, width, height)``, and
  each legend's top left. Beside the plane, the legends start at its top;
  under it, they are centred under the plane and its axes' labels."""
  left, bottom, right, top = deco
  pw, ph = plan.scale * span[0], plan.scale * span[1]
  widths = [w for w, _ in plan.sizes]
  row = max(widths) if plan.stacked else sum(widths) + gap * (len(widths) - 1)
  if plan.side == "right":
    axes = (left, top, pw, ph)
    at = (left + pw + right + gap, top)
  else:
    axes = ((plan.size[0] - (left + pw + right)) / 2 + left, top, pw, ph)
    at = ((plan.size[0] - row) / 2, top + ph + bottom + gap)
  anchors = []
  for w, h in plan.sizes:
    anchors.append(at)
    at = (at[0], at[1] + h + gap) if plan.stacked else (at[0] + w + gap, at[1])
  return axes, anchors


def _inches(fig, artist):
  """The artist's extent on the figure, in inches from its lower left."""
  bbox = artist.get_window_extent(fig.canvas.get_renderer())
  return bbox.transformed(fig.dpi_scale_trans.inverted())


def _add_legend(fig, legend: _Legend, fontsize: float, at=(0.0, 1.0)):
  """The legend on the figure, its top left at ``at`` (figure fraction)."""
  return fig.legend(handles=list(legend.handles),
                    title=legend.title,
                    ncols=legend.ncols,
                    loc="upper left",
                    bbox_to_anchor=at,
                    borderaxespad=0.0,
                    borderpad=0.0,
                    frameon=False,
                    fontsize=fontsize,
                    title_fontsize=fontsize,
                    alignment="left")


def _legend_sizes(fig, legends, fontsize: float) -> dict:
  """Legend -> its (width, height) in inches, each drawn and taken away."""
  out = {}
  for legend in legends:
    drawn = _add_legend(fig, legend, fontsize)
    box = _inches(fig, drawn)
    out[legend] = (box.width, box.height)
    drawn.remove()
  return out


def _decorations(fig, ax) -> tuple[float, float, float, float]:
  """What the axes' ticks and labels take around the plane: (left, bottom,
  right, top) inches."""
  renderer = fig.canvas.get_renderer()
  box = ax.get_window_extent(renderer)
  tight = ax.get_tightbbox(renderer)
  return tuple(
      max(0.0, d) / fig.dpi for d in (box.x0 - tight.x0, box.y0 - tight.y0,
                                      tight.x1 - box.x1, tight.y1 - box.y1))


def _wrap(text: str, inches: float, fontsize: float) -> str:
  """The text wrapped to lines about ``inches`` wide."""
  chars = max(12, int(inches * 72 / (_CHAR_EM * fontsize)))
  return "\n".join(textwrap.fill(line, chars) for line in text.split("\n"))


def tokamak_grid(
    name: str,
    *,
    path: str = "./",
    geqdsk: str | None = None,
    stride: tuple[int, int] = (1, 1),
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    fontsize: float = 10.0,
    no_show: bool = False,
    saveas: str | None = None,
) -> plt.Figure:
  """Draw a tokamak run's grid in the poloidal plane, each block in its
  region's colour and labelled.

  Each block is filled lightly and its cell edges drawn in its region's
  colour (core, SOL, private flux), its own edges heavier. The separatrix is
  dashed, the target plates heavy, a half domain's reflecting midplane
  dotted, all in ink. Each block is labelled ``b<k>`` on the plane; a key
  names the regions and lines, and a list names each block, what it is and
  its psi x theta cells.

  The legends go beside the plane or under it, in one or two columns,
  wherever the plane comes out largest in ``figsize``; the block list is
  left out when the plane would keep less than 70 % of its size with it.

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
    figsize: ``(width, height)``: the room the picture has, in inches at the
      size it will be shown (a slide's figure area, say); it is laid out to
      fill as much of it as it can. Default: the plane's longer side 7.5 in,
      the figure as large as the plane and the legends need.
    fontsize: The text's size in points (the title's 2 pt larger). Lines
      thicken in proportion: their widths are set for 10 pt text.
    no_show: Return without opening a plot window.
    saveas: If given, save the figure to this path (raster formats at 300
      dpi), trimmed to what it holds.

  Returns:
    The Figure.

  Raises:
    ValueError: ``stride`` is not two numbers of at least 1, ``figsize`` or
      ``fontsize`` is not positive, or ``figsize`` leaves no room for the
      plane and its key.
  """
  if len(stride) != 2:
    raise ValueError(f"stride takes (psi, theta), not {stride}.")
  if fontsize <= 0:
    raise ValueError(f"fontsize must be positive, not {fontsize}.")
  if figsize is not None and (len(figsize) != 2 or min(figsize) <= 0):
    raise ValueError(f"figsize takes a positive (width, height), "
                     f"not {figsize}.")
  layout = multib_layout(name, path=path, geqdsk=geqdsk)
  every = np.concatenate([nd.reshape(-1, 2) for nd in layout.nodes])
  pad = 0.03 * max(np.ptp(every[:, 0]), np.ptp(every[:, 1]))
  rlim = xlim or (every[:, 0].min() - pad, every[:, 0].max() + pad)
  zlim = ylim or (every[:, 1].min() - pad, every[:, 1].max() + pad)
  extent = (*rlim, *zlim)
  span = (extent[1] - extent[0], extent[3] - extent[2])
  scale = fontsize / _FONT_SIZE
  em = fontsize / 72  # inches

  fig = plt.figure(figsize=figsize or (12.0, 9.0), dpi=_DPI)
  ax = fig.add_axes((0.1, 0.1, 0.5, 0.8))
  _draw_grid(ax, layout, stride, scale)
  key = _draw_lines(ax, layout, geqdsk, scale)
  ax.set_xlim(*rlim)
  ax.set_ylim(*zlim)
  ax.set_aspect("equal", adjustable="box")
  ax.set_xlabel("R (m)", fontsize=fontsize)
  ax.set_ylabel("Z (m)", fontsize=fontsize)
  ax.tick_params(labelsize=fontsize,
                 width=_WIDTHS["axes"] * scale,
                 length=3.5 * scale)
  for spine in ax.spines.values():
    spine.set_linewidth(_WIDTHS["axes"] * scale)

  blocks = tuple(
      Patch(facecolor=REGION_COLORS[layout.region[b]],
            edgecolor=REGION_COLORS[layout.region[b]],
            alpha=0.6,
            label=f"b{b}  {block_title(layout, b)}  "
            f"{nd.shape[0] - 1} × {nd.shape[1] - 1}")
      for b, nd in enumerate(layout.nodes))
  shown = ("every cell edge" if tuple(stride) == (1, 1) else
           f"{_nth(stride[0])} flux surface from the separatrix, "
           f"{_nth(stride[1])} θ line; block edges always")
  # the key's title wrapped to about its entries' width (in characters)
  chars = max(24, 6 + max(len(h.get_label()) for h in key))
  keys = [
      _Legend(tuple(key), textwrap.fill(f"lines drawn: {shown}", n * chars), n)
      for n in ((1, 2) if len(key) >= 4 else (1, ))
  ]
  lists = [
      _Legend(blocks, "blocks: ψ × θ cells", n)
      for n in ((1, 2) if len(blocks) >= 4 else (1, ))
  ]
  sizes = _legend_sizes(fig, keys + lists, fontsize)

  ncells = sum((nd.shape[0] - 1) * (nd.shape[1] - 1) for nd in layout.nodes)
  domain = "half domain" if layout.half_domain else "full domain"
  heading = (f"{title or name}\n"
             f"{layout.num_blocks} blocks · {ncells:,} cells · {domain}")
  suptitle = fig.suptitle(heading, fontsize=fontsize + 2, color=_INK)

  def title_height(width):
    suptitle.set_text(_wrap(heading, width, fontsize + 2))
    return _inches(fig, suptitle).height + 0.6 * _GAP_EM * em

  cap = math.inf if figsize else _PAGE_INCHES / max(span)
  if figsize:
    head = title_height(figsize[0] - 2 * _MARGIN)
    room = (figsize[0] - 2 * _MARGIN, figsize[1] - 2 * _MARGIN - head)
  else:
    room = (math.inf, math.inf)
  gap = _GAP_EM * em
  # twice: the ticks the plane's final size gets may take other room
  for _ in range(2):
    deco = _decorations(fig, ax)
    plan = _choose(
        _plan(side,
              stacked, (k, ) + lst, [sizes[k]] + [sizes[x] for x in lst],
              span=span,
              room=room,
              deco=deco,
              gap=gap,
              cap=cap) for side in ("right", "below")
        for stacked in (True, False) for k in keys
        for lst in [()] + [(x, ) for x in lists] if stacked or lst)
    if figsize:
      width, height = figsize
    else:
      head = title_height(max(plan.size[0], 4.0))
      width = max(plan.size[0], _inches(fig, suptitle).width) + 2 * _MARGIN
      height = plan.size[1] + head + 2 * _MARGIN
    fig.set_size_inches(width, height)
    # the picture centred under the title; inches from the figure's top left
    x0, y0 = (width - plan.size[0]) / 2, _MARGIN + head
    (left, top, pw, ph), anchors = _positions(plan, deco, span, gap)
    ax.set_position(((x0 + left) / width, 1 - (y0 + top + ph) / height,
                     pw / width, ph / height))
  suptitle.set_position((0.5, 1 - _MARGIN / height))
  suptitle.set_verticalalignment("top")
  for legend, (x, y) in zip(plan.legends, anchors):
    _add_legend(fig, legend, fontsize,
                ((x0 + x) / width, 1 - (y0 + y) / height))

  for b, (at, points_at) in _place_labels(layout, extent,
                                          em / plan.scale).items():
    if points_at is not None:
      ax.plot(*np.transpose([at, points_at]),
              color=_INK,
              linewidth=_WIDTHS["leader"] * scale,
              zorder=5.5,
              label=f"b{b} leader")
    ax.text(*at,
            f"b{b}",
            color=_INK,
            fontsize=fontsize,
            ha="center",
            va="center",
            clip_on=True,
            zorder=6,
            path_effects=[
                patheffects.withStroke(linewidth=_WIDTHS["halo"] * scale,
                                       foreground="white")
            ])

  fig.set_dpi(plt.rcParams["figure.dpi"])  # measured; shown at the screen's
  if saveas:
    fig.savefig(saveas, dpi=_DPI, bbox_inches="tight", pad_inches=_MARGIN)
  if not no_show:
    plt.show()
  return fig
