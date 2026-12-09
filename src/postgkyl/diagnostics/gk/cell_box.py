"""A box of cells in a tokamak run's blocks, and a quantity's profiles
across it.

A box is the rectangle of cells between two corner cells in the run's
(psi, theta) index space, its rows inside out (:meth:`~.multib_layout.
MultibLayout.rows`). It may cross block faces where the blocks are aligned
(:func:`~.multib_layout.neighbour`): along psi, from a core or private-flux
block into the SOL block over it; along theta, along the blocks' theta
chain; and both where the blocks make a rectangle, each band of blocks
joined along theta as the innermost is. Where more than one rectangle joins
the two corners (around a closed core), the box is the one holding the
fewest cells. A line is a box one cell wide through all the aligned blocks
along one direction: a theta cell's column of cells across the separatrix,
or a row along its whole chain.

Per frame, :func:`box_profiles` gives

- along psi: each of the box's cell rows, the mean over its theta cells;
- along theta: each of its theta cells, the mean over its rows;

each mean weighting a cell's average by the cell's volume ``int J dx``
(:func:`~.regions.cell_volumes`), cells whose average is not finite left
out. Along a line one cell wide, a profile is that line's cell averages.
Beside each average, its edge values: a row's at its inner and outer psi
faces, a theta cell's at its lower and upper theta faces, each the same
volume mean of the cells' face means (:class:`~.cell_values.CellValues`'
``faces``). A discontinuous solution's jump between two cells is the step
from one cell's edge value to the next one's.

Positions: a row's distance from the separatrix along the box's theta
cells' columns (:func:`column_distances`), a theta cell's length along the
box's rows from the box's lower theta edge, its edges' alike; each the plain mean over the box's other direction. Both paths run
through the faces' middles and the cell centres in turn, so an average sits
halfway between its edges on a straight column or row.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

import numpy as np

from postgkyl.cli_spec import CliType

from .cell_values import CellValues, layout_cell_values, name_list
from .distf import FrameSpec
from .multib_layout import MultibLayout, cell_centres, multib_layout, neighbour
from .regions import cell_volumes

PSI, THETA = 0, 1


@dataclass(frozen=True)
class CellBox:
  """A rectangle of cells across a tokamak run's blocks.

  Attributes:
    blocks: The block of each psi band (inside out) and theta column (in
      theta order): ``blocks[band][column]``.
    rows: Each band's cell rows ``(start, stop)``, inside out.
    cols: Each column's theta cells ``(start, stop)``, in its blocks' order.
  """

  blocks: tuple[tuple[int, ...], ...]
  rows: tuple[tuple[int, int], ...]
  cols: tuple[tuple[int, int], ...]

  def __post_init__(self):
    if (not self.blocks or len(self.blocks) != len(self.rows)
        or any(len(band) != len(self.cols) for band in self.blocks)):
      raise ValueError("CellBox: one band of blocks per row range, each "
                       "with one block per theta range")
    flat = [b for band in self.blocks for b in band]
    if len(set(flat)) != len(flat):
      raise ValueError(f"CellBox: a block appears twice in {self.blocks}")
    if any(not 0 <= a < b for a, b in self.rows + self.cols):
      raise ValueError("CellBox: every range needs 0 <= start < stop; got "
                       f"rows {self.rows}, cols {self.cols}")

  @property
  def shape(self) -> tuple[int, int]:
    """``(rows, theta cells)``."""
    return (sum(b - a for a, b in self.rows), sum(b - a for a, b in self.cols))

  @property
  def row_starts(self) -> tuple[int, ...]:
    """Each band's first row among the box's rows."""
    return tuple(np.cumsum([0] + [b - a for a, b in self.rows[:-1]]).tolist())

  @property
  def col_starts(self) -> tuple[int, ...]:
    """Each column's first theta cell among the box's theta cells."""
    return tuple(np.cumsum([0] + [b - a for a, b in self.cols[:-1]]).tolist())

  def cells(self) -> list[tuple[int, int, int]]:
    """Every cell ``(block, row, theta cell)``, rows inside out: the box's
    rows from the innermost, each in theta order."""
    return [(band[t], i, j) for band, (r0, r1) in zip(self.blocks, self.rows)
            for i in range(r0, r1) for t, (c0, c1) in enumerate(self.cols)
            for j in range(c0, c1)]

  def gather(self, per_block: dict[int, np.ndarray]) -> np.ndarray:
    """The box's cells of per-block cell arrays ``(..., nr, nt)`` (rows
    inside out): ``(..., rows, theta cells)``."""
    return np.concatenate([
        np.concatenate([
            per_block[b][..., r0:r1, c0:c1]
            for b, (c0, c1) in zip(band, self.cols)
        ],
                       axis=-1)
        for band, (r0, r1) in zip(self.blocks, self.rows)
    ],
                          axis=-2)

  def __str__(self) -> str:
    nr, nt = self.shape
    lines = [f"box of {nr} x {nt} cells (rows inside out x theta cells):"]
    for band, (r0, r1) in zip(self.blocks, self.rows):
      lines.append("  rows " + f"{r0}..{r1 - 1}: " +
                   ", ".join(f"block {b} theta {c0}..{c1 - 1}"
                             for b, (c0, c1) in zip(band, self.cols)))
    return "\n".join(lines)


def _walk(conn: np.ndarray, block: int, direction: int,
          steps: int) -> int | None:
  """The block ``|steps|`` aligned faces away along a direction (the sign:
  toward the upper faces or the lower), or ``None``."""
  side = 1 if steps > 0 else 0
  for _ in range(abs(steps)):
    block = neighbour(conn, block, direction, side)
    if block is None:
      return None
  return block


def _grid(layout: MultibLayout, start: int, bands: int,
          turns: int) -> tuple[tuple[int, ...], ...] | None:
  """The blocks of the rectangle reaching ``bands`` psi faces outward and
  ``turns`` theta faces along from ``start``: its bands inside out, each
  in theta order; ``None`` where those blocks make no rectangle."""
  conn = layout.connections
  first = [
      _walk(conn, start, THETA, t) for t in range(min(0, turns),
                                                  max(0, turns) + 1)
  ]
  if None in first:
    return None
  grid = [first]
  for _ in range(bands):
    band = [neighbour(conn, b, PSI, 1) for b in grid[-1]]
    if None in band or any(
        neighbour(conn, a, THETA, 1) != b for a, b in zip(band, band[1:])):
      return None
    grid.append(band)
  flat = [b for band in grid for b in band]
  nodes = layout.nodes
  if (len(set(flat)) != len(flat)
      or any(len({nodes[b].shape[0]
                  for b in band}) > 1 for band in grid)
      or any(len({nodes[b].shape[1]
                  for b in col}) > 1 for col in zip(*grid))):
    return None
  return tuple(tuple(band) for band in grid)


def _inside_out(layout: MultibLayout, cell) -> tuple[int, int, int]:
  """A cell ``(block, file row, theta cell)`` with its row inside out.

  Raises:
    ValueError: The run has no such cell.
  """
  b, i, j = (int(v) for v in cell)
  if not 0 <= b < layout.num_blocks:
    raise ValueError(f"{layout.name} has blocks 0 to "
                     f"{layout.num_blocks - 1}, not {b}")
  nr, nt = (n - 1 for n in layout.nodes[b].shape[:2])
  if not (0 <= i < nr and 0 <= j < nt):
    raise ValueError(f"block {b} has cells i = 0..{nr - 1}, j = 0..{nt - 1}; "
                     f"not ({i}, {j})")
  return b, layout.file_row(b, i), j


def _rectangle(layout: MultibLayout, grid, inner, outer, turns: int) -> CellBox:
  """The box of a grid of blocks from the inner corner (in its first band)
  to the outer one (in its last), ``turns`` theta faces apart."""
  (_, ra, ja), (_, rb, jb) = inner, outer
  nr = [layout.nodes[band[0]].shape[0] - 1 for band in grid]
  nt = [layout.nodes[b].shape[1] - 1 for b in grid[0]]
  if len(grid) == 1:
    rows = ((min(ra, rb), max(ra, rb) + 1), )
  else:
    rows = ((ra, nr[0]), *((0, n) for n in nr[1:-1]), (0, rb + 1))
  if turns == 0:
    cols = ((min(ja, jb), max(ja, jb) + 1), )
  else:
    lo, hi = (ja, jb) if turns > 0 else (jb, ja)
    cols = ((lo, nt[0]), *((0, n) for n in nt[1:-1]), (0, hi + 1))
  return CellBox(grid, rows, cols)


def _line(layout: MultibLayout, cell, direction: int) -> CellBox:
  """The whole line of cells through a cell (block, row inside out, theta
  cell) along a direction: its blocks' aligned neighbours from the line's
  lower end to its upper; a closed ring of blocks once round, in its chain's
  order.

  Raises:
    ValueError: The line's blocks differ in their cells across it.
  """
  b0, i, j = cell
  conn, nodes = layout.connections, layout.nodes
  lower, upper, b = [], [], b0
  while (b := neighbour(conn, b, direction, 0)) not in (None, b0, *lower):
    lower.append(b)
  b = b0
  while (b := neighbour(conn, b, direction,
                        1)) not in (None, b0, *lower, *upper):
    upper.append(b)
  line = lower[::-1] + [b0] + upper
  ring = next((c.blocks
               for c in layout.chains if c.ring and set(c.blocks) == set(line)),
              None)
  if direction == THETA and ring is not None:
    line = list(ring)
  across = 1 - direction  # the cells across the line: theta cells of a psi line
  if len({nodes[b].shape[across] for b in line}) > 1:
    raise ValueError(f"{layout.name}: the blocks {line} along "
                     f"{('psi', 'theta')[direction]} through block {b0} differ "
                     f"in their {('psi', 'theta')[across]} cells")
  full = tuple((0, nodes[b].shape[direction] - 1) for b in line)
  if direction == PSI:
    return CellBox(tuple((b, ) for b in line), full, ((j, j + 1), ))
  return CellBox((tuple(line), ), ((i, i + 1), ), full)


def layout_box(layout: MultibLayout,
               corner,
               opposite=None,
               line: str | None = None) -> CellBox:
  """:func:`box_profiles`' box of a layout already built (not a CLI
  command: it takes a :class:`~.multib_layout.MultibLayout`).

  Args:
    layout: The run's layout.
    corner: One corner cell ``(block, i, j)``, the files' indices.
    opposite: The cell at the opposite corner; ``None``: ``corner``.
    line: ``'psi'`` or ``'theta'``: instead of a box between two corners,
      the whole line of cells through ``corner`` along that direction.

  Raises:
    ValueError: A cell does not exist; both ``opposite`` and ``line`` are
      given; no rectangle of aligned blocks joins the two corners; or the
      line's blocks differ in their cells across it.
  """
  a = _inside_out(layout, corner)
  if line is not None:
    if opposite is not None:
      raise ValueError("a box takes an opposite corner or a line, not both")
    return _line(layout, a, {"psi": PSI, "theta": THETA}[line])
  b = a if opposite is None else _inside_out(layout, opposite)
  n = layout.num_blocks
  turns = [0] + [t for k in range(1, n) for t in (k, -k)]
  best = None
  for inner, outer in ((a, b), (b, a)):
    for bands in range(n):
      for t in turns:
        grid = _grid(layout, inner[0], bands, t)
        if grid is None or grid[-1][t - min(0, t)] != outer[0]:
          continue
        box = _rectangle(layout, grid, inner, outer, t)
        if best is None or np.prod(box.shape) < np.prod(best.shape):
          best = box
  if best is None:
    raise ValueError(
        f"{layout.name}: no box of cells joins block {a[0]} to block {b[0]}: "
        "a box crosses only aligned block faces, along psi from a core or "
        "private-flux block into the SOL block over it, along theta along "
        "the blocks' chain")
  return best


def separatrix_row(layout: MultibLayout, block: int) -> int:
  """The node row a block's distances from the separatrix start from: its
  LCFS row (a block holding closed and open field lines), else a SOL block's
  inner face (row 0), else a core or private-flux block's outer face."""
  m = layout.lcfs_row[block]
  if m is not None:
    return m
  return 0 if layout.region[block] == "sol" else layout.nodes[block].shape[0] - 1


def _path_lengths(faces: np.ndarray,
                  centres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """The lengths along paths through faces' middles and cell centres in turn
  (face 0, cell 0, face 1, ..., face n), from face 0: the cells' ``(n,
  ...)`` and the faces' ``(n + 1, ...)``.

  Args:
    faces: The faces' middles ``(n + 1, ..., 2)`` in (R, Z).
    centres: The cell centres between them ``(n, ..., 2)``.
  """
  path = np.empty((2 * len(centres) + 1, ) + centres.shape[1:])
  path[0::2], path[1::2] = faces, centres
  steps = np.hypot(path[1:, ..., 0] - path[:-1, ..., 0],
                   path[1:, ..., 1] - path[:-1, ..., 1])
  along = np.concatenate(
      [np.zeros((1, ) + steps.shape[1:]),
       np.cumsum(steps, 0)])
  return along[1::2], along[0::2]


def column_distances(nodes: np.ndarray,
                     row: int) -> tuple[np.ndarray, np.ndarray]:
  """Each cell's centre's distance ``(nr, nt)``, and each psi face's middle's
  ``(nr + 1, nt)``, from node row ``row`` along its theta cell's column of
  cells: the path through the column's psi faces' middles and cell centres in
  turn (:func:`~.multib_layout.cell_centres`), negative under that row.

  Args:
    nodes: A block's corner nodes ``(nr + 1, nt + 1, 2)``, rows inside out.
    row: The node row, ``0`` to ``nr``.
  """
  cells, faces = _path_lengths(0.5 * (nodes[:, :-1] + nodes[:, 1:]),
                               cell_centres(nodes))
  return cells - faces[row], faces - faces[row]


def _volume_mean(values: np.ndarray, volumes: np.ndarray,
                 axis: int) -> np.ndarray:
  """The volume-weighted mean along an axis of the cells' values, cells whose
  value or volume is not finite left out (``nan`` where none is left)."""
  ok = np.isfinite(values) & np.isfinite(volumes)
  w = np.where(ok, volumes, 0.0)
  num = np.sum(np.where(ok, values, 0.0) * w, axis=axis)
  den = np.sum(w, axis=axis)
  with np.errstate(divide="ignore", invalid="ignore"):
    return np.where(den != 0, num / den, np.nan)


@dataclass(frozen=True, eq=False)
class BoxProfiles:
  """A quantity's profiles across a box of cells at a run's frames.

  Attributes:
    name: The run's file prefix.
    path: Its directory.
    quantity: The registry quantities summed.
    species: The species summed over, or ``None``.
    box: The box.
    frames: The frame numbers ``(n_f,)``.
    time: Each frame's time (s) ``(n_f,)``.
    distance: Each of the box's rows' distance from the separatrix (m),
      positive outward: the mean over the box's theta cells of the cells'
      :func:`column_distances` from their block's :func:`separatrix_row`.
    distance_edges: Each row's inner and outer psi edges' distances
      ``(rows, 2)``, alike.
    length: Each of the box's theta cells' length (m) along the box's rows
      from its lower theta edge, through the theta faces' middles and the
      cell centres in turn; the mean over the rows.
    length_edges: Each theta cell's lower and upper edges' lengths
      ``(theta cells, 2)``, alike.
    along_psi: Each row's volume mean over the box's theta cells at each
      frame ``(n_f, rows)``, in the registry's units.
    along_theta: Each theta cell's volume mean over the box's rows at each
      frame ``(n_f, theta cells)``.
    psi_edges: Each row's inner and outer edge values ``(n_f, rows, 2)``:
      the volume mean, over the box's theta cells, of the cells' means over
      those psi faces.
    theta_edges: Each theta cell's lower and upper edge values ``(n_f,
      theta cells, 2)``: the volume mean, over the box's rows, of the cells'
      means over those theta faces.
  """

  name: str
  path: str
  quantity: tuple[str, ...]
  species: tuple[str, ...] | None
  box: CellBox
  frames: np.ndarray
  time: np.ndarray
  distance: np.ndarray
  distance_edges: np.ndarray
  length: np.ndarray
  length_edges: np.ndarray
  along_psi: np.ndarray
  along_theta: np.ndarray
  psi_edges: np.ndarray
  theta_edges: np.ndarray

  def __post_init__(self):
    nr, nt = self.box.shape
    nf = len(self.frames)
    want = {
        "time": (nf, ),
        "distance": (nr, ),
        "distance_edges": (nr, 2),
        "length": (nt, ),
        "length_edges": (nt, 2),
        "along_psi": (nf, nr),
        "along_theta": (nf, nt),
        "psi_edges": (nf, nr, 2),
        "theta_edges": (nf, nt, 2)
    }
    for name, shape in want.items():
      a = np.array(getattr(self, name))
      if a.shape != shape:
        raise ValueError(f"BoxProfiles: {name} must be {shape}, got "
                         f"{a.shape}")
    for name in ("frames", *want):
      a = np.array(getattr(self, name))
      a.setflags(write=False)
      object.__setattr__(self, name, a)

  def __str__(self) -> str:
    what = " + ".join(self.quantity) + (f" over {', '.join(self.species)}"
                                        if self.species else "")
    n = len(self.frames)
    lines = [
        f"{self.name}: {what}, volume means across a " + str(self.box),
        (f"frame {self.frames[0]}:" if n == 1 else
         f"{n} frames ({self.frames[0]} to {self.frames[-1]}); at frame "
         f"{self.frames[-1]}:"), "  along psi (each row over the box's theta "
        "cells):", f"  {'row':>4} {'distance (m)':>13} {'value':>13} "
        f"{'inner edge':>13} {'outer edge':>13}"
    ]
    lines += [
        f"  {i:4d} {d:13.5e} {v:13.5e} {e[0]:13.5e} {e[1]:13.5e}"
        for i, (d, v, e) in enumerate(
            zip(self.distance, self.along_psi[-1], self.psi_edges[-1]))
    ]
    lines += [
        "  along theta (each theta cell over the box's rows):",
        f"  {'cell':>4} {'length (m)':>13} {'value':>13} {'lower edge':>13} "
        f"{'upper edge':>13}"
    ]
    lines += [
        f"  {j:4d} {s:13.5e} {v:13.5e} {e[0]:13.5e} {e[1]:13.5e}"
        for j, (s, v, e) in enumerate(
            zip(self.length, self.along_theta[-1], self.theta_edges[-1]))
    ]
    return "\n".join(lines)


def layout_box_profiles(layout: MultibLayout, box: CellBox,
                        cells: CellValues) -> BoxProfiles:
  """:func:`box_profiles` of a layout and a box already built, from the
  quantity's cell averages and face means (holding at least the box's
  blocks); not a CLI command.

  Raises:
    ValueError: ``cells`` holds no face means, or not the box's blocks.
  """
  blocks = {b for band in box.blocks for b in band}
  nodes = layout.nodes
  volumes = box.gather(
      {b: layout.rows(b, cell_volumes(layout, b))
       for b in blocks})[None]
  values = box.gather({b: cells.block(b) for b in blocks})
  # (direction, side, n_f, rows, theta cells)
  faces = box.gather(
      {b: np.moveaxis(cells.block_faces(b), (-2, -1), (0, 1))
       for b in blocks})
  centre, edge = {}, {}
  for b in blocks:
    c, f = column_distances(nodes[b], separatrix_row(layout, b))
    centre[b], edge[b] = c, np.stack([f[:-1], f[1:]])
  # each cell's centre and lower and upper theta faces' middles, (R, Z) first
  points = {
      b:
      np.moveaxis(
          np.stack([
              cell_centres(nodes[b]),
              0.5 * (nodes[b][:-1, :-1] + nodes[b][1:, :-1]),
              0.5 * (nodes[b][:-1, 1:] + nodes[b][1:, 1:])
          ]), -1, 1)
      for b in blocks
  }
  # (rows, theta cells, 2) each; the path runs along theta, so theta first
  mid, lower, upper = np.moveaxis(box.gather(points), 1, -1)
  along, at_faces = _path_lengths(
      np.swapaxes(np.concatenate([lower, upper[:, -1:]], axis=1), 0, 1),
      np.swapaxes(mid, 0, 1))
  return BoxProfiles(
      name=cells.name,
      path=cells.path,
      quantity=cells.quantity,
      species=cells.species,
      box=box,
      frames=cells.frames,
      time=cells.time,
      distance=box.gather(centre).mean(axis=1),
      distance_edges=box.gather(edge).mean(axis=2).T,
      length=along.mean(axis=1),
      length_edges=np.stack([at_faces[:-1], at_faces[1:]], -1).mean(axis=1),
      along_psi=_volume_mean(values, volumes, axis=2),
      along_theta=_volume_mean(values, volumes, axis=1),
      psi_edges=np.moveaxis(_volume_mean(faces[0], volumes, axis=3), 0, -1),
      theta_edges=np.moveaxis(_volume_mean(faces[1], volumes, axis=2), 0, -1))


def box_profiles(quantity: list[str],
                 name: str,
                 corner: tuple[int, int, int],
                 frame: Annotated[FrameSpec, CliType(str)] = ":",
                 *,
                 opposite: tuple[int, int, int] | None = None,
                 line: Literal["psi", "theta"] | None = None,
                 species: list[str] | None = None,
                 path: str = "./",
                 geqdsk: str | None = None,
                 gamma_e: float | None = None,
                 gamma_i: float | None = None) -> BoxProfiles:
  """A quantity across a box of cells of a tokamak run, along psi and along
  theta, at the run's frames.

  The box is the rectangle of cells from ``corner`` to ``opposite`` in the
  run's (psi, theta) cell indices, or the whole ``line`` through ``corner``. It may cross aligned block faces: along
  psi from a core or private-flux block into the SOL block over it (a line
  across the separatrix), along theta along the blocks' chain (into a leg);
  around a closed core, the way holding fewer cells. Along psi, each of the
  box's rows is the volume mean (``int J dx``) of its theta cells' averages;
  along theta, each theta cell is the volume mean of its rows' averages.
  Along a line one cell wide, a profile is that line's cell averages. Each
  average comes with its edge values, the same means of the cells' face
  means, where a discontinuous solution's jumps between cells show.

  The quantity is the sum of the listed registry quantities over the listed
  species, as for :func:`~.cell_values.cell_values`. The rows are placed at
  their distance from the separatrix along the box's columns of cells, the
  theta cells at their length from the box's first along its rows.

  Args:
    quantity: Registry quantities to sum (``quantity_catalog()`` lists
      them): ``['M0']`` the density, ``['temp']`` the temperature (J),
      ``['field']`` the potential.
    name: The run's file prefix (without ``_b<k>``).
    corner: One corner cell ``(block, i, j)``: its block and its psi and
      theta cell indices in the block's files.
    frame: Frame number, comma list, or ``'start:stop[:step]'`` range
      (``':'``: all); frames without the quantity's files are skipped.
    opposite: The cell at the opposite corner; ``None``: ``corner`` (a box of
      one cell).
    line: ``'psi'``: instead of a box between two corners, the whole line of
      cells through ``corner`` along psi, its theta cell's column through
      every aligned block it meets (from a core or private-flux block's inner
      edge across the separatrix to the SOL's outer edge); ``'theta'``: its
      row along the whole chain (target to target, or once round a closed
      core).
    species: Species to sum over; ``None`` for species-independent
      quantities.
    path: Directory holding the run's output.
    geqdsk: The run's equilibrium file, for its layout (see
      :func:`~.multib_layout.multib_layout`).
    gamma_e: The electrons' adiabatic index in the sound-speed quantities
      (``c_s_hot_i``, ``mach_hot_i``); ``None``: their default (1).
    gamma_i: The ions' adiabatic index there; ``None``: their default (3).

  Returns:
    The :class:`BoxProfiles`.

  Raises:
    ValueError: A corner cell does not exist, no rectangle of aligned blocks
      joins the two, both ``opposite`` and ``line`` are given, or as for
      :func:`~.cell_values.cell_values`.
  """
  quantity = name_list(quantity, "quantity")
  species = None if species is None else name_list(species, "species")
  layout = multib_layout(name, path=path, geqdsk=geqdsk)
  box = layout_box(layout, corner, opposite, line)
  cells = layout_cell_values(layout,
                             quantity,
                             frame,
                             species=species,
                             blocks=sorted(
                                 {b
                                  for band in box.blocks
                                  for b in band}),
                             gamma_e=gamma_e,
                             gamma_i=gamma_i,
                             faces=True)
  return layout_box_profiles(layout, box, cells)


__all__ = [
    "BoxProfiles", "CellBox", "box_profiles", "column_distances", "layout_box",
    "layout_box_profiles", "separatrix_row"
]
