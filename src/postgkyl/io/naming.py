"""Gkeyll's output-file naming convention -- the ONE home for reading a
dataset's *identity* out of its path.

Current multiblock files use ``<sim>-b<N>_<quantity>[_<frame>].gkyl``;
legacy files use ``<sim>_b<N>-<quantity>[_<frame>].gkyl``. Single-block
files use ``<sim>-<quantity>[_<frame>].gkyl``. Parsing records the original
convention so sibling paths and stems can be reconstructed without renaming.

This convention is shared by geometry lookup, output discovery, and frame
grouping. It lives in ``io`` because it describes Gkeyll's files and sits below
every consumer: ``gdatastate`` stamps identity into ``ctx`` at load time and
``diagnostics`` builds quantity discovery on top of it.

The parser is *pure*: it never touches the filesystem. ``os.path.exists`` is
the caller's business.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

# Require digits in block tokens; names containing "beta" are ordinary names.
_BLOCK_RE = re.compile(r"^(?P<sim>.*)_b(?P<block>\d+)$")
_CURRENT_BLOCK_RE = re.compile(
    r"^(?P<sim>.*)-b(?P<block>\d+)_(?P<quantity>.+)$")

# The frame index: a trailing "_<digits>" run. Requiring *only* digits is what
# keeps a geometry field like "geo_int_B3" (frame-less) from being read as
# quantity "geo_int_B" at frame 3.
_FRAME_RE = re.compile(r"^(?P<quantity>.*)_(?P<frame>\d+)$")

_RESTART_SUFFIX = "_restart"


def output_prefix(name: str,
                  block: int | str | None = None,
                  *,
                  legacy: bool = False) -> str:
  """Build the path before a quantity, including its separator.

  ``name`` may include a directory. ``block='*'`` builds a discovery pattern.
  Single-block paths are identical in both conventions.
  """
  if block is None:
    return f"{name}-"
  return f"{name}_b{block}-" if legacy else f"{name}-b{block}_"


@dataclass(frozen=True)
class OutputName:
  """The identity of one Gkeyll output file, parsed from its path.

  Attributes:
    directory: The path's directory part ("" for a bare file name).
    sim: The simulation name, with any block token removed.
    block: The multiblock block index, or ``None`` for single-block output.
    quantity: The output name, with any frame index and ``_restart`` removed.
    frame: The frame index, or ``None`` when the name carries none.
    restart: True when the name carried a ``_restart`` suffix.
    legacy_block: True for the older ``_b<N>-`` convention.
  """

  directory: str
  sim: str
  block: int | None
  quantity: str
  frame: int | None
  restart: bool = False
  legacy_block: bool = False

  @property
  def quantity_prefix(self) -> str:
    """Directory and block prefix including the separator before a quantity."""
    name = os.path.join(self.directory,
                        self.sim) if self.directory else self.sim
    return output_prefix(name, self.block, legacy=self.legacy_block)

  @property
  def prefix(self) -> str:
    """Per-block path without the final quantity separator."""
    return self.quantity_prefix[:-1]

  @property
  def stem(self) -> str:
    """Original-style filename without directory, frame, restart or extension."""
    if not self.quantity:
      return os.path.basename(self.prefix)
    return os.path.basename(self.quantity_prefix) + self.quantity

  @property
  def field_key(self) -> tuple:
    """What two files of the **same field on different blocks** share.

    Deliberately excludes ``block`` (and the directory): it is the key
    :func:`postgkyl.gdatastate.collection.group_blocks` partitions a working
    set on.
    """
    return (self.sim, self.quantity, self.frame)


def parse_output_name(path: str | None) -> OutputName | None:
  """Parse a Gkeyll output path into its :class:`OutputName` identity.

  Args:
    path: A file path, e.g. ``"data/sim_b2-elc_M0_7.gkyl"``. May be any
      extension, or none.

  Returns:
    The parsed identity, or ``None`` for an empty/absent path (a dataset a
    verb computed rather than read from disk).

  Notes:
    The split is deliberately total -- every non-empty path parses. A name
    with no ``'-'`` at all (out of convention) yields the whole stem as
    ``sim`` and an empty ``quantity``; the frame index is then taken off the
    ``sim``, since that is the only component there is.
  """
  if not path:
    return None
  directory, base = os.path.split(str(path))
  stem = os.path.splitext(base)[0]

  restart = stem.endswith(_RESTART_SUFFIX)
  if restart:
    stem = stem[:-len(_RESTART_SUFFIX)]

  current = _CURRENT_BLOCK_RE.match(stem)
  block = None
  if current:
    sim_part, quantity = current.group("sim"), current.group("quantity")
    block = int(current.group("block"))
  elif "-" in stem:
    sim_part, quantity = stem.rsplit("-", 1)
  else:
    sim_part, quantity = stem, ""

  # The frame index trails the *last* component of the name -- the quantity
  # normally, the sim itself for a dash-less name.
  tail = quantity or sim_part
  frame = None
  match = _FRAME_RE.match(tail)
  if match:
    tail = match.group("quantity")
    frame = int(match.group("frame"))
  if quantity:
    quantity = tail
  else:
    sim_part = tail

  legacy_block = False
  match = _BLOCK_RE.match(sim_part) if current is None else None
  if match:
    legacy_block = True
    sim_part = match.group("sim")
    block = int(match.group("block"))

  return OutputName(directory=directory,
                    sim=sim_part,
                    block=block,
                    quantity=quantity,
                    frame=frame,
                    restart=restart,
                    legacy_block=legacy_block)
