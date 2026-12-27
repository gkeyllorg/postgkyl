"""Gkeyll type-4 topology: immutable connectivity, without a field payload."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import struct

from .metadata import unpack_gkyl_metadata

Edge = tuple[int, int, int]
Block = tuple[tuple[Edge, Edge], ...]


@dataclass(frozen=True)
class BlockTopology:
  """Checked block/direction/lower-upper connectivity; edge codes follow Gkeyll."""

  ndim: int
  num_blocks: int
  connections: tuple[Block, ...]

  def __post_init__(self):
    if type(self.ndim) is not int or not 1 <= self.ndim <= 3:
      raise ValueError("topology ndim must be an integer from 1 to 3")
    if type(self.num_blocks) is not int or self.num_blocks < 1:
      raise ValueError("topology num_blocks must be a positive integer")
    if not isinstance(self.connections, tuple) or len(
        self.connections) != self.num_blocks:
      raise ValueError("topology connections do not match num_blocks")
    for block, directions in enumerate(self.connections):
      if not isinstance(directions, tuple) or len(directions) != self.ndim:
        raise ValueError("topology connections do not match ndim")
      for direction, faces in enumerate(directions):
        if not isinstance(faces, tuple) or len(faces) != 2:
          raise ValueError(
              "each topology direction needs lower and upper faces")
        for side, target in enumerate(faces):
          if not isinstance(target, tuple) or len(target) != 3 or any(
              type(v) is not int for v in target):
            raise ValueError(
                "each topology face needs three integer target values")
          bid, axis, edge = target
          if not 1 <= edge <= 5:
            raise ValueError(
                f"invalid edge code {edge} at block {block}, direction {direction}, side {side}"
            )
          if edge != 5 and not (0 <= bid < self.num_blocks
                                and 0 <= axis < self.ndim):
            raise ValueError(
                f"invalid target at block {block}, direction {direction}, side {side}"
            )
    for block, directions in enumerate(self.connections):
      for direction, faces in enumerate(directions):
        for side, (bid, axis, edge) in enumerate(faces):
          if edge == 5:
            continue
          target_side = (edge - 1) // 2
          back_edge = 2 * side + 1 + (edge - 1) % 2
          if self.connections[bid][axis][target_side] != (block, direction,
                                                          back_edge):
            raise ValueError(
                f"nonreciprocal topology connection at block {block}, direction {direction}, side {side}"
            )


def topology_from_metadata(metadata: dict) -> BlockTopology:
  """Parse the flat Gkeyll connectivity in block, direction, side order."""
  if not isinstance(metadata, dict):
    raise ValueError("topology metadata must be a map")
  try:
    ndim, count, raw = (metadata[k]
                        for k in ("ndim", "num_blocks", "connections"))
  except KeyError as error:
    raise ValueError(f"missing topology metadata: {error.args[0]}") from error
  if type(ndim) is not int or not 1 <= ndim <= 3 or type(
      count) is not int or count < 1:
    raise ValueError("invalid topology dimensions or block count")
  if not isinstance(raw, (list, tuple)) or len(raw) != count * ndim * 6:
    raise ValueError(
        "topology connections must contain num_blocks * ndim * 6 integers")
  connections = tuple(
      tuple(
          tuple(
              tuple(raw[((b * ndim + d) * 2 + s) *
                        3:((b * ndim + d) * 2 + s + 1) * 3]) for s in range(2))
          for d in range(ndim)) for b in range(count))
  return BlockTopology(ndim, count, connections)


class GkylTopologyReader:
  """Read type-4 metadata only; no native Gkeyll library is required."""

  def __init__(self, file_name, ctx=None, **kwargs):
    self.file_name = file_name
    self.ctx = ctx if ctx is not None else {}
    self.options = kwargs

  def is_compatible(self):
    with open(self.file_name, "rb") as stream:
      header = stream.read(21)
    return len(header) == 21 and header[:5] == b"gkyl0" and struct.unpack(
        "=Q", header[13:21])[0] == 4

  def preload(self):
    if (any(v is not None for v in self.options.get("axes") or ()) or any(
        self.options.get(k) is not None
        for k in ("comp", "basis_type", "poly_order", "value_form"))):
      raise ValueError(
          "topology files have no field axes, components, or DG basis to override"
      )
    with open(self.file_name, "rb") as stream:
      header = stream.read(29)
      if len(header) != 29 or header[:5] != b"gkyl0":
        raise ValueError("truncated Gkeyll topology header")
      version, kind, size = struct.unpack("=QQQ", header[5:])
      if (version, kind) != (1, 4):
        raise ValueError("expected Gkeyll version 1, file type 4")
      stream.seek(0, 2)
      if size != stream.tell() - 29:
        raise ValueError("topology metadata length does not match file size")
      stream.seek(29)
      payload = stream.read(size)
      if len(payload) != size:
        raise ValueError("topology metadata length does not match file size")
    try:
      metadata = unpack_gkyl_metadata(payload)
    except (ValueError, TypeError) as error:
      raise ValueError(f"invalid topology MessagePack: {error}") from error
    topology = topology_from_metadata(metadata)
    self.ctx.update({
        k: v
        for k, v in metadata.items()
        if k not in ("ndim", "num_blocks", "connections", "_topology",
                     "_load_metadata")
    })
    self.ctx["_topology"] = topology
    self.ctx.setdefault("_load_metadata",
                        {})["file_metadata"] = deepcopy(metadata)

  def load(self):
    return None, None
