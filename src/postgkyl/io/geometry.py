"""Gkeyll auxiliary geometry filenames and on-disk coordinate layouts.

These conventions are shared by all equation systems. File resolution returns
paths; decoding consumes arrays and metadata, without importing dataset state.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal
import numpy as np

from postgkyl.numerics import gauss_points
from .naming import parse_output_name

# Mirrors enum gkyl_geometry_id in gkeyll/core/zero/gkyl_eqn_type.h.
GKYL_GEOMETRY_ID = (
    "GKYL_GEOMETRY_NONE",
    "GKYL_GEOMETRY_TOKAMAK",
    "GKYL_GEOMETRY_MIRROR",
    "GKYL_GEOMETRY_MAPC2P",
    "GKYL_GEOMETRY_FROMFILE",
)
_MAPC2P_IDX = GKYL_GEOMETRY_ID.index("GKYL_GEOMETRY_MAPC2P")
# Gkeyll's interior geometry files.
_NODES, _MAPC2P = "geo_int_nodes", "geo_int_mapc2p"


@dataclass(frozen=True)
class GeometryFiles:
  """Resolved geometry files; ``tangents`` is Gkeyll's ``geo_int_dxdz``.

  ``faces`` maps a face's normal axis to its ``geo_surf<d>_nodes`` file.
  """

  interior: str
  kind: Literal["nodes", "mapc2p"]
  corner: str | None
  tangents: str | None
  faces: dict[int, str]


def is_geo_mapc2p(ctx: dict) -> bool:
  """Identify Cartesian MAPC2P output; absent metadata has this legacy default."""
  return ctx.get("geometry_type", _MAPC2P_IDX) == _MAPC2P_IDX


def geometry_prefix(file_name: str | None) -> str | None:
  """Return the simulation prefix, including its block index when present."""
  name = parse_output_name(file_name)
  return name.prefix if name is not None else None


def mapc2p_path(prefix: str) -> str:
  """The modal coordinate map written by the simulation with ``prefix``."""
  return f"{prefix}-geo_int_mapc2p.gkyl"


def per_block_path(path: str | None, block: int | None) -> str | None:
  """Substitute a block index for '*' in an explicit geometry path."""
  if path is None or block is None or "*" not in path:
    return path
  return path.replace("*", str(block))


def resolve_geometry_files(file_name: str | None,
                           *,
                           mapc2p: str | None = None,
                           nodes_file: str | None = None) -> GeometryFiles:
  """Find a block's geometry, preferring interior nodes over a modal map.

  Overrides are mutually exclusive. ``mapc2p=''`` requests the inferred modal
  file. A '*' in either override is replaced by the source file's block index.
  Corner and tangent files come from a Gkeyll-named geometry file's own run,
  else from the data's.
  """
  if mapc2p is not None and nodes_file is not None:
    raise ValueError("Pass either mapc2p= or nodes_file=, not both.")

  parsed = parse_output_name(file_name)
  prefix = parsed.prefix if parsed is not None else None
  block = parsed.block if parsed is not None else None
  nodes_file = per_block_path(nodes_file, block)
  mapc2p = per_block_path(mapc2p, block)
  if nodes_file is not None:
    path, kind = nodes_file, "nodes"
  elif mapc2p is not None:
    path = mapc2p or (f"{prefix}-{_MAPC2P}.gkyl" if prefix else None)
    kind = "mapc2p"
  elif prefix is not None:
    path, kind = f"{prefix}-{_NODES}.gkyl", "nodes"
    if not os.path.exists(path):
      path, kind = f"{prefix}-{_MAPC2P}.gkyl", "mapc2p"
  else:
    path, kind = None, "nodes"

  if path is None or not os.path.exists(path):
    raise FileNotFoundError(
        "Could not find a geometry file; pass nodes_file= or mapc2p= explicitly."
    )

  interior = parse_output_name(path)
  names_its_run = interior.quantity in (_NODES, _MAPC2P)
  source = interior.prefix if names_its_run else prefix

  def optional(name: str) -> str | None:
    found = f"{source}-{name}.gkyl" if source is not None else None
    return found if found is not None and os.path.exists(found) else None

  faces = {d: optional(f"geo_surf{d}_nodes") for d in range(3)}
  return GeometryFiles(path, kind, optional("geo_corn_nodes"),
                       optional("geo_int_dxdz"), {
                           d: f
                           for d, f in faces.items() if f is not None
                       })


def geometry_components(
    values: np.ndarray, ctx: dict,
    path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
  """Decode point coordinates as R, Z and optional toroidal angle.

  MAPC2P files hold Cartesian X/Y/Z; other layouts hold R/Z[/phi]. The caller
  supplies point values, evaluating DG coefficients before calling this decoder.
  """
  cartesian = is_geo_mapc2p(ctx)
  required = 3 if cartesian else 2
  if values.ndim < 2 or values.shape[-1] < required:
    kind = "Cartesian X/Y/Z" if cartesian else "R/Z"
    raise ValueError(
        f"Geometry file '{path}' must contain at least {required} {kind} components."
    )
  if cartesian:
    x, y, z = values[..., 0], values[..., 1], values[..., 2]
    return np.sqrt(x**2 + y**2), z, np.arctan2(y, x)
  r, z = values[..., 0], values[..., 1]
  phi = values[..., 2] if values.shape[-1] >= 3 else None
  return r, z, phi


def tangent_components(num_components: int,
                       num_dims: int) -> tuple[tuple[int, int, int], ...]:
  """Indices of each grid axis's tangent, Cartesian X, Y, Z, in geo_int_dxdz.

  The file holds the tangents along x, y and z; a 2-D grid is (x, z).
  """
  if num_components != 9:
    raise ValueError(
        f"Tangent geometry must hold nine components; got {num_components}.")
  axes = {1: (2, ), 2: (0, 2), 3: (0, 1, 2)}[num_dims]
  return tuple((3 * a, 3 * a + 1, 3 * a + 2) for a in axes)


def geometry_coordinates(
    grid: list[np.ndarray],
    values: np.ndarray,
    path: str,
    *,
    edge_axes: tuple[int, ...] = ()) -> list[np.ndarray]:
  """Decode a point file's coordinates: cell edges along ``edge_axes``.

  Elsewhere the points are Gauss points, stored on a 2x-refined grid. Corner
  files use edges on every axis, face files along their normal.
  """
  coords = []
  for dim, axis in enumerate(grid):
    n = values.shape[dim]
    if dim in edge_axes:
      coords.append(np.linspace(axis[0], axis[-1], n))
      continue
    if axis.ndim != 1 or axis.shape[0] != n + 1 or n % 2:
      raise ValueError(f"Unrecognized nodal geometry layout in '{path}'.")
    coords.append(gauss_points(axis[::2]))
  return coords
