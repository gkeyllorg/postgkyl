"""Locate samples within cells: centers of a nodal grid and Gauss points."""

from __future__ import annotations

import numpy as np


def gauss_points(edges: np.ndarray, count: int = 2) -> np.ndarray:
  """``count`` Gauss-Legendre points in each cell, in order."""
  edges = np.asarray(edges, dtype=float)
  reference, _ = np.polynomial.legendre.leggauss(count)
  centers = 0.5 * (edges[:-1] + edges[1:])
  return np.ravel(centers[:, None] + 0.5 * np.diff(edges)[:, None] * reference)


def sample_coordinates(coord: np.ndarray, count: int) -> np.ndarray:
  """Locate ``count`` samples on a separable point or cell-edge axis.

  Coordinates matching the sample count are already point locations. One
  extra coordinate denotes cell edges, whose samples live at the midpoints.
  No domain extent is inferred beyond the supplied coordinates.
  """
  coord = np.asarray(coord)
  if coord.ndim != 1:
    raise ValueError("sample coordinates require a one-dimensional axis")
  if len(coord) == count:
    return coord
  if len(coord) == count + 1:
    return 0.5 * (coord[:-1] + coord[1:])
  raise ValueError(
      f"coordinate count {len(coord)} must match {count} samples or "
      f"{count + 1} cell edges")


def nodal_to_cell_centered_grid(grid: list[np.ndarray],
                                cells: np.ndarray,
                                meshgrid: bool = False) -> list[np.ndarray]:
  """Return the cell-centered grid corresponding to a nodal (edge) grid.

  Args:
    grid: List of NumPy arrays giving the nodal grid coordinates.
    cells: Number of cells in each dimension.
    meshgrid: If ``True`` and the coordinates are 1-D, return an
      ij-indexed meshgrid instead of the plain 1-D per-axis arrays.

  Returns:
    List of NumPy arrays giving the cell-centered grid coordinates.

  Raises:
    ValueError: If ``grid`` and ``cells`` disagree on the number of
      dimensions, or an axis is neither nodal nor already cell-centered.
  """
  num_dims = len(grid)
  grid_out = []
  if num_dims != len(cells):
    raise ValueError("Number dimensions for 'grid' and 'values' doesn't match")
  for d in range(num_dims):
    if len(grid[d].shape) == 1:
      grid_out.append(sample_coordinates(grid[d], cells[d]))
    else:
      if grid[d].shape[d] == cells[d]:
        grid_out.append(grid[d])
      elif grid[d].shape[d] == cells[d] + 1:
        if num_dims == 1:
          grid_out.append(0.5 * (grid[d][:-1] + grid[d][1:]))
        else:
          grid_out.append(0.5 * (grid[d][:-1, :-1] + grid[d][1:, 1:]))
      else:
        raise ValueError("Something is terribly wrong...")

  if meshgrid and num_dims > 1 and all(axis.ndim == 1 for axis in grid_out):
    return list(np.meshgrid(*grid_out, indexing="ij"))

  return grid_out
