"""Dataset state and ownership, without operations or rendering dependencies.

Storage (native Gkeyll or NumPy) is independent of representation (modal
coefficients, packed DG nodes, or ordinary point values). Native arrays expose
read-only views; point consumers validate the representation before using them.
The fluent API and arithmetic dispatch live on the GData subclass.
"""

from __future__ import annotations

from copy import deepcopy
import numbers
import os
from typing import Tuple

import numpy as np

from postgkyl import io  # leaf layer (below); top-level import -- never a cycle
from postgkyl import gpython  # foreign floor (below): GkylArray backend type
from .layout import resolve_basis_split
from .topology import format_topology


class GDataState:
  """Storage + metadata for one dataset. No verbs; no upward imports."""

  def __init__(self,
               file_name: str = "",
               *,
               ctx: dict | None = None,
               tag: str = "default",
               label: str = "",
               value_form: str | None = None,
               basis_type: str | None = None,
               poly_order: int | None = None,
               **read_kwargs):
    self._grid: list | None = None
    self._values: np.ndarray | gpython.GkylArray | None = None
    self.ctx: dict = {}
    if ctx:
      self.ctx.update(deepcopy(ctx))
    self._tag = tag
    self._label = ""
    self._custom_label = label
    self._file_name = str(file_name)
    self.color = None

    if self._file_name:
      self._grid, self._values = io.read(self._file_name,
                                         self.ctx,
                                         value_form=value_form,
                                         basis_type=basis_type,
                                         poly_order=poly_order,
                                         **read_kwargs)
      self._stamp_output_name()
      if self.topology is not None:
        return
      # A dynvector/diagnostic file (no "cells" in ctx: no reader ever stamps
      # one without a spatial grid, e.g. a dynvector time series) has no DG
      # basis to speak of -- basis_type/poly_order/value_form genuinely don't
      # apply, so no defaulting is needed here.
      if self.ctx.get("cells") is not None:
        defaulted = []
        if self.ctx.get("basis_type") is None:
          self.ctx["basis_type"] = "serendipity"
          defaulted.append("basis_type")
        if self.ctx.get("poly_order") is None:
          self.ctx["poly_order"] = 0
          defaulted.append("poly_order")
        if "value_form" not in self.ctx:
          self.ctx["value_form"] = "nodal"
          defaulted.append("value_form")
        if defaulted:
          defaults = self.ctx.setdefault("_load_metadata",
                                         {}).setdefault("defaults", {})
          for key in defaulted:
            defaults[key] = (self.ctx[key],
                             "not specified; spatial data fallback")

      if (self.ctx.get("basis_type") in ("hybrid", "gkhybrid")
          and not self.ctx.get("interpolated", False)):
        cdim, vdim = resolve_basis_split(self.ctx, self.num_dims,
                                         self.values.shape[-1])
        self.ctx.update(num_cdim=cdim, num_vdim=vdim)

  @property
  def topology(self) -> io.BlockTopology | None:
    """The immutable connectivity record for a type-4 file, otherwise None."""
    value = self.ctx.get("_topology")
    return value if isinstance(value, io.BlockTopology) else None

  # -------------------------------------------------------------- identity
  def _stamp_output_name(self) -> None:
    """Record the file's Gkeyll *identity* (sim, block, quantity, frame) in
    ``ctx``, parsed once from its path by :mod:`postgkyl.io.naming`.

    Header metadata wins: only missing keys are filled from the filename,
    preserving any ``frame`` (or other identity) read from the file. Because
    ``clone`` copies ``ctx``, the identity survives every verb, so a
    multiblock family is still recognizable after ``interpolate``/``map_to_torus_rz``
    -- which is what lets terminal verbs draw one field's blocks together
    (see ``gdatastate.collection.group_blocks``).
    """
    name = io.parse_output_name(self._file_name)
    if name is None:
      return
    identity = {"sim": name.sim, "block": name.block, "quantity": name.quantity}
    if name.frame is not None:
      identity["frame"] = name.frame
    inferred = {
        key: val
        for key, val in identity.items() if key not in self.ctx
    }
    self.ctx.update(inferred)
    self.ctx.setdefault("_load_metadata", {})["filename"] = inferred

  @property
  def output_name(self):
    """This dataset's parsed source-file identity (:class:`postgkyl.io.OutputName`),
    or ``None`` when it was never read from disk."""
    return io.parse_output_name(self._file_name)

  # ------------------------------------------------------------------ tags
  def get_tag(self) -> str:
    """Return the short identifier used to select this dataset."""
    return self._tag

  def set_tag(self, tag: str = "") -> None:
    """Replace the dataset tag when ``tag`` is nonempty."""
    if tag:
      self._tag = tag

  tag = property(get_tag, set_tag)

  def get_label(self) -> str:
    """Return the custom label, generated label, or source filename, in order."""
    return self._custom_label or self._label or os.path.basename(
        self._file_name)

  def set_label(self, label: str) -> None:
    """Set the generated display label."""
    self._label = label

  label = property(get_label, set_label)

  @property
  def file_name(self) -> str:
    """Source file path this dataset was loaded from ("" if it was never
    read from disk, e.g. a verb's freshly-computed result)."""
    return self._file_name

  # ------------------------------------------------------------- shape info
  def get_num_cells(self) -> np.ndarray:
    """Return the cell count in each spatial dimension."""
    if self.ctx.get("cells") is not None:
      return np.asarray(self.ctx["cells"])
    if isinstance(self._values, np.ndarray):
      return np.array(self._values.shape[:-1], dtype=np.int64)
    return np.array([], dtype=np.int64)

  num_cells = property(get_num_cells)

  def get_num_comps(self) -> int:
    """Return the stored component-axis size (packed slots for DG data)."""
    if self.ctx.get("num_comps"):
      return int(self.ctx["num_comps"])
    if isinstance(self._values, gpython.GkylArray):
      return self._values.ncomp
    if self._values is not None:
      return int(self._values.shape[-1])
    return 0

  num_comps = property(get_num_comps)

  def get_num_dims(self) -> int:
    """Return the number of spatial dimensions."""
    if self.ctx.get("cells") is not None:
      return len(self.ctx["cells"])
    if isinstance(self._values, np.ndarray):
      return int(self._values.ndim - 1)
    return 0

  num_dims = property(get_num_dims)

  def get_bounds(self) -> Tuple[np.ndarray, np.ndarray]:
    """Return arrays containing the lower and upper spatial bounds."""
    if "lower" in self.ctx and "upper" in self.ctx:
      return np.asarray(self.ctx["lower"]), np.asarray(self.ctx["upper"])
    if self._grid is not None:
      num_dims = self.get_num_dims()
      lo = np.array([self._grid[d].min() for d in range(num_dims)])
      up = np.array([self._grid[d].max() for d in range(num_dims)])
      return lo, up
    return None, None

  bounds = property(get_bounds)

  def get_grid_type(self) -> str:
    """Return the grid classification, defaulting to ``"uniform"``."""
    return self.ctx.get("grid_type", "uniform")

  # --------------------------------------------------------- grid / values
  def get_grid(self) -> list:
    """Return the coordinate array for each spatial dimension."""
    return self._grid

  def set_grid(self, grid: list) -> None:
    """Replace the coordinate arrays and update their stored bounds."""
    self._grid = grid
    # ``len(grid)`` (not ``get_num_dims()``) on purpose: for a gkyl-backed
    # dataset, num_dims reads ctx["cells"], which a dimension-reducing verb
    # (e.g. ``average``) updates via ``_result``'s ctx_updates -- AFTER
    # ``push`` calls this method. Deriving straight from the just-given grid
    # avoids depending on that update having landed yet.
    num_dims = len(grid)
    self.ctx["lower"] = np.array([grid[d].min() for d in range(num_dims)])
    self.ctx["upper"] = np.array([grid[d].max() for d in range(num_dims)])

  grid = property(get_grid, set_grid)

  @property
  def backend(self) -> str:
    """Array storage backend: ``"gkyl"`` or ``"numpy"``."""
    return "gkyl" if isinstance(self._values, gpython.GkylArray) else "numpy"

  @property
  def native(self) -> gpython.GkylArray | None:
    """The native ``GkylArray`` when gkyl-backed; None otherwise. This is the
    handle the modal verbs pass to the Gkeyll kernels."""
    return self._values if isinstance(self._values, gpython.GkylArray) else None

  def get_values(self) -> np.ndarray:
    """Values for *reading*: gkyl-backed data yields a read-only NumPy view of
    the C buffer (valid while this dataset is alive); numpy-backed data yields
    the array itself. Mutation of modal data must go through the kernels."""
    self._require_field()
    if isinstance(self._values, gpython.GkylArray):
      return self._values.view(self.ctx.get("cells"))
    return self._values

  def set_values(self, values) -> None:
    """Replace stored values and update cell/component metadata."""
    self._values = values
    if isinstance(values, gpython.GkylArray):
      # Cell layout is not derivable from the flat native array; it comes from
      # ctx (set by the reader, and carried through metadata-only copies).
      self.ctx["num_comps"] = values.ncomp
    else:
      self.ctx["cells"] = np.array(values.shape[:-1], dtype=np.int64)
      self.ctx["num_comps"] = int(values.shape[-1])

  values = property(get_values, set_values)

  def __getitem__(self, index):
    """Index values using their ordinary NumPy axis order.

    The value layout is ``(*spatial_axes, component)``, so, for example, a
    one-dimensional four-component dataset supports ``data[:, 2:4]``.  This
    deliberately mirrors indexing ``data.values`` rather than treating every
    subscript as a component-only selector.  A component is selected explicitly with ``data[..., 1]``.
    """
    if self._values is None:
      raise ValueError("GData values are not loaded; cannot subscript.")
    return self.get_values()[index]

  def __setitem__(self, index, value) -> None:
    """Assign through NumPy-style indexing on NumPy-backed data.

    Native Gkeyll storage is intentionally read-only from Python; use the
    appropriate operation/kernel, or interpolate first, before mutating it.
    """
    if self._values is None:
      raise ValueError(
          "GData values are not loaded; cannot assign by subscript.")
    if isinstance(self._values, gpython.GkylArray):
      raise ValueError(
          "Cannot assign through indexing to native Gkeyll storage; call "
          ".interpolate() first to obtain mutable NumPy-backed values.")
    self._values[index] = value

  def push(self, grid, values):
    """Set values (updating cell/comp ctx) then the grid (updating bounds)."""
    self.set_values(values)
    self.set_grid(grid)
    return self

  # ------------------------------------------------------------- duplication
  def clone(self, metadata_only: bool = False) -> "GDataState":
    """Deep-copy without re-reading. Builds ``type(self)`` so subclasses
    (e.g. the fluent ``GData``) propagate through every verb result.

    Set ``metadata_only=True`` to omit the grid and values from the copy.
    """
    new = type(self)(tag=self._tag, label=self._custom_label, ctx=self.ctx)
    new.set_label(self._label)
    new._file_name = self._file_name
    new.color = deepcopy(self.color)
    if not metadata_only and self._values is not None:
      dup = (self._values.clone() if isinstance(self._values, gpython.GkylArray)
             else np.array(self._values, copy=True))
      new.push([np.array(g, copy=True) for g in self._grid], dup)
    return new

  def _result(self,
              grid,
              values,
              *,
              inplace: bool = False,
              tag: str | None = None,
              label: str | None = None,
              **ctx_updates):
    """The single 'mutate self vs. emit a new dataset' decision point.

    Every verb funnels its computed ``(grid, values)`` through here. Because
    ``copy`` uses ``type(self)``, the result is the *same* (sub)class as the
    input -- so operations preserve the fluent dataset type. New results
    own independent grid arrays and nested metadata.
    """
    target = self if inplace else self.clone(metadata_only=True)
    target.push(grid if inplace else [np.array(g, copy=True) for g in grid],
                values)
    if tag is not None:
      target.set_tag(tag)
    if label is not None:
      target._custom_label = label
    if ctx_updates:
      target.ctx.update(deepcopy(ctx_updates))
    return target

  # ---------------------------------------------------------- operability
  @property
  def is_interpolated(self) -> bool:
    """True when values are safe for element-wise math: data with no DG
    structure at all (no ``basis_type`` -- plain point values by
    construction), never-modal DG data (``value_form`` is ``nodal``/
    ``quad``), or modal data already run through ``interpolate``
    (``ctx['interpolated']``)."""
    if self.ctx.get("interpolated", False):
      return True
    form = self.ctx.get("value_form")
    if form in ("nodal", "quad"):
      return True
    if form == "modal":
      return False
    return not self.ctx.get("basis_type") and self.backend == "numpy"

  def _require_field(self) -> None:
    """Reject connectivity-only state before interpreting it as field data."""
    if self.topology is not None:
      raise ValueError(
          "Field operations do not apply to block topology; use data.topology or multib_topo."
      )

  def _require_operable(self) -> None:
    """Pointwise math is allowed exactly where the data are point values:
    the NumPy field domain, or the nodal/quad value forms. Modal
    coefficients refuse -- a pointwise operation has no basis-space meaning.
    ``value_form`` applies uniformly regardless of ``backend`` -- it is the
    one fact for "what do these values mean", set once at load time."""
    self._require_field()
    if self._values is None:
      raise ValueError("GData has no values to operate on.")
    if not self.is_interpolated:
      raise ValueError(
          "Cannot do NumPy math on modal DG coefficients. Convert explicitly: "
          ".represent(to='nodal')/.represent(to='quad') "
          "(pointwise, stays native), .apply(fn) "
          "(pointwise via quadrature, projects back to modal), or .interpolate() "
          "(leave for the NumPy field domain).")

  # ----------------------------------------------------- numpy interop (read)
  _HANDLED_TYPES = (numbers.Number, np.ndarray, np.generic)

  def __array__(self, dtype=None):
    """Expose values so ``np.asarray(data)`` / matplotlib accept the dataset.

    This is a pure *reader* (no ``operations``), so it lives on the container; the
    computing operators (``__add__``, ``__array_ufunc__``) live on the fluent
    subclass. Nodal/quad data expose their point values; modal coefficients
    refuse regardless of storage: handing them out as if
    they were point values is a correctness trap."""
    self._require_operable()
    return np.asarray(self.get_values(), dtype=dtype)

  # -------------------------------------------------------------- reporting
  def info(self,
           index: int = 0,
           no_header: bool = False,
           *,
           all: bool = False) -> str:
    """Print current state; ``all`` adds source metadata and load assumptions."""
    if self.topology is not None:
      out = "" if no_header else f"{self.get_label()} ({self.get_tag()}#{index})\n"
      out += format_topology(self.topology, summary=True)
      if all:
        out += self._metadata_sources()
      out += f"File: {self._file_name}\n"
      print(out)
      return out
    values, num_comps = self.get_values(), self.num_comps
    num_dims, num_cells = self.num_dims, self.num_cells
    lo, up = self.bounds
    out = ""
    if not no_header:
      lbl = self.get_label()
      out += f"{lbl}{' ' if lbl else ''}({self.get_tag()}#{index})\n"
    if self.ctx.get("time") is not None:
      out += f"├─ Time: {self.ctx['time']:e}\n"
    if self.ctx.get("frame") is not None:
      out += f"├─ Frame: {self.ctx['frame']:d}\n"
    if self.ctx.get("block") is not None:
      out += f"├─ Block: {self.ctx['block']:d} (sim '{self.ctx.get('sim', '')}')\n"
    out += f"├─ Number of components: {num_comps:d}\n"
    out += f"├─ Number of dimensions: {num_dims:d}\n"
    if lo is not None:
      out += f"├─ Grid: ({self.get_grid_type()})\n"
      for d in range(num_dims):
        branch = "└" if d == num_dims - 1 else "├"
        out += (f"│  {branch}─ Dim {d}: Num. cells: {int(num_cells[d]):d}; "
                f"Lower: {lo[d]:e}; Upper: {up[d]:e}\n")
    if values is not None:
      vmax = np.nanmax(values)
      vmin = np.nanmin(values)
      max_idx = np.unravel_index(np.nanargmax(values), values.shape)
      min_idx = np.unravel_index(np.nanargmin(values), values.shape)
      max_pos = tuple(int(i) for i in max_idx[:num_dims])
      min_pos = tuple(int(i) for i in min_idx[:num_dims])
      out += f"├─ Maximum: {vmax:e} at {max_pos}"
      out += f" component {int(max_idx[-1]):d}\n" if num_comps > 1 else "\n"
      out += f"├─ Minimum: {vmin:e} at {min_pos}"
      out += f" component {int(min_idx[-1]):d}\n" if num_comps > 1 else "\n"
    if self.ctx.get("basis_type"):
      form = self.ctx.get("value_form", "modal")
      if self.ctx.get("interpolated"):
        form = "interpolated"
      elif form == "quad" and self.ctx.get("num_quad"):
        rule = ", Gkeyll nodes" if self.ctx.get("quad_rule") == "gkeyll" else ""
        form = f"quad, num_quad={self.ctx['num_quad']}{rule}"
      out += f"├─ DG: {self.ctx['basis_type']} p{self.ctx.get('poly_order', '?')} ({form})\n"
    if "changeset" in self.ctx or "builddate" in self.ctx:
      out += "├─ Created with Gkeyll:\n"
      if "changeset" in self.ctx:
        out += f"│  ├─ Changeset: {self.ctx['changeset']}\n"
      if "builddate" in self.ctx:
        out += f"│  └─ Build Date: {self.ctx['builddate']}\n"
    geometry_info = [(title, self.ctx[key])
                     for key, title in self._INFO_GEOMETRY_LABELS.items()
                     if key in self.ctx]
    if geometry_info:
      out += "├─ Geometry info:\n"
      for i, (title, value) in enumerate(geometry_info):
        branch = "└" if i == len(geometry_info) - 1 else "├"
        out += f"│  {branch}─ {title}: {value}\n"
    if any(k in self.ctx for k in ("mass", "charge", "gas_gamma", "vdim")):
      out += "├─ Species properties:\n"
      if "mass" in self.ctx:
        out += f"│  ├─ Mass: {self.ctx['mass']:e}\n"
      if "charge" in self.ctx:
        out += f"│  ├─ Charge: {self.ctx['charge']:e}\n"
      if "gas_gamma" in self.ctx:
        out += f"│  ├─ Adiabatic index: {self.ctx['gas_gamma']:e}\n"
      if "vdim" in self.ctx:
        out += f"│  ├─ Velocity dimensions: {self.ctx['vdim']:d}\n"
    input_keys = self.ctx.get("input_metadata_keys", ())
    input_info = {
        key: self.ctx[key]
        for key in input_keys
        if key in self.ctx and key not in self._INFO_HANDLED_CTX_KEYS
    }
    if input_info:
      out += "├─ From input file:\n"
      for i, (key, value) in enumerate(input_info.items()):
        branch = "└" if i == len(input_info) - 1 else "├"
        out += f"│  {branch}─ {key}: {value}\n"
    for key, val in self.ctx.items():
      if key not in self._INFO_HANDLED_CTX_KEYS and key not in input_info:
        out += f"├─ {key}: {val}\n"
    if all:
      out += self._metadata_sources()
    out += "└─ File: " + (self._file_name or "<no file>") + "\n"
    print(out)
    return out

  def _metadata_sources(self) -> str:
    out = ""
    if (provenance := self.ctx.get("_load_metadata")):
      out += "├─ Metadata sources (at load; summary above is current state):\n"
      for key, title in (
          ("file_header", "File header (stored grid and array layout)"),
          ("file_metadata", "File metadata (verbatim keys)"),
          ("context", "Explicit initial context"),
          ("overrides", "Explicit load overrides"),
          ("defaults", "Assumed metadata (inferred/defaulted)"),
          ("filename", "Inferred from filename"),
      ):
        entries = provenance.get(key, {})
        if not entries and key != "file_metadata":
          continue
        if key == "file_metadata" and key not in provenance:
          continue
        out += f"│  ├─ {title}:"
        if not isinstance(entries, dict):
          out += f" {entries!r}\n"
        elif not entries:
          out += " <none>\n"
        else:
          out += "\n"
          for name, value in entries.items():
            if key == "defaults":
              value, reason = value
              out += f"│  │  ├─ {name}: {value!r} ({reason})\n"
            else:
              out += f"│  │  ├─ {name}: {value!r}\n"
    return out

  _INFO_GEOMETRY_LABELS = {
      "geometry_type": "Type",
      "geqdsk_sign_convention": "GEQDSK sign convention",
      "equilibrium_cocos": "Equilibrium COCOS",
      "parallel_coordinate": "Parallel coordinate",
      "tokamak_geo_type": "Tokamak geometry type",
      "geqdsk_file": "GEQDSK file",
      "half_domain": "Half domain",
      "geometry_generator": "Geometry generator",
  }

  # Keys already rendered above; remaining context is shown in the current
  # summary without claiming that it came directly from a file.
  _INFO_HANDLED_CTX_KEYS = frozenset({
      "time",
      "frame",
      "sim",
      "block",
      "quantity",
      "lower",
      "upper",
      "cells",
      "grid_type",
      "poly_order",
      "basis_type",
      "num_comps",
      "value_form",
      "num_quad",
      "quad_rule",
      "interpolated",
      "changeset",
      "builddate",
      "mass",
      "charge",
      "gas_gamma",
      "vdim",
      "_load_metadata",
      "input_metadata_keys",
  }).union(_INFO_GEOMETRY_LABELS)

  # --------------------------------------------------------------- summary
  def _summary(self) -> str:
    if self.topology is not None:
      return f"<{type(self).__name__} topology {self.topology.ndim}D, {self.topology.num_blocks} blocks>"
    if self._values is None:
      return f"<{type(self).__name__} empty | tag '{self._tag}'>"
    cells = tuple(int(c) for c in self.get_num_cells())
    parts = [f"<{type(self).__name__} {cells}", f"{self.num_comps:d} comp"]
    lo, up = self.bounds
    if lo is not None:
      parts.append(" ".join(f"[{lo[d]:g},{up[d]:g}]"
                            for d in range(self.num_dims)))
    value_form = self.ctx.get("value_form", "modal")
    if self.ctx.get("basis_type"):
      dg = str(self.ctx["basis_type"])
      if self.ctx.get("poly_order") is not None:
        dg += f" p{self.ctx['poly_order']}"
      if self.ctx.get("interpolated"):
        dg += " interpolate"
      elif value_form == "modal":
        dg += " modal"
      parts.append(dg)
    if self.backend == "gkyl":
      parts.append("gkyl-native" if value_form ==
                   "modal" else f"gkyl-native ({value_form})")
    parts.append(f"tag '{self._tag}'")
    return " | ".join(parts) + ">"

  def __repr__(self) -> str:
    return self._summary()

  def __str__(self) -> str:
    if self._values is None:
      return self._summary()
    return (f"{self._summary()}\n"
            f"{np.array2string(self.get_values(), threshold=20, edgeitems=2)}")
