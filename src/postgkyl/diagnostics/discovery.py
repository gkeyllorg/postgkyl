"""Equation-blind output discovery -- Gkeyll's file-naming convention.

The ONE home for "what outputs does this directory hold" (CLAUDE.md,
diagnostics layer). Every equation loader in ``gk/`` and every
program-scale diagnostic (layer 13) resolves files through here, never with
private ``glob`` logic of its own -- doctrine V, one home per fact.

Ported from ``src_bak/postgkyl/loader.py``'s ``find_output_stems`` plus a new
``available_frames`` helper factored out of
``src_bak/postgkyl/gk/gk_quantities/gkquantity.py``'s ``_avail_frames_src``
(the gyrokinetic quantity registry no longer globs on its own -- see
``diagnostics/gk/quantity.py``).
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

from postgkyl import io
from postgkyl.io.naming import output_prefix


def _iter_outputs(path: str, ext: str):
  """Yield each output filename and its parsed identity, without reading it."""
  for fn in glob.glob(f"{path}/*.{ext:s}"):
    if os.path.isfile(fn):
      yield os.path.basename(fn), io.parse_output_name(os.path.basename(fn))


def resolve_output_prefix(name: str,
                          block: int | str | None = None,
                          *,
                          suffix: str = "*.gkyl") -> str:
  """Choose an existing file family's prefix, preferring current names.

  ``name`` includes any directory; ``block='*'`` selects a multiblock family.
  ``suffix`` is the quantity-side discovery pattern. If neither convention
  exists, return the current spelling for a useful missing-file diagnostic.
  Never mix legacy and current files within one resolved family.
  """
  if block is None:
    return output_prefix(name)
  for legacy in (False, True):
    pattern = output_prefix(glob.escape(name), block, legacy=legacy) + suffix
    if any(os.path.isfile(fn) for fn in glob.glob(pattern)):
      return output_prefix(name, block, legacy=legacy)
  return output_prefix(name, block)


def find_output_stems(extensions: str = "gkyl", path: str = ".") -> dict:
  """Map each extension to the sorted unique Gkeyll filename stems in ``path``.

  Frame indices and a trailing ``_restart`` are stripped from each stem by
  :func:`postgkyl.io.parse_output_name` -- the one home for Gkeyll's naming
  convention -- rather than by a private regex here.

  Args:
    extensions: Comma-separated list of file extensions to scan.
    path: Directory to scan.

  Returns:
    A dict mapping each extension to a sorted list of unique stems.
  """
  result = {}
  for ext in extensions.split(","):
    unique = []
    for _, parsed in _iter_outputs(path, ext):
      if parsed.stem not in unique:
        unique.append(parsed.stem)
    result[ext] = sorted(unique)
  return result


def available_frames(stem: str, *, frames: list[int] | None = None) -> set[int]:
  """Set of available frame numbers for a ``<stem><frame>.gkyl`` file family.

  Args:
    stem: The file stem, including any trailing separator before the frame
      number (e.g. ``"path/name-elc_M0_"``).
    frames: Restrict the search to these candidate frame numbers instead of
      globbing the whole directory (cheaper when the caller already has a
      short candidate list).

  Returns:
    The set of frame numbers for which ``<stem><frame>.gkyl`` exists.
  """
  found: set[int] = set()
  if frames:
    candidates = (f"{stem}{f}.gkyl" for f in frames
                  if os.path.isfile(f"{stem}{f}.gkyl"))
  else:
    candidates = glob.glob(f"{glob.escape(stem)}*.gkyl")
  for f in candidates:
    suffix = f[len(stem):-5]
    if suffix.isdigit():
      found.add(int(suffix))
  return found


@dataclass(frozen=True)
class DiagnosticFrames:
  """One diagnostic's (stem's) available-frame summary.

  Attributes:
    frames: Sorted frame numbers found for a framed ``<stem>_<frame>.gkyl``
      file family; empty when none were found (including the frame-less
      and restart-only cases below).
    frameless: True for an individually listed JSON file or a single
      ``<stem>.gkyl`` file carrying no frame index (e.g. ``geo_int_B3``).
  """

  frames: tuple[int, ...]
  frameless: bool = False

  @property
  def count(self) -> int:
    """Number of files this diagnostic represents."""
    return 1 if self.frameless else len(self.frames)


def _format_frames(frames: tuple[int, ...]) -> str:
  """``"0-20"`` for a contiguous run, a bare number for one frame, else the
  frames comma-separated."""
  if not frames:
    return "none found"
  if len(frames) == 1:
    return str(frames[0])
  if frames == tuple(range(frames[0], frames[-1] + 1)):
    return f"{frames[0]}-{frames[-1]}"
  return ", ".join(str(f) for f in frames)


class _AvailFilesReport(dict):
  """The dict ``avail_files()`` returns -- a plain ``dict[str,
  DiagnosticFrames]`` to every Python caller, except for how it prints at
  the CLI edge: the CLI echoes a command's return value via ``repr()``
  (see ``postgkyl.cli.compiler._present``), and the default dict repr is
  not the glance report this command exists for. This renders one aligned
  line per diagnostic instead."""

  def __repr__(self) -> str:
    if not self:
      return "(no .gkyl or .json diagnostics found)"
    width = max(len(stem) for stem in self)
    lines = []
    for stem, summary in self.items():
      if summary.frameless:
        lines.append(f"{stem:<{width}}  1 file")
      else:
        lines.append(f"{stem:<{width}}  {summary.count} frame(s): "
                     f"{_format_frames(summary.frames)}")
    return "\n".join(lines)


def avail_files(path: str = ".",
                sim_name: str | None = None,
                substr: str | None = None) -> dict[str, DiagnosticFrames]:
  """List Gkeyll .gkyl frame families and individual .json files in ``path``.

  Combines output discovery with :func:`available_frames` (which frames each
  stem has) into one glance report: for every stem, the sorted frame numbers
  found and how many files that represents. A stem with no numbered frames
  at all -- a single ``<stem>.gkyl`` file, e.g. a geometry field -- is
  reported as one frame-less file rather than zero frames. JSON files are
  listed individually with their extension, preserving numeric suffixes
  without treating them as frame numbers. File contents are not read.

  Args:
    path: Directory to scan.
    sim_name: If given, only include diagnostics whose parsed simulation
      name equals this.
    substr: If given, only include .gkyl stems or JSON filenames containing
      this substring.

  Returns:
    A dict mapping each .gkyl stem or JSON filename to its
    :class:`DiagnosticFrames` summary, in alphabetical order. Including the
    JSON extension distinguishes it from a .gkyl family with the same stem.
  """
  outputs = set()
  for ext in ("gkyl", "json"):
    for filename, parsed in _iter_outputs(path, ext):
      if sim_name is not None and parsed.sim != sim_name:
        continue
      key = filename if ext == "json" else parsed.stem
      if substr is not None and substr not in key:
        continue
      outputs.add((key, ext))

  report = _AvailFilesReport()
  for key, ext in sorted(outputs):
    if ext == "json":
      report[key] = DiagnosticFrames(frames=(), frameless=True)
      continue
    frames = available_frames(os.path.join(path, f"{key}_"))
    if frames:
      report[key] = DiagnosticFrames(frames=tuple(sorted(frames)))
    elif os.path.isfile(os.path.join(path, f"{key}.gkyl")):
      report[key] = DiagnosticFrames(frames=(), frameless=True)
    else:
      report[key] = DiagnosticFrames(frames=())
  return report
