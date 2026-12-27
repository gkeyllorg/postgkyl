"""Standalone multiblock topology inspection."""

import builtins
from pathlib import Path

from matplotlib.figure import Figure

from postgkyl.cli_spec import CommandSpec, Execution, ResultPolicy, Section, command
from postgkyl.gdata.gdata import GData
from postgkyl.gdatastate.topology import format_topology
from postgkyl.render.multib_topo import plot_topology


@command(
    CommandSpec(Section.DIAGNOSTICS, Execution.LOAD,
                result=ResultPolicy.SILENT))
def topo(*,
         path: str = ".",
         sim_name: str | None = None,
         print: bool = False,
         plot: bool = False,
         dirs: tuple[int, int] | None = None,
         no_show: bool = False,
         saveas: str | None = None,
         save_as: str | None = None,
         title: str | None = None) -> Figure | None:
  """Print connectivity or draw an automatic block-topology schematic.

  With neither output flag, print the face table. Both flags may be combined.
  Rectangles show connectivity, not physical sizes or positions. Plots of
  topologies with more than two directions require an explicit direction pair.

  Args:
    path: Simulation directory, or the topology file itself.
    sim_name: Simulation prefix; required when path is a directory.
    print: Print dimensions, block count, and the face-by-face connectivity table.
    plot: Draw each block and its selected interfaces in a schematic.
    dirs: Two distinct direction indices, horizontal then vertical; required
      for plots above 2D. CLI syntax: --dirs 0 2. Omitted directions are hidden.
    no_show: Return a plot without opening its window; requires plot.
    saveas: Save the plot to this filename; requires plot.
    save_as: Equivalent spelling of saveas; requires plot.
    title: Optional plot title.

  Returns:
    A Matplotlib Figure when plotting, otherwise None.
  """
  if save_as is not None:
    if saveas is not None and saveas != save_as:
      raise ValueError("saveas and save_as must name the same output file")
    saveas = save_as
  source = Path(path).expanduser()
  if sim_name is not None:
    if source.is_file():
      raise ValueError(
          "sim_name is used with a simulation directory, not a file path")
    source = source / f"{sim_name}-block_topo.gkyl"
  elif source.is_dir():
    raise ValueError("sim_name is required when path is a simulation directory")
  if not plot and (saveas is not None or no_show or dirs is not None):
    raise ValueError("saveas, no_show, and dirs require plot=True (--plot)")
  data = GData(str(source))
  if data.topology is None:
    raise ValueError(f"{source}: expected a type-4 block topology file")
  if print or not plot:
    builtins.print(f"File: {source}")
    builtins.print(format_topology(data.topology), end="")
  if plot:
    return plot_topology(data,
                         dirs=dirs,
                         title=title,
                         no_show=no_show,
                         saveas=saveas)
  return None


__all__ = ["topo"]
