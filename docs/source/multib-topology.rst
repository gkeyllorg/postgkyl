Block topology
==============

Gkeyll type-4 files contain dimensions, a block count, and connectivity in their
MessagePack header. They have no field grid or numerical array. Postgkyl reads
them without the native Gkeyll library::

    import postgkyl as pg
    data = pg.load("run-block_topo.gkyl")
    topology = data.topology
    print(topology.ndim, topology.num_blocks)
    print(topology.connections[0])

``connections[block][direction][side]`` is the target triple
``(block, direction, edge_code)``. Side 0 is lower and side 1 is upper.
Codes 1/2 mean target lower with positive/reversed orientation; 3/4 mean target
upper with positive/reversed orientation. Code 5 is a physical boundary, whose
target block and direction are unused. The record is immutable and connections
must be reciprocal. Field operations and field output do not apply to topology.

Inspect a file or draw its connectivity schematic::

    pgkyl run-block_topo.gkyl info
    pgkyl multib_topo --path run-block_topo.gkyl --print
    pgkyl multib_topo --path /runs/case --sim_name run --print
    pgkyl multib_topo --path run-block_topo.gkyl --plot
    pgkyl multib_topo --path run-block_topo.gkyl --print --plot --no_show --save_as topology.pdf

With neither output flag, ``multib_topo`` prints. A directory path requires
``--sim_name``; a file path identifies the topology directly. Python uses the
same canonical function, ``pg.multib_topo(path=..., plot=True)``; plotting returns
a Matplotlib Figure. ``save_as`` (also spelled ``saveas``) and ``no_show``
require plotting.

Rectangles have equal schematic sizes. Automatic placement favors neighboring
faces but does not reconstruct physical positions. Each interface is drawn once,
including periodic connections and self-loops. Routing avoids rectangle
interiors; interface crossings can be necessary. Dashed lines indicate reversed
orientation; orange boundary marks indicate physical faces.

Face labels use block-local coordinates ``z_0``, ``z_1``, and ``z_2``, with
``lo`` and ``up`` for lower and upper faces. In 1D, ``z_0`` is horizontal.
In 2D, directions default to ``0,1`` (horizontal,vertical). For topologies above
2D, plotting requires ``--dirs`` to choose these two directions explicitly::

    pgkyl multib_topo --path run-block_topo.gkyl --plot --dirs 0 2

Python accepts ``pg.multib_topo(path=..., plot=True, dirs=(0, 2))``.
The directions must be distinct and within the topology dimensions. Their order
sets the horizontal and vertical axes; for example, ``--dirs 2 1`` puts ``z_2``
horizontally and ``z_1`` vertically. Connections are drawn only when both their
source and target directions are selected. Other faces and connections are
omitted, and the plot notes the omitted directions. Printing always shows the
complete topology. The outer plot axes are unlabeled because coordinates belong
to each block. The default title is ``<simulation_name> block topology``.

Runnable example
----------------

.. include:: _pairs/21_multib_topo.inc
