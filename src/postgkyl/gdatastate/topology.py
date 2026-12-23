"""Pure presentation and interface identities for checked topology records."""

from postgkyl.io.topology import BlockTopology


def topology_face(direction: int, side: int, *, mathtext: bool = False) -> str:
  """Name a block-local lower/upper face in Postgkyl coordinate notation."""
  subscript = f"{direction}{('lo', 'up')[side]}"
  return f"$z_{{{subscript}}}$" if mathtext else f"z_{subscript}"


def topology_interfaces(topology: BlockTopology):
  """Return each reciprocal interface once, including self-connections."""
  interfaces = []
  for block, directions in enumerate(topology.connections):
    for direction, faces in enumerate(directions):
      for side, (bid, axis, edge) in enumerate(faces):
        source = (block, direction, side)
        target = (bid, axis, (edge - 1) // 2)
        if edge != 5 and source <= target:
          interfaces.append((source, target, edge in (2, 4)))
  return tuple(interfaces)


def format_topology(topology: BlockTopology, *, summary: bool = False) -> str:
  """Describe dimensions and interfaces, optionally including every face."""
  axes = [f"z_{d}" for d in range(topology.ndim)]
  physical = sum(edge == 5 for directions in topology.connections
                 for faces in directions for _, _, edge in faces)
  lines = [
      "Block topology (Gkeyll type 4)",
      f"Dimensions: {topology.ndim} ({', '.join(axes)})",
      f"Blocks: {topology.num_blocks}",
      f"Interfaces: {len(topology_interfaces(topology))}",
      f"Physical boundary faces: {physical}"
  ]
  if not summary:
    lines += [
        f"{'Block':>5}  {'Face':>5}  {'Target block':>17}  {'Target face':>11}  {'Orientation':>11}"
    ]
    for block, directions in enumerate(topology.connections):
      for direction, faces in enumerate(directions):
        for side, (bid, axis, edge) in enumerate(faces):
          face = topology_face(direction, side)
          if edge == 5:
            lines.append(f"{block:5}  {face:>5}  physical boundary")
          else:
            target = topology_face(axis, (edge - 1) // 2)
            orientation = "reversed" if edge in (2, 4) else "positive"
            lines.append(
                f"{block:5}  {face:>5}  {bid:17}  {target:>11}  {orientation:>11}"
            )
  return "\n".join(lines) + "\n"
