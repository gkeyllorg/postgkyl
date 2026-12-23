"""Deterministic schematic placement and obstacle-avoiding orthogonal routes."""

from collections import deque
from heapq import heappop, heappush


def layout_blocks(connections, axes):
  """Place equal rectangles on a spaced lattice, packing components separately."""
  rectangles = [None] * len(connections)
  remaining = set(range(len(connections)))
  offset = 0
  while remaining:
    seed = min(remaining)
    positions = {seed: (0, 0)}
    occupied = {(0, 0)}
    pending = deque([seed])
    remaining.remove(seed)
    while pending:
      block = pending.popleft()
      x, y = positions[block]
      for direction, faces in enumerate(connections[block]):
        if axes[direction] not in ("x", "z"):
          continue
        for side, (target, target_axis, edge) in enumerate(faces):
          if edge == 5 or target not in remaining or axes[target_axis] not in (
              "x", "z"):
            continue
          step = 1 if side else -1
          preferred = (x + step, y) if axes[direction] == "x" else (x, y + step)
          radius = 0
          while True:
            candidates = [(preferred[0] + dx, preferred[1] + dy)
                          for dx in range(-radius, radius + 1)
                          for dy in range(-radius, radius + 1)
                          if abs(dx) + abs(dy) == radius]
            free = sorted(set(candidates) - occupied,
                          key=lambda p:
                          (abs(p[0] - x) + abs(p[1] - y), -p[1], p[0]))
            if free:
              position = free[0]
              break
            radius += 1
          positions[target] = position
          occupied.add(position)
          remaining.remove(target)
          pending.append(target)
    xmin = min(x for x, _ in positions.values())
    ymin = min(y for _, y in positions.values())
    for block, (x, y) in positions.items():
      cx, cy = 4 * (x - xmin + offset), 3 * (y - ymin)
      rectangles[block] = (cx - 1., cy - .6, cx + 1., cy + .6)
    offset += max(x for x, _ in positions.values()) - xmin + 2
  return tuple(rectangles)


def face_port(rectangle, axis, side):
  """Return the face midpoint and outward normal in schematic x/z coordinates."""
  x0, y0, x1, y1 = rectangle
  sign = 1 if side else -1
  if axis == "x":
    return ((x0, x1)[side], (y0 + y1) / 2), (sign, 0)
  return ((x0 + x1) / 2, (y0, y1)[side]), (0, sign)


def segment_hits_rectangle(a, b, rectangle, padding=0.):
  """Test an axis-aligned segment against a rectangle's open interior."""
  x0, y0, x1, y1 = rectangle
  x0, y0, x1, y1 = x0 - padding, y0 - padding, x1 + padding, y1 + padding
  if a[1] == b[1]:
    return y0 < a[1] < y1 and max(min(a[0], b[0]), x0) < min(
        max(a[0], b[0]), x1)
  return x0 < a[0] < x1 and max(min(a[1], b[1]), y0) < min(max(a[1], b[1]), y1)


def route_interfaces(rectangles, ports):
  """Route port pairs around padded rectangles; edge crossings are permitted.

  A rectilinear visibility lattice includes every port, rectangle clearance
  line, and an outer corridor. A* minimizes length with a small bend penalty.
  """
  padding = .25
  stubs = []
  for (a, na), (b, nb) in ports:
    stubs.append(((a[0] + .5 * na[0], a[1] + .5 * na[1]), (b[0] + .5 * nb[0],
                                                           b[1] + .5 * nb[1])))
  xs = {p[0] for pair in stubs for p in pair}
  ys = {p[1] for pair in stubs for p in pair}
  for x0, y0, x1, y1 in rectangles:
    xs.update((x0 - padding, x1 + padding))
    ys.update((y0 - padding, y1 + padding))
  xs.update((min(xs) - 2, max(xs) + 2))
  ys.update((min(ys) - 2, max(ys) + 2))
  xs, ys = sorted(xs), sorted(ys)
  ix, iy = {x: i for i, x in enumerate(xs)}, {y: i for i, y in enumerate(ys)}
  clear = {}
  usage = {}
  routes = []
  for port_pair, (start, finish) in zip(ports, stubs):
    (a, normal), (b, _) = port_pair
    if a == b:
      # A face mapped to itself needs a visible exterior loop, not a zero path.
      nx, ny = normal
      tx, ty = -ny, nx
      routes.append(
          tuple((a[0] + n * nx + t * tx, a[1] + n * ny + t * ty)
                for n, t in ((0, .18), (.5, .18), (1.1, .7), (1.1, -.7),
                             (.5, -.18), (0, -.18))))
      continue
    first = (ix[start[0]], iy[start[1]], 4)
    goal = (ix[finish[0]], iy[finish[1]])
    best = {first: 0.}
    previous = {}
    heap = [(abs(start[0] - finish[0]) + abs(start[1] - finish[1]), 0., first)]
    last = None
    while heap:
      _, cost, node = heappop(heap)
      if cost != best[node]:
        continue
      x, y, heading = node
      if (x, y) == goal:
        last = node
        break
      for direction, (dx, dy) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
        xx, yy = x + dx, y + dy
        if not (0 <= xx < len(xs) and 0 <= yy < len(ys)):
          continue
        edge = tuple(sorted(((x, y), (xx, yy))))
        if edge not in clear:
          clear[edge] = not any(
              segment_hits_rectangle((xs[x], ys[y]), (xs[xx],
                                                      ys[yy]), box, padding)
              for box in rectangles)
        if not clear[edge]:
          continue
        length = abs(xs[x] - xs[xx]) + abs(ys[y] - ys[yy])
        score = cost + length + (.2 if heading not in (4, direction) else
                                 0) + .1 * usage.get(edge, 0)
        target = (xx, yy, direction)
        if score < best.get(target, float("inf")):
          best[target] = score
          previous[target] = node
          estimate = abs(xs[xx] - finish[0]) + abs(ys[yy] - finish[1])
          heappush(heap, (score + estimate, score, target))
    if last is None:
      raise ValueError(
          "could not route topology interface outside block rectangles")
    nodes = [last]
    while nodes[-1] != first:
      nodes.append(previous[nodes[-1]])
    nodes.reverse()
    for left, right in zip(nodes, nodes[1:]):
      edge = tuple(sorted((left[:2], right[:2])))
      usage[edge] = usage.get(edge, 0) + 1
    points = [a] + [(xs[x], ys[y]) for x, y, _ in nodes] + [b]
    reduced = []
    for point in points:
      if reduced and point == reduced[-1]:
        continue
      while len(reduced) >= 2 and (
          (reduced[-2][0] == reduced[-1][0] == point[0]) or
          (reduced[-2][1] == reduced[-1][1] == point[1])):
        reduced.pop()
      reduced.append(point)
    routes.append(tuple(reduced))
  return tuple(routes)
