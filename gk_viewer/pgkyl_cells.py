"""postgkyl's gk_cell_values, run in the pgkyl environment viewer.json names (the viewer does not import postgkyl):
the cell averages of sums of registry quantities, one component of each, saved to an .npz the viewer reads.

    <pgkyl's python> pgkyl_cells.py '<json: [{"tag": ..., "components": [direction, ...], cell_values keyword
    arguments}, ...]>' OUT

One run computes several such sums (the viewer's drifts, each on its own, over the same frames): it loads postgkyl
and reads the layout once for all of them. OUT holds, for each tag, '<tag>__frames' (the frames all its components
have) and, for each component d and block b, '<tag>__c{d}_b{b}': the block's cell averages (n_frames, rows, theta
cells), rows inside out (postgkyl's layout). Nothing here computes: each array is cell_values' own."""
import json
import sys

import numpy as np

from postgkyl.diagnostics.gk.cell_values import cell_values


def main(specs, out):
  arrays = {}
  for spec in json.loads(specs):
    tag, components = spec.pop('tag'), spec.pop('components')
    got = {d: cell_values(**spec, direction=d) for d in components}
    first = got[components[0]]
    for d, cv in got.items():
      if not np.array_equal(cv.frames, first.frames):
        raise ValueError(
            f'{tag}: component {d} holds frames {list(cv.frames)}, component '
            f'{components[0]} {list(first.frames)}')
      for b, v in zip(cv.blocks, cv.values):
        arrays[f'{tag}__c{d}_b{b}'] = v
    arrays[f'{tag}__frames'] = first.frames
  np.savez(out, **arrays)


if __name__ == '__main__':
  main(*sys.argv[1:])
