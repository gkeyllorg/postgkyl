"""postgkyl's gk_box_profiles, run in the pgkyl environment viewer.json names (the viewer does not import postgkyl):
a quantity across a box of cells, each of its rows averaged over its theta cells and each theta cell over its rows,
saved to an .npz the viewer reads.

    <pgkyl's python> pgkyl_box.py '<json: box_profiles keyword arguments>' OUT

OUT holds BoxProfiles' arrays (frames, time, distance, distance_edges, length, length_edges, along_psi, along_theta,
psi_edges, theta_edges) and its box: cells (n, 3), each
(block, row inside out, theta cell) in CellBox.cells' order; blocks (bands, columns); rows (bands, 2) and cols
(columns, 2), each band's rows and each column's theta cells (start, stop). Nothing here computes: each array is
box_profiles' own."""
import json
import sys

import numpy as np

from postgkyl.diagnostics.gk.cell_box import box_profiles


def main(spec, out):
  p = box_profiles(**json.loads(spec))
  np.savez(out,
           frames=p.frames,
           time=p.time,
           distance=p.distance,
           distance_edges=p.distance_edges,
           length=p.length,
           length_edges=p.length_edges,
           along_psi=p.along_psi,
           along_theta=p.along_theta,
           psi_edges=p.psi_edges,
           theta_edges=p.theta_edges,
           cells=np.array(p.box.cells(), int).reshape(-1, 3),
           blocks=np.array(p.box.blocks, int),
           rows=np.array(p.box.rows, int),
           cols=np.array(p.box.cols, int))


if __name__ == '__main__':
  main(*sys.argv[1:])
