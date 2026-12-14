"""postgkyl's gk_dt_limits over a run's frames, a chunk of them per call, the rows kept in the viewer's cache file
between calls; run in the pgkyl environment viewer.json names (the viewer does not import postgkyl).

    <pgkyl's python> pgkyl_dtlimits.py '<json spec>' OUT

spec: name, species, path (gk_dt_limits' own); settings (cfl_frac, cfl_frac_omegaH, drifts, diffusivity, as
gk_dt_limits takes them); frames and stamps (every frame the run has written, and what identifies each one's files:
a frame rewritten since is rebuilt); cache (the file kept between calls); count (how many frames this call rebuilds:
the first ones not kept yet).

The cache file and OUT hold, at the frames kept, in the run's order: 'frames', 'stamps' and gk_dt_limits' per-frame
fields (time, dt_cfl, dt_omegaH, cfl_cell, omegaH_at, v_at, 'share|<term>', 'alone|<term>'); over all of them,
postgkyl's steps_taken ('taken'), agreement and reproduced; 'terms' (postgkyl's DT_TERMS), 'species', 'vel_cells' and
'notes' (JSON, as the first call's gk_dt_limits gave them), 'drifts' (its choice, kept for the later calls),
'settings' (JSON: a cache made with other settings is not used), 'total' (frames written) and 'done' (frames kept).
Nothing here computes: each number is postgkyl's own."""
import json
import os
import sys

import numpy as np

from postgkyl.diagnostics.gk.dt_limits import (DT_TERMS, agreement, dt_limits,
                                               reproduced, steps_taken)

FIELDS = ('time', 'dt_cfl', 'dt_omegaH', 'cfl_cell', 'omegaH_at', 'v_at')
META = ('drifts', 'species', 'vel_cells', 'notes')


def per_frame(lim):
  """A DtLimits' per-frame fields, by key (each an array over its frames)."""
  out = {f: np.asarray(getattr(lim, f)) for f in FIELDS}
  out |= {f'share|{n}': v for n, v in lim.share.items()}
  return out | {f'alone|{n}': v for n, v in lim.alone.items()}


def kept(cache, settings):
  """The cache file's rows ((frame, stamp) -> {key: value}) and its META, if it was made with these settings."""
  if not os.path.exists(cache):
    return {}, None
  with np.load(cache) as z:
    if str(z['settings']) != settings:
      return {}, None
    keys = [k for k in z.files if k in FIELDS or '|' in k]
    rows = {
        (int(k), int(s)): {
            key: z[key][i]
            for key in keys
        }
        for i, (k, s) in enumerate(zip(z['frames'], z['stamps']))
    }
    return rows, {k: z[k] for k in META}


def main(spec, out):
  spec = json.loads(spec)
  st = spec['settings']
  settings = json.dumps(st, sort_keys=True)
  written = [(int(k), int(s)) for k, s in zip(spec['frames'], spec['stamps'])]
  rows, meta = kept(spec['cache'], settings)
  todo = [k for k, s in written if (k, s) not in rows][:spec['count']]
  if todo:
    # auto: postgkyl's choice on the first call, then that choice
    drifts = st['drifts'] if meta is None else 'on' if meta['drifts'] else 'off'
    lim = dt_limits(spec['name'],
                    spec['species'],
                    path=spec['path'],
                    frame=','.join(str(k) for k in todo),
                    cfl_frac=st['cfl_frac'],
                    cfl_frac_omegaH=st['cfl_frac_omegaH'],
                    drifts=drifts,
                    diffusivity=st['diffusivity'])
    if meta is None:
      meta = dict(drifts=np.array(lim.drifts),
                  species=np.array(json.dumps(lim.species)),
                  vel_cells=np.array(json.dumps(lim.vel_cells)),
                  notes=np.array(json.dumps(lim.notes)))
    stamp = dict(written)
    new = per_frame(lim)
    for i, k in enumerate(lim.frames):
      rows[(int(k), stamp[int(k)])] = {key: v[i] for key, v in new.items()}
  order = [f for f in written if f in rows]
  arrays = {
      'frames': np.array([k for k, _ in order], dtype=int),
      'stamps': np.array([s for _, s in order], dtype=np.int64)
  }
  for key in (rows[order[0]] if order else ()):
    arrays[key] = np.array([rows[f][key] for f in order])
  if order:
    taken = steps_taken(os.path.join(spec['path'], f'{spec["name"]}-dt.gkyl'),
                        arrays['time'])
    agreed = agreement(arrays['frames'], taken, arrays['dt_cfl'],
                       arrays['dt_omegaH'])
    arrays |= dict(taken=taken,
                   agreement=np.array(agreed),
                   reproduced=np.array(reproduced(agreed)),
                   **meta)
  arrays |= dict(terms=np.array(DT_TERMS),
                 settings=np.array(settings),
                 total=np.array(len(written)),
                 done=np.array(len(order)))
  os.makedirs(os.path.dirname(spec['cache']), exist_ok=True)
  tmp = f"{spec['cache']}.{os.getpid()}.tmp.npz"  # its own: two writers (a run left and opened again) never share one
  np.savez(tmp, **arrays)
  os.replace(tmp, spec['cache'])
  np.savez(out, **arrays)


if __name__ == '__main__':
  main(*sys.argv[1:])
