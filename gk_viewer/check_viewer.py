#!/usr/bin/env python3
"""Checks of the viewer itself (the data layer is check_gkview.py's), with the marimo venv:

  GK_VIEWER_DATA=<data dir> <viewer venv>/bin/python check_viewer.py                    headless + exports
  GK_VIEWER_DATA=<data dir> <viewer venv>/bin/python check_viewer.py --browser CHROME   also the page in a browser
(the data directory's viewer.json must offer 'Sim 1', 'Sim 2' and '2025 re-run'; the checks read those runs)

1. headless: the notebook runs, every tab built (its tab_page), for each simulation; a launch view
   (mo.cli_args) opens where it says; one that does not fit falls back with a note per key;
2. thomson: the reader equals the sim-init workflow's 203899 channel export (n_e and T_e); the beam flattop equals
   the scan's own loop on random traces; Sim 2's profiles carry the Thomson points on each side, n and T rows;
   measured (2026-11-16): CHERS and TRANSP (part_measured's docstring), with a postgkyl venv's python (viewer.json's
   pgkyl) for scipy;
   exports: a state file round-trips and a foreign one is refused; the figure saves as png / pdf / svg (the svg names
   the theme font first); a 10-frame movie is H.264 with 10 frames;
3. --browser: ./view.sh with launch keys (OPEN=0, a fixed port) driven over the DevTools protocol: the launch frame
   and quantity, the view in the address, light by default and the switch, the movie playing with the notebook
   untouched and the open tab's charts following it at full speed, the frame synced on pause, the page drawing a
   frame as plotly does, a click on the movie probing a cell, Save figure writing its file, a reload coming back to
   the view; then a LivePlot alone in a page (no marimo): a lambda_q line hiding where lambda_q is undefined, and
   the plotly fallback following the frames without stalling the page. Server and browser are stopped by process
   group whatever happens.
4. (2026-11-10) labels: the map figures' texts measured exactly (none over another, none off the figure); the plotly
   charts hold no text above the plots but subplot titles and the legend, the legend clear of them; pgkyl: every
   curve of every chart has its command (pgkyl_cmd.py), two of them run and give the viewer's numbers; themes:
   --theme opens a theme's look, its page CSS, the overlay's side-by-side options tinted by row.
5. (2026-11-12) the colour schemes kept in viewer_plots equal their PowerPoint files, where viewer.json's
   "theme_files" names files that are there.
6. (2026-11-13) fonts: every symbol the sources write that a theme font lacks is in Viewer Symbols (fonts/), whose
   files equal a fresh build; the page gets it; matplotlib finds the tracked files before a system copy; no missing
   glyph in text_px or in any theme's notebook. sync: sync.py mirrors Sim 2's run into a stand-in laptop tree (a
   stand-in ssh) and the viewer opens the mirror with its own geqdsk, Thomson file and cache.
7. (2026-11-14) the poloidal plane's extras, on Sim 2: a device picture red inside its wall and blue outside lies
   under the map and (--browser) under the movie where its extent says; the opacity slider redraws it at its value
   without remaking the movie; the half domain shown whole puts every cell's colour at its mirror image (map and
   page); switched off, the picture leaves no trace.
8. (2026-11-14, --browser) the page's layout: the movie's poloidal plane stays in its plot area (every simulation
   in its views, mirrored too, with the device picture, light and dark: nothing but text in the canvas's margins);
   the Options tab's tables fit their panel.
9. (2026-11-16) the lines over the poloidal plane's cells (the separatrix, the wall, the block outlines), each on a
   switch: on Sim 2 each switch draws or takes away pixels along its own line only (mirrored halves too), in the map
   and (--browser) in the movie, which is not made again; all off leaves the map without lines; every map the viewer
   draws takes the switches.
10. (2026-11-16) the grid (every cell edge, curves through the Gauss nodes) and the quantity, each on a switch: on
   ASDEX Upgrade's device run (by path, beside base) and Sim 2 (chords: its surface nodes are zeros, said on the
   plane), the map, and (--browser) TCV's and DIII-D's movies: the grid draws along the cell edges only, the
   quantity inside the cells only, the grid passes through the Gauss nodes and not along the chords.
11. (2026-11-16) blank: with no viewer.json, with "sims": [] and with a simulation whose directory is missing, the
    notebook opens on the empty run with every tab built, its charts and movie empty but whole; with --browser the
    three served, every tab opened in the page, screenshots (--shots); the per-simulation and per-device settings of
    viewer.json (part_schema).
12. (2026-11-17) species: the curves shown, four switches (electrons, ions, simulation, experiment) on every line
    chart of the three simulations (an overlay and the measured profiles drawn): all on, each chart as drawn without
    them; each switch alone off takes exactly the curves the chart says are its own (legend names, hover text, panel
    titles), notes in the panels and in place of the charts it empties; a species by its charge's sign; the notebook
    keeps the switches in its view and hands the page (and its slide downloads) only the curves shown; with
    --browser, Ions clicked off in Sim 2's page and the page reloaded.
13. (2026-11-17) the whole machine view (part_machine): every simulation's poloidal plane offers 'whole machine'
    where the wall or the device picture reaches out of the whole domain's frame, framing all of both; the map at it
    shows them whole; the layout audit (--browser) opens it too.
14. (2026-11-17) themes by device (part_headless, part_themes, part_devices): every simulation opens in its device's
    theme (TCV, ASDEX Upgrade, STEP and DIII-D runs in theirs, NSTX-U's in NSTX-U's); the brand themes (TCV, ASDEX
    Upgrade, STEP: no PowerPoint file) == their cited JSON files, colours and fonts, and open light and dark with every
    tab built; a theme asked for wins and only it goes into the view; a device without a theme opens in the default
    device's; a fresh launch is light, on the newest run's simulation, in its device's theme, after a session dark on
    TCV in another theme; --browser: the page fresh, then TCV by its address, the theme dropdown, the simulation changed in the
    sidebar, a reload. The browser parts that were written for the dark default ask for it (layout, blank), and the
    layout audit adds each device's first view light.
15. (2026-11-19) what sets the time step (part_dtlimits): the CFL and omega_H limits rebuilt from Sim 1's and Sim
    2's frames reproduce every step they took (Sim 1 set by the electrons' parallel streaming, Sim 2 by their mirror
    force); the 2025 re-run, which they do not reproduce, says so; the Time traces tab draws the chart and the note.
    The curves shown (12.) are a dropdown of four choices since, its notes '<choice> not chosen'.
16. (2026-11-19) psi_N, L_theta and the sheath entrance (part_fluxsheath); gk-viewer --path DIR and the sidebar's
    directory field (part_path; --browser: a directory typed into the field opens it).
17. (2026-11-29) discover (part_discover): viewer.json's "discover" patterns add the simulations new under them to its
    "sims" at each launch, in a stand-in base (no data needed).
18. (2026-11-29; 2026-12-10: the page on one screen) screen (part_screen, on this data directory's own simulations):
    a fresh launch on the newest run; dropdowns for the choices of one of a few; the logo black on light pages and
    white on dark ones; --browser: the page fits the window (the movie beside the charts, the play bar along the
    bottom, the settings a drawer, the tabs and their menus), scrolls in a narrow one.
19. (2026-12-02) zoom (part_zoom, on this data directory's newest run with drifts): the key the kernel gives a box
    zoomed into is each view's own for its box; --browser: drag a box on the poloidal plane, Shift-drag, click,
    double-click and the reset button with real mouse events; the zoom kept by a new movie, dropped by another view.
20. (2026-12-04) labels: the map figures for a slide and in a box too; every chart's panels, alone and in pairs, titled
    as the chart shows them. zoom: a map drawn in a box (the exports follow the page's zoom), its arrows' label and
    key clear of other text; --browser: the kernel draws the zoom (the static figure's note), each view keeps its own.
    charts
    (--browser): a chart's zoom kept by the next chart, set aside while its axis is titled otherwise, drawn by the
    downloads, reset by a double-click; every tab's charts and their downloads clear of text overlaps at 1680 and
    1280 px windows.
21. (2026-12-14) reader (part_reader, on files it writes itself): a file gkeyll's parallel writer wrote over a longer
    one (in place: a restart's copied files) reads as the file alone, its extra bytes counted; a file cut short is
    refused by name.
--parts a,b: only those parts (headless, thomson, measured, exports, labels, pgkyl, themes, devices, fonts, sync,
machine, poloidal, lines, grid, blank, species, dtlimits, fluxsheath, path, discover, reader, screen, drifts, zoom, box,
compare, outliers, charts, browser, layout, liveplot, picks).
Exit status: the number of failures.
"""
import argparse
import asyncio
import base64
import contextlib
import datetime
import io
import glob
import importlib.util
import itertools
import json
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
fails = []


def check(ok, what):
  print(('PASS ' if ok else 'FAIL ') + what, flush=True)
  if not ok:
    fails.append(what)


# --------------------------------------------------------------------------------------------------- headless
def headless(cli, texts=None):
  """Run the notebook with launch keys `cli`; returns (defs, {tab: 'ok' | 'failed'}); texts: a dict to fill with each
  tab's HTML."""
  import marimo as mo
  from marimo._runtime.params import CLIArgs
  saved = mo.cli_args
  mo.cli_args = lambda: CLIArgs(cli)
  built = {}
  try:
    spec = importlib.util.spec_from_file_location(
        'gk_viewer', os.path.join(HERE, 'gk_viewer.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    _, defs = m.app.run()
    for name in defs['TABS']:
      txt = str(getattr(defs['tab_page'](name), 'text', ''))
      built[name] = 'failed' if ('traceback' in txt
                                 and 'callout' in txt) else 'ok'
      if texts is not None:
        texts[name] = txt
  finally:
    mo.cli_args = saved
  return defs, built


# the theme each device's runs open in (2026-11-17): the theme of its name; a device without one: the default
# device's (viewer.json's "device", NSTX-U here)
DEVICE_THEMES = {
    'NSTX-U': 'NSTX-U',
    'TCV': 'TCV',
    'ASDEX Upgrade': 'ASDEX Upgrade',
    'DIII-D': 'DIII-D',
    'STEP': 'STEP'
}


def part_headless():
  import gkview as gv
  for lab, _, dflt, _ in gv.SIMS:
    t = time.time()
    d, built = headless({'sim': lab})
    bad = [n for n, v in built.items() if v != 'ok']
    device = gv.sim_settings(lab).device
    theme = DEVICE_THEMES.get(device, DEVICE_THEMES.get(gv.DEVICE, 'NSTX-U'))
    check(
        d['run'].sim == lab and d['run'].name == dflt and not bad
        and len(built) == len(d['TABS']) and d['pal'].theme == theme
        and d['view']['theme'] == '',
        f'{lab}: opens on {dflt}, its last frame {d["k"]}, every tab builds, in {device}\'s theme '
        f'{d["pal"].theme} (light: {not d["pal"].dark}; the view names none) ({time.time() - t:.1f} s){bad or ""}'
    )
  want = {
      'shot': 203899,
      'frame': 15,
      'qty': 'T_elc',
      'mode': 'value',
      'probe': '6,200,7',
      'frames': '0:20',
      'tab': 'Balance & power'
  }
  d, built = headless(want)
  v = d['view']
  check(
      (v['sim'], v['frame'], v['qty'], v['mode'], v['probe'], v['frames'],
       v['tab'])
      == ('Sim 2', 15, 'T_elc', 'value', '6,200,7', '0:20', 'Balance & power')
      and len(d['movie_frames']) == 20 and not d['boot']['notes'],
      f'launch keys {want} open that view (movie: {len(d["movie_frames"])} frames)'
  )
  d, _ = headless({
      'sim': 'Sim 1',
      'run': 'nonesuch',
      'frame': 9999,
      'qty': 'bogus',
      'probe': '99,0,0'
  })
  notes = ' | '.join(d['boot']['notes'])
  check(
      d['run'].name == 'prod_D1_coll' and d['k'] == d['frames'][-1]
      and d['qty_pick'].value == 'n_elc'
      and all(w in notes for w in ('nonesuch', 'bogus', '9999', '99,0,0')),
      f'a launch view that does not fit falls back, a note per key: {notes}')
  # 2026-11-10: blocks, the overlay, the Diffusivity and Options tabs, a single-block run opened with --path
  d, built = headless({
      'sim': 'Sim 2',
      'blocks': '1-3',
      'cmp': '2025 re-run/prod',
      'tab': 'Diffusivity'
  })
  bad = [n for n, v in built.items() if v != 'ok']
  check(
      d['blocks'] == {1, 2, 3} and d['cmp'] is not None
      and d['cmp'].label == '2025 re-run · prod' and d['cmp'].k == 15
      and not bad and not d['boot']['notes'] and d['view']['blocks'] == '1-3'
      and d['view']['cmp'] == '2025 re-run/prod'
      and {'Diffusivity', 'Options'} <= set(built),
      f'blocks 1-3 with the 2025 re-run over Sim 2: the overlay at its frame {d["cmp"].k if d["cmp"] else None} '
      f'(300 us), every tab builds{bad or ""}, the view keeps both')
  d, _ = headless({'sim': 'Sim 1', 'blocks': '99', 'cmp': 'nonesuch/run'})
  notes = ' | '.join(d['boot']['notes'])
  check(
      d['blocks'] is None and d['cmp'] is None and 'blocks' in notes
      and 'nonesuch/run' in notes,
      f'blocks and an overlay that do not fit fall back to none, with notes: {notes}'
  )
  sim2 = gv.open_run(
      os.path.join(gv.BASE,
                   'sims_20261022/sim2_dense_rho09/runs/prod_th02q4_coll'))
  with tempfile.TemporaryDirectory() as tmp:
    sb = os.path.join(tmp, 'single_b2')
    os.makedirs(sb)
    for f in glob.glob(f'{sim2.path}/{sim2.stem}_b2-*.gkyl') + [
        f'{sim2.path}/{sim2.stem}-dt.gkyl'
    ]:
      os.symlink(f, os.path.join(sb, os.path.basename(f).replace('_b2-', '-')))
    saved, gv.CACHE_DIR = gv.CACHE_DIR, os.path.join(tmp, 'cache')
    try:
      d, built = headless({
          'path': sb,
          'cmp': 'Sim 2/prod_th02q4_coll',
          'probe': '0,10,3'
      })
    finally:
      gv.CACHE_DIR = saved
    bad = [n for n, v in built.items() if v != 'ok']
    check(
        d['run'].single and d['run'].path == sb and d['cmp'] is not None
        and d['cmp'].k == d['k'] and not bad and not d['boot']['notes'],
        f'--path: a single-block run (Sim 2 block 2 under single-block names) opens '
        f'with Sim 2 over it, every tab builds{bad or ""}')


# ---------------------------------------------------------------------------------------------------- thomson
def part_thomson():
  import csv
  import gkview as gv
  import thomson
  import viewer_plots as vp
  # the reader against the sim-init workflow's own export of 203899's channels at its TS frame nearest 325 ms
  th = thomson.read(203899)
  ref = os.path.join(gv.BASE, 'nstxu_sim_init_workflow', 'reference_run',
                     'shot203899_ms325',
                     'mpts_fit_channels_exact_geqdsk_rho.csv')
  rows = list(csv.DictReader(open(ref)))
  i = int(np.argmin(np.abs(th.t - 0.325)))
  R = np.array([float(r['RADIUS_M']) for r in rows])
  rel, same = 0.0, True
  for ch, col, unit in ((th.ne, 'FIT_NE_CM3', 1e6), (th.te, 'FIT_TE_KEV', 1e3)):
    want = np.array([
        float(r[col]) * unit if float(r['VALID']) == 1 else np.nan for r in rows
    ])
    rel = max(rel, np.nanmax(np.abs(ch.v[:, i] / want - 1)))
    same &= np.array_equal(R, ch.R) and np.array_equal(np.isnan(want),
                                                       np.isnan(ch.v[:, i]))
  check(
      th.branch == 'TS3' and same and rel < 1e-14,
      f'Thomson reader == the workflow\'s 203899 channel export, n_e and T_e ({th.branch}, frame {i}, '
      f'max rel {rel:.1e})')
  # the flattop rule against the scan's own loop (upstream/elong_tri_range_scan.py), on beam traces with steps,
  # notches and noise
  rng = np.random.default_rng(0)
  agree = 0
  for _ in range(200):
    t = np.linspace(0, 1, 400)
    p = np.clip(
        rng.uniform(1, 6) * ((t > rng.uniform(0.05, 0.3)) &
                             (t < rng.uniform(0.5, 0.95))), 0, None)
    p[rng.integers(0, 400, 3)] -= rng.uniform(0, 1, 3)
    p += rng.normal(0, rng.uniform(0, 0.12), 400)
    sel = [
        i for i in range(len(p))
        if p[i] >= np.max(p) - 0.2 and 15 <= i < len(p) - 15 and all(
            abs(p[j] - p[i]) <= 0.2 for j in range(i - 15, i + 16))
    ]
    want = (t[sel].min(), t[sel].max()) if sel else None
    agree += thomson.flattop(t, p) == want
  check(agree == 200,
        f'beam flattop == the scan\'s loop on {agree}/200 random traces')
  # Sim 2 (203899) draws the Thomson points on its density row, inside the run's span on each side
  lab, d, dflt, _ = gv.SIMS[[s[0] for s in gv.SIMS].index('Sim 2')]
  run = gv.open_run(os.path.join(gv.BASE, d, 'runs', dflt), lab)
  fs = run.frames()
  fr = gv.frame(run, fs[-1])
  t0, t1 = thomson.default_window(th, run.eq_ms / 1e3)
  fig = vp.profiles_figure(run,
                           fr,
                           gv.frame(run, fs[0]),
                           '',
                           'distance',
                           measured=(th, t0, t1))
  cell = _cells(fig)
  pts = {
      cell[tr.xaxis, tr.yaxis]: len(tr.x)
      for tr in fig.data if tr.legendgroup == 'thomson'
  }
  sides = range(1, len(run.layout.stacks) + 1)
  check(
      pts.get((1, 1), 0) > 0 and all(
          (r, c) in pts for r in (1, 2) for c in sides),
      f'Sim 2 profiles: Thomson points on the density and temperature rows, each side ({pts})'
  )


def _cells(fig):
  """{(xaxis, yaxis) of a trace: (row, column)} of a figure made by plotly's make_subplots."""
  grid = fig._grid_ref
  out = {}
  for r in range(1, len(grid) + 1):
    for c in range(1, len(grid[0]) + 1):
      sp = fig.get_subplot(r, c)
      out[sp.xaxis.plotly_name.replace('axis', ''),
          sp.yaxis.plotly_name.replace('axis', '')] = (r, c)
  return out


# ---------------------------------------------------------------------------------- measured profiles (11-16)
# A TRANSP run for part_measured, NOT TRANSP output, made with a postgkyl venv's python (scipy): the variables of a
# real slim TRANSP CDF (argv[1]) and, which the slim copies lack, a SYNTHETIC ND (0.8 NE) and RMAJM (midplane radii
# of the zone boundaries, moving in time), as netCDF-3 classic (argv[2]), leaving out the variables named after
# argv[4:]; then every variable of it as scipy reads it (argv[3], .npz; the units as 'units:<name>')
TRANSP_FIXTURE = r'''
import sys
import numpy as np
from scipy.io import netcdf_file
src, dst, ref, drop = sys.argv[1], sys.argv[2], sys.argv[3], set(sys.argv[4:])
with netcdf_file(src, 'r', mmap=False) as f:
  out = netcdf_file(dst, 'w', version=1)
  out.synthetic = b'gk_viewer check fixture: ND and RMAJM are made up, not TRANSP output'
  for k, n in f.dimensions.items():
    out.createDimension(k, n)
  nb = f.dimensions['XB']
  out.createDimension('RMJSYMB', 2 * nb + 1)
  for name, v in f.variables.items():
    if name not in drop:
      w = out.createVariable(name, v.data.dtype, v.dimensions)
      w[:] = v.data
      for a, val in v._attributes.items():
        setattr(w, a, val)
  t = f.variables['TIME3'].data.astype(float)
  xb = f.variables['XB'].data.astype(float)
  ne = f.variables['NE'].data
  if 'ND' not in drop:
    w = out.createVariable('ND', ne.dtype, ('TIME3', 'X'))
    w[:] = (0.8 * ne).astype(ne.dtype)
    w.units, w.long_name = b'N/CM**3', b'SYNTHETIC: 0.8 NE (a viewer check fixture)'
  if 'RMAJM' not in drop:
    axis = 100 + 3 * np.sin(4 * t)  # cm
    a_out, a_in = 47 + np.cos(3 * t), 68 + 0.5 * np.sin(5 * t)
    shape = 0.75 * xb + 0.25 * xb**2
    R = np.hstack([(axis[:, None] - a_in[:, None] * shape)[:, ::-1], axis[:, None],
                   axis[:, None] + a_out[:, None] * shape])
    w = out.createVariable('RMAJM', np.dtype('>f4'), ('TIME3', 'RMJSYMB'))
    w[:] = R.astype('>f4')
    w.units, w.long_name = b'CM', b'SYNTHETIC: midplane radii (a viewer check fixture)'
  out.close()
with netcdf_file(dst, 'r', mmap=False) as g:
  np.savez(ref, **{k: np.asarray(v.data) for k, v in g.variables.items()},
           **{f'units:{k}': np.array(v._attributes.get('units', b'').decode().strip())
              for k, v in g.variables.items()})
'''
NAMELIST = {  # TRANSP namelists made up for the stand-in archive
    'unset': '! made up for the viewer\'s checks: no lpredict set\nNZONES=40\n',
    'interpretive': 'lpredict_te = 0\nlpredict_ti = 0, lpredict_ne = 0\n',
    'predictive': 'lpredict_te = 0\nlpredict_ti = 0\nlpredict_ne = 0\n~update_time = 0.2\nlpredict_te = 1\n',
}


def _h5_datasets(path, skip=None):
  """{name: value} of every dataset of an HDF5 file, but those under `skip`."""
  import h5py
  out = {}
  with h5py.File(path, 'r') as f:
    f.visititems(lambda n, o: out.__setitem__(n, o[()]) if isinstance(
        o, h5py.Dataset) and not (skip and n.startswith(skip)) else None)
  return out


def _without_transp(src, dst, shot):
  """dst: a copy of the shot file src with no /<shot>/TRANSP group, as Flux's MDSplus dumps are and as a file fetched
  before TRANSP was (the data directory's own copy may hold TRANSP since a later fetch). Returns dst."""
  import shutil
  import h5py
  shutil.copy(src, dst)
  with h5py.File(dst, 'r+') as f:
    if f'{shot}/TRANSP' in f:
      del f[f'{shot}/TRANSP']
  return dst


def _same(a, b):
  try:
    return np.array_equal(a, b, equal_nan=True)
  except TypeError:  # strings
    return np.array_equal(a, b)


def _by_hand(nrow, idx, value, dist, R):
  """Per row with a value: (mean R, mean distance, mean value, count) over the samples idx, in plain loops (the
    definition, against thomson._average)."""
  out = []
  for j in range(nrow):
    got = [(R(j, i), dist(j, i), value(j, i)) for i in idx
           if np.isfinite(value(j, i)) and np.isfinite(dist(j, i))]
    if got:
      out.append([sum(g[q] for g in got) / len(got)
                  for q in range(3)] + [len(got)])
  return np.array(out).reshape(-1, 4)


def part_measured():
  """(2026-11-16) Thomson T_e, CHERS T_i and TRANSP's T_i and n_D (thomson.py, flux_transp.py, fetch_flux.sh): CHERS
    against the sim-init workflow's direct points, its VALID masking, wrong units and axes refused (Thomson left
    standing where CHERS or TRANSP fail); a TRANSP run made up for the check (TRANSP_FIXTURE: the real slim 203899S18
    CDF and a synthetic ND and RMAJM) read as scipy reads it; fetch_flux.sh through a stand-in Flux (part_sync's ssh,
    a banner on stdout; the MDSplus dumps and TRANSP's archive in a temporary directory, the archive with runs that
    each rule step passes over) choosing each shot's run and delivering the files; window means against plain loops;
    the profiles figure's rows, colours and both x modes; the notes for missing sources; the notebook on the files."""
  import csv
  import shutil
  import h5py
  import flux_transp as ft
  import gkview as gv
  import pgkyl_cmd as pc
  import thomson
  import viewer_plots as vp
  wf = os.path.join(gv.BASE, 'nstxu_sim_init_workflow')
  slim = os.path.join(wf, 'data', 'transp', 'NSTU', '16')
  with tempfile.TemporaryDirectory() as tmp:
    # the fixture, and the netCDF-3 reader against scipy on it
    py = os.path.join(os.path.dirname(shutil.which(pc.PGKYL) or pc.PGKYL),
                      'python')
    with open(f'{tmp}/fixture.py', 'w') as f:
      f.write(TRANSP_FIXTURE)
    made = [
        subprocess.run([
            py, f'{tmp}/fixture.py', f'{slim}/203899S18.CDF', f'{tmp}/{nm}.CDF',
            f'{tmp}/{nm}.npz', *drop
        ],
                       capture_output=True,
                       text=True,
                       timeout=300)
        for nm, drop in (('full', ()), ('noND', ('ND', )))
    ]
    if any(p.returncode for p in made):
      check(
          False,
          f'TRANSP fixture: made with {py} (a postgkyl venv: scipy): {[p.stderr[-300:] for p in made]}'
      )
      return
    bad, nvar = [], 0
    for nm in ('full', 'noND'):
      ref, head = np.load(f'{tmp}/{nm}.npz'), ft.netcdf3(f'{tmp}/{nm}.CDF')
      names = [k for k in ref.files if not k.startswith('units:')]
      nvar += len(names)
      bad += [
          f'{nm}:{n}' for n in names if n not in head or not np.array_equal(
              ft.netcdf3_data(f'{tmp}/{nm}.CDF', head[n]), ref[n])
          or str(head[n][2].get('units', '')).strip() != str(ref[f'units:{n}'])
      ] + ([f'{nm}: other names'] if set(names) != set(head) else [])
    check(
        not bad,
        f'TRANSP fixture (the slim 203899S18 CDF + a synthetic ND, RMAJM): flux_transp\'s netCDF-3 reader == '
        f'scipy, values and units, {nvar} variables in 2 files {bad[:4] or ""}')
    # a stand-in Flux: the MDSplus dumps, TRANSP's archive with a run for each step of the rule to pass over
    arch, troot, dest, data = (f'{tmp}/{d}' for d in ('archive', 'transparch',
                                                      'dest', 'data'))
    for d in (arch, f'{troot}/16', data, f'{tmp}/bin'):
      os.makedirs(d)
    # the archive's dumps: the data directory's copies without TRANSP (Flux's MDSplus dumps hold none)
    sources = {
        s: _without_transp(p, f'{arch}/{s}.h5', s)
        for s, p in ((203655, os.path.join(thomson.flux_dir(), '203655.h5')),
                     (203899,
                      os.path.join(thomson.fallback_dir(), '203899.h5')))
    }
    t_old = time.time() - 86400
    runs = {  # run: (its CDF, namelist, TR.MSG, age order)
        '203899S18': ('full', None, None, 0),
        '203899X01': ('full', 'predictive', '', 9),
        '203655A01': ('full', 'unset', ' MCINIT: fine\n', 0),
        '203655A02': ('noND', 'unset', '', 1),
        '203655A03': ('full', 'unset', ' ... TRANSP ABORT ...\n', 2),
        '203655S05': (None, 'interpretive', '', 3),
    }
    for run, (cdf, nl, msg, age) in runs.items():
      base = f'{troot}/16/{run}'
      if cdf:
        os.symlink(f'{tmp}/{cdf}.CDF', f'{base}.CDF')
      if nl is None:  # the real namelist and log
        shutil.copy(f'{slim}/{run}TR.DAT', f'{base}TR.DAT')
        shutil.copy(f'{slim}/{run}TR.MSG', f'{base}TR.MSG')
      else:
        with open(f'{base}TR.DAT', 'w') as f:
          f.write(NAMELIST[nl])
        with open(f'{base}TR.MSG', 'w') as f:
          f.write(msg)
      os.utime(f'{base}TR.DAT', (t_old + 60 * age, t_old + 60 * age))
    with open(f'{tmp}/bin/ssh', 'w') as f:
      f.write(
          STAND_IN_SSH.replace(
              'exec sh -c "$*"',
              'echo "Flux stand-in: welcome"; echo "module: loaded"\nexec sh -c "$*"'
          ))
    os.chmod(f'{tmp}/bin/ssh', 0o755)
    with open(f'{data}/flux.env', 'w') as f:
      f.write(f'FLUX_HOST=stand-in\nFLUX_PY={sys.executable}\n'
              f'FLUX_TOOL={wf}/tools/extract_slim_h5.py\n'
              f'FLUX_TRANSP_ROOT={troot}\nFLUX_H5_ROOT={arch}\n')
    open(f'{tmp}/cm',
         'w').close()  # view.sh --flux's login, as the stand-in keeps one
    env = {k: v for k, v in os.environ.items() if not k.startswith('FLUX_')}
    env.update(GK_VIEWER_DATA=data,
               PATH=f'{tmp}/bin:' + os.environ['PATH'],
               FLUX_CM=f'{tmp}/cm',
               FLUX_DEST=dest,
               TMPDIR=tmp)
    p = subprocess.run(
        ['bash',
         os.path.join(HERE, 'fetch_flux.sh'), '203655', '203899'],
        env=env,
        capture_output=True,
        text=True,
        timeout=900)
    got = {s: f'{dest}/{s}.h5' for s in sources}
    check(
        p.returncode == 0 and all(os.path.exists(g) for g in got.values())
        and 'Flux stand-in: welcome' not in p.stdout + p.stderr
        and '203899: TRANSP 203899S18' in p.stderr,
        f'fetch_flux.sh through a stand-in Flux (banner on stdout; the workflow\'s CSV found from FLUX_TOOL): '
        f'rc {p.returncode}, delivered {sorted(os.listdir(dest)) if os.path.isdir(dest) else None} '
        f'{"" if p.returncode == 0 else p.stderr[-400:]}')
    if p.returncode:
      return
    diff = []
    for s, src in sources.items():
      a, b = _h5_datasets(src), _h5_datasets(got[s], skip=f'{s}/TRANSP')
      diff += [f'{s}: {set(a) ^ set(b)}'] if set(a) != set(b) else []
      diff += [f'{s}: {n}' for n in a if n in b and not _same(a[n], b[n])]
    check(
        not diff,
        f'fetch: Thomson, EFIT01, CHERS (and beam power) == the archive\'s, dataset for dataset, both shots '
        f'{diff[:4] or ""}')
    # the run each shot got, and why
    att = {}
    for s in sources:
      with h5py.File(got[s], 'r') as f:
        g = f[f'{s}/TRANSP']
        att[s] = {k: g.attrs[k] for k in g.attrs}
    txt = lambda v: [thomson._text(x) for x in np.atleast_1d(v)]
    c55, c99 = ' | '.join(txt(att[203655]['considered'])), ' | '.join(
        txt(att[203899]['considered']))
    check(
        thomson._text(att[203899]['run']) == '203899S18'
        and 'workflow' in thomson._text(att[203899]['why'])
        and '203899X01: namelist predictive' in c99
        and txt(att[203899]['predicts']) == ['lpredict_te', 'lpredict_ti']
        and np.allclose(att[203899]['predicts_from'], 0.128287)
        and thomson._text(att[203655]['run']) == '203655A01'
        and 'set no lpredict' in thomson._text(att[203655]['why'])
        and '203655S05: namelist interpretive; no CDF' in c55
        and '203655A03: namelist unset; TR.MSG: TRANSP ABORT' in c55
        and '203655A02: namelist unset; no ND' in c55
        and '203655A01: namelist unset; CHOSEN' in c55,
        f'TRANSP run choice: 203899 -> {txt(att[203899]["run"])} (the workflow\'s CSV; predicts '
        f'{txt(att[203899]["predicts"])} from {att[203899]["predicts_from"]} s), 203655 -> '
        f'{txt(att[203655]["run"])} ({c55})')
    none = ft.choose(203899, troot)
    check(
        none[0] == '' and none[2] == 'no run qualifies'
        and ft.choose(203655, troot, '203655Z99')[3][-1].startswith(
            '203655Z99: the sim-init workflow\'s choice: not in the archive'),
        f'TRANSP run choice without the CSV: 203899 (both runs predictive) gets none ({none[2]!r}); a CSV run '
        'missing from the archive is said so')
    # the delivered TRANSP == the fixture; the reader's units and midplane geometry
    ref = np.load(f'{tmp}/full.npz')
    head = ft.netcdf3(f'{tmp}/full.CDF')
    with h5py.File(got[203899], 'r') as f:
      g = f['203899/TRANSP']
      bad = [
          n for n in ft.VARIABLES
          if not np.array_equal(g[n]['data'][()], ref[n])
          or thomson._text(g[n]['units'][()]) != str(ref[f'units:{n}'])
          or tuple(txt(g[n]['dims'][()])) != head[n][0]
      ]
    th = thomson.load(got[203899])
    tr, nb = th.transp, ref['XB'].shape[1]
    rm = ref['RMAJM'].astype(float) / 100
    mid = lambda b: 0.5 * (b[:, :-1] + b[:, 1:]
                           ).T  # the fixture's X: midway between its XB
    geo = (np.array_equal(tr.edge['outboard'], rm[:, -1])
           and np.array_equal(tr.edge['inboard'], rm[:, 0])
           and np.allclose(tr.R['outboard'], mid(rm[:, nb:]), rtol=0, atol=1e-6)
           and np.allclose(
               tr.R['inboard'], mid(rm[:, nb::-1]), rtol=0, atol=1e-6))
    check(
        not bad and geo and np.array_equal(tr.ti, ref['TI'].T.astype(float))
        and np.array_equal(tr.nd, ref['ND'].T.astype(float) * 1e6)
        and tr.predicts == {
            'lpredict_te': 0.128287,
            'lpredict_ti': 0.128287
        },
        f'TRANSP delivered == the fixture ({len(ft.VARIABLES)} variables, units, dims {bad or ""}); read: n_D = '
        f'1e6 ND (m^-3), T_i in eV, the boundary at RMAJM\'s ends, each zone centre midway between its boundaries '
        f'({geo}), predicts {tr.predicts}')
    # CHERS: against the workflow's direct points at 325 ms; VALID masking
    pts = [
        r for r in csv.DictReader(
            open(
                os.path.join(wf, 'reference_run',
                             'transp_chers_rhoi_direct_chers_points.csv')))
        if r['SHOT'] == '203899'
    ]
    by = {c.name: c for c in th.chers}
    rel = 0.0
    for r in pts:
      c = by[r['CHERS_SYSTEM']]
      i, j = int(np.argmin(np.abs(c.t - float(r['NEAREST_TIME_S'])))), int(
          r['CHANNEL_INDEX'])
      rel = max(rel, abs(c.v[j, i] / float(r['TI_EV']) - 1),
                abs(c.err[j, i] / float(r['DTI_EV']) - 1),
                abs(c.R[j] / float(r['R_M']) - 1))
    check(
        len(pts) > 0 and rel < 1e-14,
        f'CHERS reader == the workflow\'s direct CHERS points (203899 @ 325 ms, CT1 and CT2): {len(pts)} points, '
        f'R, T_i, dT_i to max rel {rel:.1e}')
    pre = thomson.CHERS[1]
    masks = []
    with h5py.File(got[203899], 'r') as f:
      for c in th.chers:
        raw = {
            n: f[f'203899/NSTX/{pre}{c.name}:{n}/data'][()]
            for n in ('TI', 'DTI', 'VALID')
        }
        want = (raw['VALID'] == 1) & (raw['TI'] > 0) & (raw['DTI'] >= 0)
        masks.append((c.name, int(want.sum()), want.size,
                      np.array_equal(want.T, np.isfinite(c.v))))
    check(
        len(masks) == 2 and all(m[3] for m in masks),
        f'CHERS: a point counts exactly where VALID == 1, T_i > 0, dT_i >= 0 (analysis, counted, of): {masks}'
    )

    # units and axes refused: CHERS or TRANSP give way with a reason, Thomson stays; a wrong MPTS unit refuses all
    def broken(name, edit):
      path = f'{tmp}/{name}.h5'
      shutil.copy(got[203899], path)
      with h5py.File(path, 'a') as f:
        edit(f['203899'])
      return path

    def relabel(g, units):
      del g['units']
      g['units'] = units

    def swap(g):
      a, b = g['dim0'][()], g['dim1'][()]
      del g['dim0'], g['dim1']
      g['dim0'], g['dim1'] = b, a

    cases = [
        ('chers_units', lambda s: relabel(s['NSTX'][f'{pre}CT2:TI'], 'eV'),
         'chers', 'units'),
        ('chers_axes', lambda s: swap(s['NSTX'][f'{pre}CT1:TI']), 'chers',
         '(sample, channel)'),
        ('transp_units', lambda s: relabel(s['TRANSP/TI'], 'KEV'), 'transp',
         'units'),
        ('transp_rmajm',
         lambda s: s['TRANSP/RMAJM/data'].write_direct(s['TRANSP/RMAJM/data'][
             ()][:, ::-1].copy()), 'transp', 'RMAJM'),
    ]
    out = []
    for name, edit, src, word in cases:
      b = thomson.load(broken(name, edit))
      why = b.chers_why if src == 'chers' else b.transp_why
      gone = b.chers == () if src == 'chers' else b.transp is None
      out.append((name, gone and 'unreadable' in why and word in why
                  and b.branch == 'TS3' and np.isfinite(b.te.v).any()))
    try:
      thomson.load(
          broken(
              'mpts_units', lambda s: relabel(
                  s['ACTIVESPEC'][f'{thomson.MPTS}TS3:FIT_TE'], 'eV')))
      out.append(('mpts_units', False))
    except ValueError:
      out.append(('mpts_units', True))
    check(
        all(o for _, o in out),
        f'wrong units / axes: CHERS (TI in eV; dims swapped) and TRANSP (TI in KEV; RMAJM reversed) give way with '
        f'the reason, Thomson still read; MPTS T_e in eV refused: {out}')
    # window means against plain loops: 3 Thomson frames around 325 ms, the band half a frame past them
    i = int(np.argmin(np.abs(th.t - 0.325)))
    t0, t1, t_ref = th.t[i - 1], th.t[i + 1], 0.325
    rsep_ref = th.separatrix('outboard', t_ref)
    h = 0.5 * np.median(np.diff(th.t))
    lo, hi = t0 - h, t1 + h
    ps = {
        (p.source, p.quantity): p
        for p in thomson.profiles(th, 'outboard', t0, t1, t_ref, rsep_ref)
    }
    sep = lambda t: np.interp(t, th.efit_t, th.r_out)
    on = lambda R, t: R > 0.5 * (np.interp(t, th.efit_t, th.r_in) + sep(t))
    dist = lambda ch: lambda j, i: (ch.R[j] -
                                    (rsep_ref + sep(ch.t[i]) - sep(t_ref))
                                    if on(ch.R[j], ch.t[i]) else np.nan)
    inb = lambda t: [i for i in range(len(t)) if lo <= t[i] <= hi]
    cts = {
        c.name:
        sum(np.isfinite(c.v[j, i]) for j in range(len(c.R)) for i in inb(c.t))
        for c in th.chers
    }
    ch = by[max(cts, key=lambda n: (cts[n], n == 'CT2'))]
    want = {
        ('Thomson', 'T_e'):
        (_by_hand(len(th.te.R),
                  [i for i in range(len(th.t)) if t0 <= th.t[i] <= t1],
                  lambda j, i: th.te.v[j, i], dist(th.te),
                  lambda j, i: th.te.R[j]), 3),
        ('CHERS', 'T_i'): (_by_hand(len(ch.R), inb(ch.t),
                                    lambda j, i: ch.v[j, i], dist(ch),
                                    lambda j, i: ch.R[j]), len(inb(ch.t))),
    }
    for q, v in (('T_i', tr.ti), ('n_D', tr.nd)):
      want['TRANSP', q] = (_by_hand(
          v.shape[0], inb(tr.t), lambda j, i: v[j, i],
          lambda j, i: tr.R['outboard'][j, i] - tr.edge['outboard'][i],
          lambda j, i: tr.R['outboard'][j, i]), len(inb(tr.t)))
    bad = []
    for k, (w, n) in want.items():
      p = ps.get(k)
      if p is None or p.samples != n or len(w) != len(p.d) or not np.allclose(
          np.c_[p.R, p.d, p.v, p.n], w, rtol=1e-12, atol=1e-12):
        bad.append(k)
    check(
        not bad and thomson.band(th, t0, t1) == (lo, hi)
        and ps['CHERS', 'T_i'].label == f'CHERS {ch.name}',
        f'window means == plain loops (203899, frames {t0 * 1e3:.1f}-{t1 * 1e3:.1f} ms, band {lo * 1e3:.1f}-'
        f'{hi * 1e3:.1f} ms): ' +
        ', '.join(f'{k[0]} {k[1]} {len(w)} rows of {n} samples'
                  for k, (w, n) in want.items()) + f' {bad or ""}')
    # the profiles figure: each source on its rows and species, both x modes the same points
    lab, d, dflt, _ = gv.SIMS[[s[0] for s in gv.SIMS].index('Sim 2')]
    run = gv.open_run(os.path.join(gv.BASE, d, 'runs', dflt), lab)
    fs = run.frames()
    fr, fr0 = gv.frame(run, fs[-1]), gv.frame(run, fs[0])
    t0, t1 = thomson.default_window(th, run.eq_ms / 1e3)
    pal = vp.LOOKS['dark']
    figs = {
        x: vp.profiles_figure(run, fr, fr0, '', x, measured=(th, t0, t1))
        for x in ('distance', 'R')
    }
    cell, seen, moved = _cells(figs['distance']), {}, []
    sides = [s for s in ('outboard', 'inboard') if s in run.layout.stacks]
    for a, b in zip(figs['distance'].data, figs['R'].data):
      if a.legendgroup not in ('thomson', 'chers', 'transp'):
        continue
      r, c = cell[a.xaxis, a.yaxis]
      line = a.mode == 'lines'
      seen.setdefault(a.legendgroup, set()).add(
          (r, a.line.color if line else a.marker.color,
           a.line.dash if line else None))
      rsep = gv.midplane_profile(run, fr, sides[c - 1], 'n_elc')[2]
      sign = 1.0 if sides[c - 1] == 'outboard' else -1.0
      moved.append(
          np.allclose(b.x, rsep + sign * np.asarray(a.x) / 1e3, atol=1e-9))
    want = {
        'thomson': {(1, pal.elc, None), (2, pal.elc, None)},
        'chers': {(2, pal.ion, None)},
        'transp': {(1, pal.ion, 'solid'), (2, pal.ion, 'dot')}
    }
    keys = [t.name for t in figs['distance'].data if t.legendgroup == 'key']
    note = vp.measured_note(run, fr, th, t0, t1)
    words = (
        'TRANSP run 203899S18', 'T_e from 128 ms, T_i from 128 ms',
        f'CHERS T_i ({thomson.chers_in(th, *thomson.band(th, t0, t1)).name}',
        'nothing in the SOL')
    check(
        seen == want and all(moved) and len(moved) >= 5
        and 'TRANSP, predicted by its model' in keys and all(w in note
                                                             for w in words),
        f'profiles figure (Sim 2 on the fetched 203899): rows / colours / dashes {seen == want} '
        f'({ {k: sorted(v) for k, v in seen.items()} }), {len(moved)} measured traces the same points in both x '
        f'modes ({sum(moved)}), the predicted key, the note names each source '
        f'({[w for w in words if w not in note] or "all"})')
    # the notes where a source is missing or has nothing in the window
    lab1, d1, dflt1, _ = gv.SIMS[[s[0] for s in gv.SIMS].index('Sim 1')]
    run1 = gv.open_run(os.path.join(gv.BASE, d1, 'runs', dflt1), lab1)
    fr1 = gv.frame(run1, run1.frames()[-1])

    def note_of(th1):
      w = thomson.default_window(th1, run1.eq_ms / 1e3)
      return vp.measured_note(run1, fr1, th1, *w), thomson.profiles(
          th1, 'outboard', *w, run1.eq_ms / 1e3,
          gv.midplane_profile(run1, fr1, 'outboard', 'n_elc')[2])

    empty = f'{tmp}/no_run_203655.h5'
    shutil.copy(got[203655], empty)
    ft.record(empty, 203655, '', 'no run qualifies', ['203655A01: made up'],
              troot)
    nochers = broken('no_chers', lambda s: s.__delitem__('NSTX'))
    cases = {
        'fetched 203655 (CHERS ends at 216 ms)':
        (thomson.load(got[203655]), 'CHERS T_i: no sample from', 'CHERS'),
        'the Flux copy fetched before TRANSP':
        (thomson.load(sources[203655]), 'TRANSP: this file has none', 'TRANSP'),
        'no run qualified':
        (thomson.load(empty), 'TRANSP: none for this shot (no run qualifies)',
         'TRANSP'),
        'no CHERS in the file':
        (thomson.load(nochers), 'CHERS T_i: none in this file.', 'CHERS'),
    }
    out = {}
    for name, (th1, words1, src) in cases.items():
      n1, p1 = note_of(th1)
      out[name] = words1 in n1 and src not in {p.source for p in p1}
    check(
        all(out.values()),
        f'a source missing or with nothing in the window: the note says so, nothing drawn for it: {out}'
    )
    # the notebook on the fetched files (Sim 2: TRANSP 203899S18) and on a copy fetched before TRANSP (Sim 1)
    keep = thomson.flux_dir
    thomson.flux_dir = lambda: dest
    try:
      d2, b2 = headless({'sim': 'Sim 2'})
    finally:
      thomson.flux_dir = keep
    before = f'{tmp}/before_transp'
    os.makedirs(before)
    _without_transp(sources[203655], f'{before}/203655.h5', 203655)
    thomson.flux_dir = lambda: before
    try:
      d1, b1 = headless({'sim': 'Sim 1'})
    finally:
      thomson.flux_dir = keep
    bad = [n for n, v in {**b1, **b2}.items() if v != 'ok']
    check(
        not bad and d2['th'].transp.run == '203899S18'
        and d2['th'].path == got[203899] and d1['th'].transp_why is None
        and len(b1) == len(d1['TABS']) and len(b2) == len(d2['TABS']),
        f'notebook: Sim 2 on the fetched 203899 (TRANSP {d2["th"].transp.run if d2["th"].transp else None}) and '
        f'Sim 1 on the copy without TRANSP, every tab builds ({len(b2)} + {len(b1)} tabs) {bad or ""}'
    )


# ---------------------------------------------------------------------------------------------------- exports
def part_exports():
  import imageio_ffmpeg
  import gkview as gv
  import viewer_plots as vp
  import viewer_state as vs
  tmp = tempfile.mkdtemp(prefix='check_viewer_')
  view = {
      'sim': 'Sim 2',
      'run': 'prod_th02q4_coll',
      'frame': 15,
      'qty': 'T_elc',
      'frames': '0:20'
  }
  check(
      vs.load_state(vs.save_state(f'{tmp}/v.json', view)) == view,
      'a state file round-trips')
  json.dump({'other': 1}, open(f'{tmp}/bad.json', 'w'))
  try:
    vs.load_state(f'{tmp}/bad.json')
    check(False, 'a foreign json is refused as a state file')
  except ValueError:
    check(True, 'a foreign json is refused as a state file')
  r = gv.open_run(
      f'{gv.BASE}/sims_20261022/sim2_dense_rho09/runs/prod_th02q4_coll',
      'Sim 2')
  summ = gv.summary(r)
  for ext in ('png', 'pdf', 'svg'):
    fig = vp.map_figure(r,
                        gv.frame(r, 30),
                        gv.frame(r, 0),
                        'T_elc',
                        'value',
                        pal=vp.LOOKS['light'])
    path = vp.save_figure(fig, f'{tmp}/fig.{ext}')
    vp.plt.close(fig)
    font = ext != 'svg' or all(
        f"'{real}', '{drawn}'" in open(path).read()
        for drawn, real in getattr(fig, 'gkv_fonts', {}).items())
    check(
        os.path.getsize(path) > 10000 and font,
        f'figure saves as {ext} ({os.path.getsize(path)} bytes)' +
        (', the theme font named first' if ext == 'svg' else ''))
  path = vp.render_movie(r,
                         summ,
                         list(range(10)),
                         'n_elc',
                         'step',
                         False,
                         'whole domain',
                         vp.LOOKS['dark'],
                         f'{tmp}/m.mp4',
                         fps=10)
  info = subprocess.run([
      imageio_ffmpeg.get_ffmpeg_exe(), '-i', path, '-map', '0:v', '-f', 'null',
      '-'
  ],
                        capture_output=True,
                        text=True).stderr
  nfr = re.findall(r'frame=\s*(\d+)', info)
  check('h264' in info and nfr and int(nfr[-1]) == 10,
        f'a 10-frame movie is H.264 with {nfr[-1] if nfr else "?"} '
        'frames')
  # 2026-11-10: a block choice and the diffusivity map save too; the movie's data for a block choice draws only
  # those blocks' cells, on their own colour scale; a state file keeps the new keys
  import movie_widget as mm
  fig = vp.map_figure(r,
                      gv.frame(r, 30),
                      gv.frame(r, 0),
                      'n_elc',
                      'value',
                      pal=vp.LOOKS['dark'],
                      blocks={1, 2, 3})
  p1 = vp.save_figure(fig, f'{tmp}/blocks.png')
  vp.plt.close(fig)
  fig = vp.diffusivity_map(r, gv.diffusivity(r), pal=vp.LOOKS['dark'])
  p2 = vp.save_figure(fig, f'{tmp}/D.png')
  vp.plt.close(fig)
  D = mm.movie_data(r, summ, 'n_elc', 'value', blocks={1, 2, 3})
  rz = np.frombuffer(base64.b64decode(D['rz']), np.int32)
  want = gv.region_cells(r, [1, 2, 3])
  in_strips = np.concatenate([
      np.frombuffer(base64.b64decode(st['cells']), np.int32)
      for st in D['strips']
  ])
  check(
      os.path.getsize(p1) > 10000 and os.path.getsize(p2) > 10000
      and np.array_equal(rz, want) and set(in_strips) == set(want)
      and all(st['sep'] == 4.0 for st in D['strips']),
      f'blocks 1-3: the figure and the D map save; the movie draws their {len(want)} cells (plane and strips) only'
  )
  view2 = dict(view, blocks='1-3', cmp='2025 re-run/prod', path='')
  check(
      vs.load_state(vs.save_state(f'{tmp}/v2.json', view2)) == view2
      and vs.parse_blocks('1-3,7', 8) == {1, 2, 3, 7}
      and vs.blocks_text({1, 2, 3, 7}) == '1-3,7',
      'a state file keeps blocks and the overlay; blocks text round-trips (1-3,7)'
  )


# ----------------------------------------------------------------------------------- labels, pgkyl, themes (11-10)
def _charts(run, summ, cmp=None):
  """Every plotly chart the tabs draw for a run, at its last frame (with an overlay where given)."""
  import gkview as gv
  import thomson
  import viewer_plots as vp
  fs = run.frames()
  k = fs[-1]
  fr, fr0, t = gv.frame(run, k), gv.frame(run, fs[0]), run.time(k)
  out = {
      'profiles':
      vp.profiles_figure(run, fr, fr0, '', cmp=cmp),
      'history':
      vp.history_figure(run, summ, f'n_{run.species[0]}', 'change', t),
      'targets':
      vp.targets_figure(run, fr, summ, t, cmp=cmp),
      'time traces':
      vp.timetraces_figure(run,
                           summ,
                           gv.dt_history(run),
                           gv.integrated(run),
                           gv.field_energy(run),
                           t,
                           cmp=cmp,
                           blocks={0, 1}),
      'probe':
      vp.probe_figure(run,
                      summ, [gv.cell_offsets(run)[min(1, run.nb - 1)] + 2],
                      t,
                      cmp=cmp),  # block 1, or a single block's
      'probe cells compared':
      vp.probe_figure(
          run, summ, [0, gv.cell_offsets(run)[run.nb - 1] + 1], t,
          cmp=cmp)  # block 0's first cell and the last block's second
  }
  lim = gv.dt_limits(run)
  if not lim['why']:
    out['dt limits'] = vp.dtlimits_figure(run, lim, gv.dt_history(run), t)
  sh = gv.sheath_profiles(run, k)
  if sh['frame'] is not None:
    out['sheath'] = vp.sheath_figure(run, sh)
  B = gv.balance(run, summ['t'])
  if B is not None:
    Bc = gv.balance(cmp.run, cmp.summ['t']) if cmp else None
    out['conservation'] = vp.conservation_figure(run, B, t, cmp=cmp,
                                                 B_cmp=Bc)[0]
    out['balance'] = vp.balance_figure(run, B, t, cmp=cmp, B_cmp=Bc)[0]
  D = gv.diffusivity(run)
  if D['kind']:
    out['diffusivity'] = vp.diffusivity_figure(
        run, D, cmp=cmp, D_cmp=gv.diffusivity(cmp.run) if cmp else None)
  if not run.single:  # the Probe tab's box of cells: 2 x 2 cells in the middle of the block with the most cells
    b, ((c, _), _) = _box_cells(run)
    nt = run.nodes[b].shape[1] - 1
    i, j = divmod(c - gv.cell_offsets(run)[b], nt)
    bts = [
        gv.box_traces(run, 'phi', gv.box_pick_of(run, text), fs[-2:])
        for text in (f'{b},{i},{j} to {b},{i + 1},{j + 1}', f'{b},:,{j}')
    ]
    out['box'] = vp.box_figure(run, bts[:1], k)
    out['boxes compared'] = vp.box_figure(run, bts, k)
  try:
    th = thomson.read(
        run.shot
    )  # None: no file holds the shot (a device run: shot 0), as the notebook reads it
    if th is not None:
      t0, t1 = thomson.default_window(th, run.eq_ms / 1e3)
      out['thomson'] = vp.thomson_timeline(th, t0, t1, run.eq_ms / 1e3)
  except (OSError, KeyError, ValueError):
    pass
  return out


def _overlay(summ, other):
  """A run drawn over the one of summary summ (a viewer_plots.Cmp, as the notebook makes it): at its frame matched to
  that run's last."""
  import gkview as gv
  import viewer_plots as vp
  s2 = gv.summary(other)
  idx = gv.match_frames(summ['t'], s2['t'])
  j = int(idx[-1])
  return vp.Cmp(other,
                s2,
                other.name,
                fr=gv.frame(other, int(s2['frames'][j])) if j >= 0 else None,
                fr0=gv.frame(other, int(s2['frames'][0])),
                k=int(s2['frames'][j]) if j >= 0 else -1,
                hist=(gv.dt_history(other), gv.integrated(other),
                      gv.field_energy(other)),
                idx=idx)


def figure_texts(fig):
  """Every text of a matplotlib figure: its artists' (findobj) and its quiver keys' (which findobj does not reach)."""
  from matplotlib.quiver import QuiverKey
  from matplotlib.text import Text
  return fig.findobj(Text) + [
      a.text for ax in fig.axes
      for a in ax.get_children() if isinstance(a, QuiverKey)
  ]


def text_clashes(fig, tag):
  """A matplotlib figure's drawn texts (Agg; tick labels of ticks in view; figure_texts) over one another or off the
    figure, as problems tagged tag; and how many texts it draws."""
  fig.canvas.draw()
  r = fig.canvas.get_renderer()
  skip = {
      id(lb)
      for ax in fig.axes
      for axis in (ax.xaxis, ax.yaxis)
      for tk in axis.get_major_ticks() + axis.get_minor_ticks()
      for lb in (tk.label1, tk.label2) if not min(axis.get_view_interval()) -
      1e-9 <= tk.get_loc() <= max(axis.get_view_interval()) + 1e-9
  }
  boxes = [(t.get_text(), t.get_window_extent(r)) for t in figure_texts(fig)
           if t.get_visible() and t.get_text().strip() and id(t) not in skip]
  W, H = fig.bbox.width, fig.bbox.height
  bad = [
      f'{tag}: {ta[:30]!r} over {tb[:30]!r}'
      for (ta, a), (tb, b) in itertools.combinations(boxes, 2)
      if min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) -
      max(a.y0, b.y0) > 1
  ]
  bad += [
      f'{tag}: {t[:30]!r} off the figure' for t, b in boxes
      if b.x0 < -1 or b.y0 < -1 or b.x1 > W + 1 or b.y1 > H + 1
  ]
  return bad, len(boxes)


def part_labels():
  """No text overlaps: the matplotlib maps measured exactly (every drawn text's box, Agg: text_clashes), as shown,
    for a slide (full and half width) and zoomed into a box (12-04); the plotly charts by construction (no text but
    the subplot titles and the legend above the plots, the legend clear of the titles); every chart's panels taken
    alone and in pairs (viewer_plots.panels_figure, 12-04) titled as the chart shows them: an x title and tick
    labels at the foot of each column (a panel above shares its axis), a y title in each row."""
  import gkview as gv
  import viewer_plots as vp
  bad, n = [], 0
  for lab, d, dflt, _ in gv.SIMS:
    run = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
    fs = run.frames()
    fr, fr0 = gv.frame(run, fs[-1]), gv.frame(run, fs[0])
    sol = [b for b in range(run.nb) if run.layout.region[b] == 'sol'][:2]
    figs = [
        ('map', dict()),
        ('titled',
         dict(title=
              f'{run.title} · {run.sim} · {run.name} · a quantity   t = 1.234 '
              'ms   (frame 123)')), ('blocks', dict(blocks=set(sol)))
    ]
    figs += [(z, dict(zoom=z)) for z in vp.zoom_boxes(run)
             if z != 'whole domain']
    b0 = vp.zoom_boxes(run)['whole domain']
    figs += [(f'slide {sz}', dict(slide=sz, title=figs[1][1]['title']))
             for sz in vp.SLIDE_SIZES
             ] + [('in a box',
                   dict(box=(b0[0], 0.5 * (b0[0] + b0[1]), b0[2], 0.5 *
                             (b0[2] + b0[3]))))]
    for name, kw in figs:
      fig = vp.map_figure(run, fr, fr0, 'q_par', 'value', **kw)
      got, k = text_clashes(fig, f'{lab} {name}')
      bad, n = bad + got, n + k
      vp.plt.close(fig)
  check(
      not bad,
      f'map figures: {n} texts over 3 simulations (whole, zoomed, titled, blocks, for a slide, in a box), none over '
      f'another or off the figure{bad[:6] or ""}')
  bad, nfig = [], 0
  for lab, d, dflt, _ in gv.SIMS:
    run = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
    for name, fig in _charts(run, gv.summary(run)).items():
      nfig += 1
      h = fig.layout.height - fig.layout.margin.t - fig.layout.margin.b
      for a in fig.layout.annotations:
        if a.yref == 'paper' and not (a.yanchor == 'bottom'
                                      and a.font.size == vp.SUBTITLE):
          bad.append(f'{lab} {name}: a free note {a.text[:30]!r}')
      titled = any(a.yref == 'paper' and a.font.size == vp.SUBTITLE
                   for a in fig.layout.annotations)
      if titled and (fig.layout.legend.y - 1) * h < vp.SUBTITLE * 1.3 + 6:
        bad.append(
            f'{lab} {name}: legend {(fig.layout.legend.y - 1) * h:.0f} px above the plots'
        )
  check(
      not bad,
      f'{nfig} charts: above the plots only subplot titles and the legend, the legend clear of the '
      f'titles{bad[:6] or ""}')
  bad, nset = [], 0
  for lab, d, dflt, _ in gv.SIMS[1:2]:
    run = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
    for name, fig in _charts(run, gv.summary(run)).items():
      refs = vp.subplot_refs(fig)
      shown = vp.axis_titles(fig)
      for sel in [[x] for x in refs
                  ] + [list(p) for p in itertools.combinations(refs, 2)]:
        for ncols in (None, 1):
          nset += 1
          pf, _, _, axes = vp.panels_figure(fig, sel, ncols)
          lay, xs = pf.layout, vp.subplot_refs(pf)
          for nx in xs:
            xa = lay['xaxis' + nx[1:]]
            yk = 'yaxis' + (xa.anchor or 'y')[1:]
            ya = lay[yk]
            row = [
                lay['yaxis' + (lay['xaxis' + k[1:]].anchor or 'y')[1:]]
                for k in xs
                if tuple(lay['yaxis' +
                             (lay['xaxis' + k[1:]].anchor or 'y')[1:]].domain)
                == tuple(ya.domain)
            ]
            if not (xa.matches or
                    (xa.title.text and xa.showticklabels is not False)):
              bad.append(f'{lab} {name} {sel} {ncols}: {nx} untitled')
            if shown[axes[yk]] and not any(y.title.text for y in row):
              bad.append(
                  f'{lab} {name} {sel} {ncols}: row of {nx} has no y title')
            if xa.title.text and xa.title.text not in shown.values():
              bad.append(f'{lab} {name} {sel}: {nx} titled {xa.title.text!r}')
  check(
      not bad and nset > 50,
      f'every chart\'s panels alone and in pairs ({nset} sets, as the chart\'s columns and in one): an x title and '
      f'tick labels at each column\'s foot, a y title in each row the chart titles, the titles the chart shows'
      f'{bad[:6] or ""}')
  # (12-10) static charts: every download of their panels, alone and in pairs, that draws curves coloured by time
  # holds the colour bar of times, and no other does
  bad, nset = [], 0
  for lab, d, dflt, _ in gv.SIMS[1:2]:
    run = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
    summ, fs = gv.summary(run), run.frames()
    fr, fr0, t = gv.frame(run, fs[-1]), gv.frame(run, fs[0]), run.time(fs[-1])
    st = vp.static_frames(summ, summ['frames'])
    timed = {vp.time_colour(st, ts) for ts in st.t}
    for name, fig in (('profiles',
                       vp.profiles_figure(run, fr, fr0, '', static=st)),
                      ('targets', vp.targets_figure(run, fr, summ, t,
                                                    static=st))):
      refs = vp.subplot_refs(fig)
      for sel in [[x] for x in refs
                  ] + [list(p) for p in itertools.combinations(refs, 2)]:
        for size, sp in vp.selection_spec(fig, sel, vp.LOOKS['light'],
                                          name).items():
          nset += 1
          want = any(fig.data[i].line.color in timed for i in sp['indices'])
          bars = sum(
              bool((tr.get('marker') or {}).get('showscale'))
              for tr in sp['traces'])
          if bars != want:
            bad.append(f'{name} {sel} {size}: {bars} colour bars')
  check(
      not bad and nset > 50,
      f'static charts: the colour bar of times in each download ({nset}) with curves coloured by time'
      f'{bad[:6] or ""}')
  # their species: two told apart by dash (either solid), one alone solid, in the chart and in a download of its panel
  lines = lambda f: {
      k:
      sorted({
          tr.line.dash
          for tr in f.data if k in ((tr.meta or {}).get('curve') or ())
      })
      for k in ('electrons', 'ions')
  }  # noqa: E731
  figs = {
      swap: vp.profiles_figure(run, fr, fr0, '', static=st, ions_solid=swap)
      for swap in (False, True)
  }
  both = {swap: lines(f) for swap, f in figs.items()}
  alone = {
      off: lines(vp.shown_curves(figs[on == 'ions'],
                                 vp.Curves(**{off: False})))[on]
      for off, on in (('electrons', 'ions'), ('ions', 'electrons'))
  }
  mach = {
      x: {(tr.name, tr.line.dash)
          for tr in f.data if tr.name in ('electrons', 'ions')}
      for x in vp.subplot_refs(figs[False])[6:8]
      for f in vp.panels_figure(figs[False], [x])[:1]
  }
  check(
      both == {
          False: dict(electrons=['solid'], ions=['dash']),
          True: dict(electrons=['dash'], ions=['solid'])
      } and all(d == ['solid'] for d in alone.values())
      and all(v == {('ions', 'solid')} for v in mach.values()),
      f'static charts: the species\' dashes {both[False]}, swapped {both[True]}; one alone solid: '
      f'{alone}; the Mach number\'s panels downloaded alone: {mach}')


def part_pgkyl():
  """Every curve has its pgkyl command; two of them run and give the viewer's numbers."""
  import gkview as gv
  import movie_widget as mm
  import pgkyl_cmd as pc
  bad, ncurve = [], 0
  runs = [
      gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
      for lab, d, dflt, _ in gv.SIMS
  ]
  for n, run in enumerate(runs):
    summ = gv.summary(run)
    cmp = _overlay(summ, runs[(n + 1) % len(runs)])
    for name, fig in _charts(run, summ, cmp).items():
      for tr in fig.data:
        if tr.legendgroup == 'key' or tr.x is None or all(
            v is None for v in tr.x):  # legend entries only
          continue
        ncurve += 1
        m = tr.meta if isinstance(tr.meta, dict) else {}
        cmd = m.get('pgkyl')
        if not cmd or not isinstance(cmd, str):
          bad.append(f'{run.sim} {name}: {tr.name!r} has no command')
          continue
        left = set(re.findall(r'\{(\w+)\}',
                              cmd)) - {'frame', 'cmp_frame', 'point_frame'}
        if left:
          bad.append(f'{run.sim} {name}: {tr.name!r} leaves {left}')
        if '{point_frame}' in cmd and len(m.get('pgkyl_frames') or []) != len(
            tr.x):
          bad.append(
              f'{run.sim} {name}: {tr.name!r} has no frame for each point')
    D = mm.movie_data(run, summ, 'T_elc', 'change')
    if not all(x in D['pg']['map'] for x in ('{b}', '{frame}', '{ref}')) or \
            not all(x in D['pg']['cell'] for x in ('{b}', '{i}', '{j}', '{frame}')):
      bad.append(f'{run.sim}: the movie\'s cell templates')
  check(
      not bad,
      f'{ncurve} curves over every chart of 3 simulations (overlays too): each has its pgkyl command, '
      f'every placeholder known{bad[:6] or ""}')
  # commands run against the viewer's numbers (each result saved as .npy): a cell's T_e, a midplane profile, the
  # cell's T_e at every frame, the electrons' number; every other kind of command runs to a saved figure
  run = runs[1]
  fr = gv.frame(run, 20)
  b = [bb for bb in range(run.nb) if run.layout.region[bb] == 'sol'][0]
  i, j = min(1, run.nodes[b].shape[0] - 2), min(3, run.nodes[b].shape[1] - 2)
  side = next(iter(run.layout.stacks))
  st = run.layout.stacks[side]
  env = dict(os.environ, MPLBACKEND='Agg')

  def bare(cmd):
    return '\n'.join(x for x in cmd.split('\n') if not x.startswith('#'))

  def results(cmd, tmp, nm):
    """The command's results in order, its plot / print step replaced by saving each (pgkyl's save writes one
        file a call); None when pgkyl fails."""
    steps = bare(cmd).split(' \\\n  ')
    while steps[-1].startswith(('plot', 'print', 'activate')):
      steps.pop()
    outs = re.findall(r'evaluate -t (\S+)', bare(cmd))
    steps += [
        x for o in outs
        for x in (f'activate -t {o}', f'save -e npy -o {tmp}/{nm}_{o}')
    ]
    p = subprocess.run(['bash', '-c', ' \\\n  '.join(steps)],
                       capture_output=True,
                       text=True,
                       env=env)
    return [np.load(f'{tmp}/{nm}_{o}.npy')
            for o in outs] if not p.returncode else None

  with tempfile.TemporaryDirectory() as tmp:
    got = [
        results(pc.cell_value(run, b, run.file_row(b, i), j, 'T_elc', 20), tmp,
                'cell'),
        results(pc.midplane(run, side, 'n_ion', 20), tmp, 'mid'),
        results(pc.cell_history(run, b, run.file_row(b, i), j, 'T_elc'), tmp,
                'hist'),
        results(pc.particles(run, 'elc'), tmp, 'parts')
    ]
    want_mid = np.concatenate([
        run.rows(bb, fr[bb]['n_ion'])[:, pc._mid_column(run, bb, st.j)] * 1e-19
        for bb in gv.stack_blocks(st)
    ])
    want_hist = [gv.frame(run, kk)[b]['T_elc'][i, j] for kk in run.frames()]
    parts = gv.integrated_name(run, 'elc_')
    want_parts = sum(
        gv.read_dynvec(run.f(bb, parts))[1][:, 0] for bb in range(run.nb)
        if os.path.exists(run.f(bb, parts)))
    ok = (None not in got and np.isclose(
        float(np.ravel(got[0][0])[0]), fr[b]['T_elc'][i, j], rtol=1e-12)
          and np.allclose(np.concatenate([np.ravel(g) for g in got[1]]),
                          want_mid,
                          rtol=1e-12)
          and np.allclose(np.ravel(got[2][0]), want_hist, rtol=1e-12)
          and np.allclose(np.ravel(got[3][0]), want_parts, rtol=1e-12))
    check(
        ok,
        f'pgkyl runs four of them (Sim 2): a cell\'s T_e at frame 20 and at every frame, the {side} midplane '
        'n_i, the electrons\' number: the viewer\'s numbers (rtol 1e-12)')
    tg = run.layout.targets[0]
    figs = {
        'block map': pc.block_map(run, b, 'n_elc', 20),
        'change map': pc.block_map(run, b, 'T_elc', 20, 'change', 0),
        'midplane history': pc.midplane(run, side, 'n_ion', history=True),
        'plate': pc.plate(run, tg, 20),
        'dt': pc.dt(run),
        'field energy': pc.field_energy(run),
        'target power': pc.target_power(run, tg),
        'particle balance': pc.balance(run),
        'energy balance': pc.balance(run, True),
        'D map': pc.diffusivity(run, b, 'elc'),
        'midplane D': pc.diffusivity(run, None, 'elc', side)
    }
    failed = []
    for nm, cmd in figs.items():
      png = f'{tmp}/{nm.replace(" ", "_")}.png'
      s = re.sub(
          r'(\b(?:plot|gk_balance)\b[^\\\n]*)', lambda m: m.group(1) +
          (' --no_show'
           if m.group(1).startswith('plot') else '') + f' --saveas {png}',
          bare(cmd or ''))
      p = subprocess.run(['bash', '-c', s],
                         capture_output=True,
                         text=True,
                         env=env)
      if not cmd or p.returncode or not os.path.exists(png):
        failed.append(
            f'{nm}: {p.stderr.strip()[-200:] if cmd else "no command"}')
    check(
        not failed,
        f'every other kind of pgkyl command runs to a figure ({len(figs)} kinds){failed or ""}'
    )


def part_themes():
  """Each theme opens from its launch key, in the mode asked; its page CSS has its fonts and surfaces; the overlay's
    side-by-side options are tinted by row, whatever the row order."""
  import marimo as mo
  import gkview as gv
  import viewer_plots as vp
  import viewer_state as vs
  got = {}
  for theme, dark in (('PPPL', 'false'), ('diii-d', 'true')):
    d, built = headless({'sim': 'Sim 2', 'theme': theme, 'dark': dark})
    got[theme] = (d['pal'].name, d['view']['theme'],
                  all(v == 'ok' for v in built.values()))
  check(
      got == {
          'PPPL': ('pppl-light', 'PPPL', True),
          'diii-d': ('diii-d-dark', 'DIII-D', True)
      } and 'theme' in vs.KEYS,
      f'--theme PPPL --dark false / --theme diii-d open those looks, every tab builds: {got}'
  )
  files = {t: f for t, f in (gv.CONFIG.get('theme_files') or {}).items()}
  paths = {
      t: os.path.join(gv.BASE, f)
      for t, f in files.items() if os.path.exists(os.path.join(gv.BASE, f))
  }
  read = {t: vp.read_theme_file(p) for t, p in paths.items()}
  navy = dict(vp.SCHEMES['DIII-D'][0])
  navy.pop('navy')
  kept = {
      t: (navy, vp.SCHEMES[t][1]) if t == 'DIII-D' else vp.SCHEMES[t]
      for t in read
  }
  check(
      set(files) <= set(vp.SCHEMES) and kept == read and all(
          os.path.basename(f) == vp.THEME_SOURCES[t] for t, f in files.items()),
      f'the themes kept in viewer_plots == their source files, PowerPoint or a brand theme\'s cited JSON '
      f'({", ".join(sorted(read)) or "none here"})')
  # 2026-11-17: the brand themes (no PowerPoint file): each colour cites its source, and the fonts are the file's
  brand = {
      t: json.load(open(p))
      for t, p in paths.items() if p.endswith('.json')
  }
  check(
      all(
          len(b['colours']) == 12 and all(
              c.get('source')
              for c in b['colours'].values()) and vp.theme_fonts(t) ==
          (b['fonts']['text']['typeface'], b['fonts']['titles']['typeface'])
          for t, b in brand.items()),
      f'the brand themes\' files: twelve scheme colours, each with its source; text and title fonts == viewer_plots\' '
      f'({ {t: vp.theme_fonts(t) for t in brand} })')
  css = {t: vp.page_css(t) for t in vp.THEME_LOOKS}
  check(
      set(css) == {'NSTX-U', 'PPPL', 'DIII-D', 'TCV', 'ASDEX Upgrade', 'STEP'}
      and 'Roboto Condensed' in css['PPPL']
      and 'Century Gothic' in css['DIII-D'] and "'Arial'" in css['TCV']
      and "--marimo-heading-font: 'Merriweather'" in css['ASDEX Upgrade']
      and "--marimo-text-font: 'Roboto'" in css['ASDEX Upgrade']
      and "'Neue Haas Grotesk Display', 'Liberation Sans'" in css['STEP']
      and 'uppercase' in css['STEP'] and all(
          vp.look(t, True).surf in c and '--background' in c
          for t, c in css.items()),
      'each theme\'s page CSS: its fonts (PPPL Roboto Condensed titles, DIII-D Century Gothic, TCV Arial, ASDEX '
      'Upgrade Roboto with Merriweather titles, STEP Neue Haas Grotesk standing in as Liberation Sans, capitals) '
      'and dark surface')
  # the brand themes open in both modes with every tab built, each on its device's first run (its own theme)
  runs = {}
  for lab, *_ in gv.SIMS:
    runs.setdefault(gv.sim_settings(lab).device, lab)
  got = {}
  for theme in ('TCV', 'ASDEX Upgrade', 'STEP'):
    if theme not in runs:
      print(
          f'SKIP the {theme} theme on its device: no simulation of {theme} offered',
          flush=True)
      continue
    for dark in ('false', 'true'):
      d, built = headless({'sim': runs[theme], 'dark': dark})
      got[theme, dark] = (d['pal'].theme, d['pal'].dark,
                          sorted(n for n, v in built.items() if v != 'ok'))
  check(
      all(g == (t, dark == 'true', []) for (t, dark), g in got.items()),
      f'TCV, ASDEX Upgrade and STEP, light and dark: each device\'s run opens in that look, every tab builds: {got}'
  )
  pal = vp.LOOKS['pppl-dark']
  rows = [
      dict(compare=c,
           option=f'o{i}',
           this_run='1',
           overlay='1' if c == 'same' else '2',
           set_by='')
      for i, c in enumerate(['differs', 'same', 'same', 'differs', 'same'])
  ]
  tint = vp._compare_tints(pal)
  ok = True
  for order in (rows, rows[::-1]):
    t = mo.ui.table(order, selection=None, style_cell=vp.compare_style(pal))
    styles = t._style_cells(0, len(order), len(order))
    ok &= all(styles[str(i)][col].get('backgroundColor') == tint[r['compare']]
              for i, r in enumerate(order) for col in r)
  check(
      ok,
      'options side by side: every cell of a row tinted by its compare value (differs / same), either order'
  )


# ----------------------------------------------------------------------------------- the device's theme (11-17)
def part_devices(chrome=None, shots=None):
  """The theme follows the shown simulation's device (each simulation in its device's theme: part_headless): a
  theme asked for wins (a launch key; the address and a saved view are the same prefs) and only a theme asked for goes
  into the view; a name of no theme is none; a device without a theme of its own opens in the default device's; a
  fresh launch opens light (marimo's first paint too), on the simulation whose newest run began last, in its
  device's theme, also in a process whose last session ended dark on another simulation and another theme. --browser:
  the page (_drive_devices)."""
  import tomllib
  import gkview as gv
  import viewer_plots as vp
  import viewer_state as vs
  got = {}
  for name, cli in (('TCV, --theme asdex upgrade', {
      'sim': 'TCV',
      'theme': 'asdex upgrade'
  }), ('STEP, --theme pppl, dark', {
      'sim': 'STEP',
      'theme': 'pppl',
      'dark': 'true'
  }), ('TCV, --theme nonesuch', {
      'sim': 'TCV',
      'theme': 'nonesuch'
  })):
    d, _ = headless(cli)
    got[name] = (d['run'].sim, d['pal'].name, d['view']['theme'])
  check(
      got == {
          'TCV, --theme asdex upgrade': ('TCV', 'aug-light', 'ASDEX Upgrade'),
          'STEP, --theme pppl, dark': ('STEP', 'pppl-dark', 'PPPL'),
          'TCV, --theme nonesuch': ('TCV', 'tcv-light', '')
      },
      f'a theme asked for wins over the device\'s and the view keeps it; a name of no theme is none: {got}'
  )
  # a device without a theme: Sim 2's runs offered once more as another device's
  lab, simdir, run_name, _ = next(s for s in gv.SIMS if s[0] == 'Sim 2')
  with tempfile.TemporaryDirectory() as tmp:
    cfg = dict(gv.CONFIG,
               base=gv.BASE,
               sims=[[lab, simdir, run_name, 'Sim 2'],
                     [
                         'Elsewhere', simdir, run_name, 'Sim 2 as JET\'s', {
                             'device': 'JET'
                         }
                     ]])
    json.dump(cfg, open(os.path.join(tmp, 'viewer.json'), 'w'))
    with config_file(os.path.join(tmp, 'viewer.json')):
      d, built = headless({'sim': 'Elsewhere'})
  check(
      d['run'].sim == 'Elsewhere' and d['run'].device == 'JET'
      and d['pal'].theme == vp.device_theme('JET', 'NSTX-U') == 'NSTX-U'
      and vp.device_theme('JET', 'my-tokamak') == vp.DEFAULT_THEME
      and all(v == 'ok' for v in built.values()),
      f'a device without a theme (JET) opens in the default device\'s ({d["pal"].theme}); with no default device\'s '
      f'theme either, in {vp.DEFAULT_THEME}')
  # a fresh launch after a session that ended dark, on another simulation, in a theme asked for
  headless({'sim': 'TCV', 'dark': 'true', 'theme': 'STEP'})
  d, _ = headless({})
  # the simulation whose newest run began last (part_screen), in its device's theme
  newest = {lab: gv.newest_run(gv.runs_root(sd))[1] for lab, sd, *_ in gv.SIMS}
  first = max(newest, key=newest.get)
  theme = vp.device_theme(gv.sim_settings(first).device, gv.DEVICE)
  with open(os.path.join(HERE, 'pyproject.toml'), 'rb') as f:
    paint = tomllib.load(f)['tool']['marimo']['display']['theme']
  check(
      d['run'].sim == first and d['pal'] is vp.look(theme, False)
      and d['theme_pick'].value == theme and not d['dark_pick'].value
      and (d['view']['dark'], d['view']['theme']) == (False, '')
      and vs.DEFAULTS['dark'] is False and paint == 'light',
      f'a fresh launch, after a session dark on TCV in STEP\'s theme: {d["run"].sim} (the simulation whose newest '
      f'run began last: {first}), {d["pal"].name} ({d["theme_pick"].value}), dark {d["view"]["dark"]}; marimo\'s '
      f'first paint {paint}')
  if chrome is None:
    return
  with served(chrome, []) as (url, dbg):
    check(url is not None, 'the device\'s theme: view.sh serves the page')
    if url is None:
      return
    try:
      st = asyncio.run(_drive_devices(url, dbg, shots))
    except RuntimeError as e:
      check(False, f'the device\'s theme, the page: {e}')
      return
  heads = st.get('headings') or {}
  low = {
      f'{t} {"dark" if d else "light"}':
      (round(min(contrast(h['text'], b)
                 for b in h['bg']), 1), h['case']) if h else None
      for (t, d), h in heads.items()
  }
  check(
      len(low) == 2 * len(vp.THEME_LOOKS)
      and all(v is not None and v[0] >= 3 and
              (v[1] == 'uppercase') == k.startswith('STEP ')
              for k, v in low.items()),
      'every theme, light and dark: the run\'s title against what it sits on (a title bar\'s every stop), WCAG '
      'contrast 3:1 or more (large text), in capitals in STEP\'s only (the first paint\'s sheet, NSTX-U\'s, '
      f'stays in the page): {low}')
  fresh, tcv, tcv_dark, chosen, moved, reloaded = (st.get(k)
                                                   for k in ('fresh', 'tcv',
                                                             'tcv_dark',
                                                             'chosen', 'moved',
                                                             'reloaded'))
  surf = ','.join(
      str(int(vp.LOOKS['tcv-dark'].surf[i:i + 2], 16)) for i in (1, 3, 5))
  check(
      fresh and (fresh['checked'], fresh['style'], fresh['dark'], fresh['bg'])
      == (theme, theme, False, '255,255,255') and 'sim=' in fresh['search']
      and 'theme=' not in fresh['search'] and 'dark=false' in fresh['search']
      and tcv and (tcv['checked'], tcv['style'],
                   tcv['primary'].upper()) == ('TCV', 'TCV', '#FF0000')
      and 'theme=' not in tcv['search'] and tcv_dark
      and (tcv_dark['style'], tcv_dark['bg']) == ('TCV', surf) and chosen and
      (chosen['checked'], chosen['style']) == ('ASDEX Upgrade', 'ASDEX Upgrade')
      and 'theme=ASDEX' in chosen['search'] and moved and
      (moved['checked'], moved['style']) == ('ASDEX Upgrade', 'ASDEX Upgrade')
      and 'sim=STEP' in moved['search'] and reloaded
      and (reloaded['checked'], reloaded['style']) == ('ASDEX Upgrade',
                                                       'ASDEX Upgrade'),
      f'the page: a fresh launch light, on {first}, in {theme}\'s theme, the address naming no theme; TCV (the '
      'address) in TCV\'s, red controls, and dark on its Taupe; ASDEX Upgrade chosen in the theme dropdown re-themes the page, the address keeps '
      f'it, and it stays when the simulation changes (STEP) and on a reload: '
      f'{ {k: [(v or {}).get(f) for f in ("checked", "style", "dark", "bg", "primary")] for k, v in st.items()} }; '
      f'the addresses: { {k: (v or {}).get("search", "")[:40] for k, v in st.items()} }'
  )


# a CSS colour as 'r,g,b' (through a canvas: whatever form the browser computes it in)
CSS_RGB = (
    "(c => { const k = document.createElement('canvas').getContext('2d'); k.fillStyle = c; k.fillRect(0, 0, 1, 1); "
    "return [...k.getImageData(0, 0, 1, 1).data].slice(0, 3).join(','); })")
THEME_SELECT = "__deep('select').find(e => [...e.options].some(o => names.includes(o.textContent.trim())))"
THEME_STATE = (
    "(names => { const sel = " + THEME_SELECT +
    "; const r = sel ? [...sel.options].map(o => o.textContent.trim())"
    ".filter(t => names.includes(t)) : []; "
    "const st = document.getElementById('gkv-theme'); return {checked: sel && sel.selectedIndex >= 0 ? "
    "sel.options[sel.selectedIndex].textContent.trim() : null, "
    "n: r.length, style: st ? ((st.textContent.match(/viewer, (.*?) theme \\(/) || [])[1] || null) : null, "
    "dark: document.body.classList.contains('dark'), bg: " + CSS_RGB +
    "(getComputedStyle(document.body).backgroundColor), "
    "primary: getComputedStyle(document.documentElement).getPropertyValue('--primary').trim(), "
    "search: decodeURIComponent(location.search.replace(/\\+/g, ' ')).replace(/ /g, '+') }; })"
)
# the run's title (the header's, .gkv-name): its text colour and what it sits on, the stops of its own
# background image (a theme's title bar) or the first background colour up its ancestors ('r,g,b' each)
HEADING_STATE = (
    "(() => { const h = __deep('.gkv-name')[0]; if (!h) return null; const cs = getComputedStyle(h); "
    "let bg = cs.backgroundImage.match(/rgba?\\([^)]*\\)/g) || []; "
    "for (let e = h; !bg.length && e; e = e.parentElement || (e.getRootNode() || {}).host) { "
    "const b = getComputedStyle(e).backgroundColor; if (!/^(transparent|rgba\\(0, 0, 0, 0\\))$/.test(b)) bg = [b]; } "
    "if (!bg.length) bg = [getComputedStyle(document.body).backgroundColor]; "
    "const rgb = " + CSS_RGB +
    "; return {text: rgb(cs.color), bg: bg.map(rgb), case: cs.textTransform, "
    "title: h.textContent.trim().slice(0, 30)}; })()")
# a theme chosen in the sidebar's theme dropdown (a <select>), as picking its option does: the change event React reads
CHOOSE_THEME = (
    "((names, name) => { const sel = " + THEME_SELECT +
    "; const o = sel && [...sel.options].find(o => "
    "o.textContent.trim() === name); if (!o) throw new Error('no theme ' + name + ' in the dropdown'); "
    "sel.value = o.value; sel.dispatchEvent(new Event('change', {bubbles: true})); return true; })"
)


def contrast(a, b):
  """WCAG 2 contrast ratio of two 'r,g,b' colours."""

  def lum(c):
    v = [int(x) / 255 for x in c.split(',')]
    v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055)**2.4 for x in v]
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

  hi, lo = sorted((lum(a), lum(b)), reverse=True)
  return (hi + 0.05) / (lo + 0.05)


async def _drive_devices(url, dbg, shots):
  """The page fresh (no launch key); on TCV by its address; ASDEX Upgrade chosen in the theme dropdown; the simulation
  changed to STEP in the settings' list; reloaded: {step: THEME_STATE}; screenshots in shots."""
  from urllib.parse import urlencode
  import viewer_plots as vp
  state = THEME_STATE + f'({json.dumps(list(vp.THEME_LOOKS))})'
  out = {}

  async def settle(cond, timeout=120):
    await c.js(DEEP)
    await c.until(  # the helpers installed again if a navigation replaced the page since
        f'(window.__frame || eval({json.dumps(DEEP)})) && __frame() !== null && (s => s.n > 0 && ({cond}))({state})',
        timeout)
    await asyncio.sleep(1)
    return await c.js(state)

  async def shot(name):
    """A screenshot once the movie has drawn."""
    if shots:
      await c.until(
          "(e => e && +(e.dataset.draws || 0) > 0)(__deep('.gkv-movie')[0])",
          60)
      await asyncio.sleep(1)
      await c.shot(os.path.join(shots, f'devices_{name}.png'))

  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    out['fresh'] = await settle("s.style !== null && s.checked !== null")
    await shot('fresh')
    await c.call('Page.navigate', url=url + '&' + urlencode({'sim': 'TCV'}))
    await asyncio.sleep(3)
    out['tcv'] = await settle("s.checked === 'TCV' && s.style === 'TCV'")
    await shot('tcv')
    await c.js("__switch('dark mode').click()"
               )  # and dark: the page on the theme's own dark surface
    out['tcv_dark'] = await settle("s.dark")
    await shot('tcv_dark')
    await c.js("__switch('dark mode').click()")
    await settle("!s.dark")
    await c.strict(
        f"{CHOOSE_THEME}({json.dumps(list(vp.THEME_LOOKS))}, 'ASDEX Upgrade')")
    out['chosen'] = await settle(
        "s.style === 'ASDEX Upgrade' && s.search.includes('theme=')")
    await shot('chosen')
    # the settings' simulation list (a searchable dropdown): opened, its option 'STEP' taken
    await c.settings()
    combo = (
        "(d => d && d.querySelector('button'))(__deep('[data-testid=marimo-plugin-searchable-dropdown]')"
        ".find(e => / · TCV$/.test((e.textContent || '').trim())))")
    await c.press(combo)
    await asyncio.sleep(1)
    option = (
        "__deep('[role=option]').find(o => / · STEP$/.test((o.textContent || '').trim()))"
    )
    await c.until(f'!!({option})', 20)
    await c.press(option)
    await c.settings(False)
    out['moved'] = await settle("s.search.includes('sim=STEP')", 180)
    await c.call('Page.reload')
    await asyncio.sleep(3)
    out['reloaded'] = await settle("s.style !== null && s.checked !== null")
    # every theme by its dropdown, light and dark: the run's title as drawn (HEADING_STATE)
    out['headings'] = {}
    for name in vp.THEME_LOOKS:
      await c.strict(
          f"{CHOOSE_THEME}({json.dumps(list(vp.THEME_LOOKS))}, {json.dumps(name)})"
      )
      for dark in (False, True):
        if dark:
          await c.js("__switch('dark mode').click()")
        await settle(
            f"s.style === {json.dumps(name)} && s.dark === {json.dumps(dark)}")
        out['headings'][name, dark] = await c.js(HEADING_STATE)
        await shot(
            f'heading_{name.replace(" ", "_")}_{"dark" if dark else "light"}')
      await c.js("__switch('dark mode').click()")
      await settle("!s.dark")
  return out


# ------------------------------------------------------------------------------------------------- fonts (11-13)
def part_fonts():
  """The symbols the sources write that a theme face lacks (∥, ⊥, ...) are all in Viewer Symbols, whose tracked
    files equal a fresh build (fonts/make_symbols.py); the page receives both faces; text_px measures each symbol, in
    every theme's fonts, without a missing glyph."""
  import warnings
  import movie_widget as mw
  import viewer_plots as vp
  spec = importlib.util.spec_from_file_location(
      'make_symbols', os.path.join(HERE, 'fonts', 'make_symbols.py'))
  ms = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(ms)
  need = ms.lacking(ms.source_chars())
  tracked = {out: os.path.join(ms.FONTS, out) for out, _, _ in ms.FACES}
  short = {
      out:
      ''.join(c for c in need
              if ord(c) not in ms.cmap(p)) if os.path.exists(p) else 'no file'
      for out, p in tracked.items()
  }
  check(
      not any(short.values()),
      f'Viewer Symbols has the {len(need)} symbols the theme fonts lack '
      f'(short: {short}; else run fonts/make_symbols.py)')
  with tempfile.TemporaryDirectory() as tmp:
    same = {}
    for out, face, style in ms.FACES:
      ms.build(face, style, need, os.path.join(tmp, out))
      same[out] = (os.path.exists(tracked[out])
                   and open(os.path.join(tmp, out), 'rb').read() == open(
                       tracked[out], 'rb').read())
  check(all(same.values()),
        f'the tracked Viewer Symbols files == a fresh build: {same}')
  sent = {(f['family'], f['weight']) for f in mw.font_loader().faces}
  check({(vp.SYMBOLS, 400), (vp.SYMBOLS, 700)} <= sent and all(
      vp.SYMBOLS in vp.css_font(f) for t in vp.THEME_LOOKS
      for f in vp.theme_fonts(t)
  ), 'the page gets both Viewer Symbols faces, and every theme font\'s CSS stack falls back to them'
        )
  from matplotlib import font_manager
  found = {
      f'{fam} {w}':
      font_manager.findfont(font_manager.FontProperties(family=fam, weight=w),
                            fallback_to_default=False)
      for fam in vp._TRACKED
      for w in ('normal', 'bold')
  }
  check(
      all(os.path.dirname(p) == vp.FONT_DIR for p in found.values()),
      f'matplotlib finds each tracked family in its tracked file, not a system copy: '
      f'{ {k: p for k, p in found.items() if os.path.dirname(p) != vp.FONT_DIR} }'
  )
  with warnings.catch_warnings(record=True) as got:
    warnings.simplefilter('always')
    for f in {f for t in vp.THEME_LOOKS for f in vp.theme_fonts(t)}:
      vp.text_px(''.join(need), 16, f)
    for theme in vp.THEME_LOOKS:
      headless({'sim': 'Sim 2', 'theme': theme})
  lost = sorted(
      {str(w.message)
       for w in got if 'missing from font' in str(w.message)})
  check(
      not lost,
      f'no missing glyph: text_px over every symbol in each theme\'s fonts, and each theme\'s notebook '
      f'(Sim 2, every tab) {lost[:3]}')


# ------------------------------------------------------------------------------------------------- sync (11-13)
# ssh for part_sync: a kept login (-M -S cm) is a file at cm, -O check / exit test / remove it; any other call drops
# the options and the host and runs the command here, as the remote's shell would
STAND_IN_SSH = r'''#!/bin/bash
cm= master= op=
while [ $# -gt 0 ]; do
  case "$1" in -M) master=1; shift ;; -S) cm=$2; shift 2 ;; -O) op=$2; shift 2 ;; -o|-l|-p) shift 2 ;;
               -*) shift ;; *) break ;; esac
done
shift
[ -n "$master" ] && { touch "$cm"; exit 0; }
[ -n "$op" ] && { [ -e "$cm" ] || exit 255; [ "$op" = exit ] && rm -f "$cm"; exit 0; }
[ -z "$cm" ] || [ -e "$cm" ] || exit 255
exec sh -c "$*"
'''


def part_sync():
  """sync.py mirrors Sim 2's default run into a stand-in laptop (a temporary directory: its base and, apart from
    it, its data directory; ssh a stand-in that runs the remote's side here): the run without its
    distribution-function frames, its geqdsk and its Thomson file each at its place under the base, its cache into
    the data directory; a second sync copies nothing; the viewer opens the mirror with every tab, the geqdsk, Thomson
    file and cache the mirror's own; where the remote base is this machine's, nothing to do."""
  import gkview as gv
  import sync
  lab, simdir, run, _ = next(s for s in gv.SIMS if s[0] == 'Sim 2')
  with tempfile.TemporaryDirectory() as tmp:
    base, data = os.path.join(tmp, 'base'), os.path.join(tmp, 'data')
    os.makedirs(data)
    remote = {'host': 'stand-in', 'base': gv.BASE, 'data': gv.DATA}
    json.dump(dict(gv.CONFIG, base=base, remote=remote),
              open(f'{data}/viewer.json', 'w'))
    os.makedirs(f'{tmp}/bin')
    with open(f'{tmp}/bin/ssh', 'w') as f:
      f.write(STAND_IN_SSH)
    os.chmod(f'{tmp}/bin/ssh', 0o755)
    env = dict(os.environ,
               GK_VIEWER_DATA=data,
               PATH=f'{tmp}/bin:' + os.environ['PATH'])
    env.pop('SYNC_CM', None)
    sync_cmd = [
        sys.executable,
        os.path.join(HERE, 'sync.py'), '--batch', '--sim', lab
    ]
    first, again = (subprocess.run(sync_cmd,
                                   env=env,
                                   capture_output=True,
                                   text=True,
                                   timeout=1200) for _ in range(2))
    src, dst = os.path.join(gv.BASE, simdir, 'runs',
                            run), os.path.join(base, simdir, 'runs', run)
    want = sorted(
        os.path.relpath(os.path.join(d, f), src) for d, _, fs in os.walk(src)
        for f in fs if not re.search(
            r'-(?!field_)[A-Za-z0-9]+_[0-9]+\.gkyl$|_source_[0-9]+\.gkyl$|restart',
            f))
    got = sorted(
        os.path.relpath(os.path.join(d, f), dst) for d, _, fs in os.walk(dst)
        for f in fs)
    check(
        first.returncode == 0 and got == want and len(want) > 0,
        f'sync: {lab} / {run} mirrored without distribution-function, source and restart files '
        f'({len(got)} of {len(want)} files; rc {first.returncode} {first.stderr.strip()[-200:]})'
    )
    copied = re.findall(r'copied (\S+) files', again.stdout)
    check(
        again.returncode == 0 and len(copied) >= 4 and set(copied) == {'0'},
        f'sync: a second sync copies nothing (runs, caches, geqdsks, Thomson files): {again.stdout!r}'
    )
    p = subprocess.run([
        sys.executable, '-c',
        'import json, os, check_viewer as c, gkview as gv, thomson\n'
        f'd, built = c.headless({{"sim": "{lab}"}})\n'
        'r = d["run"]\n'
        'print(json.dumps([gv.geqdsk_path(r), thomson.shot_file(r.shot), d["sync_from"], '
        'os.path.exists(gv.cache_path(r.path)), sorted(set(built.values()))]))'
    ],
                       env=env,
                       capture_output=True,
                       text=True,
                       timeout=900,
                       cwd=HERE)
    out = json.loads(
        p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else None
    check(
        out is not None and out[0].startswith(base) and out[1]
        # the Thomson file: the mirror's sim-init copy (under base) or its own Flux copy (data/runs/flux), which
        # the viewer prefers when the shot has one
        and out[1].startswith(
            (base, data)) and out[2] == ['stand-in', gv.BASE, gv.DATA] and
        out[3] and out[4] == ['ok'],
        f'sync: the viewer opens the mirror, every tab, its geqdsk, Thomson file and cache the mirror\'s own, '
        f'and offers the Sync button: {out or p.stderr.strip()[-300:]}; the sync said {first.stdout!r}'
    )
  keep = gv.CONFIG.get('remote')
  try:
    gv.CONFIG['remote'] = {'host': 'stand-in', 'base': gv.BASE}
    own = sync.remote()
  finally:
    gv.CONFIG.pop('remote') if keep is None else gv.CONFIG.update(remote=keep)
  check(
      own is None,
      'sync: a remote whose base is this machine\'s own base: nothing to sync')


# --------------------------------------------------------------------------------------- device background (11-14)
def _wall_picture(w, path):
  """A picture of the wall polygon w (R, Z), red inside and blue outside, written to path; returns its extent (the
  wall with a margin), [R_left, R_right, Z_bottom, Z_top]."""
  from PIL import Image, ImageDraw
  r0, r1, z0, z1 = w[:, 0].min() - 0.2, w[:, 0].max() + 0.3, w[:, 1].min(
  ) - 0.2, w[:, 1].max() + 0.2
  h = 1600
  wd = int(round(h * (r1 - r0) / (z1 - z0)))
  im = Image.new('RGB', (wd, h), (0, 0, 255))
  ImageDraw.Draw(im).polygon([((r - r0) / (r1 - r0) * wd,
                               (z1 - z) / (z1 - z0) * h) for r, z in w],
                             fill=(255, 0, 0))
  im.save(path)
  return [float(r0), float(r1), float(z0), float(z1)]


def _side_points(wall, clip, off):
  """Points off pixels either side of each wall segment at a quarter, half and three quarters of its length (wall
  in pixels, x right and y down; clip: the drawn box x0, y0, x1, y1), with whether each is inside the wall polygon.
  Points nearer the wall than off - 1 px (a corner, the wall line) and outside clip are left out."""
  from matplotlib.path import Path
  wall = np.asarray(wall, float)
  poly, a, b = Path(wall), wall[:-1], wall[1:]
  seg = b - a
  out = []
  for p0, d in zip(a, seg):
    length = np.hypot(*d)
    if length < 3 * off:
      continue
    for f, sgn in [(f, sgn) for f in (0.25, 0.5, 0.75) for sgn in (1, -1)]:
      p = p0 + f * d + sgn * off * np.array([-d[1], d[0]]) / length
      if not (clip[0] + off <= p[0] <= clip[2] - off
              and clip[1] + off <= p[1] <= clip[3] - off):
        continue
      t = np.clip(
          np.einsum('ij,ij->i', p - a, seg) /
          np.maximum(np.einsum('ij,ij->i', seg, seg), 1e-12), 0, 1)
      if np.min(np.hypot(*(a + t[:, None] * seg - p).T)) < off - 1:
        continue
      out.append((p, poly.contains_point(p)))
  return out


def _side_errors(img, wall, clip, off):
  """Sample img (rows from the top) at _side_points: a point outside the wall polygon must be blue, one inside must
  not be (the picture, or the cells over it). Returns (points sampled, the wrong ones)."""
  wrong, pts = [], _side_points(wall, clip, off)
  for p, inside in pts:
    r, g, bl = img[int(round(p[1])), int(round(p[0]))][:3]
    if (bl > 180 and r < 80 and g < 80) == inside:
      wrong.append((round(p[0]), round(p[1]), 'inside' if inside else 'outside',
                    (r, g, bl)))
  return len(pts), wrong


def _blue(px):
  """Pixels of the test picture's blue (outside the wall), drawn at full opacity."""
  return (px[..., 2] > 180) & (px[..., 0] < 80) & (px[..., 1] < 80)


def _pair_colours(img, pairs, clip):
  """Of pairs of pixels ((x, y), (x', y')) that both lie inside one colour (each one's 3 x 3 neighbourhood: a
  cell's inside, not its edge or a line, nor a pixel's rounding onto one; a thin cell gives none) inside clip (the
  drawn box x0, y0, x1, y1, 2 px in), how many have the same colour at both (each channel within 6), and how many
  there were."""
  n = same = 0
  for (x0, y0), (x1, y1) in pairs:
    p0, p1 = (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1)))
    if not all(clip[0] + 2 <= q[0] <= clip[2] - 2 and clip[1] +
               2 <= q[1] <= clip[3] - 2 for q in (p0, p1)):
      continue
    if any(
        np.ptp(img[q[1] - 1:q[1] + 2,
                   q[0] - 1:q[0] + 2, :3].astype(int).reshape(-1, 3),
               axis=0).max() > 6 for q in (p0, p1)):
      continue
    n += 1
    same += int(
        np.abs(img[p0[1], p0[0], :3].astype(int) -
               img[p1[1], p1[0], :3].astype(int)).max() <= 6)
  return same, n


async def _drive_poloidal(url, dbg, wall, centres):
  """The movie's poloidal plane, step by step (launched --background true --opacity 1 on Sim 2, a half domain):
  {'on': the picture at full opacity, 'slider': after the opacity slider's arrow keys, 'mirror': the half domain shown
  whole, 'off': the picture switched off}, each (canvas RGBA, the wall in canvas px, the drawn box in canvas px, the
  device pixel ratio, cell-centre pairs (Z, -Z) in canvas px, the surface colour, the slider's shown value, the
  render number of the movie shown, movie_widget's)."""
  from PIL import Image
  latest = "__deep('.gkv-movie').reduce((a, e) => (+e.dataset.render || 0) > (+(a && a.dataset.render) || 0) ? e : a, null)"  # the movie the page shows now (marimo may render a new one into the same element)
  grab = (
      "(() => { const el = " + latest + ", cv = el.querySelector('canvas.rz'), "
      f"b = el.__rz.box(), w = {json.dumps(np.asarray(wall).tolist())}, "
      f"c = {json.dumps(np.asarray(centres).round(5).tolist())}; "
      "const p0 = el.__rz.px(b[0], b[3]), p1 = el.__rz.px(b[1], b[2]), x = cv.getContext('2d'), "
      "s = x.getImageData(1, 1, 1, 1).data, sl = __deep('[role=slider]').find(e => { let n = e; for (let i = 0; "
      "i < 6 && n; i++) { n = n.parentElement || (n.getRootNode() && n.getRootNode().host); if (n && "
      "(n.textContent || '').includes('background opacity')) return true; } return false; }); "
      # the value the slider shows beside it (marimo's show_value): its aria-valuenow is an index into steps=
      "let v = null; for (let n = sl, i = 0; n && v === null && i < 6; i++) { "
      "n = n.parentElement || (n.getRootNode() && n.getRootNode().host); "
      "const d = n && n.querySelector && n.querySelector('div.text-muted-foreground'); "
      "if (d && /^\\d*\\.?\\d+$/.test(d.textContent.trim())) v = +d.textContent.trim(); } "
      "return { png: cv.toDataURL('image/png'), wall: w.map(q => el.__rz.px(q[0], q[1])), "
      "clip: [p0[0], p0[1], p1[0], p1[1]], dpr: window.devicePixelRatio || 1, "
      "pairs: c.map(q => [el.__rz.px(q[0], q[1]), el.__rz.px(q[0], -q[1])]), surf: [s[0], s[1], s[2]], "
      "slider: v, render: +el.dataset.render }; })()")
  out = {}

  async def shot(name):
    try:
      g = await c.strict(grab)
    except RuntimeError as e:
      raise RuntimeError(f'step {name!r}: {e}') from None
    out[name] = (np.asarray(
        Image.open(io.BytesIO(base64.b64decode(g['png'].split(
            ',', 1)[1]))).convert('RGBA')), g['wall'], g['clip'], g['dpr'],
                 g['pairs'], g['surf'], g['slider'], g['render'])

  async def rebuilt(
      switch):  # a switch that remakes the movie: wait for the new one, drawn
    before = await c.strict(f"+(({latest}) || {{}}).dataset.render || 0")
    try:
      await c.strict(f"__switch({json.dumps(switch)}).click()")
    except RuntimeError as e:
      raise RuntimeError(f'the switch {switch!r}: {e}') from None
    if not await c.until(
        f"(e => e && +e.dataset.render > {before} && +(e.dataset.draws || 0) > 0)({latest})",
        120):
      raise RuntimeError(f'the switch {switch!r}: no new movie in 120 s')
    await asyncio.sleep(2)

  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until(f"(e => e && +(e.dataset.draws || 0) > 0)({latest})", 180)
    await c.until(
        "Object.values(window.__gkvBackground || {}).some(i => i.complete && i.naturalWidth)",
        60)
    await asyncio.sleep(2)  # the movie redraws when the picture arrives
    await shot('on')
    # the opacity slider: eight steps down with the keyboard (Radix: the focused thumb takes the arrow keys)
    await c.strict(
        "__deep('[role=slider]').find(e => { let n = e; for (let i = 0; i < 6 && n; i++) { n = n.parentElement "
        "|| (n.getRootNode() && n.getRootNode().host); if (n && (n.textContent || '').includes('background "
        "opacity')) return true; } return false; }).focus()")
    for _ in range(8):
      for kind in ('keyDown', 'keyUp'):
        await c.call('Input.dispatchKeyEvent',
                     type=kind,
                     key='ArrowLeft',
                     code='ArrowLeft',
                     windowsVirtualKeyCode=37)
      await asyncio.sleep(0.15)
    await asyncio.sleep(3)
    await shot('slider')
    await rebuilt('show the full domain')
    await shot('mirror')
    # the picture off: the same movie redraws without it (a property of the widget, not a new movie)
    await c.strict_choose(LAYERS_DROPDOWN, 'the device background')
    await asyncio.sleep(4)
    await shot('off')
  return out


def part_machine():
  """(2026-11-17) The whole machine view of the poloidal plane: on every simulation viewer.json offers (a half domain
  also shown whole), 'whole machine' follows 'whole domain' and frames the domain, the whole wall and the device
  picture (its extent); where it is not offered neither reaches out of the whole domain's frame; a run with neither
  has none; the map drawn at it has the wall and the picture inside its axes."""
  import matplotlib.pyplot as plt
  import gkview as gv
  import viewer_plots as vp

  def inside(inner, outer, tol=1e-9):
    return (inner[0] >= outer[0] - tol and inner[1] <= outer[1] + tol
            and inner[2] >= outer[2] - tol and inner[3] <= outer[3] + tol)

  def extents(run):
    """(name, (R0, R1, Z0, Z1)) of the machine's parts: the whole wall, the picture."""
    w, pic = gv.wall(run), gv.device_image(run.device)
    p = [] if w is None else [('wall', (w[:, 0].min(), w[:, 0].max(),
                                        w[:, 1].min(), w[:, 1].max()))]
    return p + ([] if pic is None else [('picture', tuple(pic[1]))])

  runs, seen, bad = {}, [], []
  for lab, d, dflt, _ in gv.SIMS:
    runs[lab] = run = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
    for mirror in ((False, True) if run.layout.half else (False, )):
      b = vp.zoom_boxes(run, mirror=mirror)
      keys, m = list(b), b.get('whole machine')
      frame = m if m is not None else b['whole domain']
      ok = all(inside(e, frame)
               for _, e in extents(run)) and inside(b['whole domain'], frame)
      if m is not None:
        ok &= keys.index('whole machine') == keys.index('whole domain') + 1
        seen.append(lab + (' mirrored' if mirror else ''))
      if not ok:
        bad.append((lab, mirror, keys, m, extents(run)))
  check(
      not bad and len(seen) >= 1,
      f"whole machine: offered after 'whole domain' on {seen}; it (or, where not offered, the whole domain) frames "
      f"the whole wall and the device picture of every simulation; failures {bad}"
  )

  run = runs['Sim 2']
  keep = gv.wall, gv.device_image
  gv.wall, gv.device_image = (lambda r: None), (lambda dev: None)
  try:
    none = vp.zoom_boxes(run, mirror=True)
  finally:
    gv.wall, gv.device_image = keep
  check(
      'whole machine' not in none and 'whole domain' in none,
      f'whole machine: not offered for a run with no wall and no picture (Sim 2 with both taken away): {list(none)}'
  )

  got = {}
  for lab in [l for l in ('ASDEX Upgrade', 'Sim 2') if l in runs]:
    run = runs[lab]
    fs = run.frames()
    fr, fr0 = gv.frame(run, fs[-1]), gv.frame(run, fs[0])
    fig = vp.map_figure(run,
                        fr,
                        fr0,
                        'n_elc',
                        'value',
                        zoom='whole machine',
                        background=vp.device_background(run.device),
                        mirror=run.layout.half)
    fig.canvas.draw()
    ax = next(a for a in fig.axes if a.get_xlabel().startswith('R'))
    lim = (*sorted(ax.get_xlim()), *sorted(ax.get_ylim()))
    got[lab] = (all(inside(e, lim, 1e-6)
                    for _, e in extents(run)), tuple(round(v, 3) for v in lim))
    plt.close(fig)
  check(
      len(got) == 2 and all(v[0] for v in got.values()),
      f'whole machine, matplotlib: the axes hold the whole wall and the picture (ASDEX Upgrade, Sim 2 shown whole): '
      f'{got}')


def part_poloidal(chrome=None):
  """The poloidal plane's extras on Sim 2 (a half domain), with a test picture red inside its wall and blue outside
  (viewer.json "device_image"): the picture lies where its extent says, under the map (matplotlib: the whole domain
  and the lower divertor) and, with chrome, under the page's movie (a few pixels either side of every wall segment,
  outside is blue and inside is not); the opacity slider redraws the movie's picture at its value without remaking
  the movie; the half domain shown whole puts each cell's colour at its mirror image (the map and the page; not
  without the switch); switched off, the picture leaves no trace."""
  import matplotlib.pyplot as plt
  import gkview as gv
  import viewer_plots as vp
  lab, simdir, run_name, _ = next(s for s in gv.SIMS if s[0] == 'Sim 2')
  run = gv.open_run(os.path.join(gv.runs_root(simdir), run_name), lab)
  w = gv.wall(run)
  cen = np.concatenate(
      [gv.cell_centres(run.nodes[b]).reshape(-1, 2) for b in range(run.nb)])
  with tempfile.TemporaryDirectory() as tmp:
    pic = os.path.join(tmp, 'wall.png')
    image = {'file': pic, 'extent': _wall_picture(w, pic), 'opacity': 1.0}
    keep = gv.CONFIG.get('device_image')
    gv.CONFIG['device_image'] = image
    try:
      bg = vp.device_background(run.device)
    finally:
      gv.CONFIG.pop('device_image') if keep is None else gv.CONFIG.update(
          device_image=keep)
    fs = run.frames()
    fr, fr0 = gv.frame(run, fs[-1]), gv.frame(run, fs[0])
    got, pairs = {}, {}
    for zoom, mirror in (('whole domain', False), ('lower divertor', False),
                         ('whole domain', True), ('outboard midplane', True),
                         ('inboard midplane', True)):
      fig = vp.map_figure(run,
                          fr,
                          fr0,
                          'T_elc',
                          'value',
                          zoom=zoom,
                          background=bg,
                          mirror=mirror)
      fig.set_dpi(150)
      fig.canvas.draw()
      img = np.asarray(fig.canvas.buffer_rgba())
      ax = next(a for a in fig.axes if a.get_xlabel().startswith('R'))
      h = img.shape[0]
      to_px = lambda pts: np.c_[ax.transData.transform(pts)[:, 0], h - ax.
                                transData.transform(pts)[:, 1]]  # noqa: E731
      bb = ax.bbox
      if mirror:
        pairs[zoom] = _pair_colours(img, zip(to_px(cen), to_px(cen * [1, -1])),
                                    (bb.x0, h - bb.y1, bb.x1, h - bb.y0))
      else:
        got[zoom] = _side_errors(img, to_px(w),
                                 (bb.x0, h - bb.y1, bb.x1, h - bb.y0), 5)
      plt.close(fig)
    check(
        all(n >= 10 and not bad for n, bad in got.values()),
        'device background, matplotlib: the picture under the map is where its extent puts it (outside the wall '
        f'blue, inside not, 5 px either side of each wall segment): '
        f'{ {z: (n, bad[:3]) for z, (n, bad) in got.items()} }')
    same, n = (sum(v[k] for v in pairs.values()) for k in (0, 1))
    check(
        n >= 50 and same == n
        and 'upper divertor' in vp.zoom_boxes(run, mirror=True)
        and 'upper divertor' not in vp.zoom_boxes(run),
        f"half domain shown whole, matplotlib: every cell's colour also at its mirror image ({same} of {n} cell "
        f"insides; by view {pairs}); "
        "the mirror image's divertor offered as a view")
    if chrome is None:
      return
    data = os.path.join(tmp, 'data')
    os.makedirs(data)
    json.dump(dict(gv.CONFIG, base=gv.BASE, device_image=image),
              open(os.path.join(data, 'viewer.json'), 'w'))
    os.symlink(gv.RUNS,
               os.path.join(data,
                            'runs'))  # the caches: the movie opens at once
    args = [
        '--sim', 'Sim 2', '--background', 'true', '--opacity', '1', '--mirror',
        'false'
    ]
    with served(chrome, args, env={'GK_VIEWER_DATA': data}) as (url, dbg):
      check(
          url is not None,
          'poloidal extras: view.sh serves the page on a data directory with a picture'
      )
      if url is None:
        return
      st = asyncio.run(_drive_poloidal(url, dbg, w, cen))
  img, wall_px, clip, dpr, pr, surf, _, _ = st['on']
  n_on, bad_on = _side_errors(img, wall_px, clip, 6 * dpr)
  check(
      n_on >= 10 and not bad_on,
      f'device background, the page: the movie draws the picture where its extent puts it ({n_on} points, '
      f'wrong {bad_on[:3]})')
  img2, wall2, clip2, dpr2, _, surf2, val, render2 = st['slider']
  same_movie = render2 == st['on'][7]
  # outside the wall (no cells there), the picture's blue over the surface at the slider's opacity
  want = None if val is None else np.array(
      [0, 0, 255]) * val + np.array(surf2) * (1 - val)
  seen = [
      img2[int(round(p[1])), int(round(p[0])), :3].astype(int)
      for p, inside in _side_points(wall2, clip2, 6 * dpr2) if not inside
  ]
  off_blend = [
      c.tolist() for c in seen if want is None or np.abs(c - want).max() > 12
  ]
  check(
      val is not None and abs(val - 0.6) < 1e-6 and same_movie
      and len(seen) >= 5 and not off_blend,
      f'the opacity slider: eight arrow-key steps take it to {val}, the movie redraws the picture at that opacity '
      f'(outside the wall {len(seen) - len(off_blend)} of {len(seen)} pixels the blend '
      f'{None if want is None else want.round().tolist()}; others {off_blend[:4]}), the movie itself not remade '
      f'({same_movie})')
  same_off, n_off = _pair_colours(st['on'][0], st['on'][4], st['on'][2])
  same_m, n_m = _pair_colours(st['mirror'][0], st['mirror'][4], st['mirror'][2])
  check(
      n_m >= 15 and same_m == n_m and (n_off == 0 or same_off < 0.2 * n_off),
      f"half domain shown whole, the page: every sampled cell's colour also at its mirror image ({same_m} of "
      f"{n_m}); without the switch the view holds no mirror image ({n_off} pairs in the drawn box, {same_off} alike)"
  )
  check(
      int(_blue(st['off'][0]).sum()) == 0 and st['off'][7] == st['mirror'][7],
      f'device background switched off: no trace of the picture ({int(_blue(st["off"][0]).sum())} blue pixels), '
      f'the movie not made again (render {st["mirror"][7]} -> {st["off"][7]})')


# ------------------------------------------------------------------------------ the lines over the cells (11-16)
# viewer_plots.Layers' fields for the lines over the cells, the view keys, the switches
LINES = ('separatrix', 'wall', 'outlines')
LINE_LABELS = {  # their choices in the sidebar's LAYERS_DROPDOWN (until 2026-11-19 switches, 'show ...')
    'separatrix': 'the separatrix',
    'wall': 'the wall (limiter)',
    'outlines': 'the block boundaries'
}


def _line_paths(run, mirror):
  """The lines the poloidal plane draws, by switch, as groups of (R, Z) polylines along the cell edges
  (gkview.cell_edges: curves through the Gauss nodes, or chords): the separatrix (the inner edge of each SOL block
  with an aligned block under it, the LCFS row of a limited block), every block's outline and the grid (every node
  row and column), one group each, and for a half domain shown whole a second one, their mirror image across Z = 0;
  the wall (the geqdsk's limiter, the whole vessel already), one group."""
  import gkview as gv
  lay, sz = run.layout, (1, -1) if mirror and run.layout.half else (1, )
  E = gv.cell_edges(run)
  rows, cols = E['rows'], E['cols']
  ring = lambda b: np.concatenate(  # noqa: E731
      [rows[b][0], cols[b][-1], rows[b][-1][::-1], cols[b][0][::-1]])
  sep = [(b, 0) for b in range(run.nb)
         if lay.region[b] == 'sol' and lay.under.get(b) is not None] + list(
             lay.lcfs.items())
  return {
      'separatrix': [[rows[b][i] * [1, s] for b, i in sep] for s in sz],
      'wall': [[gv.wall(run)]] if gv.wall(run) is not None else [[]],
      'outlines': [[ring(b) * [1, s] for b in range(run.nb)] for s in sz],
      'grid':
      [[p * [1, s] for b in range(run.nb) for p in (*rows[b], *cols[b])]
       for s in sz]
  }


def _near(shape, paths, r):
  """A mask [h, w] of the pixels within about r of the polylines paths (px: x right, y down)."""
  from PIL import Image, ImageDraw
  im = Image.new('L', (shape[1], shape[0]), 0)
  d = ImageDraw.Draw(im)
  for p in paths:
    p = np.asarray(p, float)
    d.line([tuple(q) for q in p], fill=255, width=int(2 * r + 1), joint='curve')
    for q in (p[0], p[-1]):
      d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=255)
  return np.asarray(im) > 0


def _along(paths, clip, step=3.0):
  """Points every step px along the polylines paths (px) that lie inside clip (x0, y0, x1, y1), 3 px in."""
  out = []
  for p in paths:
    p = np.asarray(p, float)
    for a, b in zip(p[:-1], p[1:]):
      n = max(int(np.hypot(*(b - a)) // step), 1)
      out += [a + (b - a) * t for t in np.arange(n) / n]
  out = np.array(out).reshape(-1, 2)
  return out[(out[:, 0] >= clip[0] + 3) & (out[:, 0] <= clip[2] - 3) &
             (out[:, 1] >= clip[1] + 3) & (out[:, 1] <= clip[3] - 3)]


def _switched(a, b, groups, clip, r):
  """What one switch changed between images a and b (rows from the top), judged on its line's groups of paths (px;
  _line_paths') inside the drawn box clip (x0, y0, x1, y1): (the least, over the groups, share of points along a
  group's paths, every 3 px, where a pixel within 1 px differs by more than 8 in a channel; the fewest points of a
  group; how many pixels of the whole image differ but further than r from the paths or outside clip: what else it
  changed)."""
  diff = np.abs(a[..., :3].astype(int) - b[..., :3].astype(int)).max(-1) > 8
  grown = diff.copy()
  for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
      grown |= np.roll(np.roll(diff, dy, 0), dx, 1)
  share, npts = [], []
  for paths in groups:
    pts = _along(paths, clip)
    hit = grown[np.round(pts[:, 1]).astype(int),
                np.round(pts[:, 0]).astype(int)]
    share.append(float(hit.mean()) if len(pts) else 0.0)
    npts.append(len(pts))
  x0, y0, x1, y1 = (int(round(v)) for v in clip)
  allowed = np.zeros_like(diff)
  allowed[max(y0 - 1, 0):y1 + 2, max(x0 - 1, 0):x1 + 2] = True
  allowed &= _near(diff.shape, [p for paths in groups for p in paths], r)
  return round(min(share), 3), min(npts), int((diff & ~allowed).sum())


def _line_verdicts(imgs, paths, clip, r):
  """imgs: {(separatrix, wall, outlines) switch states: image}, with all on, all off, each alone and each but one.
  For each line: (alone against all off: its switch draws it, and nothing else; all on against all but it: its
  switch takes it away, and nothing else), each _switched's."""
  out = {}
  for k, name in enumerate(LINES):
    alone = tuple(i == k for i in range(3))
    but = tuple(i != k for i in range(3))
    out[name] = (_switched(imgs[alone], imgs[(False, ) * 3], paths[name], clip,
                           r),
                 _switched(imgs[(True, ) * 3], imgs[but], paths[name], clip, r))
  return out


def _verdicts_ok(v, share=0.5):
  return all(n >= 10 and s >= share and not stray for pair in v.values()
             for s, n, stray in pair)


LINE_STATES = [(True, True, True), (False, True, True), (True, False, True),
               (True, True, False), (True, False, False), (False, True, False),
               (False, False, True), (False, False, False)]


async def _drive_lines(url, dbg, paths, shots):
  """The movie of Sim 2 (launched with its half domain shown whole and the device picture), its poloidal plane in
  each LINE_STATES state, reached by clicking the sidebar's switches: {state: (canvas RGBA, the drawn box in canvas
  px, the paths in canvas px by line, the render number of the movie shown, the page's address)}. A screenshot of
  the page in each state with one line off, in shots."""
  from PIL import Image
  latest = (
      "__deep('.gkv-movie').reduce((a, e) => (+e.dataset.render || 0) > (+(a && a.dataset.render) || 0) "
      "? e : a, null)")
  rz = {
      k: [[np.asarray(p).round(5).tolist() for p in g] for g in v]
      for k, v in paths.items()
  }
  grab = (
      "(() => { const el = " + latest + ", cv = el.querySelector('canvas.rz'), "
      f"P = {json.dumps(rz)}; "
      "const px = {}; for (const k in P) px[k] = P[k].map(g => g.map(p => p.map(q => el.__rz.px(q[0], q[1])))); "
      "return { png: cv.toDataURL('image/png'), area: el.__rz.area(), px, render: +el.dataset.render, "
      "search: location.search }; })()")
  out = {}
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until(f"(e => e && +(e.dataset.draws || 0) > 0)({latest})", 180)
    await c.until(
        "Object.values(window.__gkvBackground || {}).some(i => i.complete && i.naturalWidth)",
        60)
    await asyncio.sleep(2)  # the movie redraws when the picture arrives
    now = (True, True, True)
    for state in LINE_STATES:
      # the movie shown, drawn again (or a new one: the check below then fails on its render number)
      render, draws = await c.strict(
          f"(e => [+e.dataset.render, +e.dataset.draws])({latest})")
      for name, a, b in zip(LINES, now, state):
        if a != b:
          await c.strict_choose(LAYERS_DROPDOWN, LINE_LABELS[name])
      if state != now:
        kinds = sorted(
            ['quantity'] +
            [k for k, on in zip(('sep', 'wall', 'outline'), state) if on])
        if not await c.until(
            f"(e => e && (+e.dataset.render !== {render} || +e.dataset.draws > {draws}) && "
            f"JSON.stringify([...e.__rz.lines()].sort()) === "
            f"{json.dumps(json.dumps(kinds, separators=(',', ':')))})({latest})",
            60):
          raise RuntimeError(
              f'the movie did not redraw with the lines {kinds} in 60 s')
        await asyncio.sleep(1.5)
      now = state
      g = await c.strict(grab)
      out[state] = (np.asarray(
          Image.open(io.BytesIO(base64.b64decode(g['png'].split(
              ',', 1)[1]))).convert('RGBA')), g['area'], g['px'], g['render'],
                    g['search'])
      if shots and sum(state) == 2:
        await c.shot(
            os.path.join(shots, f'lines_{LINES[state.index(False)]}_off.png'))
  return out


def part_lines(chrome=None, shots=None):
  """The lines over the poloidal plane's cells (2026-11-16), each on a switch: the separatrix, the wall, the block
  outlines. On Sim 2 (a half domain), the map (matplotlib: the whole domain shown whole, the lower divertor) and,
  with chrome, the page's movie (the whole domain shown whole, over the device picture): each line's switch alone
  draws pixels along that line and nowhere else, and taking it away from all three changes pixels along that line
  and nowhere else (the strips unchanged); every switch off leaves the map as it is with its lines removed; the
  movie redraws at each click, not made again. The Static figure and Diffusivity tabs (the notebook launched with
  switches off) and the movie export draw with the switches given."""
  import matplotlib.pyplot as plt
  import gkview as gv
  import viewer_plots as vp
  lab, simdir, run_name, _ = next(s for s in gv.SIMS if s[0] == 'Sim 2')
  run = gv.open_run(os.path.join(gv.runs_root(simdir), run_name), lab)
  fs = run.frames()
  fr, fr0 = gv.frame(run, fs[-1]), gv.frame(run, fs[0])
  for zoom, mirror in (('whole domain', True), ('lower divertor', False)):
    imgs, bare = {}, None
    for state in LINE_STATES:
      fig = vp.map_figure(run,
                          fr,
                          fr0,
                          'T_elc',
                          'value',
                          zoom=zoom,
                          mirror=mirror,
                          layers=vp.Layers(**dict(zip(LINES, state))))
      fig.set_dpi(150)
      fig.canvas.draw()
      imgs[state] = np.asarray(fig.canvas.buffer_rgba()).copy()
      ax = next(a for a in fig.axes if a.get_xlabel().startswith('R'))
      # all on: the paths in px, and the same map with every line taken off its axes (what all off must give)
      if all(state):
        h = imgs[state].shape[0]
        to_px = lambda pts: np.c_[ax.transData.transform(pts)[:, 0], h - ax.
                                  transData.transform(pts)[:, 1]]  # noqa: E731
        clip = (ax.bbox.x0, h - ax.bbox.y1, ax.bbox.x1, h - ax.bbox.y0)
        px = {
            k: [[to_px(p) for p in g] for g in v]
            for k, v in _line_paths(run, mirror).items()
        }
        for ln in list(ax.lines):
          ln.remove()
        fig.canvas.draw()
        bare = np.asarray(fig.canvas.buffer_rgba()).copy()
      plt.close(fig)
    v = _line_verdicts(imgs, px, clip, 4)
    left = int((np.abs(imgs[(False, ) * 3][..., :3].astype(int) -
                       bare[..., :3].astype(int)).max(-1) > 0).sum())
    check(
        _verdicts_ok(v) and left == 0,
        f'lines over the cells, matplotlib ({zoom}{", shown whole" if mirror else ""}): each switch alone draws '
        f'its line and nothing else, and taken away removes it and nothing else (share of points along the line '
        f'changed, points, pixels changed elsewhere: {v}); all off = the map with its lines removed ({left} '
        f'pixels differ)')
  # every map the viewer draws takes the switches: the notebook's Static figure and Diffusivity tabs (launched with
  # the separatrix and the outlines off), the movie export
  want = vp.Layers(separatrix=False, outlines=False)
  seen, orig = [], vp.map_figure

  def recorded(*a, **kw):
    seen.append((sys._getframe(1).f_code.co_name, kw.get('layers')))
    return orig(*a, **kw)

  vp.map_figure = recorded
  try:
    d, built = headless({
        'sim': 'Sim 2',
        'separatrix': 'false',
        'outlines': 'false'
    })
    plt.close(d['static_figure']())
    with tempfile.TemporaryDirectory() as tmp:
      vp.render_movie(run,
                      d['summ'],
                      fs[-2:],
                      'T_elc',
                      'value',
                      False,
                      'whole domain',
                      vp.LOOKS['dark'],
                      os.path.join(tmp, 'm.mp4'),
                      layers=want)
  finally:
    vp.map_figure = orig
  callers = {f for f, _ in seen}
  check(
      d['layers_shown'] == want
      and d['movie'].widget.layers == ['quantity', 'wall']
      and {'static_figure', 'diffusivity_map', 'render_movie'} <= callers
      and all(ln == want for _, ln in seen)
      and (d['view']['separatrix'], d['view']['wall'],
           d['view']['outlines']) == (False, True, False),
      f'launched with the separatrix and the block outlines off: the switches {d["layers_shown"]}, the movie draws '
      f'{d["movie"].widget.layers}, every map drawn takes them ({sorted(callers)}: '
      f'{sorted({str(ln) for _, ln in seen})}), the view keeps them')
  if chrome is None:
    return
  args = [
      '--sim', 'Sim 2', '--mirror', 'true', '--background', 'true', '--opacity',
      '0.6'
  ]
  with served(chrome, args) as (url, dbg):
    check(url is not None, 'lines over the cells: view.sh serves the page')
    if url is None:
      return
    try:
      st = asyncio.run(
          _drive_lines(url, dbg, {
              k: v
              for k, v in _line_paths(run, True).items() if k in LINES
          }, shots))
    except RuntimeError as e:
      check(False, f'lines over the cells, the page: {e}')
      return
  _, area, px, render0, _ = st[(True, ) * 3]
  v = _line_verdicts({k: s[0] for k, s in st.items()}, px, area, 3)
  renders = {s[3] for s in st.values()}
  search = st[(False, ) * 3][4]
  check(
      _verdicts_ok(v) and renders == {render0}
      and all(f'{k}=false' in search for k in LINES),
      f'lines over the cells, the page (the whole domain shown whole, over the device picture): each switch alone '
      f'draws its line and nothing else, and taken away removes it and nothing else ({v}); the movie redrawn at '
      f'each click, not made again (renders {sorted(renders)}); the address holds the switches ({search[-80:]})'
  )
  if shots:
    from PIL import Image
    for state, s in st.items():
      if sum(state) == 2:
        Image.fromarray(s[0]).save(
            os.path.join(shots,
                         f'lines_canvas_{LINES[state.index(False)]}_off.png'))


# ------------------------------------------------------------------------------ the grid and the quantity (11-16)
# the four device runs of research/tokamak/regr_devices_20261116 (beside base's research/nstxu): ASDEX Upgrade's
# coarse grid for the curves, TCV's and DIII-D's in the page
DEVICE_RUNS = os.path.join('..', 'tokamak', 'regr_devices_20261116', 'runs')


def _cells_mask(shape, polys, r):
  """A mask [h, w] of the pixels inside the polygons polys (px) or within about r of them."""
  from PIL import Image, ImageDraw
  im = Image.new('L', (shape[1], shape[0]), 0)
  d = ImageDraw.Draw(im)
  for q in polys:
    d.polygon([tuple(p) for p in q], fill=255)
  # grown by r: each outline drawn r wide on either side (a polygon's own outline width grows it inward)
  return (np.asarray(im) > 0) | _near(shape,
                                      [np.vstack([q, q[:1]]) for q in polys], r)


def _quantity_verdict(on, off, polys, centres, clip, r):
  """What the quantity switch changed between images on and off: (the share of the cell centres, px, inside clip,
  where a pixel differs; how many; how many pixels differ outside the cells, polys px, grown by r, or outside
  clip)."""
  diff = np.abs(on[..., :3].astype(int) - off[..., :3].astype(int)).max(-1) > 8
  c = np.array([
      p for p in centres if clip[0] + 3 <= p[0] <= clip[2] - 3 and clip[1] +
      3 <= p[1] <= clip[3] - 3
  ]).reshape(-1, 2)
  hit = diff[np.round(c[:, 1]).astype(int), np.round(c[:, 0]).astype(int)]
  x0, y0, x1, y1 = (int(round(v)) for v in clip)
  allowed = np.zeros_like(diff)
  allowed[max(y0 - 1, 0):y1 + 2, max(x0 - 1, 0):x1 + 2] = True
  allowed &= _cells_mask(diff.shape, polys, r)
  return (round(float(hit.mean()), 3) if len(c) else 0.0, len(c),
          int((diff & ~allowed).sum()))


def _cell_geometry(run, mirror):
  """(cell polygons [n, m, (R, Z)]: the regions their edges bound, gkview.cell_polygons; a point inside each [n, (R, Z)])
  of every block, mirrored too for a half domain shown whole; cells without a value at the first frame left out
  (they are not filled)."""
  import gkview as gv
  fr = gv.frame(run, run.frames()[0])
  quads, cen = [], []
  for s in ((1, -1) if mirror and run.layout.half else (1, )):
    for b in range(run.nb):
      q = gv.cell_polygons(run, b) * [1, s]
      ok = np.isfinite(fr[b]['T_elc'])
      quads.append(q[ok])
      k = q.shape[
          2] // 4  # points to an edge: a point inside each cell, between its psi edges' middles (the
      # corners' mean of a long curved cell lies outside it)
      cen.append(0.5 * (q[:, :, k // 2] + q[:, :, 2 * k + k // 2])[ok])
  return np.concatenate(quads), np.concatenate(cen)


def _gauss_vs_chords(img_grid, img_none, run, to_px, clip):
  """Curves, not chords: (the share of the Gauss nodes, px, where the grid image differs from the bare one; how
  many; of the points on the chords facing Gauss nodes 4 px or more off their chord, those further than 2 px from
  every curve: how many, and how many of them differ, i.e. a chord drawn)."""
  import gkview as gv
  from gkyl_read import read_gkyl
  diff = np.abs(img_grid[..., :3].astype(int) -
                img_none[..., :3].astype(int)).max(-1) > 8
  grown = diff.copy()
  for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
      grown |= np.roll(np.roll(diff, dy, 0), dx, 1)
  E = gv.cell_edges(run)
  near = _near(
      diff.shape,
      [to_px(p) for b in range(run.nb)
       for p in (*E['rows'][b], *E['cols'][b])], 2)
  gauss, chord = [], []
  for b in range(run.nb):
    g = read_gkyl(run.f(b, 'geo_corn_nodes'))
    gt = int(g['meta'].get('geometry_type', -1))
    C = to_px(gv.physical_rz(g['data'], gt).reshape(
        -1, 2)).reshape(np.shape(g['data'])[:2] + (2, ))
    for d, (A, B) in ((0, (C[:, :-1], C[:, 1:])), (1, (C[:-1], C[1:]))):
      s = gv.physical_rz(
          np.asarray(read_gkyl(run.f(
              b, f'geo_surf{d}_mc2p_nodal_fd'))['data'])[..., :3], gt)
      S = to_px(s.reshape(-1, 2)).reshape(s.shape)
      for G in ((S[:, 0::2], S[:, 1::2]) if d == 0 else (S[0::2], S[1::2])):
        AB = B - A
        t = np.clip(((G - A) * AB).sum(-1) / np.maximum(
            (AB * AB).sum(-1), 1e-9), 0, 1)
        P = A + t[..., None] * AB  # the chord's point facing the node
        off = np.hypot(*(G - P).transpose(2, 0, 1))
        gauss += list(G.reshape(-1, 2))
        chord += list(P[off >= 4].reshape(-1, 2))
  inside = lambda p: (
      clip[0] + 3 <= p[0] <= clip[2] - 3 and clip[1] + 3 <= p[  # noqa: E731
          1] <= clip[3] - 3)
  gauss = np.array([p for p in gauss if inside(p)]).reshape(-1, 2)
  chord = np.array([
      p for p in chord if inside(p) and not near[int(round(p[1])),
                                                 int(round(p[0]))]
  ]).reshape(-1, 2)
  at = lambda m, P: m[np.round(P[:, 1]).astype(int),
                      np.round(P[:, 0]).astype(int)]  # noqa: E731
  return (round(float(at(grown, gauss).mean()), 3) if len(gauss) else 0.0,
          len(gauss), len(chord),
          int(at(diff, chord).sum()) if len(chord) else 0)


async def _drive_grid(url, dbg, cases, shots):
  """The movie's poloidal plane of each case (name, view keys opening it with the grid on and the quantity off, the
  grid's paths, cell quadrilaterals, cell centres in (R, Z)), the switches clicked through (quantity, grid) =
  (off, on), (on, on), (on, off), (off, off): {name: {state: (canvas RGBA, drawn box, grid paths px, quads px,
  centres px, render number)}}; screenshots of the first two states (the page and the plane) in shots."""
  from urllib.parse import urlencode
  from PIL import Image
  latest = (
      "__deep('.gkv-movie').reduce((a, e) => (+e.dataset.render || 0) > (+(a && a.dataset.render) || 0) "
      "? e : a, null)")
  out = {}
  async with opened(url, dbg) as c:
    for name, state, paths, quads, cen in cases:
      await c.call('Page.navigate', url=url + '&' + urlencode(state))
      await asyncio.sleep(3)
      await c.js(DEEP)
      await c.until(f"(e => e && +(e.dataset.draws || 0) > 0)({latest})", 240)
      await asyncio.sleep(2)
      P = json.dumps({
          'g': [[np.asarray(p).round(5).tolist() for p in g] for g in paths],
          'q':
          np.asarray(quads).round(5).tolist(),
          'c':
          np.asarray(cen).round(5).tolist()
      })
      grab = (
          "(() => { const el = " + latest +
          ", cv = el.querySelector('canvas.rz'), P = " + P + ", "
          "f = q => el.__rz.px(q[0], q[1]); return { png: cv.toDataURL('image/png'), area: el.__rz.area(), "
          "g: P.g.map(g => g.map(p => p.map(f))), q: P.q.map(p => p.map(f)), c: P.c.map(f), "
          "render: +el.dataset.render, layers: el.__rz.lines() }; })()")
      got, now = {}, (False, True)
      for st in ((False, True), (True, True), (True, False), (False, False)):
        render, draws = await c.strict(
            f"(e => [+e.dataset.render, +e.dataset.draws])({latest})")
        for lab, a, b in zip(
            ('the plotted quantity', 'the grid (every cell edge)'), now, st):
          if a != b:
            await c.strict_choose(LAYERS_DROPDOWN, lab)
        if st != now:  # the movie drawn again with the quantity and the grid as clicked (a line the run lacks: on)
          if not await c.until(
              f"(e => e && (+e.dataset.render !== {render} || +e.dataset.draws > {draws}) && "
              f"e.__rz.lines().includes('quantity') === {str(st[0]).lower()} && "
              f"e.__rz.lines().includes('grid') === {str(st[1]).lower()})({latest})",
              60):
            raise RuntimeError(
                f'{name}: the movie did not redraw with quantity, grid = {st} in 60 s'
            )
          await asyncio.sleep(1.5)
        now = st
        g = await c.strict(grab)
        got[st] = (np.asarray(
            Image.open(io.BytesIO(base64.b64decode(g['png'].split(
                ',', 1)[1]))).convert('RGBA')), g['area'], g['g'], g['q'],
                   g['c'], g['render'])
        if shots and st[1]:
          tag = f'grid_{name}_quantity_{"on" if st[0] else "off"}'
          await c.shot(os.path.join(shots, f'{tag}.png'))
          Image.fromarray(got[st][0]).save(
              os.path.join(shots, f'{tag}_plane.png'))
      out[name] = got
  return out


def part_grid(chrome=None, shots=None):
  """The grid (every cell edge, as curves) and the quantity on the poloidal plane, each on a switch (2026-11-16):
  on ASDEX Upgrade's device run (a coarse grid: curved edges, by path) and Sim 2 (shown whole; its surface node files hold zeros: chords and
  a note), the map (matplotlib) and, with chrome, the page's movie (TCV and DIII-D): the grid's switch draws or takes
  away pixels along the cell edges only (over the quantity too); the quantity's, inside the cells only, nearly every
  cell's centre; with both off and no other line the plane is bare; the grid passes through the Gauss nodes and not
  along the chords where they bend away; the plane alone (a half-width slide) loses its colour bar with the
  quantity; the movie is not made again."""
  import matplotlib.pyplot as plt
  import gkview as gv
  import viewer_plots as vp
  devices = os.path.normpath(os.path.join(gv.BASE, DEVICE_RUNS))
  runs = []
  if os.path.isdir(os.path.join(devices, 'asdex', 'rt_2x2v_p1')):
    runs.append(('ASDEX Upgrade',
                 gv.open_run(os.path.join(devices, 'asdex',
                                          'rt_2x2v_p1')), False))
  else:
    print(f'SKIP the grid on a device run: no {devices}/asdex/rt_2x2v_p1',
          flush=True)
  lab, simdir, run_name, _ = next(s for s in gv.SIMS if s[0] == 'Sim 2')
  runs.append(
      (lab, gv.open_run(os.path.join(gv.runs_root(simdir), run_name),
                        lab), True))
  off = dict(outlines=False, separatrix=False, wall=False)
  for name, run, mirror in runs:
    fr = fr0 = gv.frame(
        run,
        run.frames()[0])  # the first frame: no cell marked n <= 0 (its x)
    imgs = {}
    for q, g in ((False, False), (False, True), (True, False), (True, True)):
      fig = vp.map_figure(run,
                          fr,
                          fr0,
                          'T_elc',
                          'value',
                          mirror=mirror,
                          layers=vp.Layers(quantity=q, grid=g, **off))
      fig.set_dpi(150)
      ax = next(a for a in fig.axes if a.get_xlabel().startswith('R'))
      if (q, g) == (False, True):
        notes = [t.get_text() for t in ax.texts]
      for t in list(
          ax.texts):  # the chords' note (checked above): not a line's pixels
        t.remove()
      fig.canvas.draw()
      imgs[q, g] = np.asarray(fig.canvas.buffer_rgba()).copy()
      # (R, Z) -> px, frozen: a closed figure's transforms change
      h, tr = imgs[q, g].shape[0], ax.transData.frozen()
      to_px = lambda pts, tr=tr, h=h: tr.transform(
          pts) * [1, -1] + [0, h]  # noqa: E731
      clip = (ax.bbox.x0, h - ax.bbox.y1, ax.bbox.x1, h - ax.bbox.y0)
      plt.close(fig)
    E = gv.cell_edges(run)
    grid = [[to_px(p) for p in grp] for grp in _line_paths(run, mirror)['grid']]
    quads, cen = _cell_geometry(run, mirror)
    qpx = [to_px(qq) for qq in quads]
    v_alone = _switched(imgs[False, True], imgs[False, False], grid, clip, 3)
    v_over = _switched(imgs[True, True], imgs[True, False], grid, clip, 3)
    v_q = _quantity_verdict(imgs[True, False], imgs[False, False], qpx,
                            to_px(cen), clip, 2)
    x0, y0, x1, y1 = (int(round(v)) for v in clip)
    inner = imgs[False, False][y0 + 2:y1 - 2, x0 + 2:x1 - 2, :3].astype(int)
    surf = np.array(
        [int(vp.LOOKS['dark'].surf[i:i + 2], 16) for i in (1, 3, 5)])
    bare = int((np.abs(inner - surf).max(-1) > 2).sum())
    curves = _gauss_vs_chords(imgs[False, True], imgs[False, False], run, to_px,
                              clip) if E['curved'] else None
    figs = [
        vp.map_figure(run,
                      fr,
                      fr0,
                      'T_elc',
                      'value',
                      slide='half',
                      layers=vp.Layers(quantity=q)) for q in (True, False)
    ]
    nax = [len(f.axes) for f in figs]
    for f in figs:
      plt.close(f)
    note_ok = (not E['curved']) == any(
        t.startswith('cell edges drawn as chords') for t in notes)
    check(
        v_alone[0] >= 0.5 and v_alone[1] >= 10 and not v_alone[2]
        and v_over[0] >= 0.5 and not v_over[2] and v_q[0] >= 0.9
        and v_q[1] >= 10 and not v_q[2] and bare == 0 and nax == [2, 1]
        and note_ok
        and (curves is None or
             (curves[0] >= 0.9 and curves[2] >= 5 and curves[3] == 0)),
        f'the grid and the quantity, matplotlib ({name}{", shown whole" if mirror else ""}; edges '
        f'{"curved" if E["curved"] else "chords, said on the plane"}): the grid alone {v_alone}, over the quantity '
        f'{v_over} (share of points along the edges changed, points, pixels changed elsewhere); the quantity '
        f'{v_q} (share of cell centres changed, centres, pixels changed outside the cells); both off: {bare} '
        f'pixels of the plane not its surface; the plane alone has {nax} axes with / without the quantity'
        +
        ('' if curves is None else
         f'; through the Gauss nodes {curves[0]} of {curves[1]}, along the chords where they bend away '
         f'{curves[3]} of {curves[2]} points'))
  if chrome is None:
    return
  cases = []
  for dev in ('tcv', 'd3d'):
    p = os.path.join(devices, dev, 'rt_2x2v_p1')
    if not os.path.isdir(p):
      continue
    run = gv.open_run(p)
    quads, cen = _cell_geometry(run, False)
    cases.append(
        (dev,
         dict(path=p,
              frame='0',
              grid='true',
              quantity='false',
              **{k: 'false'
                 for k in off}), _line_paths(run, False)['grid'], quads, cen))
  if not cases:
    return
  with served(chrome, ['--path', cases[0][1]['path']]) as (url, dbg):
    check(url is not None, 'the grid and the quantity: view.sh serves the page')
    if url is None:
      return
    try:
      got = asyncio.run(_drive_grid(url, dbg, cases, shots))
    except RuntimeError as e:
      check(False, f'the grid and the quantity, the page: {e}')
      return
  for name, st in got.items():
    _, area, gpx, qpx, cpx, _ = st[False, True]
    v_alone = _switched(st[False, True][0], st[False, False][0], gpx, area, 3)
    v_over = _switched(st[True, True][0], st[True, False][0], gpx, area, 3)
    v_q = _quantity_verdict(st[True, False][0], st[False, False][0], qpx, cpx,
                            area, 2)
    renders = {s[5] for s in st.values()}
    check(
        v_alone[0] >= 0.5 and v_alone[1] >= 10 and not v_alone[2]
        and v_over[0] >= 0.5 and not v_over[2] and v_q[0] >= 0.9 and not v_q[2]
        and len(renders) == 1,
        f'the grid and the quantity, the page ({name}): the grid alone {v_alone}, over the quantity {v_over}; the '
        f'quantity {v_q}; the movie not made again (renders {sorted(renders)})')


# --------------------------------------------------------------------------------------- the movie's margins (11-14)
def _margin_foreign(img, area, surf, texts):
  """Pixels of img outside the plot area (x0, y0, x1, y1; 1 px slack) that are neither the surface nor text: off the
  colour line from surf to each text colour (antialiased glyphs lie on it) by more than 40. What the poloidal plane
  drew past its area."""
  h, w = img.shape[:2]
  x0, y0, x1, y1 = (int(round(v)) for v in area)
  mask = np.ones((h, w), bool)
  mask[max(y0 - 1, 0):y1 + 2, max(x0 - 1, 0):x1 + 2] = False
  px = img[mask][:, :3].astype(float)
  surf = np.asarray(surf, float)
  d = np.full(len(px), np.inf)
  for t in texts:
    v = np.asarray(t, float) - surf
    u = np.clip((px - surf) @ v / max(v @ v, 1e-9), 0, 1)
    d = np.minimum(d, np.linalg.norm(px - (surf + u[:, None] * v), axis=1))
  return int((d > 40).sum())


async def _drive_canvas(url, dbg, states, shots):
  """For each state (view keys), the page opened on it: (state, the poloidal canvas RGBA, its plot area in canvas
  px, the surface colour, the text colours, the view's title on the canvas); a screenshot of each in shots."""
  from urllib.parse import urlencode
  from PIL import Image
  latest = (
      "__deep('.gkv-movie').reduce((a, e) => (+e.dataset.render || 0) > (+(a && a.dataset.render) || 0) "
      "? e : a, null)")
  rgb = (
      "(c => { const k = document.createElement('canvas').getContext('2d'); k.fillStyle = c; k.fillRect(0, 0, 1, 1); "
      "return [...k.getImageData(0, 0, 1, 1).data].slice(0, 3); })")
  grab = (
      "(() => { const el = " + latest +
      ", cv = el.querySelector('canvas.rz'), st = el.style, c = " + rgb + "; "
      "return { png: cv.toDataURL('image/png'), area: el.__rz.area(), surf: c(st.getPropertyValue('--nm-surf')), "
      "texts: [c(st.getPropertyValue('--nm-ink')), c(st.getPropertyValue('--nm-ink2'))] }; })()"
  )
  out = []
  async with opened(url, dbg) as c:
    for k, state in enumerate(states):
      await c.call('Page.navigate', url=url + '&' + urlencode(state))
      await asyncio.sleep(3)
      await c.js(DEEP)
      await c.until(f"(e => e && +(e.dataset.draws || 0) > 0)({latest})", 180)
      if vs_bool(state.get('background')):
        await c.until(
            "Object.values(window.__gkvBackground || {}).some(i => i.complete && i.naturalWidth)",
            60)
      await asyncio.sleep(2.5)
      g = await c.strict(grab)
      out.append((state,
                  np.asarray(
                      Image.open(
                          io.BytesIO(base64.b64decode(g['png'].split(
                              ',', 1)[1]))).convert('RGBA')), g['area'],
                  g['surf'], g['texts']))
      if shots:
        await c.shot(os.path.join(shots, f'canvas_{k:02d}.png'))
  return out


def vs_bool(v):
  return str(v).lower() in ('1', 'true', 'yes', 'on')


def canvas_states(full=False):
  """Views of the movie's poloidal plane to open: each simulation in its views (full: every one; else the whole
  domain, the whole machine where it has one, and a divertor), a half domain mirrored too, with the device picture
  where viewer.json names one, dark, each in its device's theme; and light (the default since 2026-11-17): a half
  domain's divertor, and each other device's first view in its own theme."""
  import gkview as gv
  import viewer_plots as vp
  out = []
  for lab, d, dflt, _ in gv.SIMS:
    run = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
    pic = 'true' if gv.device_image(run.device) else 'false'
    for mirror in ((False, True) if run.layout.half else (False, )):
      views = list(vp.zoom_boxes(run, mirror=mirror))
      views = views if full else [
          v for v in views if v.startswith('whole ') or v.endswith('divertor')
      ][:3]
      out += [
          dict(sim=lab,
               zoom=v,
               mirror=str(mirror).lower(),
               background=pic,
               opacity='0.6',
               dark='true') for v in views
      ]
  half = next((st for st in out
               if st['mirror'] == 'false' and st['zoom'] == 'lower divertor'),
              out[0])
  out.append(dict(half, dark='false'))
  firsts = {}
  for st in out:
    firsts.setdefault(gv.sim_settings(st['sim']).device, st)
  out += [
      dict(st, dark='false') for dev, st in firsts.items() if dev != gv.DEVICE
  ]
  return out


async def _drive_tables(url, dbg):
  """The Options tab of Sim 2 with the 2025 re-run over it (both its tables): [(content width, visible width)] of
  each table on the page."""
  from urllib.parse import urlencode
  async with opened(url, dbg) as c:
    await c.call(
        'Page.navigate',
        url=url + '&' +
        urlencode(dict(sim='Sim 2', cmp='2025 re-run/prod', tab='Options')))
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until("__deep('table').length >= 2", 180)
    await asyncio.sleep(3)
    return await c.strict(
        "__deep('table').map(t => [Math.round(t.scrollWidth), "
        "Math.round((t.parentElement || t).clientWidth)])")


def part_layout(chrome, shots=None, full=False):
  """The page's layout (2026-11-14): the movie's poloidal plane stays in its plot area (in every state of
  canvas_states, nothing but text in the canvas's margins: a zoomed view's cells and wall covered the title and the
  axes); the Options tab's tables fit their panel (their last columns ran off its edge)."""
  states = canvas_states(full)
  with served(chrome, []) as (url, dbg):
    check(url is not None, "the page's layout: view.sh serves the page")
    if url is None:
      return
    got = asyncio.run(_drive_canvas(url, dbg, states, shots))
    tables = asyncio.run(_drive_tables(url, dbg))
  check(
      len(tables) >= 2 and all(w <= v + 1 for w, v in tables),
      f'the Options tab with an overlay: each table fits its panel ((content, visible) px: {tables})'
  )
  bad = [(st, n) for st, img, area, surf, texts in got
         if (n := _margin_foreign(img, area, surf, texts))]
  check(
      len(got) == len(states) and not bad,
      f"the movie's margins: nothing of the poloidal plane past its plot area in {len(got)} views "
      f"(simulations x views, mirrored, the device picture, light and dark); stray pixels: "
      f"{[(st['sim'], st['zoom'], st['mirror'], st['dark'], n) for st, n in bad][:6]}"
  )


# ------------------------------------------------------------------------------------ a blank start, devices (11-16)
@contextlib.contextmanager
def config_file(path):
  """gkview reading the viewer.json at path (gkview.reload, as a form that writes it would), its own afterwards."""
  import gkview as gv
  keep = gv.CONFIG_FILE
  gv.CONFIG_FILE = path
  gv.reload()
  try:
    yield gv
  finally:
    gv.CONFIG_FILE = keep
    gv.reload()


BLANK_CASES = {  # data directory -> its viewer.json (None: none)
    'no viewer.json': None,
    '"sims": []': {
        'sims': []
    },
    'a simulation whose directory is missing': {
        'device': 'NSTX-U',
        'sims': [['Gone', 'no_such_simulation', 'prod', 'its directory is missing']]
    },
}


def blank_data_dirs(tmp):
  """BLANK_CASES as data directories under tmp: {case: directory}."""
  out = {}
  for i, (case, cfg) in enumerate(BLANK_CASES.items()):
    d = os.path.join(tmp, f'blank{i}')
    os.makedirs(d)
    if cfg is not None:
      json.dump(cfg, open(os.path.join(d, 'viewer.json'), 'w'))
    out[case] = d
  return out


def _plotly_blank(fig):
  """(data points drawn, panel titles, axis titles, legend entries) of a plotly figure."""
  pts = 0
  for tr in fig.data:
    for a in ('x', 'y', 'z'):
      v = getattr(tr, a, None)
      if v is not None:
        pts = max(
            pts,
            sum(x is not None for x in np.ravel(np.asarray(v, dtype=object))))
  titles = [a.text for a in fig.layout.annotations or ()
            ] + ([fig.layout.title.text] if fig.layout.title.text else [])
  axes = [
      fig.layout[k].title.text for k in fig.layout
      if k.startswith(('xaxis', 'yaxis')) and fig.layout[k].title.text
  ]
  legend = [
      tr.name for tr in fig.data if tr.showlegend is not False and tr.name
  ]
  return pts, titles, axes, legend


def part_blank(chrome=None, shots=None):
  """A blank start (2026-11-16): on a data directory with no viewer.json, with "sims": [], and naming a simulation
  whose directory is missing, the notebook runs with every tab built on the empty run (gkview.empty_run); each chart
  of the empty run has its panel titles, axis titles and legend and draws no data point; the movie has no frame and
  every view of the poloidal plane none. With chrome, the same three served by view.sh: the note at the top, the
  movie's canvases with its controls idle, every tab opened with its charts drawn and no error text (screenshots of
  the blank page, dark and light, in shots). The per-device schema of viewer.json: an old file reads as before; a
  simulation's own device, picture, geqdsk and wall; entries that do not parse left out with a note."""
  import gkview as gv
  import movie_widget as mm
  import viewer_plots as vp
  with tempfile.TemporaryDirectory() as tmp:
    dirs = blank_data_dirs(tmp)
    tabs = None
    for case, d in dirs.items():
      t = time.time()
      with config_file(os.path.join(d, 'viewer.json')):
        defs, built = headless({})
      tabs = defs['TABS']
      bad = [n for n, v in built.items() if v != 'ok']
      notes = defs['boot']['notes']
      check(
          defs['run'].path == '' and not defs['frames'] and defs['k'] is None
          and defs['sim_pick'].value is None and defs['run_pick'].value is None
          and len(built) == len(tabs) and not bad
          and (any('Gone: skipped' in n
                   for n in notes) if 'missing' in case else not notes),
          f'a blank start, {case}: the notebook opens on the empty run, every tab builds ({len(built)} of '
          f'{len(tabs)}{", failed: " + str(bad) if bad else ""}), notes {notes} ({time.time() - t:.1f} s)'
      )
    run, pal = gv.empty_run(), vp.look('NSTX-U', True)
    summ = gv.summary(run)
    B = gv.balance(run, summ['t'])
    figs = {
        'profiles':
        vp.profiles_figure(run, {}, {}, '', pal=pal),
        'profiles (R)':
        vp.profiles_figure(run, {}, {}, '', 'R', pal=pal),
        'midplane history':
        vp.history_figure(run, summ, 'n_elc', 'change', np.nan, pal=pal),
        'targets':
        vp.targets_figure(run, {}, summ, np.nan, pal=pal),
        'time traces':
        vp.timetraces_figure(run,
                             summ,
                             gv.dt_history(run),
                             gv.integrated(run),
                             gv.field_energy(run),
                             np.nan,
                             pal=pal),
        'conservation':
        vp.conservation_figure(run, B, np.nan, pal=pal)[0],
        'balance':
        vp.balance_figure(run, B, np.nan, pal=pal)[0],
        'diffusivity':
        vp.diffusivity_figure(run, gv.diffusivity(run), pal=pal),
    }
    got = {name: _plotly_blank(f) for name, f in figs.items()}
    live = [
        mm.live_plot(f, summ, None, [], pal, name) for name, f in figs.items()
    ]
    # (the midplane history, a heat map, has no legend, data or not)
    check(
        all(p == 0 and ax and (leg or name == 'midplane history')
            for name, (p, _, ax, leg) in got.items()) and
        all(ti for name, (_, ti, _, _) in got.items() if name != 'conservation')
        and all(not w.live['frames'] and not w.live['shapes'] for w in live),
        'the empty run\'s charts: panels, axis titles and legend, no data point and nothing following a frame '
        f'(points, panel titles, axis titles, legend entries: '
        f'{ {n: (p, len(ti), len(ax), leg) for n, (p, ti, ax, leg) in got.items()} })'
    )
    data = mm.movie_data(run, summ, 'n_elc', 'change')
    fig = vp.map_figure(run, {}, {}, 'n_elc', 'change', pal=pal)
    # the poloidal plane's meshes (the colour bar has its own)
    meshes = len(fig.axes[0].collections)
    labels = [a.get_title(loc='left')
              for a in fig.axes] + [a.get_xlabel() for a in fig.axes]
    vp.plt.close(fig)
    check(
        data['frames'] == [] and data['ncell'] == 0 and data['strips'] == []
        and data['boxes'] == {'whole domain': None} and meshes == 0
        and 'poloidal plane' in labels and 'R (m)' in labels,
        f'the empty run\'s movie: no frame, no cell, no strip, no view to frame; its map: '
        f'{meshes} meshes, the axes {[x for x in labels if x]}')
    part_schema(tmp)
    if chrome is None:
      return
    # the charts each tab draws (the midplane history, a heat map, has no legend with data or without)
    want = {
        'Midplane profiles': 2,
        'Targets': 1,
        'Time traces': 1,
        'Balance & power': 2,
        'Diffusivity': 1
    }
    for k, (case, d) in enumerate(dirs.items()):
      with served(chrome, ['--dark', 'true'],
                  env={'GK_VIEWER_DATA':
                       d}) as (url, dbg):  # dark, then light (shots)
        check(url is not None,
              f'a blank start, {case}: view.sh serves the page')
        if url is None:
          continue
        st = asyncio.run(
            _drive_blank(url, dbg, tabs, want, shots if k == 0 else None))
      charts = {t: v['charts'] for t, v in st['tabs'].items()}
      not_blank = [(t, c['title'], c['lines'], c['images'], len(c['axes']),
                    c['legend']) for t, v in charts.items() for c in v
                   if c['lines'] or c['images'] or not c['axes']
                   or not (c['legend'] or 'over time' in c['title'])]
      check(
          st['note'] and st['movie']
          and st['movie']['time'] == 'no frames (no run)'
          and st['movie']['canvases'] == 3 and st['movie']['idle']
          and all(len(charts.get(t, [])) == n
                  for t, n in want.items()) and not not_blank
          and st['tabs']['Static figure']['images'] >= 1 and not st['errors'],
          f'a blank start in the browser, {case}: the note at the top {st["note"]}, the movie {st["movie"]}, every '
          f'tab opened ({len(st["tabs"])}): charts drawn {({t: len(c) for t, c in charts.items() if c})} of {want}, '
          f'each with axis titles and a legend and no curve or map in it (but {not_blank}), the static figure an '
          f'image ({st["tabs"]["Static figure"]["images"]}); error text: {st["errors"][:3]}'
      )


async def _drive_blank(url, dbg, tabs, want, shots):
  """The blank page: the note at the top, the movie, each tab opened (want: tab -> the charts it should draw, waited
  for; each chart scrolled into view and drawn: its title, axis titles, legend, drawn lines and images), the page's
  error text; screenshots (dark, then light) in shots."""
  panel = f'[{CHARTS}]'
  inside = (
      "(root, s) => { const o = []; const w = r => { r.querySelectorAll(s).forEach(e => o.push(e)); "
      "r.querySelectorAll('*').forEach(e => { if (e.shadowRoot) w(e.shadowRoot); }); }; w(root); return o; }"
  )
  text = (
      "(() => { const o = []; const w = r => { for (const n of r.childNodes) { if (n.nodeType === 3) "
      "o.push(n.textContent); else if (n.nodeType === 1) { if (n.shadowRoot) w(n.shadowRoot); w(n); } } }; "
      "w(document.body); return o.join(' '); })()")
  out = {'tabs': {}}
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until("__deep('.gkv-movie').some(e => +(e.dataset.draws || 0) > 0)",
                  180)
    await asyncio.sleep(2)
    out['movie'] = await c.js(
        "(e => e && {time: e.querySelector('.time').textContent, canvases: e.querySelectorAll('canvas').length, "
        "idle: ['.play', '.prev', '.next', '.scrub'].every(s => e.querySelector(s).disabled)})"
        "(__deep('.gkv-movie')[0])")
    out['note'] = bool(await c.js(f"{text}.includes('No simulation data yet')"))
    if shots:
      os.makedirs(shots, exist_ok=True)
      await c.shot(os.path.join(shots, 'blank_dark_top.png'))
    for name in tabs:
      await c.tab(name)
      await asyncio.sleep(2)
      # the panel scrolled to until the charts it should draw are there
      count = (
          f"(p => {{ if (!p) return 0; p.scrollIntoView({{block: 'end'}}); "
          f"return ({inside})(p, '.gkv-live').length; }})(({panel})[0])")
      if want.get(name):
        await c.until(f"{count} >= {want[name]}", 90)
      await asyncio.sleep(2)
      n = await c.js(count) or 0
      charts = []
      for i in range(n):
        await c.js(
            f"({inside})({panel}[0], '.gkv-live')[{i}].scrollIntoView({{block: 'center'}})"
        )
        await c.until(
            f"!!({inside})({panel}[0], '.gkv-live')[{i}].querySelector('svg.main-svg .xtitle, "
            f"svg.main-svg .g-xtitle text')", 60)
        await asyncio.sleep(0.5)
        charts.append(await c.js(
            f"(e => ({{title: [...e.querySelectorAll('.gtitle, .annotation-text')].map(t => t.textContent)"
            f".join(' / '), axes: [...e.querySelectorAll('g[class^=g-x][class$=title] text, g[class^=g-y][class$=title] text')]"
            f".map(t => t.textContent)"
            f".filter(Boolean), legend: [...e.querySelectorAll('.legendtext')].map(t => t.textContent), "
            f"lines: [...e.querySelectorAll('.scatterlayer path.js-line')].filter(p => /L/.test(p.getAttribute('d') "
            f"|| '')).length, images: e.querySelectorAll('.heatmaplayer image, .hm image').length}}))"
            f"(({inside})({panel}[0], '.gkv-live')[{i}])"))
      images = await c.js(
          f"({panel}).length ? ({inside})({panel}[0], 'img').length : 0") or 0
      out['tabs'][name] = {'charts': charts, 'images': images}
      if shots and name == 'Midplane profiles':
        await c.shot(os.path.join(shots, 'blank_dark_profiles.png'))
    page = await c.js(text) or ''
    out['errors'] = re.findall(
        r'\b[A-Z][A-Za-z]*Error\b[^.]{0,60}|Traceback|An internal error occurred',
        page)
    if shots:  # the light look: the top, then the profiles tab's charts
      await c.js("__switch('dark mode').click()")
      await c.until("!document.body.classList.contains('dark')", 15)
      await asyncio.sleep(3)
      await c.shot(os.path.join(shots, 'blank_light_top.png'))
      await c.tab('Midplane profiles')
      await asyncio.sleep(2)
      await c.until(
          f"(p => p && ({inside})(p, '.gkv-live').length >= 2)(({panel})[0])",
          60)
      await c.js(
          f"({inside})(({panel})[0], '.gkv-live')[0].scrollIntoView({{block: 'start'}})"
      )
      await asyncio.sleep(3)
      await c.shot(os.path.join(shots, 'blank_light_profiles.png'))
  return out


def part_schema(tmp):
  """viewer.json's per-simulation and per-device settings (gkview.load_config): this data directory's own file reads
  as it did before them (the old reading, written out here); a simulation's own device names its runs and picks
  its picture over the top-level one, which stays the default device's; its geqdsk serves a run whose files name
  none (shot, time, wall), the run's own winning where both name one (the disagreement said); a device's wall where
  the geqdsk's limiter has fewer than 3 points, never its shot; entries that do not parse left out with a note."""
  import gkview as gv
  cfg = json.load(open(gv.CONFIG_FILE))
  old_base = os.path.normpath(os.path.join(gv.DATA, cfg.get('base', '.')))
  d = cfg.get('device_image')
  old_image = d and (os.path.normpath(os.path.join(old_base, d['file'])),
                     tuple(float(v)
                           for v in d['extent']), float(d.get('opacity', 1.0)))
  lab, simdir, dflt, _ = next(s for s in gv.SIMS if s[0] == 'Sim 2')
  sim2 = gv.open_run(os.path.join(gv.runs_root(simdir), dflt), lab)
  # its entries without settings of their own (the NSTX-U simulations) read as before; those with their own (the
  # device runs, since 2026-11-17) name their device
  plain = [e for e in cfg['sims'] if len(e) == 4]
  own = [e for e in cfg['sims'] if len(e) == 5]
  check(
      len(plain) >= 3 and gv.SIMS == [tuple(e[:4]) for e in cfg['sims']]
      and gv.BASE == old_base and gv.DEVICE == cfg.get('device', '')
      and not gv.CONFIG_PROBLEMS
      and all(gv.SIM_SETTINGS[e[0]] == gv.SimSettings(gv.DEVICE, None)
              for e in plain)
      and all(gv.SIM_SETTINGS[e[0]].device == (e[4].get('device') or gv.DEVICE)
              for e in own) and gv.device_image(gv.DEVICE) == old_image
      and sim2.device == gv.DEVICE
      and sim2.title == f'{gv.DEVICE} #203899 @ 325 ms'
      and gv.geqdsk_disagreement(sim2) is None,
      f'this data directory\'s viewer.json reads as before for its {len(plain)} simulations without settings of '
      f'their own (the {len(own)} with their own name their device): the simulations, base, device '
      f'{gv.DEVICE!r}, its picture, Sim 2\'s title {sim2.title!r}')
  geq = gv.geqdsk_path(sim2)
  # a run that names no geqdsk: Sim 2's files but its options and command, under a stem naming no shot
  farm = os.path.join(tmp, 'farm', 'runs', 'run')
  os.makedirs(farm)
  k0 = sim2.frames()[0]
  for pat in (f'{sim2.stem}-block_topo.gkyl',
              f'{sim2.stem}_b*-geo_corn_nodes.gkyl',
              f'{sim2.stem}_b0-field_[0-9]*.gkyl',
              f'{sim2.stem}_b0-*_M0_{k0}.gkyl'):
    for f in glob.glob(os.path.join(sim2.path, pat)):
      os.symlink(
          f, os.path.join(farm,
                          os.path.basename(f).replace(sim2.stem, 'farm')))
  # a geqdsk with no shot in its header and a 1-point limiter (as STEP's)
  lines = open(geq).read().split('\n')
  i = next(i for i, ln in enumerate(lines)
           if i > 5 and re.fullmatch(r'\s*\d+\s+\d+\s*', ln))
  lines[0] = re.sub(r'#\s*\d+\s+\d+\s*ms', 'no shot here', lines[0])
  lines[i] = f'{lines[i].split()[0]:>5} {1:>4}'
  one = os.path.join(tmp, 'one_point_limiter.geqdsk')
  open(one, 'w').write('\n'.join(lines))
  pic = os.path.join(tmp, 'test_picture.png')
  from PIL import Image
  Image.new('RGB', (40, 80), (0, 0, 255)).save(pic)
  image = {'file': pic, 'extent': [0.1, 2.1, -2.0, 2.0], 'opacity': 0.5}
  test = dict(cfg,
              base=old_base,
              sims=[[
                  'Sim 2 as Test', simdir, dflt, 'Sim 2, of device Test', {
                      'device': 'Test',
                      'geqdsk': one
                  }
              ],
                    [
                        'Farm',
                        os.path.join(tmp, 'farm'), 'run',
                        'Sim 2 naming no geqdsk', {
                            'geqdsk': geq
                        }
                    ],
                    [
                        'Farm, one point',
                        os.path.join(tmp, 'farm'), 'run', 'the same', {
                            'device': 'Walled',
                            'geqdsk': one
                        }
                    ],
                    [
                        'Other', simdir, dflt,
                        'a device with nothing of its own', {
                            'device': 'Other'
                        }
                    ], ['bad', 'x', 'y'],
                    ['bad too', 'x', 'y', 'z', {
                        'geqdks': 'typo'
                    }]],
              devices={
                  'Test': {
                      'device_image': image
                  },
                  'Walled': {
                      'wall': geq
                  }
              })
  path = os.path.join(tmp, 'schema', 'viewer.json')
  os.makedirs(os.path.dirname(path))
  json.dump(test, open(path, 'w'))
  with config_file(path):
    a = gv.open_run(os.path.join(gv.runs_root(simdir), dflt), 'Sim 2 as Test')
    b = gv.open_run(farm, 'Farm')
    c = gv.open_run(farm, 'Farm, one point')
    o = gv.open_run(os.path.join(gv.runs_root(simdir), dflt), 'Other')
    got = dict(labels=[s[0] for s in gv.SIMS],
               problems=len(gv.CONFIG_PROBLEMS),
               test_image=gv.device_image('Test'),
               default_image=gv.device_image(gv.DEVICE),
               other_image=gv.device_image('Other'),
               a=(a.device, a.title, gv.geqdsk_path(a) == geq,
                  gv.geqdsk_disagreement(a) == (geq, one)),
               b=(b.device, b.title, gv.geqdsk_path(b) == geq,
                  np.array_equal(gv.wall(b), gv.limiter(geq))),
               c=(c.title == c.name, gv.limiter(one)
                  is None, np.array_equal(gv.wall(c), gv.limiter(geq))),
               o=(o.device, o.title))
  check(
      got['labels'] == ['Sim 2 as Test', 'Farm', 'Farm, one point', 'Other']
      and got['problems'] == 2
      and got['test_image'] == (pic, (0.1, 2.1, -2.0, 2.0), 0.5)
      and got['default_image'] == old_image and got['other_image'] is None
      and got['a'] == ('Test', 'Test #203899 @ 325 ms', True, True)
      and got['b'] == (cfg.get('device', ''),
                       f'{cfg.get("device", "")} #203899 @ 325 ms', True, True)
      and got['c'] == (True, True, True)
      and got['o'] == ('Other', 'Other #203899 @ 325 ms'),
      'viewer.json per simulation and per device: a simulation\'s own device names its runs and gets its own picture '
      '(the top-level one stays the default device\'s; a device with none gets none); a run naming its geqdsk keeps it '
      'over the simulation\'s (the disagreement said); one naming none takes the simulation\'s (shot, time, wall); a '
      '1-point limiter gives way to the device\'s wall, which gives no shot; 2 malformed entries left out with notes: '
      f'{ {k: v for k, v in got.items() if k not in ("test_image", "default_image")} }'
  )


# the charts' column of the page (gk_viewer.py's cell at_charts)
CHARTS = "document.querySelector('.marimo-cell[data-cell-name=at_charts]')"
# a marimo multiselect (its text holds the given label): its trigger, and one of its options once it is open
DROPDOWN_TRIGGER = (
    "(m => m && (m.shadowRoot || m).querySelector('[role=combobox], button'))(__deep('marimo-multiselect').find(e => "
    "((e.shadowRoot || e).textContent || '').includes(%s)))")
DROPDOWN_OPTION = "__deep('[role=option]').find(o => (o.textContent || '').trim() === %s)"
LAYERS_DROPDOWN = 'drawn on it'  # the settings' choices of what the poloidal plane draws (11-19)

# ----------------------------------------------------------------------------------------- the curves shown (11-17)
MEASURED_GROUPS = {'thomson', 'chers',
                   'transp'}  # measured_trace's legend groups, one per source
SAID = {  # a species named in what the page shows of a curve (its words, a subscript, a measured quantity)
    'electrons': re.compile(r'\belectrons?\b|\belc\b|<sub>e</sub>|\b[nT]_e\b'),
    'ions': re.compile(r'\bions?\b|<sub>i</sub>|\bT_i\b|\bn_D\b')
}


def _said(fig):
  """What a chart says each of its traces is, read from what the page shows of it, not from its tag: [(kind,
  species)]. kind: 'experiment' for a measured source's trace (its legend group: thomson, chers, transp) and TRANSP's
  legend key, None for a reference line's key (the separatrix), else 'simulation'; species: electrons or ions where
  exactly one of them is named by the trace's legend name or group, its hover text or (not a legend key) its panel's
  title and y axis title, else None; TRANSP's key: ions (the profile it marks, T_i)."""
  import viewer_plots as vp
  panel, out = {}, []
  for tr in fig.data:
    if tr.legendgroup == 'key':
      name = tr.name or ''
      out.append((None, None) if 'separatrix' in name else (
          'experiment', 'ions') if name.startswith('TRANSP') else ('simulation',
                                                                   None))
      continue
    x = tr.xaxis or 'x'
    if x not in panel:
      pf = vp.panel_figure(fig, x)[0]
      panel[
          x] = f'{pf.layout.title.text or ""} | {pf.layout.yaxis.title.text or ""}'
    text = ' | '.join(
        str(v or '')
        for v in (tr.name, tr.legendgroup, tr.hovertemplate, panel[x]))
    named = [k for k, rx in SAID.items() if rx.search(text)]
    out.append(
        ('experiment' if tr.legendgroup in MEASURED_GROUPS else 'simulation',
         named[0] if len(named) == 1 else None))
  return out


def _numbered(fig):
  """A copy of a chart with each trace's uid its index (shown_curves keeps them: what it removed can be read)."""
  import plotly.graph_objects as go
  f = go.Figure(fig)
  for i, tr in enumerate(f.data):
    tr.uid = str(i)
  return f


def _removed(fig, curves):
  """The traces of a _numbered chart that the switches take away; None: the chart is left with no curve."""
  import viewer_plots as vp
  shown = vp.shown_curves(fig, curves)
  return None if shown is None else set(range(len(
      fig.data))) - {int(tr.uid)
                     for tr in shown.data}


def _one_off(f, k):
  """Switch k alone off on a _numbered chart: (the problems, the traces it should take away, whether it empties the
  chart). It should take away exactly the traces _said makes its own; leave the rest as they were (a legend entry may
  move to a trace of its group: name and showlegend aside), each group left with its legend entry; put the note
  '<k> not chosen' in each panel it empties and nowhere else; leave no label (an annotation in a panel's data
  coordinates) in such a panel; and where it takes every curve, leave none and give hidden_note's words."""
  from plotly.utils import PlotlyJSONEncoder
  import viewer_plots as vp
  curves = vp.Curves(**{k: False})
  shown = vp.shown_curves(f, curves)
  gone = {i for i, said in enumerate(_said(f)) if k in said}
  data = [i for i, tr in enumerate(f.data) if tr.legendgroup != 'key']
  if all(i in gone for i in data):
    return ([]
            if shown is None and vp.hidden_note(f, curves) == f'{k} not chosen'
            else ['not emptied, or a wrong note']), gone, True
  if shown is None:
    return ['emptied'], gone, False
  bad, kept = [], {int(tr.uid): tr for tr in shown.data}
  if set(kept) != set(range(len(f.data))) - gone:
    bad.append(
        f'took {sorted(set(range(len(f.data))) - set(kept))}, its own: {sorted(gone)}'
    )
  for i, tr in kept.items():
    a, b = (json.loads(json.dumps(t.to_plotly_json(), cls=PlotlyJSONEncoder))
            for t in (tr, f.data[i]))
    for d in (a, b):
      d.pop('showlegend', None)
      d.pop('name', None)
    if a != b:
      bad.append(f'trace {i} ({f.data[i].name}) changed')
  for g in {tr.legendgroup for tr in f.data} - {None, '', 'key'}:
    had = any(tr.showlegend is not False for tr in f.data
              if tr.legendgroup == g)
    left = [tr for tr in shown.data if tr.legendgroup == g]
    if had and left and all(tr.showlegend is False for tr in left):
      bad.append(f'legend group {g} lost its entry')
  where = lambda tr: (tr.xaxis or 'x', tr.yaxis or 'y')  # noqa: E731
  emptied = {where(tr)
             for tr in f.data if tr.legendgroup != 'key'
             } - {where(tr)
                  for tr in shown.data if tr.legendgroup != 'key'}
  notes = {(a.xref.split(' ')[0], a.yref.split(' ')[0])
           for a in shown.layout.annotations
           if (a.xref or '').endswith(' domain') and a.text == f'{k} not chosen'
           }
  if notes != emptied:
    bad.append(f'notes in panels {sorted(notes)}, emptied {sorted(emptied)}')
  stray = [
      a.text for a in shown.layout.annotations if (a.xref, a.yref) in emptied
  ]
  if stray:
    bad.append(f'labels left in emptied panels: {stray}')
  return bad, gone, False


ROLE_CHARTS = (
    'sheath',
)  # a panel per role (the electrons', the ions': gkview.sheath_profiles by charge), not a curve per species
KEPT_CHARTS = (
    'history', 'thomson'
)  # the midplane over time (a map of one quantity), the shot's timeline
CURVE_LABELS = ['Electrons', 'Ions', 'Simulation', 'Experiment']
CURVES_DROPDOWN = 'curves'  # the charts' dropdown of them (CDP.choose)
CURVES_TRIGGER = DROPDOWN_TRIGGER % json.dumps(CURVES_DROPDOWN)
# the four curves choices' states as the page's address carries them (the view writes each key)
CURVE_STATES = ("(q => " + json.dumps([k.lower() for k in CURVE_LABELS]) +
                ".map(k => q.get(k)))(new URLSearchParams(location.search))")
# the Midplane profiles chart drawn (its plotly div), and what it draws: its traces, those tagged ions, the name its
# slide downloads go by
PROFILES_CHART = (
    "__deep('.gkv-live .js-plotly-plot').find(d => d.querySelector('svg.main-svg') && (d.data || []).some(t => "
    "String((t.meta || {}).live || '').startsWith('mid|')))")
PROFILES_READ = (
    "(d => d && { n: d.data.length, ions: d.data.filter(t => ((t.meta || {}).curve || []).includes('ions')).length, "
    "name: Object.keys(window.__gkvSlides || {}).find(k => k.includes('_midplane_profiles_')) })("
    + PROFILES_CHART + ")")


async def _drive_species(url, dbg, shots):
  """Sim 2's page: the four curves choices' states, the profiles chart, Ions taken off in the dropdown (the chart drawn
  again, its slide figure, the address), then the page reloaded. Returns those readings."""
  out = {}

  async def ready():
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until("__deep('[role=tablist]').length > 0", 180)
    return await c.until(PROFILES_READ, 180)

  states = CURVE_STATES
  async with opened(url, dbg) as c:
    out['before'] = await ready()
    out['states'] = await c.until(
        f"(s => s.every(v => v) ? s : null)({states})", 60)
    await c.strict_choose(CURVES_DROPDOWN, 'Ions')
    out['off'] = await c.until(
        f"(r => r && r.ions === 0 ? r : null)({PROFILES_READ})", 120)
    out['search'] = await c.js('location.search')
    if out['off'] and out['off']['name']:
      out['slide'] = await c.js(
          f"(f => ({{n: f.data.length, ions: f.data.filter(t => ((t.meta || {{}}).curve || [])"
          f".includes('ions')).length}}))(window.__gkvSlides[{json.dumps(out['off']['name'])}]('full', true))"
      )
    if shots:  # the control, then the profiles chart without the ions
      for what, el in (('control', CURVES_TRIGGER), ('profiles',
                                                     PROFILES_CHART)):
        await c.js(f"(e => e && e.scrollIntoView({{block: 'center'}}))({el})")
        await asyncio.sleep(1)
        await c.shot(os.path.join(shots, f'species_ions_off_{what}.png'))
    await c.call('Page.reload')
    out['reloaded'] = await ready()
    out['states_reloaded'] = await c.js(states)
  return out


def part_species(chrome=None, shots=None):
  """The curves shown (2026-11-17): the sidebar's four switches (electrons, ions, simulation, experiment) on every
  line chart of the three NSTX-U simulations, each with another drawn over it and its shot's measured profiles. All on,
  each chart is the one drawn without the switches (shown_curves gives it back). Each switch alone off takes away
  exactly the curves the chart says are its own (_said: legend names and groups, hover text, panel titles; not the
  tags) and their labels, leaves the rest as they were with a legend entry for each group left, puts a note in each
  panel it empties, and leaves a note in place of a chart it empties (_one_off). A species is told by its charge's
  sign: the charges swapped, electrons and ions swap; a charge of 0 answers to neither. The notebook, launched with
  switches off: the view keeps them (the ./view.sh line, a state file), every chart it hands the page and its slide
  downloads hold only the curves shown, and a tab whose chart is emptied shows the note. With chrome, Sim 2's page:
  the four switches, on by default; Ions clicked off, the profiles chart drawn again without its ion curves (its
  slide figure too) and the address saying so; reloaded, still so."""
  import dataclasses
  import gkview as gv
  import movie_widget as mm
  import thomson
  import viewer_plots as vp
  import viewer_state as vs
  runs = [
      gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
      for lab, d, dflt, _ in gv.SIMS if lab in ('Sim 1', 'Sim 2', '2025 re-run')
  ]

  def charts(run, summ, cmp=None):
    # every line chart of a run (_charts), its profiles with the shot's measured ones over them
    out = _charts(run, summ, cmp)
    fs = run.frames()
    th = thomson.read(run.shot)
    t0, t1 = thomson.default_window(th, run.eq_ms / 1e3)
    out['profiles'] = vp.profiles_figure(run,
                                         gv.frame(run, fs[-1]),
                                         gv.frame(run, fs[0]),
                                         '',
                                         measured=(th, t0, t1),
                                         cmp=cmp)
    return out

  same, bad, n, ntr, empty, kept = [], [], 0, 0, set(), []
  took = dict.fromkeys(vp.CURVE_SWITCHES, 0)
  for i, run in enumerate(runs):
    summ = gv.summary(run)
    cmp = _overlay(summ, runs[(i + 1) % len(runs)])
    for name, fig in charts(run, summ, cmp).items():
      if name in KEPT_CHARTS:  # whatever the switches
        kept += [
            vp.shown_curves(fig, vp.Curves(**{k: False})) is fig
            for k in vp.CURVE_SWITCHES
        ]
        continue
      n, ntr = n + 1, ntr + len(fig.data)
      same.append(vp.shown_curves(fig, vp.Curves()) is fig)
      f = _numbered(fig)
      for k in vp.CURVE_SWITCHES:
        problems, gone, emptied = _one_off(f, k)
        took[k] += len(gone)
        bad += [f'{run.sim} {name}, {k} off: {p}' for p in problems]
        if emptied:
          empty.add(f'{name} ({k})')
  check(
      all(same) and not bad and all(took.values()) and all(kept),
      f'{n} line charts of 3 simulations with an overlay and the measured profiles ({ntr} traces): all on, each as '
      f'drawn without the switches; each switch alone off takes exactly the curves the chart says are its own '
      f'({took}) and their labels, the rest unchanged with their legend entries, a note in each panel it empties, a '
      f'note in place of the chart it empties ({sorted(empty)}); the midplane over time (a map) and the shot\'s '
      f'timeline as they are whatever the switches ({sum(kept)} of {len(kept)}){bad[:6] or ""}'
  )
  # a species by its charge's sign, not its name: swapped charges swap the switches; a neutral answers to neither
  run = runs[1]
  summ = gv.summary(run)
  e = next(s for s, q in run.charge.items() if q < 0)
  swapped = dataclasses.replace(run,
                                charge={
                                    s: -q
                                    for s, q in run.charge.items()
                                })
  neutral = dataclasses.replace(run, charge=dict(run.charge, **{e: 0.0}))
  off = {k: vp.Curves(**{k: False}) for k in ('electrons', 'ions')}
  wrong, nsw = [], 0
  B, C = charts(swapped, summ), charts(
      neutral, summ)  # paired by name: a chart may need both species
  for name, a in charts(run, summ).items():
    a, b = _numbered(a), _numbered(B[name])
    ra = {k: _removed(a, v) for k, v in off.items()}
    nsw += len(ra['electrons'] or ()) + len(ra['ions'] or ())
    if name in ROLE_CHARTS:  # its panels are the electrons' and the ions' (by charge): swapped, the roles stay put
      if (_removed(b, off['electrons']),
          _removed(b, off['ions'])) != (ra['electrons'], ra['ions']):
        wrong.append(f'{name}: swapped charges')
      if name in C:
        wrong.append(f'{name}: drawn with no electrons ({e} neutral)')
      continue
    c = _numbered(C[name])
    if (_removed(b, off['electrons']),
        _removed(b, off['ions'])) != (ra['ions'], ra['electrons']):
      wrong.append(f'{name}: swapped charges')
    if (_removed(c, off['electrons']),
        _removed(c, off['ions'])) != (set(), ra['ions']):
      wrong.append(f'{name}: {e} neutral')
  check(
      not wrong and nsw > 0,
      f'a species by its charge\'s sign (Sim 2, {nsw} species curves): the charges swapped, the electrons\' switch '
      f'takes what the ions\' took and back; {e} given a charge of 0, its switch takes nothing, the ions\' the same as '
      f'before{wrong or ""}')
  # the notebook: launched with ions and the experiment off (as a reload of an address saying so would be)
  handed, orig = [], mm.live_plot

  def recorded(fig, *a, **kw):
    w = orig(fig, *a, **kw)
    handed.append(w)
    return w

  mm.live_plot = recorded
  try:
    d, built = headless({
        'sim': 'Sim 2',
        'cmp': '2025 re-run/prod',
        'probe': '6,200,7',
        'ions': 'false',
        'experiment': 'false'
    })
  finally:
    mm.live_plot = orig
  want = vp.Curves(ions=False, experiment=False)
  v = d['view']
  cmd = vs.command_line(v)
  with tempfile.TemporaryDirectory() as tmp:
    back, _ = vs.merge(
        vs.load_state(vs.save_state(os.path.join(tmp, 's.json'), v)))
  keys = {k: vs.as_bool(back[k]) for k in vp.CURVE_SWITCHES}
  tags = lambda w: [((t.get('meta') or {}).get('curve') or [])
                    for t in w.fig['data']]  # noqa: E731
  leaks = [
      w.name for w in handed
      if any('ions' in t or 'experiment' in t for t in tags(w))
  ]
  slides = [
      w.name for w in handed
      if w.slides['full']['indices'] != list(range(len(w.fig['data'])))
  ]
  check(
      d['curves_shown'] == want and keys == dataclasses.asdict(want)
      and '--ions false --experiment false' in cmd and '--electrons' not in cmd
      and '--simulation' not in cmd and not leaks and not slides
      and len(handed) >= 8 and all(x == 'ok' for x in built.values()),
      f'the notebook launched with ions and the experiment off: switches {d["curves_shown"]}, the view keeps them '
      f'({cmd[cmd.find("--ions"):][:40]}...; a state file: {keys}); the {len(handed)} charts it hands the page, and '
      f'their slide downloads, hold only the curves shown (leaks {leaks}, slides {slides}); every tab builds'
  )
  texts = {}
  d, built = headless(
      {
          'sim': 'Sim 2',
          'probe': '6,200,7',
          'simulation': 'false'
      }, texts=texts)
  note = 'Nothing to draw here: simulation not chosen among the curves.'
  count = {t: texts[t].count(note) for t in texts if note in texts[t]}
  check(
      count == {
          'Targets': 2,
          'Time traces': 2,
          'Probe': 1,
          'Balance & power': 2,
          'Diffusivity': 1
      } and all(x == 'ok' for x in built.values()),
      f'the simulation switched off (Sim 2): each tab\'s simulated chart is the note "{note}" ({count}); the '
      'midplane profiles keep the measured ones')
  if chrome is None:
    return
  with served(chrome, ['--sim', 'Sim 2']) as (url, dbg):
    check(url is not None, 'curves shown: view.sh serves the page')
    if url is None:
      return
    r = asyncio.run(_drive_species(url, dbg, shots))
  b, o, a = r.get('before'), r.get('off'), r.get('reloaded')
  check(
      r.get('states') == ['true'] * 4 and b and b['ions'] > 0 and o
      and o['n'] == b['n'] - b['ions'] and 'ions=false' in r.get('search', '')
      and r.get('slide') == {
          'n': o['n'],
          'ions': 0
      } and r.get('states_reloaded') == ['true', 'false', 'true', 'true'] and a
      and a['ions'] == 0 and a['n'] == o['n'],
      f'the page (Sim 2): the curves {CURVE_LABELS} chosen by default ({r.get("states")}); Ions taken off in the dropdown, the '
      f'profiles chart drawn again without its {b and b["ions"]} ion curves ({b and b["n"]} -> {o and o["n"]} '
      f'traces; its slide figure {r.get("slide")}), the address saying so; reloaded, still off '
      f'({r.get("states_reloaded")}, {a and a["n"]} traces)')


# --------------------------------------------------------------------------------------- the time step (11-19)
DT_FRAME_TOL = 0.05  # every frame but frame 0: the step taken within 5 % of the rebuilt one (a transient's)


def part_dtlimits():
  """What sets the time step (2026-11-19; postgkyl's gk_dt_limits since 2026-12-14): gkview.dt_limits gives each
  frame's CFL and omega_H limits, rebuilt from the files the way the library takes its step. On Sim 1 (drifts) and
  Sim 2 (none) it reproduces the steps taken: their median within postgkyl's margin (twice the library's 1 %
  keep-the-step rule) of the rebuilt one, every frame but frame 0 within DT_FRAME_TOL; Sim 1's step is set by
  the electrons' parallel streaming, Sim 2's by their mirror force (the larger share of the CFL rate, at most of
  their frames); omega_H binds at none; the polarization weight is the same in every block. The 2025 re-run (an
  older library) is not reproduced, and its chart and note say so. A run whose frames are all kept opens without
  running postgkyl; a frame rebuilt again (postgkyl on it alone) equals its kept row; the chart and the note build
  at the first and last frames; the empty run has none and says why."""
  import tempfile
  import gkview as gv
  import viewer_plots as vp
  runs = {
      lab: gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
      for lab, d, dflt, _ in gv.SIMS if lab in ('Sim 1', 'Sim 2', '2025 re-run')
  }
  lead = {'Sim 1': 'streaming', 'Sim 2': 'mirror'}
  bridge = gv.pgkyl_bridge
  for lab, run in runs.items():
    try:
      gv.dt_limits(run)  # every frame kept
      calls = []
      gv.pgkyl_bridge = lambda *a: calls.append(a) or bridge(*a)
      t0 = time.time()
      lim = gv.dt_limits(run)
    except RuntimeError as e:
      check(False, f'{lab}: no time-step limits ({e})')
      continue
    finally:
      gv.pgkyl_bridge = bridge
    if lim['why']:
      check(False, f'{lab}: no time-step limits ({lim["why"]})')
      continue
    check(
        not calls,
        f'{lab}: its limits all kept, opening them again runs no postgkyl ({len(calls)} calls; '
        f'{time.time() - t0:.2f} s)')
    med, lo, hi = lim['agreement']
    later = lim[
        'frames'] != 0  # frame 0's step starts from the initial condition
    r = lim['taken'][later] / np.fmin(lim['dt_cfl'][later],
                                      lim['dt_omegaH'][later])
    r = r[np.isfinite(r)]
    row = len(lim['frames']) // 2
    k = int(lim['frames'][row])
    with tempfile.TemporaryDirectory(
    ) as tmp:  # postgkyl on frame k alone, kept apart
      spec = gv.dt_spec(run)
      again = gv.pgkyl_bridge(
          'pgkyl_dtlimits.py',
          dict(spec,
               frames=[k],
               stamps=[spec['stamps'][row]],
               cache=os.path.join(tmp, 'dt.npz'),
               count=1), 'gk_dt_limits')
    keys = [
        key for key in again
        if key in ('time', 'dt_cfl', 'dt_omegaH', 'cfl_cell', 'omegaH_at',
                   'v_at') or '|' in key
    ]
    same = bool(keys) and all(
        np.allclose(np.asarray(again[key][0], float),
                    np.asarray(lim[key][row], float),
                    rtol=1e-12,
                    atol=0,
                    equal_nan=True) for key in keys)
    notes = [vp.dtlimits_note(run, lim, int(f)) for f in lim['frames'][[0, -1]]]
    fig = vp.dtlimits_figure(run, lim, gv.dt_history(run), lim['time'][-1])
    warned = any('not reproduced' in (a.text or '')
                 for a in fig.layout.annotations)
    W = re.search(r'blocks agree to (\S+)\)', ' '.join(lim['notes']))
    if lab in lead:
      n = lead[lab]
      top = [
          max(lim['terms'], key=lambda m: lim[f'share|{m}'][i])
          for i in range(len(lim['time']))
      ]
      H = int((lim['dt_omegaH'] < lim['dt_cfl']).sum())
      check(
          lim['reproduced'] and np.all(np.abs(r - 1) <= DT_FRAME_TOL)
          and top.count(n) > len(top) / 2 and H == 0 and same and not warned
          and W and float(W.group(1)) < 1e-12
          and all('reproduces' in x and 'CFL limit' in x for x in notes),
          f'{lab}: the step rebuilt at its {len(lim["time"])} frames: taken / rebuilt median {med:.4f} '
          f'({lo:.4f}-{hi:.4f}, every frame but frame 0 within {DT_FRAME_TOL:.0%}); set by the CFL limit, '
          f'{vp.DT_TERM_NAME[n]} the larger share at {top.count(n)} of them (the others: '
          f'{ {m: top.count(m) for m in set(top) - {n}} }), omega_H binding at '
          f'{H} frames; W the same in every block ({W and W.group(1)}); frame {k} rebuilt again == its kept row '
          f'({same}); the chart and the notes say it reproduces')
    else:
      check(
          not lim['reproduced'] and warned and same
          and all('does not reproduce' in x for x in notes),
          f'{lab}: the rebuild does not reproduce its steps (taken / rebuilt median {med:.3f}, {lo:.3f}-{hi:.3f}): '
          f'the chart says "not reproduced" ({warned}), the notes say so; frame {k} rebuilt again == its kept '
          f'row ({same})')
  e = gv.dt_limits(gv.empty_run())
  check(e == {'why': 'no frames'},
        f'the empty run: no time-step limits, and why ({e["why"]!r})')


# ------------------------------------------------------------------------------- gk-viewer --path DIR (11-19)
async def _drive_path(url, dbg, other):
  """The page opened on one directory (--path): its title; the directory field given another (Enter); its title and
  address then (written by the view's cell, which runs after the new run's: waited for)."""
  from urllib.parse import urlencode
  out = {}
  head = "(h => h ? h.textContent : null)(__deep('.gkv-name')[0])"
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    out['before'] = await c.until(head, 180)
    out['typed'] = await c.type_into('directory (--path)', other)
    out['after'] = await c.until(
        f"(t => t && t !== {json.dumps(out['before'])} ? t : null)({head})",
        180)
    want = json.dumps(urlencode({'path': other}))
    out['search'] = await c.until(
        f"location.search.includes({want}) ? location.search : null",
        120) or await c.js('location.search')
  return out


def part_path(chrome=None):
  """gk-viewer --path DIR (2026-11-19): view.sh through a link (~/.local/bin/gk-viewer) finds its own directory (its
  help lists every key); a run directory, a directory of runs and a simulation's directory (its runs/) each open as a
  simulation of their own, named after the simulation (past a runs/ directory), and a missing path or a file says why;
  the notebook launched with --path opens it, the directory field holding it, the view keeping it; launched with a
  missing path it says so beside the field and opens the default simulation. With chrome: the page opened on Sim 2's
  production run, the 2025 re-run's typed into the directory field opens that instead (its title, the address)."""
  import urllib.parse
  import gkview as gv
  sim2 = os.path.join(gv.BASE, 'sims_20261022/sim2_dense_rho09')
  run2 = os.path.join(sim2, 'runs/prod_th02q4_coll')
  other = os.path.join(gv.BASE, 'sim203655_20261012/runs/prod')
  got = {
      k: gv.path_simulation(p)
      for k, p in (('run', run2), ('runs', os.path.join(sim2, 'runs')),
                   ('sim', sim2), ('missing', '/no/such/dir'), ('file',
                                                                gv.CONFIG_FILE))
  }
  with tempfile.TemporaryDirectory() as tmp:
    link = os.path.join(tmp, 'gk-viewer')
    os.symlink(os.path.join(HERE, 'view.sh'), link)
    h = subprocess.run([link, '--help'],
                       capture_output=True,
                       text=True,
                       cwd=tmp,
                       timeout=120)
  d, _ = headless({'path': sim2})
  dm, _ = headless({'path': '/no/such/dir'})
  check(
      h.returncode == 0 and '--path' in h.stdout and h.stdout.count('  --') > 20
      and got['run'][0] == ('sim2_dense_rho09 (--path)',
                            os.path.join(sim2, 'runs'), 'prod_th02q4_coll',
                            f'the run directory {run2}')
      and got['runs'][0][0] == got['sim'][0][0] == 'sim2_dense_rho09 (--path)'
      and got['sim'][0][1] == os.path.join(sim2, 'runs')
      and got['missing'][0] is None and 'does not exist' in got['missing'][1]
      and got['file'][0] is None
      and d['sim_pick'].value[0] == 'sim2_dense_rho09 (--path)'
      and d['path_text'].value == sim2 and d['path_note'] is None
      and d['view']['path'] == sim2 and dm['path_note'] is not None
      and dm['sim_pick'].value[0] != 'no such dir (--path)',
      f'gk-viewer --path: view.sh through a link (help rc {h.returncode}, {h.stdout.count("  --")} keys); a run, its '
      f'runs/ and its simulation\'s directory open as {got["run"][0] and got["run"][0][0]!r} '
      f'({[g[0] and g[0][2] for g in got.values()][:3]}); a missing path / a file: {got["missing"][1]!r}, '
      f'{got["file"][1][:60]!r}...; launched with --path: {d["sim_pick"].value[0]!r}, the field and the view keep it; '
      f'a missing path: the note beside the field, {dm["sim_pick"].value[0]!r} opened'
  )
  if chrome is None:
    return
  with served(chrome, ['--path', run2]) as (url, dbg):
    check(url is not None, 'gk-viewer --path: view.sh serves the page')
    if url is None:
      return
    r = asyncio.run(_drive_path(url, dbg, other))
  q = urllib.parse.parse_qs((r.get('search') or '').lstrip('?'))
  check(
      r.get('typed') and '#203899' in (r.get('before') or '')
      and '#203655' in (r.get('after') or '') and q.get('path') == [other],
      f'the page: opened on Sim 2\'s production run ({(r.get("before") or "")[:50]!r}); the 2025 re-run typed into '
      f'the directory field opens it ({(r.get("after") or "")[:50]!r}), the address saying so ({q.get("path")})'
  )


# ----------------------------------------------------------------------- new simulations at each launch (11-29)
def part_discover():
  """viewer.json's "discover" (gkview.add_discovered, view.sh at every launch), in a stand-in base: the directories
  its patterns match that hold a run and that "sims" does not offer join "sims" (a run/ directory under its
  package's name, the last of its runs, its README's first heading; a runs/ directory's package through runs_root,
  the pattern and the day), and no other (one offered already, one left out by !, one whose run has no frame, one
  with no run); every other setting stays, each "sims" entry on a line; a second launch adds nothing and leaves the
  file as it is; no "discover" adds nothing; a "discover" that is no list of patterns is refused."""
  import gkview as gv
  with tempfile.TemporaryDirectory() as tmp:
    base = os.path.join(tmp, 'base')

    def run(
        d,
        frame=True
    ):  # a run directory as run discovery reads it: a topology file and block 0's field frames
      os.makedirs(os.path.join(base, d))
      names = ['x-block_topo.gkyl'] + (['x_b0-field_0.gkyl'] if frame else [])
      for n in names:
        open(os.path.join(base, d, n), 'w').close()

    for d in ('pkg/run/r1', 'pkg/run/r2', 'other/runs/a', 'listed/run/b',
              'skipme/run/c'):
      run(d)
    run('noframe/run/d', frame=False)
    os.makedirs(os.path.join(base, 'norun', 'run', 'e'))
    with open(os.path.join(base, 'pkg', 'README.md'), 'w') as f:
      f.write('no heading\n# Package one: a test\n## Later\n')
    path = os.path.join(tmp, 'viewer.json')

    def write(cfg):
      with open(path, 'w') as f:
        json.dump(cfg, f)
      return open(path).read()

    cfg = {
        'base': 'base',
        'device': 'Test',
        'sims': [['Listed', 'listed/run', 'b', 'offered already']],
        'discover': ['*', '*/run', '!skipme/run'],
        'theme_files': {
            'X': 'x.json'
        }
    }
    write(cfg)
    added = gv.add_discovered(path)
    want = [[
        'other', 'other', 'a',
        f'found by "discover" * on {datetime.date.today()}'
    ], ['pkg', 'pkg/run', 'r2', 'Package one: a test']]
    text = open(path).read()
    _, _, sims, _, problems = gv.load_config(path)
    check(
        added == want and json.loads(text) == dict(cfg, sims=cfg['sims'] + want)
        and len(sims) == 3 and not problems
        and sum(ln.startswith('    ["') for ln in text.splitlines()) == 3,
        f'"discover" adds {[e[:3] for e in added]} to "sims" and no other '
        'directory (offered, left out, no frame, no run); the other settings stay, an entry a line'
    )
    again = gv.add_discovered(path)
    check(again == [] and open(path).read() == text,
          'a second launch adds nothing and leaves viewer.json as it is')
    none = write({k: v for k, v in cfg.items() if k != 'discover'})
    check(
        gv.add_discovered(path) == [] and open(path).read() == none,
        'without "discover" nothing is added and the file stays')
    write(dict(cfg, discover='*'))
    try:
      gv.add_discovered(path)
      refused = False
    except ValueError:
      refused = True
    check(refused, 'a "discover" that is no list of patterns is refused')


# ---------------------------------------------------------------------------------- the page on one screen (12-10)
# where the page's parts are: the cells of the layout (viewer_plots.LAYOUT_CSS: [left, top, right, bottom, how much
# taller its contents are]), the play bar, the movie's canvases, the charts on the page; how far the page scrolls
SCREEN = (
    "(() => { const box = e => (r => [r.left, r.top, r.right, r.bottom])(e.getBoundingClientRect()), cells = {}, app = "
    "document.getElementById('App'), m = __deep('.gkv-movie')[0]; "
    "for (const e of document.querySelectorAll('.marimo-cell[data-cell-name^=at_]')) "
    "cells[e.dataset.cellName] = box(e).concat(e.scrollHeight - e.clientHeight); "
    "return {w: innerWidth, h: innerHeight, scroll: [app.scrollWidth - app.clientWidth, app.scrollHeight - "
    "app.clientHeight], cells, bar: box(m.querySelector('.bar')), canvases: [...m.querySelectorAll('canvas')].map(box), "
    "charts: __deep('.gkv-live .js-plotly-plot').map(box), draws: +(m.dataset.draws || 0)}; })()"
)
ONE_SCREENS = (
    (1680, 1000), (1440, 800), (1200, 690))  # window sizes the page fits
# the bar's play button: what the page draws at its centre (an element of the bar: the bar on top)
BAR_ON_TOP = (
    "(() => { const m = __deep('.gkv-movie')[0], bar = m.querySelector('.bar'), b = bar.querySelector('button.play')"
    ".getBoundingClientRect(), x = b.left + b.width / 2, y = b.top + b.height / 2; let e = document.elementFromPoint("
    "x, y); while (e && e.shadowRoot) { const f = e.shadowRoot.elementFromPoint(x, y); if (!f || f === e) break; "
    "e = f; } return !!e && bar.contains(e); })()")
# the movie's player options (speed, loop, interpolate), and a choice of them made on the page
MOVIE_OPTIONS = (
    "(m => ({render: m.dataset.render, fps: m.querySelector('.fps').value, loop: m.querySelector('.loop').checked, "
    "interp: m.querySelector('.interp').checked}))(__deep('.gkv-movie').slice(-1)[0])"
)
SET_OPTIONS = (
    "(m => { const set = (s, v) => { const e = m.querySelector(s); if (e.type === 'checkbox') e.checked = v; "
    "else e.value = v; e.dispatchEvent(new Event('change', {bubbles: true})); }; set('.fps', '30'); "
    "set('.loop', true); set('.interp', true); return true; })(__deep('.gkv-movie')[0])"
)
# the toolbar's 'show' dropdown set to 'value': the movie cell runs again, a new movie
SHOW_VALUE = (
    "(s => { const o = [...s.options].find(x => x.textContent.trim() === 'value'); s.value = o.value; "
    "s.dispatchEvent(new Event('change', {bubbles: true})); return true; })(__deep('select').find(e => "
    "[...e.options].some(x => x.textContent.trim() === 'change since the previous frame')))"
)


async def _drive_screen(url, dbg, rings, shots):
  """The page in windows it fits (ONE_SCREENS) and in a narrower one, scrolled; the settings opened and closed, the
  header's panels; every tab; the play button; another space-time surface (the second of rings); the player's options
  over a new movie; a cell's commands folded. Returns what was there at each."""
  out = {'fit': {}, 'tabs': {}}
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until(
        "__deep('.gkv-movie')[0] && +(__deep('.gkv-movie')[0].dataset.draws || 0) > 0",
        180)

    async def size(w, h):
      await c.call('Emulation.setDeviceMetricsOverride',
                   width=w,
                   height=h,
                   deviceScaleFactor=1,
                   mobile=False)
      await asyncio.sleep(3)

    async def shot(name):
      if shots:
        await c.shot(os.path.join(shots, f'screen_{name}.png'))

    for w, h in ONE_SCREENS:
      await size(w, h)
      await c.until("__deep('.gkv-live svg.main-svg').length > 0", 120)
      await asyncio.sleep(2)
      out['fit'][w, h] = await c.js(SCREEN)
      await shot(f'{w}x{h}')
    await size(1000, 800)
    await c.js("document.getElementById('App').scrollTo(0, 600)")
    await asyncio.sleep(1)
    out['narrow'] = dict(await c.js(SCREEN), onTop=await c.js(BAR_ON_TOP))
    await shot('1000x800')
    await c.js("document.getElementById('App').scrollTo(0, 0)")
    await size(*ONE_SCREENS[0])
    # the settings: shut, opened by the header's button, shut by Esc; the controls in it, top to bottom
    drawer = (
        "(e => { const r = e.getBoundingClientRect(); return {left: r.left, right: r.right, shown: "
        "getComputedStyle(e).visibility === 'visible', labels: [...e.querySelectorAll('[data-label]')].map(x => "
        "x.getAttribute('data-label'))}; })(document.querySelector('.marimo-cell[data-cell-name=at_settings]'))"
    )
    button = "document.querySelector('[data-gkv=settings]')"
    out['drawer'] = [await c.js(drawer)]
    await c.press(button)
    await asyncio.sleep(0.6)
    out['drawer'].append(await c.js(drawer))
    await shot('settings')
    for kind in ('keyDown', 'keyUp'):
      await c.call('Input.dispatchKeyEvent',
                   type=kind,
                   key='Escape',
                   code='Escape',
                   windowsVirtualKeyCode=27)
    await asyncio.sleep(0.6)
    out['drawer'].append(await c.js(drawer))
    # the header: its panels opened, and shut by a click elsewhere; the cluster's badge, the browser tab's title
    out['pops'] = []
    for i in range(
        await c.js("document.querySelectorAll('details.gkv-pop').length") or 0):
      pop = f"document.querySelectorAll('details.gkv-pop')[{i}]"
      await c.press(f"{pop}.querySelector('summary')")
      await asyncio.sleep(0.5)
      p = await c.js(
          f"(d => (r => ({{open: d.open, box: [r.left, r.top, r.right, r.bottom], text: "
          f"d.querySelector('.gkv-panel').textContent}}))(d.querySelector('.gkv-panel').getBoundingClientRect()))({pop})"
      )
      await shot(f'header_{i}')
      await c.press("__deep('.gkv-movie canvas.st')[0]")
      await asyncio.sleep(0.5)
      p['shut'] = await c.js(f'!{pop}.open')
      out['pops'].append(p)
    out['cluster'] = await c.js(
        "(b => b && (r => ({left: r.left, top: r.top, bottom: r.bottom, html: b.outerHTML, title: document.title}))"
        "(b.getBoundingClientRect()))(document.querySelector('.gkv-cluster'))")
    # the tabs: each opened, and the bar then (its buttons as they read)
    for name in await c.js("__deep('[data-tab]').map(b => b.dataset.tab)"):
      ok = await c.tab(name)
      await asyncio.sleep(2)
      out['tabs'][name] = (
          ok, await c.js("__deep('.gkv-tabs')[0].dataset.open"), await
          c.js("__deep('.gkv-tabs .menu > button').map(b => b.textContent)"),
          await c.js(f'{CHARTS}.getBoundingClientRect().height') or 0)
    await c.tab('Midplane profiles')
    # the play bar: its button plays the movie, and lies over the rest of the page
    play = "__deep('.gkv-movie')[0].querySelector('.bar button.play')"
    out['played'] = [(await c.js(SCREEN))['draws']]
    await c.press(play)
    await asyncio.sleep(3)
    await c.press(play)
    out['played'] += [(await c.js(SCREEN))['draws'], await c.js(BAR_ON_TOP)]
    # another space-time surface: no new movie
    render = "__deep('.gkv-movie').slice(-1)[0].dataset.render"
    was = await c.js(render)
    await c.strict(
        f'{CHOOSE_OPTION}({json.dumps(rings[0])}, {json.dumps(rings[1])})')
    out['ring'] = await c.until(
        "new URLSearchParams(location.search).get('ring') === "
        f"{json.dumps(rings[1])}", 60), await c.js(render) == was
    # the player's options chosen, then a new movie (the toolbar's 'show' changed)
    await c.strict(SET_OPTIONS)
    out['chosen'] = await c.js(MOVIE_OPTIONS)
    await c.strict(SHOW_VALUE)
    await c.until(
        f"(o => o && o.render !== {json.dumps(out['chosen']['render'])})({MOVIE_OPTIONS})",
        180)
    out['rebuilt'] = await c.js(MOVIE_OPTIONS)
    # a cell's commands: open, folded by their button, the next cell's folded too
    strips = "__deep('.gkv-movie')[0].querySelector('canvas.strips')"
    cmd = "(e => ({on: e.classList.contains('on'), folded: e.classList.contains('folded'), h: e.getBoundingClientRect().height}))(__deep('.gkv-movie .gkv-cmd')[0])"
    out['cmd'] = []
    for dx in (0.4, 0.6):
      x, y = await c.js(
          f"(r => [r.left + 82 + {dx} * (r.width - 92), r.top + 60])({strips}.getBoundingClientRect())"
      )
      for kind in ('mousePressed', 'mouseReleased'):
        await c.call('Input.dispatchMouseEvent',
                     type=kind,
                     x=x,
                     y=y,
                     button='left',
                     clickCount=1)
      await asyncio.sleep(1.5)
      out['cmd'].append(await c.js(cmd))
      if len(out['cmd']) == 1:
        await c.press("__deep('.gkv-movie .gkv-cmd .f')[0]")
        await asyncio.sleep(0.5)
        out['cmd'].append(await c.js(cmd))
    await shot('folded')
  return out


def _fits(s):
  """What of SCREEN's readings s is not as the page on one screen: [] when it is whole."""
  at, bad = s['cells'], []
  say = lambda ok, what: None if ok else bad.append(what)  # noqa: E731
  head, tools, movie, tabs, charts = (at[f'at_{n}']
                                      for n in ('header', 'tools', 'movie',
                                                'tabs', 'charts'))
  say(max(s['scroll']) <= 1, f'the page scrolls by {s["scroll"]} px')
  say(head[1] == 0 and head[0] <= 0 and head[2] >= s['w'] - 1, f'header {head}')
  say(head[3] <= tools[1] + 1 and tools[3] <= min(movie[1], tabs[1]) + 1,
      f'header, tools, movie and tabs one over another: {head, tools, movie}')
  say(movie[2] <= min(tabs[0], charts[0]) and tabs[3] <= charts[1] + 1,
      f'movie {movie} beside tabs {tabs} and charts {charts}')
  say(
      max(movie[3], charts[3]) <= s['bar'][1] + 1
      and abs(s['bar'][3] - s['h']) <= 1 and s['bar'][0] <= 0
      and s['bar'][2] >= s['w'] - 1, f'the play bar {s["bar"]}')
  say(
      movie[4] <= 1 and len(s['canvases']) == 3
      and all(c[0] >= movie[0] - 1 and c[1] >= movie[1] -
              1 and c[2] <= movie[2] + 1 and c[3] <= movie[3] + 1
              for c in s['canvases']),
      f'the movie\'s canvases {s["canvases"]} in {movie}')
  return bad


def part_reader():
  """The viewer's .gkyl reader (2026-12-14), on files written here (no run data needed): a whole field, a ranged
  field and a block topology file written over a longer copy of themselves the way gkeyll's parallel writer does it
  (in place, not emptied first: its version stamp 6 bytes shorter) read as the file alone does, and say they carry 6
  extra bytes; each file cut short at any byte past its 'gkyl0' is refused, the message naming the file."""
  from gkyl_read import read_gkyl

  def msgpack_str(s):  # MessagePack fixstr: at most 31 bytes
    return bytes([0xa0 | len(s)]) + s.encode()

  def gkyl(kind, body, changeset):  # metadata {'changeset': ..., 'time': 5e-4}
    m = (b'\x82' + msgpack_str('changeset') + msgpack_str(changeset) +
         msgpack_str('time') + b'\xcb' + struct.pack('>d', 5e-4))
    return b'gkyl0' + struct.pack('<QQQ', 1, kind, len(m)) + m + body

  cells, ncomp = (3, 2), 4
  lower, upper = (0.0, -1.0), (1.0, 1.0)
  data = np.arange(np.prod(cells) * ncomp, dtype='<f8')
  data = data.reshape(cells + (ncomp, ))
  grid = struct.pack('<QQ2Q2d2dQQ', 2, 2, *cells, *lower, *upper, 8 * ncomp,
                     np.prod(cells))

  def ranges(*spans):  # (lower, upper) cell indices, 1-based and inclusive
    out = struct.pack('<Q', len(spans))
    for lo, up in spans:
      sub = data[lo[0] - 1:up[0], lo[1] - 1:up[1]]
      out += struct.pack('<2Q2QQ', *lo, *up, sub.shape[0] * sub.shape[1])
      out += np.ascontiguousarray(sub).tobytes()
    return out

  files = {
      'whole field': (1, grid + data.tobytes()),
      'ranged field': (3, grid + ranges(((1, 1), (1, 2)), ((2, 1), (3, 2)))),
      'topology': (4, b''),
  }
  old, new = 'fe381fa7a3cc-0123456', 'fe381fa7a3cc-0'
  with tempfile.TemporaryDirectory() as tmp:
    alone = os.path.join(tmp, 'alone.gkyl')
    over = os.path.join(tmp, 'over.gkyl')
    for name, (kind, body) in files.items():
      with open(alone, 'wb') as f:
        f.write(gkyl(kind, body, new))
      with open(over, 'wb') as f:
        f.write(gkyl(kind, body, old))
      with open(over, 'r+b') as f:  # in place, not emptied: MPI_File_open
        f.write(gkyl(kind, body, new))
      try:
        a, b = read_gkyl(alone), read_gkyl(over)
      except Exception as e:  # anything but a named refusal fails
        check(False, f'reader, {name}: refused ({e})')
      else:
        check(
            a['extra_bytes'] == 0 and b['extra_bytes'] == len(old) - len(new),
            f'reader, {name}: extra bytes {a["extra_bytes"]} alone, '
            f'{b["extra_bytes"]} written over a longer file')
        same = a['meta'] == b['meta'] == {'changeset': new, 'time': 5e-4}
        if kind != 4:
          same = same and all(
              np.array_equal(r['data'], data) and r['cells'] == cells
              and np.array_equal(r['lower'], lower)
              and np.array_equal(r['upper'], upper) for r in (a, b))
        check(same,
              f'reader, {name}: written over a longer file, read as alone')

      whole, kept = gkyl(kind, body, new), []
      for n in range(5, len(whole)):
        with open(alone, 'wb') as f:
          f.write(whole[:n])
        try:
          read_gkyl(alone)
          kept.append(n)
        except Exception as e:  # anything but a named refusal fails
          if 'truncated' not in str(e) or alone not in str(e):
            kept.append(n)
      check(
          not kept, f'reader, {name}: cut short at each of the '
          f'{len(whole) - 5} lengths, refused by name' +
          (f' (not at {kept[:5]})' if kept else ''))


def part_screen(chrome=None, shots=None):
  """The page (2026-11-29, 2026-12-10), on this data directory's own simulations: a fresh launch opens the simulation
  whose newest run began last (gkview.newest_run), on that run; the choices of one of a few are dropdowns (theme, show,
  profile x axis, colour scale); every theme's page CSS puts the Gkeyll logo in the header, black on a light page and
  white on a dark one. --browser: in the windows of ONE_SCREENS the page fits the window (_fits): the header, the line
  of controls, the movie (its three canvases whole) beside the tabs and the charts, the play bar along the bottom, no
  scrolling; the first chart whole in its column in the first two; in a narrower window the page scrolls, the header
  and the play bar staying. The settings open from the header's button and shut on Esc, their controls in order; the
  header's panels lie in the window and shut on a click elsewhere; the cluster's badge at the header's right end and
  in the browser tab's title (12-08). Every tab opens, a menu's named by its button. The play button plays the movie;
  another space-time surface makes no new movie; the player's options (speed, loop, interpolate) outlive a movie
  rebuilt; a cell's commands fold to a line, and stay folded for the next cell."""
  import marimo as mo
  import gkview as gv
  import movie_widget as mm
  import viewer_plots as vp
  newest = {lab: gv.newest_run(gv.runs_root(d)) for lab, d, *_ in gv.SIMS}
  want = max(newest, key=lambda lab: newest[lab][1])
  d, built = headless({})
  picks = {
      n: type(d[n]).__name__
      for n in ('theme_pick', 'mode_pick', 'x_pick', 'scale_pick', 'ring_pick')
  }
  check(
      d['run'].sim == want and d['run'].name == newest[want][0]
      and all(v == 'ok'
              for v in built.values()) and set(built) == set(d['TABS']),
      f'a fresh launch opens the simulation whose newest run began last: {d["run"].sim} / {d["run"].name} '
      f'(newest runs: { {k: v[0] for k, v in newest.items()} }), every tab ({len(built)}) builds: {built}'
  )
  check(all(isinstance(d[n], mo.ui.dropdown) for n in picks),
        f'the choices of one of a few are dropdowns: {picks}')
  black, white = vp.logo('black')[0], vp.logo('white')[0]
  css = {t: vp.page_css(t) for t in vp.THEME_LOOKS}
  check(
      all(
          re.search(r'\.gkv-logo \{[^}]*' + re.escape(black), c) and re.search(
              r'body\.dark\) \.gkv-logo \{ background-image: url\(' +
              re.escape(white), c) and vp.LAYOUT_CSS in c
          for c in css.values()),
      f'every theme\'s page CSS ({len(css)}) puts the black logo in the header of a light page, the white one in a '
      'dark, and lays out the page')
  fr = list(range(201))
  said = {
      spec: vp.frame_list(gv.select_frames(spec, fr))
      for spec in ('', '0:20', '::5', '-10:', '3,7,12')
  }
  check(
      said == {
          '': '0–200',
          '0:20': '0–19',
          '::5': '0, 5, … 200 (every 5th)',
          '-10:': '191–200',
          '3,7,12': '3, 7, 12'
      },
      f'the movie-frames note says what an entry selects, in words (201 frames): {said}'
  )
  here = gv.this_cluster()
  badge = vp.cluster_badge(here)
  check(
      d['cluster'] == here and here.name in badge and here.host in badge,
      f'the page names the cluster it serves from: {here.name} on {here.host} (gkview.this_cluster)'
  )
  if chrome is None:
    return
  rings = [lab for lab, _, _ in mm.RINGS][:2]
  with served(chrome, ['--mode', 'change', '--ring', rings[0]]) as (url, dbg):
    check(url is not None, 'the page: view.sh serves it')
    if url is None:
      return
    r = asyncio.run(_drive_screen(url, dbg, rings, shots))
  fit = {k: _fits(s) for k, s in r['fit'].items()}
  check(
      len(fit) == len(ONE_SCREENS) and not any(fit.values()),
      f'the page fits the window, nothing to scroll to, at {list(fit)}: { {k: v for k, v in fit.items() if v} or "whole"}'
  )
  first = {
      k: (round(s['charts'][0][3]), round(s['cells']['at_charts'][3]))
      for k, s in r['fit'].items() if s['charts']
  }
  check(
      all(k in first and first[k][0] <= first[k][1] for k in ONE_SCREENS[:2]),
      f'the first tab\'s first chart whole in its column (its foot, the column\'s, px: {first})'
  )
  n = r['narrow']
  check(
      n['scroll'][1] > 600 and n['scroll'][0] <= 1
      and abs(n['cells']['at_header'][1]) <= 1
      and abs(n['bar'][3] - n['h']) <= 1 and n['onTop'],
      f'a narrow window: the page scrolls ({n["scroll"]} px), the header stays at the top '
      f'({n["cells"]["at_header"][1]}) and the play bar at the bottom ({n["bar"]}), over the rest'
  )
  shut, shown, again = r['drawer']
  labels = [
      re.sub(r'<[^>]+>', '', json.loads(x)).strip() for x in shown['labels']
      if x
  ]
  order = [
      'shot and simulation (type to search)', 'run', 'or a directory (--path)',
      'frame', 'frames played', 'drawn on it', 'cell boxes', 'theme',
      'dark mode'
  ]
  at = [
      next((i for i, lab in enumerate(labels) if lab.startswith(x)), None)
      for x in order
  ]
  check(
      not shut['shown'] and shown['shown'] and shown['left'] == 0
      and not again['shown'] and None not in at and at == sorted(at),
      f'the settings: shut at first, opened by the header\'s button, shut by Esc; their controls in order: {labels}'
  )
  check(
      len(r['pops']) == 2
      and all(p['open'] and p['shut'] and p['box'][0] >= 0 and p['box'][2] <=
              ONE_SCREENS[0][0] and p['box'][3] <= ONE_SCREENS[0][1]
              for p in r['pops']) and 'λq' in r['pops'][0]['text'],
      f'the header\'s Details (with λq) and Compare open in the window and shut on a click elsewhere: '
      f'{[(p["open"], p["shut"], [round(v) for v in p["box"]]) for p in r["pops"]]}'
  )
  b = r.get('cluster') or {}
  check(
      here.name in b.get('html', '') and here.host in b.get('html', '')
      and b.get('title', '').endswith(f'· {here.name}')
      and b['left'] > 0.5 * ONE_SCREENS[0][0]
      and b['bottom'] <= r['fit'][ONE_SCREENS[0]]['cells']['at_header'][3],
      f'the cluster\'s badge at the header\'s right end, the cluster in the browser tab\'s title: {b.get("title")!r}'
  )
  tabs = r['tabs']
  wrong = {
      k: v
      for k, v in tabs.items() if not (v[0] and v[1] == k and v[3] > 100)
  }
  named = all(f'{k} ▾' in v[2] for k, v in tabs.items()
              if k in ('Options', 'Cells', 'Static figure', 'Save & export'))
  check(
      set(tabs) == set(d['TABS']) and not wrong and named,
      f'every tab opens ({len(tabs)}), a menu named by the one of its open: {wrong or "all"}'
  )
  p0, p1, top = r['played']
  check(
      p1 > p0 + 3 and top is True,
      f'the play button plays the movie ({p0} -> {p1} frames drawn) and lies over the page'
  )
  check(
      r['ring'] == (True, True) or r['ring'] == [True, True],
      f'another space-time surface ({rings[1]!r}): the address says it, the same movie ({r["ring"]})'
  )
  chosen, rebuilt = r.get('chosen') or {}, r.get('rebuilt') or {}
  check(
      chosen.get('fps') == '30'
      and rebuilt.get('render') != chosen.get('render')
      and {k: rebuilt.get(k)
           for k in ('fps', 'loop', 'interp')} == {
               'fps': '30',
               'loop': True,
               'interp': True
           },
      f'the player\'s options outlive the movie: 30 frames/s, loop and interpolate chosen ({chosen}), show changed: '
      f'the new movie starts with them ({rebuilt})')
  full, folded, nxt = r['cmd']
  check(
      full['on'] and not full['folded'] and folded['on'] and folded['folded']
      and folded['h'] < 0.4 * full['h'] and nxt['on'] and nxt['folded'],
      f'a cell\'s pgkyl commands ({full["h"]:.0f} px high) fold to a line ({folded["h"]:.0f} px), the next cell\'s too'
  )


# ------------------------------------------------------------------------------------------- drift arrows (12-01)
def _drift_run():
  """(sim label, run) of this data directory's: the newest run with the drifts in its equations, else the newest."""
  import gkview as gv
  runs = []
  for lab, d, *_ in gv.SIMS:
    name = gv.newest_run(gv.runs_root(d))[0]
    if name:
      run = gv.open_run(os.path.join(gv.runs_root(d), name), lab)
      if run.frames() and not run.single:
        runs.append((lab, run))
  with_drifts = [x for x in runs if gv.drifts_in_equations(x[1])]
  return (with_drifts or runs)[0] if runs else (None, None)


DRIFTS_DROPDOWN = 'drift arrows'  # the toolbar's choice of the drifts (12-01)
DRIFT_SPECIES = 'species of the ∇B, curvature and diamagnetic arrows'


async def _drive_drifts(url, dbg, shots):
  """The page opened with drifts=ExB: the movie's arrows drawn (data-arrows) and what they are (data-drifts), no
  species to choose; grad B added in the sidebar: the arrows of the sum, the species dropdown shown. --shots: the
  poloidal plane's canvas each time."""
  out = {}
  movie = "__deep('.gkv-movie')[0]"
  species = f"__deep('[data-label]').some(e => (e.getAttribute('data-label') || '').includes({json.dumps(DRIFT_SPECIES)}))"
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until(f"{movie} && +({movie}.dataset.arrows || 0) > 0", 600)
    out['exb'] = await c.js(
        f"[+{movie}.dataset.arrows, {movie}.dataset.drifts, {species}]")
    if shots:
      png = await c.js(f"{movie}.querySelector('canvas.rz').toDataURL()")
      with open(os.path.join(shots, 'drifts_exb.png'), 'wb') as f:
        f.write(base64.b64decode(png.split(',', 1)[1]))
    # every view of the sidebar's poloidal view: the arrows drawn in it
    views = await c.js(
        "(s => s ? [...s.options].map(o => o.textContent.trim()) : [])(__deep('select').find(e => "
        "[...e.options].some(x => x.textContent.trim() === 'whole domain')))")
    out['views'] = {}
    for v in views:
      await c.strict(
          "(s => { const o = [...s.options].find(x => x.textContent.trim() === %s); s.value = o.value; "
          "s.dispatchEvent(new Event('change', {bubbles: true})); })(__deep('select').find(e => "
          "[...e.options].some(x => x.textContent.trim() === 'whole domain')))"
          % json.dumps(v))
      await c.until(f"{movie}.__rz.view() === {json.dumps(v)}", 60)
      await asyncio.sleep(0.5)
      out['views'][v] = await c.js(f"+{movie}.dataset.arrows")
      if shots:
        png = await c.js(f"{movie}.querySelector('canvas.rz').toDataURL()")
        with open(os.path.join(shots, f'drifts_view_{v.replace(" ", "_")}.png'),
                  'wb') as f:
          f.write(base64.b64decode(png.split(',', 1)[1]))
    await c.strict_choose(DRIFTS_DROPDOWN, '∇B')
    await c.until(
        f"({movie}.dataset.drifts || '').includes('∇B') && +({movie}.dataset.arrows || 0) > 0",
        900)
    await asyncio.sleep(1)
    out['sum'] = await c.js(
        f"[+{movie}.dataset.arrows, {movie}.dataset.drifts, {species}]")
    if shots:
      png = await c.js(f"{movie}.querySelector('canvas.rz').toDataURL()")
      with open(os.path.join(shots, 'drifts_exb_gradb.png'), 'wb') as f:
        f.write(base64.b64decode(png.split(',', 1)[1]))
  return out


def part_drifts(chrome=None, shots=None):
  """The drift arrows (2026-12-01), on a run of this data directory's (the newest with the drifts in its equations):
  postgkyl's cell values (pgkyl_cells.py) hold the cells in the viewer's order (its own potential, to roundoff); the
  sum of E x B and the ions' grad B is the two drifts' own sums, cell by cell (postgkyl sums them, the viewer does
  not); launched with drifts=ExB, the notebook draws arrows (the movie's drift data at its frames, the static figure's
  quiver) and the view keeps the key; launched without, none; a run whose equations had no drifts says so on the
  plane. --browser: the movie draws the arrows."""
  import matplotlib.quiver
  import gkview as gv
  import viewer_plots as vp
  lab, run = _drift_run()
  check(
      run is not None,
      f'the drifts: a multiblock run with frames here ({lab} / {run and run.name})'
  )
  if run is None:
    return
  ks = run.frames()[-2:]
  with tempfile.TemporaryDirectory() as tmp:
    out = os.path.join(tmp, 'phi.npz')
    spec = [
        dict(gv.drift_spec(run, ['ExB'], None, ks),
             quantity=['field'],
             rep=None,
             components=[None],
             tag='phi')
    ]
    p = subprocess.run([
        gv.pgkyl_python(), '-I',
        os.path.join(HERE, 'pgkyl_cells.py'),
        json.dumps(spec), out
    ],
                       capture_output=True,
                       text=True)
    worst = np.inf
    if not p.returncode:
      with np.load(out) as z:
        worst = max(
            np.max(np.abs(z[f'phi__cNone_b{b}'][i] -
                          gv.frame(run, k)[b]['phi'])) for i, k in enumerate(ks)
            for b in range(run.nb))
  check(
      worst < 1e-9,
      f'{run.name}: postgkyl\'s cell values of the potential are the viewer\'s, cell by cell, at '
      f'frames {ks} (largest difference {worst:.3g} V){p.stderr[-300:] if p.returncode else ""}'
  )
  # the viewer's sum (each drift cached on its own, added) against postgkyl's own (gk_cell_values of the list)
  mine = gv.drift_cells(run, ['ExB', 'gradB'], 'ion', ks)
  theirs = gv._drift_call(run, {'sum': (('ExB', 'gradB'), 'ion')}, ks)['sum']
  # float32 (as the viewer keeps them): a few 1e-8 of the largest component
  err = max(
      np.nanmax(np.abs(mine.at(k) - theirs[k])) / np.nanmax(np.abs(theirs[k]))
      for k in ks)
  check(
      err < 1e-6 and all(np.isfinite(mine.at(k)).all() for k in ks),
      f'{run.name}: the viewer\'s E x B + grad B (ions), the two drifts added, is postgkyl\'s own sum in every '
      f'cell, R and Z, at frames {ks} (largest difference {err:.2g} of the largest component, float32)'
  )
  # another choice of drifts or species reads the cache: no postgkyl call
  gv.drift_cells(run, ['ExB', 'gradB'], 'elc', ks)
  calls, real = [], gv._drift_call
  gv._drift_call = lambda *a: calls.append(a) or real(*a)
  try:
    t0 = time.time()
    for terms, sp in ((['gradB'], 'ion'), (['gradB'], 'elc'),
                      (['ExB', 'gradB'], 'elc'), (['ExB'], None)):
      gv.drift_cells(run, terms, sp, ks)
    dt = time.time() - t0
  finally:
    gv._drift_call = real
  check(
      not calls and dt < 2,
      f'another choice of drifts or species, from drifts computed before: no postgkyl call ({len(calls)}), '
      f'{dt:.2f} s')
  d, built = headless({
      'sim': lab,
      'run': run.name,
      'drifts': 'ExB',
      'frame': str(ks[-1])
  })
  w = d['movie'].widget.drifts
  # the page's ask for a drift's arrays (Movie._page_asks): the reply, each cell at each frame the movie plays
  sent = []
  d['movie'].widget.send = lambda msg, *a, **kw: sent.append(msg)
  d['movie'].widget._page_asks(None, {
      'kind': 'drift',
      'tags': ['ExB', 'nope']
  }, [])
  part = sent[0] if len(sent) == 1 else {}
  ncell = len(d['drift_layer'].cells.v[0])
  fig = d['static_figure']()
  quivers = [
      c for c in fig.axes[0].collections
      if isinstance(c, matplotlib.quiver.Quiver)
  ]
  check(
      d['drift_layer'] is not None and w.get('tags') == ['ExB']
      and w.get('frames')
      and set(w['frames']) <= set(int(k) for k in run.frames())
      and part.get('tag') == 'ExB' and part.get('frames') == w['frames']
      and part.get('ncell') == ncell
      and len(base64.b64decode(part['v'])) == 2 * 2 * ncell * len(w['frames'])
      and len(quivers) == 1 and d['view']['drifts'] == 'ExB'
      and all(v == 'ok'
              for v in built.values()) and 'gk_cell_values' in w['cmd'],
      f'launched with drifts=ExB: the movie\'s drifts {w.get("tags")} over {len(w.get("frames") or [])} frames, keys '
      f'{({z: t for z, (_, t) in (w.get("keys") or {}).items()})}; asked for ExB (and an unknown tag), the kernel '
      f'sends ExB alone ({len(sent)} message, {part.get("ncell")} cells of {ncell}); the static figure\'s quiver '
      f'({len(quivers)}), the view\'s drifts {d["view"].get("drifts")!r}, the cell\'s pgkyl command names '
      f'gk_cell_values; label {d["drift_layer"] and d["drift_layer"].label!r}')
  # the static figure in every view: arrows spread over it (a grid, viewer_plots.arrow_anchors), a typical one about
  # the view's key long
  spread = {}
  for zoom in vp.zoom_boxes(run):
    f = vp.map_figure(run,
                      gv.frame(run, ks[-1]),
                      gv.frame(run,
                               run.frames()[0]),
                      'phi',
                      'value',
                      zoom=zoom,
                      drifts=(d['drift_layer'], ks[-1]))
    q = [
        c for c in f.axes[0].collections
        if isinstance(c, matplotlib.quiver.Quiver)
    ]
    vp.plt.close(f)
    if q:
      spread[zoom] = (len(q[0].X),
                      round(
                          float(np.median(np.hypot(q[0].U, q[0].V))) /
                          d['drift_layer'].speed(zoom), 2))
  check(
      len(spread) == len(vp.zoom_boxes(run))
      and all(n >= 60 and 0.4 <= m <= 1.6 for n, m in spread.values()),
      f'the static figure in every view: (arrows, typical arrow / key) {spread}'
  )
  d0, _ = headless({'sim': lab, 'run': run.name})
  check(
      d0['drift_layer'] is None and d0['movie'].widget.drifts == {}
      and d0['view']['drifts'] == '',
      'launched without drifts: none drawn (no layer, the movie\'s drifts {})')
  no = gv.DriftCells(('ExB', ), None, np.array([0]),
                     np.zeros(
                         (1,
                          sum(
                              np.prod(np.array(run.nodes[b].shape[:2]) - 1)
                              for b in range(run.nb)), 2)), False)
  check('not in this run\'s equations' in vp.drift_layer(run, no, [0]).label,
        'a run whose equations had no drifts: said on the plane')
  if chrome is None:
    return
  with served(chrome,
              ['--sim', lab, '--run', run.name, '--drifts', 'ExB']) as (url,
                                                                        dbg):
    check(url is not None, 'the drifts: view.sh serves the page')
    if url is None:
      return
    r = asyncio.run(_drive_drifts(url, dbg, shots))
  exb, both = r.get('exb') or [0, '', None], r.get('sum') or [0, '', None]
  check(
      exb[0] > 20 and exb[1].split(';')[0] == 'drifts: E×B' and exb[2] is False,
      f'the page draws the E x B arrows on the poloidal plane ({exb[0]} arrows, {exb[1]!r}), no species to choose'
  )
  views = r.get('views') or {}
  # the page's plane is about 300 px wide: at the closest spacing (12 px) the whole device's edge holds about 60
  check(
      len(views) >= 5 and min(views.values()) >= 40,
      f'the page draws a spread of arrows in every view of the poloidal plane: {views}'
  )
  check(
      both[0] > 20 and '∇B' in both[1] and 'E×B' in both[1] and both[2] is True,
      f'grad B added in the sidebar: the arrows of the sum ({both[0]} arrows, {both[1]!r}), the species dropdown '
      f'shown ({both[2]})')


# ---------------------------------------------------------------------------- zooming the poloidal plane (12-02)
async def _mouse(c, kind, x, y, **kw):
  await c.call('Input.dispatchMouseEvent', type=kind, x=x, y=y, **kw)


async def _drag(c, p0, p1, shift=False, steps=8, alt=False):
  """A real drag with the left button from p0 to p1 (page px), Shift held for shift, Alt for alt."""
  mod = (8 if shift else 0) | (1 if alt else 0)
  await _mouse(c, 'mouseMoved', *p0, modifiers=mod)
  await _mouse(c,
               'mousePressed',
               *p0,
               button='left',
               buttons=1,
               clickCount=1,
               modifiers=mod)
  for k in range(1, steps + 1):
    await _mouse(c,
                 'mouseMoved',
                 p0[0] + (p1[0] - p0[0]) * k / steps,
                 p0[1] + (p1[1] - p0[1]) * k / steps,
                 button='left',
                 buttons=1,
                 modifiers=mod)
    await asyncio.sleep(0.03)
  await _mouse(c,
               'mouseReleased',
               *p1,
               button='left',
               clickCount=1,
               modifiers=mod)
  await asyncio.sleep(0.6)


async def _clicks(c, p, n, mod=0):
  """n clicks at p (page px) as one: a double-click for 2; mod: the keys held (CDP's: Alt 1, Shift 8)."""
  for k in range(1, n + 1):
    await _mouse(c,
                 'mousePressed',
                 *p,
                 button='left',
                 buttons=1,
                 clickCount=k,
                 modifiers=mod)
    await _mouse(c,
                 'mouseReleased',
                 *p,
                 button='left',
                 clickCount=k,
                 modifiers=mod)
  await asyncio.sleep(0.8)


# the Static figure tab's note of the box the movie's poloidal plane is zoomed into (viewer_plots.zoom_note: R0 R1 Z0
# Z1 as written there, else null)
ZOOM_NOTE = (
    "((() => { const m = (document.body.innerText + ' ' + __deep('*').filter(e => e.shadowRoot).map(e => "
    "e.shadowRoot.textContent).join(' ')).match(/Zoomed as the movie's poloidal plane: R (\\S+) to (\\S+) m, Z "
    "(\\S+) to (\\S+) m/); return m ? m.slice(1).join(' ') : null; })())")


async def _drive_zoom(url, dbg, cell, shots):
  """The page's poloidal plane zoomed, panned, clicked and reset with real mouse events around cell (R, Z), a cell's
  centre: what the movie shows after each step (state) and the boxes the steps should give (want)."""
  movie = "__deep('.gkv-movie')[0]"
  rz = f'{movie}.__rz'
  out = {}
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until(
        f'{movie} && {movie}.__rz && +({movie}.dataset.draws || 0) > 0', 600)
    await c.strict(
        f"{movie}.querySelector('canvas.rz').scrollIntoView({{block: 'center'}})"
    )
    await asyncio.sleep(0.5)

    async def page(
        R, Z
    ):  # the page px of (R, Z), and the metres per px there, once the plane is what is there
      # (just after a scroll or a new movie the page's hit test can still find what was there before: events go to it)
      await c.until(
          f"(p => {{ const r = {movie}.querySelector('canvas.rz').getBoundingClientRect(), d = devicePixelRatio, "
          f"x = r.left + p[0] / d, y = r.top + p[1] / d, h = document.elementFromPoint(x, y); "
          f"return !!h && h.shadowRoot && h.shadowRoot.elementFromPoint(x, y) === "
          f"{movie}.querySelector('canvas.rz'); }})({rz}.px({R}, {Z}))", 60)
      return await c.strict(
          f"(() => {{ const r = {movie}.querySelector('canvas.rz').getBoundingClientRect(), d = devicePixelRatio, "
          f"p = {rz}.px({R}, {Z}), q = {rz}.px({R} + 1, {Z}); "
          f"return [r.left + p[0] / d, r.top + p[1] / d, d / (q[0] - p[0])]; }})()"
      )

    async def state():
      return await c.strict(
          f"({{ box: {rz}.box(), zoomed: {rz}.zoomed(), view: {rz}.view(), render: +{movie}.dataset.render, "
          f"reset: !{movie}.querySelector('.unzoom').hidden, key: {movie}.dataset.key, arrows: +{movie}.dataset.arrows, "
          f"probe: {movie}.querySelector('.gkv-cmd').classList.contains('on') }})"
      )

    async def canvas(name):
      if shots:
        png = await c.js(f"{movie}.querySelector('canvas.rz').toDataURL()")
        with open(os.path.join(shots, f'zoom_{name}.png'), 'wb') as f:
          f.write(base64.b64decode(png.split(',', 1)[1]))

    async def choose(
        has, take
    ):  # the sidebar's dropdown with an option has: take another (its text)
      await c.strict(
          "(s => { const o = [...s.options].find(x => x.textContent.trim() === %s); s.value = o.value; "
          "s.dispatchEvent(new Event('change', {bubbles: true})); })(__deep('select').find(e => "
          "[...e.options].some(x => x.textContent.trim() === %s)))" %
          (json.dumps(take), json.dumps(has)))

    async def rebuilt(before):  # a new movie drawn after a sidebar change
      await c.until(
          f'{movie} && +{movie}.dataset.render > {before} && +({movie}.dataset.draws || 0) > 0',
          600)
      await c.js(
          f"{movie}.querySelector('canvas.rz').scrollIntoView({{block: 'center'}})"
      )
      await asyncio.sleep(0.5)

    R, Z = cell
    out['start'] = await state()
    x, y, m = await page(R, Z)
    # a box 60 px across, 40 px high about the cell: the box shown is that box (fitted, R and Z on one scale)
    await _drag(c, (x - 30, y - 20), (x + 30, y + 20))
    await asyncio.sleep(1)  # the zoomed box's key from the kernel
    out['zoom'] = await state()
    out['zoom_want'] = [R - 30 * m, R + 30 * m, Z - 20 * m, Z + 20 * m, m]
    await canvas('drag')
    # Shift-drag 40 px right and 30 px up: the box moves 40 px left and 30 px down
    x, y, m = await page(R, Z)
    b = out['zoom']['box']
    await _drag(c, (x, y), (x + 40, y - 30), shift=True)
    out['pan'] = await state()
    out['pan_want'] = [
        b[0] - 40 * m, b[1] - 40 * m, b[2] - 30 * m, b[3] - 30 * m, m
    ]
    await canvas('pan')
    # zoomed, a click on the cell still probes it (after the wait for a double-click); Esc lets it go
    x, y, _ = await page(R, Z)
    await _clicks(c, (x, y), 1)
    out['click'] = await state()
    for kind in ('keyDown', 'keyUp'):
      await c.call('Input.dispatchKeyEvent',
                   type=kind,
                   key='Escape',
                   code='Escape',
                   windowsVirtualKeyCode=27)
    await asyncio.sleep(0.5)
    out['escaped'] = await state()
    # another choice in the sidebar (show: value) makes a new movie: it keeps the zoom
    await choose('change since the first frame', 'value')
    await rebuilt(out['escaped']['render'])
    out['kept'] = await state()
    # a double-click on the plane: the sidebar's view again, no probe
    x, y, _ = await page(R, Z)
    await _clicks(c, (x, y), 2)
    out['dblclick'] = await state()
    # zoomed again, the reset button: the sidebar's view again
    x, y, _ = await page(R, Z)
    await _drag(c, (x - 30, y - 20), (x + 30, y + 20))
    out['zoom2'] = await state()
    await c.press(f"{movie}.querySelector('.unzoom')")
    await asyncio.sleep(0.8)
    out['button'] = await state()
    # zoomed again: the kernel has the box (the Static figure tab's note says it, 12-04); then another view chosen in
    # the sidebar: that view, not zoomed, no note; the first view again: its zoom again, the note again
    x, y, _ = await page(R, Z)
    await _drag(c, (x - 30, y - 20), (x + 30, y + 20))
    out['zoom3'] = await state()
    await c.tab('Static figure')
    out['note'] = await c.until(ZOOM_NOTE, 120)
    views = await c.strict(
        "[...__deep('select').find(e => [...e.options].some(x => x.textContent.trim() === 'whole domain'))"
        ".options].map(o => o.textContent.trim())")
    other = next((v for v in views if v != 'whole domain'), None)
    out['other'] = other
    if other:
      before = (await state())['render']
      await choose('whole domain', other)
      await rebuilt(before)
      out['view'] = await state()
      out['view_note'] = await c.until(f'{ZOOM_NOTE} === null', 120)
      await canvas('other_view')
      before = out['view']['render']
      await choose(other, 'whole domain')
      await rebuilt(before)
      out['back'] = await state()
      out['back_note'] = await c.until(ZOOM_NOTE, 120)
  return out


def part_zoom(chrome=None, shots=None):
  """Zooming the poloidal plane (2026-12-02), with the gestures of the tabs' plotly charts, on this data directory's
  newest run (with the drifts in its equations), E x B arrows drawn: the key the kernel gives a box zoomed into
  (movie_widget.drift_key) is each view's own key for its box (one rule, viewer_plots.key_speed). --browser: the page
  driven with real mouse events about one cell's centre: a box dragged on the plane is the box shown (fitted to the
  plot area, R and Z on one scale), the title's reset button out, no cell probed, arrows drawn with the kernel's key
  for that box; Shift-drag pans it by the drag; zoomed, a click on the cell still probes it; a new movie made by
  another choice in the sidebar keeps the zoom; a double-click shows the sidebar's view again, probing nothing; so
  does the reset button. 12-04: the kernel draws the zoom (the Static figure tab's note of the box); another view
  chosen in the sidebar is shown whole, the static figure too; the first view chosen again shows its zoom again.
  Headless: a map drawn in a box is that box, titled zoomed, its arrows' key the box's (key_speed)."""
  import movie_widget as mm
  import viewer_plots as vp
  lab, run = _drift_run()
  check(
      run is not None,
      f'the zoom: a multiblock run with frames here ({lab} / {run and run.name})'
  )
  if run is None:
    return
  launch = {
      'sim': lab,
      'run': run.name,
      'zoom': 'whole domain',
      'mode': 'change',
      'drifts': 'ExB'
  }
  d, built = headless(launch)
  layer = d['drift_layer']
  boxes = {z: b for z, b in vp.zoom_boxes(run).items() if b is not None}
  keys = {z: mm.drift_key(layer, b)['key'] for z, b in boxes.items()}
  check(
      layer is not None and all(v == 'ok' for v in built.values())
      and all(keys[z] == [layer.speed(z),
                          vp.speed_text(layer.speed(z))] for z in boxes)
      and mm.drift_key(None, boxes['whole domain'])['key'] is None,
      f'the key the kernel gives a box zoomed into is each view\'s own for its box: {keys}; none without arrows'
  )
  # the middle cell of the block with the most cells
  b = max(range(run.nb),
          key=lambda k: np.prod(np.array(run.nodes[k].shape[:2]) - 1))
  nd = run.nodes[b]
  i, j = (nd.shape[0] - 1) // 2, (nd.shape[1] - 1) // 2
  cell = [float(v) for v in nd[i:i + 2, j:j + 2].reshape(-1, 2).mean(axis=0)]
  # a map drawn in a box about it (12-04: the exports and the static figure, as the page zooms)
  zb = (cell[0] - 0.1, cell[0] + 0.1, cell[1] - 0.15, cell[1] + 0.15)
  fig = vp.map_figure(run,
                      d['fr'],
                      d['fr0'],
                      d['qty_pick'].value,
                      d['mode_pick'].value,
                      zoom='whole domain',
                      pal=d['pal'],
                      box=zb,
                      drifts=(layer, d['k']))
  ax = next(a for a in fig.axes
            if a.get_title(loc='left').startswith('poloidal plane'))
  said = vp.speed_text(vp.key_speed(layer.shown, zb))
  fig.canvas.draw()
  texts = [t.get_text() for t in figure_texts(fig)]
  check(
      np.allclose(ax.get_xlim() + ax.get_ylim(), zb)
      and ax.get_title(loc='left').endswith(', zoomed') and said in texts,
      f'a map drawn in a box zoomed into: that box ({ax.get_xlim()}, {ax.get_ylim()} for {zb}), titled '
      f'{ax.get_title(loc="left")!r}, its key the box\'s ({said!r})')
  vp.plt.close(fig)
  # the arrows' label and key on maps as shown, for a slide and in the box (12-04: on a half-width slide the label ran
  # past the plane into the colour bar's labels)
  clash = []
  for sz in (None, 'full', 'half'):
    for bx in (None, zb):
      fig = vp.map_figure(run,
                          d['fr'],
                          d['fr0'],
                          d['qty_pick'].value,
                          d['mode_pick'].value,
                          zoom='whole domain',
                          pal=d['pal'],
                          box=bx,
                          slide=sz,
                          title='a movie\'s title · a run · a quantity',
                          drifts=(layer, d['k']))
      clash += text_clashes(fig,
                            f'{sz or "page"}{" in the box" if bx else ""}')[0]
      vp.plt.close(fig)
  check(
      not clash,
      f'maps with drift arrows, as shown, for a slide (full, half) and in the box: no text over another or off the '
      f'figure{clash[:4] or ""}')
  if chrome is None:
    return
  with served(chrome, [w for k, v in launch.items()
                       for w in (f'--{k}', v)]) as (url, dbg):
    check(url is not None, 'the zoom: view.sh serves the page')
    if url is None:
      return
    r = asyncio.run(_drive_zoom(url, dbg, cell, shots))

  def near(
      box,
      want,
      px=1.5):  # the boxes the same to px pixels (want's last: metres per px)
    return box is not None and all(
        abs(a - w) <= px * want[4] for a, w in zip(box, want[:4]))

  s0, z, p = r.get('start') or {}, r.get('zoom') or {}, r.get('pan') or {}
  check(
      s0.get('zoomed') is False and z.get('zoomed') is True
      and z.get('reset') is True and not z.get('probe')
      and near(z.get('box'), r['zoom_want']),
      f'a box dragged on the poloidal plane is the box shown, the reset button out, no probe: {z.get("box")} for '
      f'{r.get("zoom_want", [])[:4]} (from {s0.get("box")})')
  want = mm.drift_key(layer, z['box'])['key'] if z.get('box') else None
  check(
      want is not None and z.get('key') == want[1] and z.get('arrows', 0) > 20,
      f'zoomed, the arrows ({z.get("arrows")}) are drawn with the kernel\'s key for the box: {z.get("key")!r} '
      f'({want and want[1]!r}; the whole domain\'s {s0.get("key")!r})')
  check(
      p.get('zoomed') is True and near(p.get('box'), r['pan_want']),
      f'Shift-drag pans it by the drag: {p.get("box")} for {r.get("pan_want", [])[:4]}'
  )
  check((r.get('click') or {}).get('probe') is True
        and (r.get('escaped') or {}).get('probe') is False,
        'zoomed, a click on a cell still probes it (Esc lets it go)')
  k = r.get('kept') or {}
  check(
      k.get('render', 0) > (r.get('escaped') or {}).get('render', 0)
      and k.get('zoomed') is True and k.get('box') == p.get('box'),
      f'a new movie (another choice of show in the sidebar) keeps the zoom: render {k.get("render")}, {k.get("box")}'
  )
  d, bt = r.get('dblclick') or {}, r.get('button') or {}
  check(
      d.get('zoomed') is False and d.get('reset') is False
      and d.get('box') == s0.get('box') and not d.get('probe'),
      f'a double-click shows the sidebar\'s view again ({d.get("box")}), probing nothing'
  )
  check((r.get('zoom2') or {}).get('zoomed') is True
        and bt.get('zoomed') is False and bt.get('box') == s0.get('box'),
        'the reset button shows the sidebar\'s view again')
  z3 = r.get('zoom3') or {}
  said = ' '.join(f'{v:.4g}'.replace('-', '−')
                  for v in z3['box']) if z3.get('box') else None
  check(
      z3.get('zoomed') is True and r.get('note') == said,
      f'the kernel draws the zoom: the Static figure tab says the box ({r.get("note")!r} for {said!r})'
  )
  v, back = r.get('view') or {}, r.get('back') or {}
  check(
      r.get('other') is not None and v.get('view') == r.get('other')
      and v.get('zoomed') is False and r.get('view_note') is True,
      f'another view chosen in the sidebar ({r.get("other")!r}) is shown whole: {v.get("view")!r}, zoomed '
      f'{v.get("zoomed")}, the static figure too (no note)')
  check(
      back.get('view') == 'whole domain' and back.get('zoomed') is True
      and back.get('box') == z3.get('box') and r.get('back_note') == said,
      f'the first view chosen again: its zoom again ({back.get("box")}), the static figure\'s too '
      f'({r.get("back_note")!r})')


# ------------------------------------------------------------------------------- the box of cells (2026-12-09)
BOX_FIELD = 'cell box'  # the settings' text field of the box (gk_viewer.py)
# all the page's text, shadow roots too (the charts' panel titles)
PAGE_TEXT = (
    "(document.body.innerText + ' ' + __deep('*').filter(e => e.shadowRoot).map(e => "
    "e.shadowRoot.textContent).join(' '))")


def _box_cells(run):
  """(block, i, j) of the block with the most cells, a middle cell of it (i the movie's row), and the cell 3 rows out and
  2 theta cells on: its cell indices (cell_offsets order) and centres (R, Z)."""
  import gkview as gv
  b = max(range(run.nb),
          key=lambda k: np.prod(np.array(run.nodes[k].shape[:2]) - 1))
  nr, nt = (n - 1 for n in run.nodes[b].shape[:2])
  i, j = nr // 2 - 1, nt // 2 - 1
  off, centres = gv.cell_offsets(run)[b], gv.cell_centres(run.nodes[b])
  return b, [(off + ii * nt + jj, [float(v) for v in centres[ii, jj]])
             for ii, jj in ((i, j), (min(i + 3, nr - 1), min(j + 2, nt - 1)))]


async def _plane_px(c, movie, R, Z):
  """The page px of (R, Z) on the movie's poloidal plane (movie: the expression of its element), the plane scrolled
  into view and hit by events there."""
  rz, cv = f'{movie}.__rz', f"{movie}.querySelector('canvas.rz')"
  await c.js(f"{cv}.scrollIntoView({{block: 'center'}})")
  await asyncio.sleep(0.4)
  await c.until(
      f"(p => {{ const r = {cv}.getBoundingClientRect(), d = devicePixelRatio, "
      f"x = r.left + p[0] / d, y = r.top + p[1] / d, h = document.elementFromPoint(x, y); "
      f"return !!h && h.shadowRoot && h.shadowRoot.elementFromPoint(x, y) === {cv}; }})({rz}.px({R}, {Z}))",
      60)
  return await c.strict(
      f"(() => {{ const r = {cv}.getBoundingClientRect(), d = devicePixelRatio, "
      f"p = {rz}.px({R}, {Z}); return [r.left + p[0] / d, r.top + p[1] / d]; }})()"
  )


def _widget_const(name):
  """A number movie_widget's script sets (const NAME = value), as the page has it."""
  src = open(os.path.join(HERE, 'movie_widget.py')).read()
  return float(re.search(rf'\b{name} = ([0-9.]+)', src).group(1))


async def _zoom_onto(c, movie, centre, size):
  """The movie's poloidal plane zoomed with real gestures onto about size (m) across centre (R, Z): the reset button
  first if it is zoomed, then drags about centre, each to that size or, where that is smaller than the movie takes for
  a drag, twice its DRAG_PX across, until one is that size or the zoom stops (its ZOOM_MAX)."""
  rz = f'{movie}.__rz'
  if await c.js(f'{rz}.zoomed()'):
    await c.press(f"{movie}.querySelector('.unzoom')")
    await c.until(f'!{rz}.zoomed()', 20)
  R, Z, least = *centre, 2 * _widget_const('DRAG_PX')
  while True:
    p = await _plane_px(c, movie, R, Z)
    h = await c.strict(
        f'Math.abs({rz}.px({R} + {size / 2}, {Z})[0] - {rz}.px({R}, {Z})[0]) / devicePixelRatio'
    )
    was = await c.strict(f'{rz}.box()')
    await _drag(c, (p[0] - max(h, least), p[1] - max(h, least)),
                (p[0] + max(h, least), p[1] + max(h, least)))
    if h >= least or await c.strict(f'{rz}.box()') == was:
      return


async def _drive_box(url, dbg, cells, want, shots):
  """The page's box gestures with real mouse events on the poloidal plane, zoomed about two cells (cells: [(index,
  (R, Z))] of each): an Alt-drag from one to the other, an Alt-click on the first (its psi line), Alt-Shift (its theta
  line), a box typed in the sidebar, Esc. want: each one's [the box as typed, its cells, its panels' first words].
  After each: the box the page's address names, the cells shaded, the probe, the zoom, the Probe tab's panel titles."""
  movie = "__deep('.gkv-movie')[0]"
  rz = f'{movie}.__rz'
  out = {}
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until(
        f'{movie} && {movie}.__rz && +({movie}.dataset.draws || 0) > 0', 600)

    page = lambda R, Z: _plane_px(c, movie, R, Z)  # noqa: E731

    async def state(
        name, box, n,
        panels):  # once the page's address names box and n cells are shaded
      at = "(new URLSearchParams(location.search).get('box') || '')"
      ok = await c.until(
          f"{at} === {json.dumps(box)} && +({movie}.dataset.boxCells || 0) === {n}",
          180)
      st = await c.strict(
          f"({{ box: {at}, cells: +({movie}.dataset.boxCells || 0), zoom: {rz}.box(), "
          f"probe: {movie}.querySelector('.gkv-cmd').classList.contains('on') }})"
      )
      st['ok'] = bool(ok)
      if shots:
        png = await c.js(f"{movie}.querySelector('canvas.rz').toDataURL()")
        with open(os.path.join(shots, f'box_{name}.png'), 'wb') as f:
          f.write(base64.b64decode(png.split(',', 1)[1]))
      # the Probe tab's panel titles once they are this box's
      titles = (
          f"[...new Set({PAGE_TEXT}.match(/along [ψθ]: (each row, the mean of its \\d+ θ cells|each θ cell, "
          f"the mean of its \\d+ rows|its cells)/g) || [])]")
      fit = ' && '.join(
          [f'(t => t.length === {len(panels)}'] +
          [f't.some(x => x.startsWith({json.dumps(p)}))' for p in panels]) + ')'
      st['titles'] = await c.until(f'(t => ({fit})(t) ? t : null)({titles})',
                                   120) if panels else []
      return st

    (_, a), (_, b) = cells
    # zoomed about the two cells (a box 40 px bigger than theirs every way) so each is many px across
    pa, pb = await page(*a), await page(*b)
    await _drag(c, (min(pa[0], pb[0]) - 40, min(pa[1], pb[1]) - 40),
                (max(pa[0], pb[0]) + 40, max(pa[1], pb[1]) + 40))
    out['zoom'] = await c.strict(f'{rz}.box()')
    pa, pb = await page(*a), await page(*b)
    await _drag(c, pa, pb, alt=True)
    out['drag'] = await state('drag', *want['drag'])
    await _clicks(c, await page(*a), 1, mod=1)
    out['psi'] = await state('psi', *want['psi'])
    await _clicks(c, await page(*a), 1, mod=1 | 8)
    out['theta'] = await state('theta', *want['theta'])
    out['typed_ok'] = await c.type_into(BOX_FIELD, want['drag'][0])
    out['typed'] = await state('typed', *want['drag'])
    await page(*a)
    await c.js(f'{movie}.focus()'
               )  # Esc is the movie's key (the sidebar's field had the focus)
    for kind in ('keyDown', 'keyUp'):
      await c.call('Input.dispatchKeyEvent',
                   type=kind,
                   key='Escape',
                   code='Escape',
                   windowsVirtualKeyCode=27)
    out['esc'] = await state('esc', '', 0, [])
  return out


def part_box(chrome=None, shots=None):
  """The box of cells (2026-12-09): a launch key (b,i,j to b,i,j; b,:,j its psi line; b,i,: its theta line) opens
  the Probe tab with postgkyl's profiles across it (gk_box_profiles), one panel for a line one cell wide, two for a
  box, none for one cell; the view keeps it; one that does not fit falls back to none with a note. The profiles are
  the movie's numbers: a line's are its cells' values, a box's each row's (each theta cell's) volume mean of them
  (gkview.cell_volumes), to rtol 1e-12; their edge values are drawn beside them (live traces box|psi|edges,
  box|theta|edges), each pair averaging to its average (n_e is p = 1, so a cell's average is the mean of its two
  opposite face means). The movie draws the box's cells (box_cells). --browser: an Alt-drag on the
  poloidal plane from one cell to another picks the box between them, an Alt-click a cell's psi line, Alt-Shift-click
  its theta line, a box typed in the sidebar is that box, Esc no box: each the box the page's address names, its
  cells shaded, no cell probed, the zoom kept, the Probe tab's panels for it."""
  import gkview as gv
  import viewer_plots as vp
  lab, run = _drift_run()
  check(
      run is not None,
      f'the box: a multiblock run with frames here ({lab} / {run and run.name})'
  )
  if run is None:
    return
  b, cells = _box_cells(run)
  (ca, _), (cb, _) = cells
  picks = {
      'drag': vp.page_box(run, {
          'a': ca,
          'b': cb
      }),
      'psi': vp.page_box(run, {
          'a': ca,
          'line': 'psi'
      }),
      'theta': vp.page_box(run, {
          'a': ca,
          'line': 'theta'
      }),
      'one': vp.page_box(run, {'a': ca})
  }
  launch = {
      'sim': lab,
      'run': run.name,
      'frames': '-3:',
      'qty': 'n_elc',
      'tab': 'Probe',
      'mode': 'value'
  }
  vol, got = gv.cell_volumes(run), {}
  for name, pick in picks.items():
    text = gv.box_pick_text(pick)
    t = time.time()
    d, built = headless(dict(launch, box=text))
    (bt, *_), bad = d['box_tr'][0] or (None, ), [
        n for n, v in built.items() if v != 'ok'
    ]
    if bt is None:
      check(False,
            f'the box {text!r}: postgkyl gives no profiles: {d["box_tr"][1]}')
      continue
    got[name] = bt
    try:
      fig = vp.box_figure(d['run'], [bt], d['k'], pal=d['pal'])
      panels = [
          a.text for a in fig.layout.annotations if a.text.startswith('along')
      ]
      lives = {(t.meta or {}).get('live') for t in fig.data}
    except ValueError:
      panels, lives = [], set()
    edges = ({
        f'{gv.box_tag(0)}|{p}|edges'
        for p, n in zip(('psi', 'theta'), bt.shape) if n > 1
    } <= lives and np.allclose(bt.psi_edges.mean(-1), bt.along_psi, rtol=1e-10)
             and np.allclose(
                 bt.theta_edges.mean(-1), bt.along_theta, rtol=1e-10))
    # the movie's own numbers at the box's cells, (rows, theta cells), at its last frame
    fr = gv.frame(run, int(bt.frames[-1]))
    own = np.concatenate(
        [np.asarray(fr[bb]['n_elc']).ravel() for bb in range(run.nb)])
    cell, v = (np.asarray(x)[list(bt.cells)].reshape(bt.shape)
               for x in (own, vol))
    same = (np.allclose(
        bt.along_psi[-1], (v * cell).sum(1) / v.sum(1), rtol=1e-12, atol=0)
            and np.allclose(bt.along_theta[-1], (v * cell).sum(0) / v.sum(0),
                            rtol=1e-12,
                            atol=0))
    check(
        not bad and d['view']['box'] == text and not d['boot']['notes']
        and list(d['movie'].widget.box_cells) == [list(bt.cells)]
        and len(panels) == (bt.shape[0] > 1) + (bt.shape[1] > 1) and same
        and edges,
        f'launch box {text!r} ({name}): {bt.shape[0]} rows x {bt.shape[1]} theta cells, every tab builds{bad or ""}, '
        f'the view keeps it, the movie draws its {len(bt.cells)} cells, panels {panels}; the profiles are the '
        f'movie\'s volume means of n_e over its cells (rtol 1e-12), drawn with their edge values, each pair '
        f'averaging to its average ({time.time() - t:.1f} s)')
  if 'psi' in got and 'theta' in got:
    nr, nt = (n - 1 for n in run.nodes[b].shape[:2])
    check(
        got['psi'].shape[1] == 1 and got['theta'].shape[0] == 1
        and got['psi'].shape[0] > nr and got['theta'].shape[1] >= nt,
        f'a line runs across the blocks: block {b}\'s psi line {got["psi"].shape[0]} rows (the block\'s {nr}), its '
        f'theta line {got["theta"].shape[1]} theta cells (the block\'s {nt})')
  d, _ = headless(dict(launch, box=f'{run.nb},0,0'))
  check(
      d['box_tr'] == ((), ()) and d['view']['box'] == ''
      and any('no box' in n
              for n in d['boot']['notes']) and not d['movie'].widget.box_cells,
      f'a box that does not fit ({run.nb},0,0) falls back to none, with a note: {d["boot"]["notes"]}'
  )
  if chrome is None:
    return

  def wanted(name, panels):
    bt = got.get(name)
    return [gv.box_pick_text(picks[name]), len(bt.cells) if bt else -1, panels]

  want = {
      'drag': wanted('drag', ['along ψ', 'along θ']),
      'psi': wanted('psi', ['along ψ']),
      'theta': wanted('theta', ['along θ'])
  }
  with served(chrome, [w for k, v in launch.items()
                       for w in (f'--{k}', v)]) as (url, dbg):
    check(url is not None, 'the box: view.sh serves the page')
    if url is None:
      return
    r = asyncio.run(_drive_box(url, dbg, cells, want, shots))
  z = r.get('zoom')

  def said(name, n):
    s = r.get(name) or {}
    return (s.get('ok') and s.get('box') == want[n][0]
            and s.get('cells') == want[n][1] and not s.get('probe')
            and s.get('zoom') == z and s.get('titles') is not None)

  ti = {n: (r.get(n) or {}).get('titles') for n in ('drag', 'psi', 'theta')}
  check(
      said('drag', 'drag'),
      f'an Alt-drag from cell {ca} to {cb} is the box {want["drag"][0]!r}: {want["drag"][1]} cells shaded, none '
      f'probed, the zoom kept; the Probe tab\'s panels {ti["drag"]} ({r.get("drag")})'
  )
  check(
      said('psi', 'psi'),
      f'an Alt-click on cell {ca} is its psi line {want["psi"][0]!r} ({want["psi"][1]} cells), one panel '
      f'{ti["psi"]} ({r.get("psi")})')
  check(
      said('theta', 'theta'),
      f'Alt-Shift-click: its theta line {want["theta"][0]!r} ({want["theta"][1]} cells), one panel '
      f'{ti["theta"]} ({r.get("theta")})')
  e = r.get('esc') or {}
  check(
      r.get('typed_ok') and said('typed', 'drag') and e.get('ok')
      and e.get('box') == '' and e.get('cells') == 0,
      f'a box typed in the sidebar is that box ({r.get("typed")}); Esc: no box, no cells shaded ({e})'
  )


async def _drive_compare(url, dbg, spots, want, shots):
  """Picks compared on the poloidal plane with real mouse events at two cells (spots: [((R, Z) of its centre, its
  width across psi (m))], the plane zoomed onto each before it is clicked, 4 widths across): a click on the first, a
  Ctrl-click on the second, a Ctrl-click on the first again, a click on the first; an Alt-click on the first (its psi
  line), a Ctrl+Alt+Shift-click on the second (its theta line, a box more); Esc. want: what the page's address names
  after each (probe, box) and the boxes' cells shaded."""
  movie = "__deep('.gkv-movie')[0]"
  out = {}
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until(
        f'{movie} && {movie}.__rz && +({movie}.dataset.draws || 0) > 0', 600)

    page = lambda R, Z: _plane_px(c, movie, R, Z)  # noqa: E731

    async def state(name, probe, box, n):
      """Once the address names probe and box, and n cells are shaded."""
      at = lambda k: f"(new URLSearchParams(location.search).get('{k}') || '')"  # noqa: E731
      ok = await c.until(
          f"{at('probe')} === {json.dumps(probe)} && {at('box')} === {json.dumps(box)} && "
          f"+({movie}.dataset.boxCells || 0) === {n}", 180)
      st = await c.strict(
          f"({{ probe: {at('probe')}, box: {at('box')}, cells: +({movie}.dataset.boxCells || 0) }})"
      )
      st['ok'] = bool(ok)
      if shots:
        png = await c.js(f"{movie}.querySelector('canvas.rz').toDataURL()")
        with open(os.path.join(shots, f'compare_{name}.png'), 'wb') as f:
          f.write(base64.b64decode(png.split(',', 1)[1]))
      return st

    a, b = spots
    # CDP's modifiers: Alt 1, Ctrl 2, Shift 8 (zoomed, a click probes once the wait for a double-click is over)
    steps = (('one', a, 0), ('add', b, 2), ('takeaway', a, 2), ('alone', a, 0),
             ('box', a, 1), ('boxadd', b, 1 | 2 | 8))
    for name, (at, width), mod in steps:
      await _zoom_onto(c, movie, at, 4 * width)
      await _clicks(c, await page(*at), 1, mod=mod)
      out[name] = await state(name, *want[name])
    await page(*a[0])
    await c.js(f'{movie}.focus()')
    for kind in ('keyDown', 'keyUp'):
      await c.call('Input.dispatchKeyEvent',
                   type=kind,
                   key='Escape',
                   code='Escape',
                   windowsVirtualKeyCode=27)
    out['esc'] = await state('esc', '', '', 0)
  return out


def part_outliers(shots=None):
  """Cells and points that spoil a scale (2026-12-10): no usable value (n <= 0, or a temperature that is not positive);
  a region's temperature is its particles' mean, its density the volume's; a measured point whose error bar is longer
  than the curves' span does not stretch the axis and is marked at its end; the movie names its hatched cells; the
  static figure hatches them; every driver option has a meaning where the driver's source is in the study."""
  import plotly.graph_objects as go
  import gkview as gv
  import viewer_plots as vp
  v = np.array([np.nan, -3., 0., 5.])
  got = {
      q: gv.unusable(q, v).tolist()
      for q in ('T_elc', 'n_elc', 'phi', 'upar_ion')
  }
  check(
      got['T_elc'] == [True, True, True, False]
      and all(got[q] == [True, False, False, False]
              for q in ('n_elc', 'phi', 'upar_ion')),
      f'no usable value: {got} for {v.tolist()}')
  saved = gv.region_cells, gv.cell_volumes
  gv.region_cells, gv.cell_volumes = (lambda run, c: np.arange(3),
                                      lambda run: np.array([1., 1., 2.]))
  try:
    summ = {
        'fld|T_elc': np.array([[100., 1e9, np.nan]]),
        'fld|n_elc': np.array([[1., 1e-9, -1.]])
    }
    t, n = (gv.region_mean(None, summ, q, 'PF')[0] for q in ('T_elc', 'n_elc'))
  finally:
    gv.region_cells, gv.cell_volumes = saved
  check(
      abs(t - 101) < 1e-5 and abs(n + 0.25) < 1e-8,
      f'region means with a nearly empty cell at 1e9 eV and one at n < 0: T {t:.6g}, n {n:.6g}'
  )
  near, vague, sure = (300., 20.), (700., 400.), (float('nan'), 1.)
  span = vp._measured_span(0., 250., [near, vague, sure])
  fig = go.Figure(
      go.Scatter(x=[0, 1],
                 y=[near[0], vague[0]],
                 mode='markers',
                 name='CHERS',
                 marker_color='red',
                 meta={'curve': ['experiment', 'ions']}))
  fig.update_layout(yaxis_range=list(span))
  vp.mark_off_scale(fig, 'yaxis')
  notes = [(a.x, a.text, a.hovertext) for a in fig.layout.annotations]
  check(
      span == (0., 300.) and len(notes) == 1 and notes[0][:2] == (1, '▲')
      and '700' in notes[0][2],
      f'measured points {near} and {vague} (value, bar) beside curves from 0 to 250: the axis {span}, marked {notes}'
  )
  import run_options as ro
  found = None  # the newest run with such cells, else the last looked at
  for lab, d, *_ in gv.SIMS:
    name = gv.newest_run(gv.runs_root(d))[0]
    run = name and gv.open_run(os.path.join(gv.runs_root(d), name), lab)
    if not run or not run.frames() or run.single:
      continue
    fr = run.frames()[-1]
    qty = f'T_{run.species[0]}'
    bad = sum(
        int((gv.unusable(qty, f[qty])
             | np.any([f[f'n_{s}'] <= 0 for s in run.species], 0)).sum())
        for f in gv.frame(run, fr).values())
    found = lab, run, fr, qty, bad
    if bad:
      break
  check(bool(found), 'hatching: a multiblock run with frames here')
  if not found:
    return
  lab, run, fr, qty, bad = found
  fig = vp.map_figure(run,
                      gv.frame(run, fr),
                      gv.frame(run,
                               run.frames()[0]),
                      qty,
                      pal=vp.LOOKS['light'])
  hatched = [
      c for ax in fig.axes for c in ax.collections
      if c.get_hatch() and len(c.get_paths())
  ]
  check(
      bool(hatched) == bool(bad),
      f'{lab} frame {fr}: {bad} cells with no usable {qty}; {len(hatched)} hatched groups of cells on its map'
  )
  if shots:
    fig.savefig(os.path.join(shots, 'outliers_map.png'), dpi=100)
  view = ro.options_view(run)
  bare = [r['key'] for r in view['rows'] if not r['what']]
  check(
      bool(view['sources']),
      f"{lab}: the driver's source {view['sources'][:1]} is found; {len(view['rows'])} options, {len(bare)} with no "
      'meaning given')


def part_compare(chrome=None, shots=None):
  """Probe cells and boxes of cells compared (2026-12-09): launch keys with ';' between them give the cells and boxes
  in order, each once (viewer_plots.MAX_PICKS at most, with a note past it); the view keeps them, the movie draws them
  (probes; box_cells, one list per box), every tab builds; the probe chart names each cell (A, B, ...) in its colour
  (pick_colour), the ions dashed; the box chart each box, whose profiles follow the movie under its own key (box_tag);
  page_boxes replaces, adds, takes away and clears. --browser: on the poloidal plane, a click probes a cell alone, a
  Ctrl-click adds one, a Ctrl-click on a probed one takes it away; an Alt-click is a box alone, Ctrl+Alt a box more;
  Esc none of either: each what the page's address names, the boxes' cells shaded."""
  import gkview as gv
  import viewer_plots as vp
  lab, run = _drift_run()
  check(run is not None,
        f'picks compared: a multiblock run with frames here ({lab})')
  if run is None:
    return
  b, cells = _box_cells(run)
  (ca, _), (cb, _) = cells
  ta, tb = (vp.probe_cells_text(run, [c]) for c in (ca, cb))
  A = vp.page_box(run, {'a': ca, 'line': 'psi'})
  B = vp.page_box(run, {'a': cb, 'line': 'theta'})
  xa, xb = gv.box_pick_text(A), gv.box_pick_text(B)
  launch = {
      'sim': lab,
      'run': run.name,
      'frames': '-3:',
      'qty': 'n_elc',
      'tab': 'Probe',
      'mode': 'value'
  }
  texts = {}
  t = time.time()
  d, built = headless(
      dict(launch, probe=f'{ta}; {tb}; {ta}', box=f'{xa}; {xb}; {xa}'), texts)
  trs, errs = d['box_tr']
  bad = [n for n, v in built.items() if v != 'ok']
  pal = d['pal']
  pf = vp.probe_figure(run, d['summ'], d['get_probe'](), d['t_now'], pal=pal)
  cell_names = {
      tr.name: tr.line.color
      for tr in pf.data if tr.showlegend and tr.legendgroup != 'key'
  }
  ions = {
      tr.line.dash
      for tr in pf.data if tr.meta and 'ions' in (tr.meta.get('curve') or ())
      and tr.legendgroup != 'key' and 'mean' not in str(tr.name)
  }
  bf = vp.box_figure(run, trs, d['k'], pal=pal)
  box_names = {
      tr.name: tr.marker.color
      for tr in bf.data if tr.mode == 'markers' and tr.showlegend
  }
  lives = {(tr.meta or {}).get('live') for tr in bf.data} - {None}
  keys = set().union(*(bt.on(d['summ']['frames'], gv.box_tag(n)).keys()
                       for n, bt in enumerate(trs)))
  want_lives = {
      f'{gv.box_tag(n)}|{p}{e}'
      for n, p in ((0, 'psi'), (1, 'theta'))
      for e in ('', '|edges')
  }
  c0, c1 = vp.pick_colour(pal, 0), vp.pick_colour(pal, 1)
  check(
      not bad and not errs and d['get_probe']() == (ca, cb)
      and d['get_box']() == (A, B) and d['view']['probe'] == f'{ta}; {tb}'
      and d['view']['box'] == f'{xa}; {xb}' and not d['boot']['notes']
      and list(d['movie'].widget.probes) == [ca, cb]
      and [list(x) for x in d['movie'].widget.box_cells
           ] == [list(bt.cells) for bt in trs]
      and all(w in texts.get('Probe', '')
              for w in ('Cell A', 'Cell B', 'Box A', 'Box B')),
      f'launch probe {ta!r}; {tb!r}; {ta!r} and box {xa!r}; {xb!r}; {xa!r}: each once, in order; the view keeps '
      f'them, the movie draws them ({len(trs)} boxes, {[len(bt.cells) for bt in trs]} cells), every tab '
      f'builds{bad or ""}, the Probe tab names cells A, B and boxes A, B ({time.time() - t:.1f} s)'
  )
  check(
      cell_names == {
          f'A ({ta})': c0,
          f'B ({tb})': c1
      } and ions == {'dash'} and box_names == {
          f'A: {xa}': c0,
          f'B: {xb}': c1
      } and want_lives <= lives <= keys,
      f'the probe chart names each cell in its colour ({cell_names}), the ions dashed ({ions}); the box chart each '
      f'box ({box_names}), whose profiles follow the movie under its own keys ({sorted(lives)})'
  )
  # page_boxes: a gesture's box replaces the boxes; with add, joins them, or leaves them if it is one; the
  # background with add leaves them; Esc clears them; past MAX_PICKS the earliest goes
  nt = run.nodes[b].shape[1] - 1
  off = gv.cell_offsets(run)[b]
  lines = [
      gv.BoxPick((b, 0, j), line='psi')
      for j in range(min(nt, vp.MAX_PICKS + 1))
  ]
  pb = lambda boxes, g: vp.page_boxes(run, boxes, g)  # noqa: E731
  steps = {
      'replace':
      pb((A, B), {
          'a': ca,
          'line': 'psi'
      }) == (A, ),
      'add':
      pb((A, ), {
          'a': cb,
          'line': 'theta',
          'add': True
      }) == (A, B),
      'take away':
      pb((A, B), {
          'a': ca,
          'line': 'psi',
          'add': True
      }) == (B, ),
      'background, add':
      pb((A, B), {'add': True}) == (A, B),
      'Esc':
      pb((A, B), {}) == (),
      'past the most':
      len(lines) <= vp.MAX_PICKS or pb(tuple(lines[:vp.MAX_PICKS]), {
          'a': off + vp.MAX_PICKS,
          'line': 'psi',
          'add': True
      }) == tuple(lines[1:])
  }
  many = '; '.join(
      vp.probe_cells_text(run, [off + j])
      for j in range(min(nt, vp.MAX_PICKS + 1)))
  dm, _ = headless(dict(launch, probe=many))
  capped = len(dm['get_probe']()) == min(
      nt, vp.MAX_PICKS) and (nt <= vp.MAX_PICKS
                             or any('kept' in n for n in dm['boot']['notes']))
  check(
      all(steps.values()) and capped,
      f'the movie\'s box gestures: {[k for k, v in steps.items() if v]} as wanted ({[k for k, v in steps.items() if not v] or "none"} '
      f'not); {min(nt, vp.MAX_PICKS + 1)} probe cells launched: {len(dm["get_probe"]())} kept, with a note '
      f'({dm["boot"]["notes"]})')
  if chrome is None:
    return
  na, nb = (len(bt.cells) for bt in trs)
  nd, spots = run.nodes[b], []
  for cell, centre in cells:  # each cell's width across psi: between its two psi faces' middles
    i, j = divmod(cell - off, nt)
    faces = [0.5 * (nd[ii, j] + nd[ii, j + 1]) for ii in (i, i + 1)]
    spots.append((centre, float(np.hypot(*(faces[1] - faces[0])))))
  want = {
      'one': (ta, '', 0),
      'add': (f'{ta}; {tb}', '', 0),
      'takeaway': (tb, '', 0),
      'alone': (ta, '', 0),
      'box': (ta, xa, na),
      'boxadd': (ta, f'{xa}; {xb}', na + nb)
  }
  with served(chrome, [w for k, v in launch.items()
                       for w in (f'--{k}', v)]) as (url, dbg):
    check(url is not None, 'picks compared: view.sh serves the page')
    if url is None:
      return
    r = asyncio.run(_drive_compare(url, dbg, spots, want, shots))
  said = {
      n: (r.get(n) or {}).get('ok')
      for n in ('one', 'add', 'takeaway', 'alone', 'box', 'boxadd', 'esc')
  }
  check(
      all(said.values()),
      f'on the poloidal plane: a click probes a cell, a Ctrl-click adds one, again takes it away, a click: that '
      f'one alone; an Alt-click a box, Ctrl+Alt+Shift a box more ({na} + {nb} cells shaded); Esc: none '
      f'({ {n: r.get(n) for n in said} })')


# ------------------------------------------------------------- the charts' zoom and their texts on the page (12-04)
# window.__textAudit(gd, tag): a plotly chart's texts (axis titles, tick labels, annotations, legend entries, titles)
# over one another, running into a plot they do not belong to, off the figure, or under the modebar or a pick box;
# window.__auditFigure(f, tag): a figure ({data, layout}) drawn off screen at its size and so audited
TEXT_AUDIT = r"""// Text audit of a plotly chart drawn in div gd: every text's box (axis titles, tick labels, annotations, legend
// entries, the title) against every other one and against every plot area; and inside the figure. Returns problems.
window.__textAudit = (gd, tag) => {
  const out = [], R = gd.getBoundingClientRect();
  const kind = t => {
    for (let n = t; n && n !== gd; n = n.parentNode) {
      const c = (n.getAttribute && n.getAttribute('class')) || '';
      if (/\bx\d*tick\b/.test(c)) return 'xtick'; if (/\by\d*tick\b/.test(c)) return 'ytick';
      if (/\b[xy]\d*title\b/.test(c) || /\bg-[xy]title\b/.test(c)) return 'axtitle';
      if (c.split(/\s+/).includes('annotation')) {   // on the paper (a subplot title): outside the plots; else in its own plot
        const a = ((gd._fullLayout || {}).annotations || [])[+n.getAttribute('data-index')] || {};
        return a.xref === 'paper' && a.yref === 'paper' ? 'title' : 'ann';
      }
      if (/\blegend\b/.test(c)) return 'legend';
      if (/\bgtitle\b/.test(c)) return 'title';
    }
    return 'other';
  };
  const texts = [...gd.querySelectorAll('svg text')].filter(t => {
    if (!(t.textContent || '').trim()) return false;
    const s = getComputedStyle(t); if (s.display === 'none' || s.visibility === 'hidden' || +s.opacity === 0) return false;
    for (let n = t; n && n !== gd; n = n.parentNode) if (n.style && (n.style.display === 'none' || n.style.opacity === '0')) return false;
    const b = t.getBoundingClientRect(); return b.width > 0 && b.height > 0;
  }).map(t => {
    const b = t.getBoundingClientRect(), k = kind(t);
    // a data annotation (end label, in-plot note): its own plot is home
    return { t, k, txt: t.textContent.trim().slice(0, 40), x0: b.left, x1: b.right, y0: b.top, y1: b.bottom };
  });
  const plots = [...gd.querySelectorAll('.nsewdrag')].map(d => { const b = d.getBoundingClientRect();
    return { id: d.getAttribute('data-subplot'), x0: b.left, x1: b.right, y0: b.top, y1: b.bottom }; });
  const inter = (a, b) => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0)) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0));
  const pad = 0.5;   // sub-pixel touching is not overlap
  const shrink = a => ({ x0: a.x0 + pad, x1: a.x1 - pad, y0: a.y0 + pad, y1: a.y1 - pad });
  for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++) {
    const a = texts[i], b = texts[j];
    if (inter(shrink(a), shrink(b)) > 1) out.push(`${tag}: "${a.txt}" (${a.k}) overlaps "${b.txt}" (${b.k})`);
  }
  for (const a of texts) {
    if (a.k === 'ann' || a.k === 'other') {   // a data annotation inside a plot: fine; a paper one (titles): outside
      const home = plots.filter(p => inter(shrink(a), p) > 1);
      const ref = a.t.closest && a.t.closest('.annotation');
      if (home.length > 1) out.push(`${tag}: "${a.txt}" (annotation) runs over ${home.length} plots`);
      continue;
    }
    for (const p of plots) if (inter(shrink(a), p) > 2) out.push(`${tag}: "${a.txt}" (${a.k}) runs into plot ${p.id}`);
  }
  // on the page: the modebar (shown on hover) and the panels' pick boxes cover no text
  const live = gd.closest && gd.closest('.gkv-live');
  const covers = [...gd.querySelectorAll('.modebar')].map(m => ['the modebar', m])
    .concat(live ? [...live.querySelectorAll('.gkv-pick')].map(m => ['a pick box', m]) : []);
  for (const [what, m] of covers) {
    const b = m.getBoundingClientRect(); if (!b.width) continue;
    const box = { x0: b.left, x1: b.right, y0: b.top, y1: b.bottom };
    for (const a of texts) if (inter(shrink(a), box) > 1) out.push(`${tag}: "${a.txt}" (${a.k}) under ${what}`);
  }
  for (const a of texts) if (a.x0 < R.left - 1 || a.x1 > R.right + 1 || a.y0 < R.top - 1 || a.y1 > R.bottom + 1)
    out.push(`${tag}: "${a.txt}" (${a.k}) runs off the figure`);
  return out;
};
// a figure ({data, layout}) drawn off screen at its size, audited, removed
window.__auditFigure = async (f, tag) => {
  const d = document.createElement('div');
  d.style.cssText = `position: absolute; left: -20000px; top: 0; width: ${f.layout.width}px; height: ${f.layout.height}px`;
  document.body.appendChild(d);
  try { await Plotly.newPlot(d, f.data, f.layout, { staticPlot: true }); return __textAudit(d, tag); }
  finally { Plotly.purge(d); d.remove(); }
};
'ok';"""
TEXT_TABS = ('Midplane profiles', 'Targets', 'Time traces', 'Probe',
             'Balance & power', 'Diffusivity')
CHART_EL = "__deep('.gkv-live').filter(e => e.dataset.chart === %s).slice(-1)[0]"
# the sidebar's dropdown that has option `has`: option `take` chosen
CHOOSE_OPTION = (
    "((has, take) => { const s = __deep('select').find(e => [...e.options].some(x => x.textContent.trim() === has)); "
    "const o = [...s.options].find(x => x.textContent.trim() === take); s.value = o.value; "
    "s.dispatchEvent(new Event('change', {bubbles: true})); return true; })")


async def _tab(c, tab):
  """The tab named tab opened with real clicks, its charts drawn."""
  await c.tab(tab)
  await asyncio.sleep(6)


async def _drive_charts(url, dbg):
  """The midplane profiles' chart zoomed by a dragged box (real mouse events), the downloads then, the chart rebuilt
  by sidebar choices (show; the profiles' x axis and back), a double-click; then every tab's charts audited for their
  texts (TEXT_AUDIT) on the page at two window widths, and (the first) their downloads: the whole chart for a slide,
  full and half width, each panel for a half-width slide, and ticked sets of panels as shown and for a slide."""
  out = {}
  el = CHART_EL % json.dumps('midplane_profiles')
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    await c.until(
        "__deep('.gkv-movie')[0] && +(__deep('.gkv-movie')[0].dataset.draws || 0) > 0",
        600)
    await c.js(TEXT_AUDIT)
    await _tab(c, 'Midplane profiles')
    if not await c.until(f"{el} && {el}.dataset.zoomed !== undefined", 300):
      return dict(out, error='no midplane profiles chart on the page')

    async def zoomed():
      return json.loads(await c.strict(f"{el}.dataset.zoomed || '{{}}'"))

    async def rebuilt(n, has, take):
      # a choice on the page: the chart drawn again, its zoom restored
      await c.strict(f"{CHOOSE_OPTION}({json.dumps(has)}, {json.dumps(take)})")
      await c.until(
          f"(e => {{ if (e) e.scrollIntoView({{block: 'center'}}); return !!e && +e.dataset.render > {n} && "
          f"e.dataset.zoomed !== undefined; }})({el})", 300)
      await asyncio.sleep(1.5)
      return int(await c.strict(f"+{el}.dataset.render")), await zoomed()

    async def middle(sub,
                     f0=0.3,
                     f1=0.6):  # page px at fractions of a subplot's plot area
      await c.js(f"{el}.scrollIntoView({{block: 'center'}})")
      await asyncio.sleep(0.6)
      r = await c.strict(
          f"(d => [d.x, d.y, d.width, d.height])({el}.querySelector('.nsewdrag[data-subplot=\"{sub}\"]')"
          ".getBoundingClientRect())")
      return (r[0] + f0 * r[2], r[1] + f0 * r[3]), (r[0] + f1 * r[2],
                                                    r[1] + f1 * r[3])

    p0, p1 = await middle('x3y3')
    await _drag(c, p0, p1)
    await asyncio.sleep(1)
    out['zoomed'] = await zoomed()
    key = await c.strict(
        "Object.keys(window.__gkvSlides).filter(k => k.includes('midplane_profiles')).slice(-1)[0]"
    )
    k = json.dumps(key)
    out['full'] = await c.strict(
        f"(async () => (await window.__gkvSlides[{k}]('full', true)).layout.xaxis3.range)()"
    )
    await c.strict(f"window.__gkvPicks[{k}].set(['x3'])")
    out['picked'] = await c.strict(
        f"(async () => (await window.__gkvPicks[{k}].figure('half')).layout.xaxis.range)()"
    )
    await c.strict(f"window.__gkvPicks[{k}].set([])")
    n = int(await c.strict(f"+{el}.dataset.render"))
    n, out['show'] = await rebuilt(n, 'change since the first frame', 'value')
    n, out['x_R'] = await rebuilt(n, 'distance from the separatrix', 'R')
    n, out['x_back'] = await rebuilt(n, 'R', 'distance from the separatrix')
    p0, _ = await middle('x3y3', 0.5)
    await _clicks(c, p0, 2)
    await asyncio.sleep(1)
    out['reset'] = await zoomed()
    n, out['after'] = await rebuilt(n, 'value', 'change since the first frame')
    # the texts
    problems, seen, out['charts'] = [], set(), []
    for width in (1680, 1280):
      await c.call('Emulation.setDeviceMetricsOverride',
                   width=width,
                   height=1000,
                   deviceScaleFactor=1,
                   mobile=False)
      await asyncio.sleep(2)
      for tab in TEXT_TABS:
        await _tab(c, tab)
        names = await c.js(
            "__deep('.gkv-live').filter(e => e.querySelector('.js-plotly-plot')).map(e => e.dataset.chart)"
        ) or []
        for name in names:
          if (name, width) in seen:
            continue
          seen.add((name, width))
          out['charts'].append(f'{name} at {width}')
          ce = CHART_EL % json.dumps(name)
          await c.js(f"{ce}.scrollIntoView({{block: 'center'}})")
          await asyncio.sleep(0.8)
          problems += await c.js(
              f"__textAudit({ce}.querySelector('.js-plotly-plot'), {json.dumps(f'{name} at {width} px')})"
          ) or []
          if width != 1680:
            continue
          key = json.dumps(await c.strict(
              f"Object.keys(window.__gkvSlides).filter(k => k.includes({json.dumps(name)})).slice(-1)[0]"
          ))
          panels = await c.js(
              f"[...{ce}.querySelectorAll('.gkv-pick input')].map(i => i.dataset.ref)"
          ) or []
          for size, x in [('full', None),
                          ('half', None)] + [('half', x) for x in panels]:
            tag = json.dumps(f'{name} slide {size} {x or ""}')
            problems += await c.js(
                f"(async () => __auditFigure(await window.__gkvSlides[{key}]({json.dumps(size)}, true, "
                f"{json.dumps(x)}), {tag}))()") or []
          sets = [list(p) for p in itertools.combinations(panels, 2)
                  ][:6] + ([panels[:3]] if len(panels) > 3 else [])
          for sel in sets:
            await c.js(f"window.__gkvPicks[{key}].set({json.dumps(sel)})")
            for size in ('page', 'full', 'half'):
              tag = json.dumps(f'{name} ticked {sel} {size}')
              problems += await c.js(
                  f"(async () => {{ const f = await window.__gkvPicks[{key}].figure({json.dumps(size)}); "
                  f"f.layout.width = f.layout.width || 1000; return __auditFigure(f, {tag}); }})()"
              ) or []
          await c.js(f"window.__gkvPicks[{key}].set([])")
    out['texts'] = problems
  return out


def part_charts(chrome, shots=None):
  """The tabs' charts on the page (2026-12-04), on this data directory's newest run: a box dragged on a panel of the
  midplane profiles (real mouse events) zooms it; the downloads draw that zoom (the whole chart for a slide, the
  panel ticked); a new chart made by another choice of show keeps it; one whose x axis is titled otherwise (R) sets
  that axis's zoom aside, the distance again brings it back; a double-click goes back to the kernel's ranges and the
  next chart keeps none. Every tab's charts (TEXT_TABS) at 1680 and 1280 px windows: no text over another, running
  into a plot or off the figure, none under the modebar or a pick box; their downloads (slides of the chart and of
  each panel, ticked sets of panels as shown and for a slide) alike."""
  del shots
  with served(chrome, ['--tab', 'Midplane profiles']) as (url, dbg):
    check(url is not None, 'the charts: view.sh serves the page')
    if url is None:
      return
    try:
      r = asyncio.run(_drive_charts(url, dbg))
    except RuntimeError as e:  # (strict: what failed in the page)
      r = dict(error=str(e))
  check(not r.get('error'), f'the charts: the page driven ({r.get("error")})')
  z = r.get('zoomed') or {}
  x3 = z.get('xaxis3')
  check(
      x3 is not None and 'yaxis3' in z,
      f'a box dragged on a panel of the midplane profiles zooms its axes: {sorted(z)}'
  )
  near = lambda a, b: a is not None and b is not None and np.allclose(
      a, b)  # noqa: E731
  check(
      near(r.get('full'), x3) and near(r.get('picked'), x3),
      f'the downloads draw the zoom: the slide {r.get("full")}, the ticked panel {r.get("picked")} for {x3}'
  )
  check(
      r.get('show') == z,
      f'a new chart (another show) keeps it: {r.get("show")}')
  check(
      'xaxis3' not in (r.get('x_R') or {}) and r.get('x_back') == z,
      f'the profiles\' x axis as R: that axis\'s zoom set aside ({sorted(r.get("x_R") or {})}); the distance '
      f'again: back ({r.get("x_back") == z})')
  check(
      r.get('reset') == {} and r.get('after') == {},
      f'a double-click: the kernel\'s ranges ({r.get("reset")}), and the next chart\'s ({r.get("after")})'
  )
  t = r.get('texts')
  check(
      t == [] and len(r.get('charts') or []) >= 16,
      f'the charts\' texts on the page at 1680 and 1280 px and in their downloads ({len(r.get("charts") or [])} '
      f'charts): none over another, in a plot not its own, off the figure, under the modebar or a pick box '
      f'{(t or [])[:6]}')


# --------------------------------------------------------------------- flux coordinates, the sheath entrance (11-19)
def part_fluxsheath():
  """psi_N, L_theta and the sheath entrance (2026-11-19; Churchill et al. 2017's coordinates and Figs. 5 and 6).
  psi_N (the geqdsk's normalization): each SOL block's separatrix row within 1e-3 of 1 on the three NSTX-U
  simulations, rising outward row by row in every block. L_theta along each open chain: rising along every cell row;
  Sim 1's full-domain outboard surfaces twice the 2025 re-run's half-domain ones (the same equilibrium and radial
  grid; Sim 1's edges chords, the 2025 run's curves) to 1 %; the outboard midplane mark of the half domain at its end.
  The sheath: the drop the boundary condition applied (its cutoff) equals phi at the plate face to 1e-9 on every
  target of Sim 1 (the wall at 0); the chart builds with a trace per target and panel; the note names the frame; the
  empty run and a run with no sheath files say why."""
  import gkview as gv
  import viewer_plots as vp
  from gkyl_read import read_gkyl
  runs = {
      lab: gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
      for lab, d, dflt, _ in gv.SIMS if lab in ('Sim 1', 'Sim 2', '2025 re-run')
  }
  bad = []
  for lab, run in runs.items():
    fc = gv.flux_coords(run)
    if fc['why']:
      bad.append(f'{lab}: no psi_N ({fc["why"]})')
      continue
    off = {b: v - 1 for b, v in fc['sep'].items() if abs(v - 1) > 1e-3}
    rise = [
        b for b, n in fc['node'].items()
        if run.layout.region[b] == 'sol' and not np.all(np.diff(n) > 0)
    ]
    flat = [
        b for b in fc['node']
        if np.ptp(gv.psi_nodes(run, b), axis=1).max() > 1e-9 *
        np.ptp(gv.psi_nodes(run, b))
    ]  # psi constant along each node row (span-relative)
    mono = [
        c['start'] for c in fc['chains'] for L in c['cells'].values()
        if not np.all(np.diff(L, axis=1) > 0) and not np.all(
            np.diff(L, axis=1) < 0)
    ]
    if off or rise or flat or mono:
      bad.append(
          f'{lab}: separatrix off 1 {off}, psi_N not rising {rise}, psi not constant along rows {flat}, '
          f'L_theta not monotonic {mono}')
  full = next(c for c in gv.flux_coords(runs['Sim 1'])['chains']
              if c['kind'] == 'sol' and c['start'] == 'lower outer target')
  half = next(c for c in gv.flux_coords(runs['2025 re-run'])['chains']
              if c['kind'] == 'sol' and c['start'] == 'lower outer target')
  ratio = full['total'] / (2 * half['total'])
  mid_end = abs(half['marks'][-1][1] -
                half['total']).max() if half['marks'] else np.inf
  check(
      not bad and np.all(np.abs(ratio - 1) < 0.01)
      and mid_end < 1e-6 * half['total'].max(),
      f'psi_N and L_theta: separatrix rows at 1, psi_N rising outward and constant along rows, L_theta monotonic '
      f'along every row ({bad or "all three simulations"}); Sim 1\'s outboard surfaces / twice the 2025 '
      f'half-domain ones: {np.round(ratio, 4)}; the half domain\'s midplane mark at its end ({mid_end:.1e} m)'
  )
  run = runs['Sim 1']
  sh = gv.sheath_profiles(run, run.frames()[-1])
  gaps = []
  for tg in run.layout.targets:
    face, ez = ('lower', -1) if tg.j == 0 else ('upper', 1)
    e = next(s for s in run.species if run.charge[s] < 0)
    v = np.asarray(
        read_gkyl(run.f(tg.leg, f'{e}_bc_z{face}_vcutsq',
                        sh['frame']))['data'])[..., 0].mean(1) / 2
    phi = np.asarray(read_gkyl(run.f(tg.leg, 'field',
                                     sh['frame']))['data'])[:, tg.j]
    phif = 0.5 * phi[:, 0] + np.sqrt(3) / 2 * phi[:, 2] * ez
    gaps.append(
        float(
            np.max(
                np.abs(run.mass[e] * v / 2 / run.e - phif[:len(v)]) /
                np.abs(phif[:len(v)]).max())))
  fig = vp.sheath_figure(run, sh)
  per = {
      tg.name: sum(tr.name == tg.name for tr in fig.data)
      for tg in run.layout.targets
  }
  note = vp.sheath_note(run, sh)
  e0 = gv.sheath_profiles(gv.empty_run(), 0)
  check(
      max(gaps) < 1e-9 and all(n == 3 for n in per.values())
      and f'At frame {sh["frame"]}' in note and e0['frame'] is None
      and e0['why'],
      f'the sheath entrance (Sim 1, frame {sh["frame"]}): the boundary condition\'s drop == phi at the plate face '
      f'(largest gap {max(gaps):.1e} of the largest phi), the chart with 3 traces per target ({per}), the note naming '
      f'its frame; the empty run: {e0["why"]!r}')


# ---------------------------------------------------------------------------------------------------- browser
DEEP = """window.__deep = s => { const o = []; const w = r => { r.querySelectorAll(s).forEach(e => o.push(e));
  r.querySelectorAll('*').forEach(e => { if (e.shadowRoot) w(e.shadowRoot); }); }; w(document);
  return o.filter(e => { for (let n = e; n; n = n.parentElement || (n.getRootNode && n.getRootNode().host))
    if (n.classList && n.classList.contains('gkv-tabpage')) return getComputedStyle(n).display !== 'none';
    return true; }); };   // (not in the tabs the page keeps hidden: gk_viewer.py's at_charts)
window.__frame = () => { for (const e of __deep('marimo-slider')) if (/frame/.test(e.dataset.label || '')) {
  const v = JSON.parse(e.dataset.initialValue), steps = JSON.parse(e.dataset.steps || 'null');
  return steps ? steps[v] : v; } return null; };
window.__switch = t => __deep('button[role=switch]').find(s => { let n = s; for (let i = 0; i < 4 && n; i++) {
  n = n.parentElement || (n.getRootNode() && n.getRootNode().host); if (n && (n.textContent || '').includes(t))
  return true; } return false; });
window.__button = t => __deep('button').find(b => (b.textContent || '').trim() === t);
window.__tab = t => __deep('[data-tab]').find(b => b.dataset.tab === t);
// the settings drawer open (its folds too), or shut; whether it was
window.__settings = on => { const d = document.documentElement.dataset, was = d.gkvSettings === 'open';
  if (on) { d.gkvSettings = 'open'; for (const f of document.querySelectorAll('details.gkv-sec')) f.open = true; }
  else delete d.gkvSettings; return was; };
'ok'"""

# every live chart's drawn curves (vertices), markers and shape lines; NEW: only charts drawn since MARK_OLD (null
# until they are all up), else every chart on the page now (marked old)
DRAWN = r"""(new_ => {
  const plot = e => e.querySelector('.js-plotly-plot');   // a redraw: the same element, a new plot in it
  const els = __deep('.gkv-live').filter(e => plot(e) && (new_ ? !plot(e).__old : true));
  if (new_ && !(els.length && els.every(e => plot(e).querySelector('svg.main-svg')))) return null;
  const nums = d => (d || '').match(/-?[\d.]+(e[-+]?\d+)?/g) || [];
  const out = {frames: els.map(e => +e.dataset.frame), charts: [], n: 0};
  for (const e of els) {
    const div = plot(e), lines = {}, points = {}, shapes = {};
    if (!new_) div.__old = true;
    for (const g of div.querySelectorAll('.scatterlayer g.trace.scatter')) {
      const t = g.__data__ && g.__data__[0] && g.__data__[0].trace, p = g.querySelector('path.js-line');
      if (!t) continue;
      if (p) { lines[t.index] = nums(p.getAttribute('d')).map(Number); out.n++; }
      points[t.index] = Array.from(g.querySelectorAll('.points path.point'), q => nums(q.getAttribute('transform')).map(Number));
    }
    for (const p of div.querySelectorAll('.shapelayer path[data-index]'))
      shapes[p.getAttribute('data-index')] = [nums(p.getAttribute('d')).map(Number), +(p.style.opacity || getComputedStyle(p).opacity)];
    out.charts.push({lines, points, shapes});
  }
  return out;
})(NEW)"""

MARK_OLD = "__deep('.gkv-live .js-plotly-plot').forEach(d => { d.__old = true; })"


def drawn_diff(a, b):
  """The largest pixel distance between two DRAWN readings of the same frame: each of b's curve vertices to a's
    (plotly drops collinear vertices), markers and visible shape lines point for point. None: they do not pair up."""
  if not (a and b and len(a['charts']) == len(b['charts'])):
    return None
  worst = 0.0
  for ca, cb in zip(a['charts'], b['charts']):
    if set(ca['lines']) != set(cb['lines']) or set(ca['shapes']) != set(
        cb['shapes']):
      return None
    for k, vb in cb['lines'].items():
      pa, pb = np.reshape(ca['lines'][k], (-1, 2)), np.reshape(vb, (-1, 2))
      if len(pb) and not len(pa):
        return None
      for x, y in pb:  # the nearest of a's vertices
        worst = max(
            worst,
            float(np.min(np.hypot(pa[:, 0] - x, pa[:, 1] -
                                  y))) if len(pa) else 0.0)
    for k, qb in cb['points'].items():
      qa = ca['points'].get(k, [])
      if len(qa) != len(qb):
        return None
      for u, v in zip(qa, qb):
        worst = max([worst] + [abs(p - q) for p, q in zip(u, v)])
    for k, (sb, ob) in cb['shapes'].items():
      sa, oa = ca['shapes'][k]
      if (oa > 0) != (ob > 0) or (ob > 0 and len(sa) != len(sb)):
        return None
      if ob > 0:
        worst = max([worst] + [abs(p - q) for p, q in zip(sa, sb)])
  return worst


class CDP:

  def __init__(self, ws):
    self.ws, self.i = ws, 0

  async def call(self, method, **params):
    self.i += 1
    mid = self.i
    await self.ws.send(
        json.dumps({
            'id': mid,
            'method': method,
            'params': params
        }))

    async def wait():
      while True:
        msg = json.loads(await self.ws.recv())
        if msg.get('id') == mid:
          return msg.get('result', msg)

    try:
      return await asyncio.wait_for(wait(), 30)
    except asyncio.TimeoutError:
      return {}

  async def js(self, expr):
    r = await self.call('Runtime.evaluate',
                        expression=expr,
                        returnByValue=True,
                        awaitPromise=True)
    return r.get('result', {}).get('value')

  async def strict(self, expr):
    """js, but an exception in the page raises here (js gives None: the waits use that)."""
    r = await self.call('Runtime.evaluate',
                        expression=expr,
                        returnByValue=True,
                        awaitPromise=True)
    if r.get('exceptionDetails'):
      d = r['exceptionDetails']
      raise RuntimeError(
          f"in the page: {d.get('exception', {}).get('description') or d.get('text')}"
      )
    return r.get('result', {}).get('value')

  async def until(self, expr, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
      v = await self.js(expr)
      if v not in (None, False, '', 0):
        return v
      await asyncio.sleep(0.5)
    return None

  async def settings(self, on=True):
    """The settings drawer open, or shut; whether it was open."""
    was = await self.js(f'__settings({json.dumps(on)})')
    await asyncio.sleep(0.4)  # (it slides)
    return was

  async def tab(self, name):
    """The charts' tab named name (one of a menu's too: the menu dropped down first) opened with real clicks."""
    tab = f'__tab({json.dumps(name)})'
    for _ in range(20):
      if await self.js(
          f"(b => !!b && b.getAttribute('aria-selected') === 'true')({tab})"):
        return True
      if await self.js(f"(b => !!b && !b.getBoundingClientRect().height)({tab})"
                       ):
        await self.press(f"{tab}.closest('.menu').querySelector('button')")
      await self.press(tab)
      await asyncio.sleep(1)
    return False

  async def choose(self, dropdown, option):
    """Takes option of the marimo multiselect whose text holds dropdown on or off: a real click on its trigger,
        then on the option, the list closed again with Escape (one in the settings: the drawer opened for it). False
        when either is not on the page."""
    trigger = DROPDOWN_TRIGGER % json.dumps(dropdown)
    inside = await self.js(
        "(e => { for (; e; e = e.parentNode || e.host) if (e.dataset && e.dataset.cellName === 'at_settings') "
        f"return true; return false; }})({trigger})")
    if inside:
      await self.settings()
    try:
      return await self._choose(trigger, option)
    finally:
      if inside:
        await self.settings(False)

  async def _choose(self, trigger, option):
    if not await self.press(trigger):
      return False
    opt = DROPDOWN_OPTION % json.dumps(option)
    if not await self.until(f'!!({opt})', 20) or await self.press(opt) is False:
      return False
    await self.call('Input.dispatchKeyEvent',
                    type='keyDown',
                    key='Escape',
                    code='Escape',
                    windowsVirtualKeyCode=27)
    await asyncio.sleep(0.3)
    return True

  async def strict_choose(self, dropdown, option):
    """choose, raising when the dropdown or its option is not on the page."""
    if not await self.choose(dropdown, option):
      raise RuntimeError(f'no {option!r} in the dropdown {dropdown!r}')

  async def type_into(self, label, text):
    """Types text into the settings' text field whose surroundings say label (its value replaced: select all,
        then the text), then Enter; the drawer opened for it. False when there is no such field."""
    await self.settings()
    try:
      return await self._type_into(label, text)
    finally:
      await self.settings(False)

  async def _type_into(self, label, text):
    field = (
        "__deep('input').find(i => { let n = i; for (let k = 0; k < 6 && n; k++) { n = n.parentElement || "
        f"(n.getRootNode() && n.getRootNode().host); if (n && (n.textContent || '').includes({json.dumps(label)})) "
        "return true; } return false; })")
    if not await self.js(
        f"(e => {{ if (!e) return false; e.focus(); e.select(); return true; }})({field})"
    ):
      return False
    await self.call('Input.insertText', text=text)
    for kind in ('keyDown', 'keyUp'):
      await self.call('Input.dispatchKeyEvent',
                      type=kind,
                      key='Enter',
                      code='Enter',
                      windowsVirtualKeyCode=13)
    return True

  async def press(self, expr):
    """A real mouse click (press + release) at the centre of the element expr finds: marimo's controls answer the
        pointer press, which a scripted element.click() does not send. False when there is no such element."""
    if not await self.js(
        f"(e => {{ if (!e) return false; e.scrollIntoView({{block: 'center'}}); return true; }})({expr})"
    ):
      return False
    await asyncio.sleep(0.5)
    box = await self.js(
        f"(e => e ? (r => [r.left + r.width / 2, r.top + r.height / 2])(e.getBoundingClientRect()) "
        f": null)({expr})")
    if not box:
      return False
    for kind in ('mousePressed', 'mouseReleased'):
      await self.call('Input.dispatchMouseEvent',
                      type=kind,
                      x=box[0],
                      y=box[1],
                      button='left',
                      clickCount=1)
    return True

  async def shot(self, path):
    r = await self.call('Page.captureScreenshot', format='png')
    if 'data' in r:
      open(path, 'wb').write(base64.b64decode(r['data']))


@contextlib.asynccontextmanager
async def opened(url, dbg):
  """The page at url in the Chrome listening on DevTools port dbg (served()): yields a CDP on it, navigated."""
  import websockets
  info = None
  for _ in range(100):
    try:
      info = json.load(
          urllib.request.urlopen(f'http://127.0.0.1:{dbg}/json/list'))
      break
    except OSError:
      await asyncio.sleep(0.2)
  ws_url = [t for t in info if t['type'] == 'page'][0]['webSocketDebuggerUrl']
  async with websockets.connect(ws_url, max_size=50_000_000) as ws:
    c = CDP(ws)
    await c.call('Page.enable')
    await c.call('Page.navigate', url=url)
    yield c


async def drive(url, dbg, shots, k0, secs):
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    k = await c.until('window.__frame && __frame() !== null && __frame()', 120)
    await c.until(
        "__deep('.gkv-movie')[0] && +(__deep('.gkv-movie')[0].dataset.draws || 0) > 0",
        120)
    await asyncio.sleep(3)
    await c.js(DEEP)
    qs = await c.js('location.search')
    check(
        k == k0 and 'qty=T_elc' in qs and f'frame={k0}' in qs,
        f'launch keys open frame {k}, T_e; the address '
        f'holds the view ({qs[:120]}...)')
    page = await c.js(
        f"[document.body.classList.contains('dark'), {CSS_RGB}(getComputedStyle(document.body).backgroundColor)]"
    )
    check(page == [False, '255,255,255'],
          f'light by default (2026-11-17; was dark), a white page ({page})')
    await c.js("__switch('dark mode').click()")
    dark = await c.until(
        f"document.body.classList.contains('dark') && {CSS_RGB}(getComputedStyle(document.body).backgroundColor)",
        15)
    await c.js("__switch('dark mode').click()")
    back = await c.until("!document.body.classList.contains('dark')", 15)
    check(
        dark == '27,38,43' and bool(back),
        f'the dark-mode switch goes dark (the theme slate {dark}) and back, live'
    )
    W = "__deep('.gkv-movie')[0]"
    await c.js(
        f"(s => {{ s.value = '30'; s.dispatchEvent(new Event('change')); }})({W}.querySelector('.fps'))"
    )
    await c.until(
        "!!window.Plotly && __deep('.gkv-live svg.main-svg').length > 0", 120)
    await asyncio.sleep(2)
    LIVE = "__deep('.gkv-live').map(e => +e.dataset.frame)"
    lv0, nplots = await c.js(LIVE), await c.js(
        "__deep('.gkv-live svg.main-svg').length")
    d0, f0 = await c.js(f'+{W}.dataset.draws'), await c.js('__frame()')
    await c.js(f"{W}.querySelector('button.play').click()")
    t0 = time.time()
    await asyncio.sleep(secs)
    d1, f1, lab = await c.js(f'+{W}.dataset.draws'), await c.js(
        '__frame()'), await c.js(f"{W}.querySelector('.time').textContent")
    elapsed = time.time() - t0
    lv1, how = await c.js(LIVE), await c.js(
        "__deep('.gkv-live').map(e => [e.dataset.path, +e.dataset.ms, e.dataset.error || ''])"
    )
    rate = (d1 - d0) / elapsed
    if shots:
      await c.shot(os.path.join(shots, 'playing.png'))
    await c.js(
        MARK_OLD
    )  # the charts drawn so far (the notebook redraws the tab once playback pauses)
    await c.js(f"{W}.querySelector('button.play').click()")
    stop = await c.js(f"{W}.querySelector('.time').textContent")
    frame_of = lambda text: int(re.search(r'frame (\d+)', text).group(
        1)) if text and re.search(r'frame (\d+)', text) else None
    mf, ms = frame_of(lab), frame_of(stop)
    synced = await c.until(f"__frame() === {ms}", 30)
    await asyncio.sleep(2)
    paused, still = await c.js('__frame()'), frame_of(
        await c.js(f"{W}.querySelector('.time').textContent"))
    check(
        bool(lv0) and nplots > 0 and all(b != a for a, b in zip(lv0, lv1))
        and mf is not None and all(abs(b - mf) <= 3 for b in lv1)
        and all(h[0] == 'svg' and not h[2] for h in how),
        f'the open tab\'s {len(lv1 or [])} live charts follow the movie in the page (frames {lv0} -> {lv1}; '
        f'movie at {mf}; path, ms a frame: {[h[:2] for h in how]})')
    frames_played = (mf - f0) if mf is not None and f0 is not None else 0
    check(
        rate > 15 and frames_played >= 0.5 * 30 * elapsed and f1 == f0
        and mf != f0 and bool(synced) and paused == ms == still,
        f'the movie plays in the page beside them ({rate:.0f} draws/s, {frames_played} frames in {elapsed:.1f} s '
        f'at 30 frames/s) with the notebook untouched (header {f0} -> {f1}); on pause at frame {ms} the notebook '
        f'follows (frame {paused}) and the movie stays (frame {still})')
    # the page draws a frame as plotly does: the notebook redraws the tab at the paused frame P, then (a scrub to
    # the movie's last frame) at F: plotly's own drawings; the page then draws P and F itself on the last charts
    # (two frames inside the axes: a frame the axes leave out widens them when shown)
    NEW = DRAWN.replace('NEW', 'true')
    theirs_p = await c.until(
        f"(r => r && r.frames.every(f => f === {paused}) ? r : null)({NEW})",
        120)
    await c.js(MARK_OLD)
    await c.js(
        f"(s => {{ s.value = s.max; s.dispatchEvent(new Event('input')); s.dispatchEvent(new Event('change')); }})"
        f"({W}.querySelector('.scrub'))")
    theirs_f = await c.until(
        f"(r => r && r.frames.length && r.frames.every(f => f === r.frames[0]) && "
        f"r.frames[0] !== {paused} ? r : null)({NEW})", 120)
    f_scrub = theirs_f and theirs_f['frames'][0]
    await c.until("__deep('.gkv-live').every(e => e.dataset.path)", 30)
    send = lambda f: c.js(
        f"window.dispatchEvent(new CustomEvent('gkv:frame', {{detail: {{frame: {f}}}}}))"
    )
    await send(paused)
    await asyncio.sleep(0.25)
    mine_p = await c.js(NEW)
    await send(f_scrub)
    await asyncio.sleep(0.25)
    mine_f = await c.js(NEW)
    same_p, same_f, moved = drawn_diff(mine_p, theirs_p), drawn_diff(
        mine_f, theirs_f), drawn_diff(mine_p, theirs_f)
    r3 = lambda v: v if v is None else round(v, 3)
    check(
        None not in (same_p, same_f, moved) and same_p < 0.05 and same_f < 0.05
        and moved > 1 and mine_p['frames'] == [paused] * len(mine_p['frames']),
        f'the page draws a frame as plotly does (frames {paused} and {f_scrub}: every curve vertex, marker and '
        f'line within {r3(same_p)} / {r3(same_f)} px; {mine_p and mine_p["n"]} curves; the two frames '
        f'{r3(moved)} px apart)')
    # a click on the strips (first strip, its leftmost column: the strip's last cell, reflected; top SOL row) probes it
    # scrolled into view first: a click outside the viewport (the page scrolled past the strips) reaches nothing
    box = await c.js(
        f"(e => {{ e.scrollIntoView({{block: 'center'}}); const r = e.getBoundingClientRect(); "
        f"return [r.left, r.top, r.width]; }})({W}.querySelector('canvas.strips'))"
    )
    x, y = box[0] + 82 + 2, box[1] + 42 + 3
    for kind in ('mousePressed', 'mouseReleased'):
      await c.call('Input.dispatchMouseEvent',
                   type=kind,
                   x=x,
                   y=y,
                   button='left',
                   clickCount=1)
    probe = await c.until("new URLSearchParams(location.search).get('probe')",
                          20)
    check(bool(probe),
          f'a click on the movie probes a cell (block,i,j = {probe})')
    # the same cell again lets it go; so does Esc; then probe it once more (the reload check below wants one)
    boxes = []

    async def click(
    ):  # where the strips are now: a re-run may have moved or re-made the movie
      b = await c.js(
          f"(e => {{ e.scrollIntoView({{block: 'center'}}); const r = e.getBoundingClientRect(); "
          f"return [r.left, r.top]; }})({W}.querySelector('canvas.strips'))")
      boxes.append([round(v) for v in b])
      for kind in ('mousePressed', 'mouseReleased'):
        await c.call('Input.dispatchMouseEvent',
                     type=kind,
                     x=b[0] + 82 + 2,
                     y=b[1] + 42 + 3,
                     button='left',
                     clickCount=1)

    none = "!new URLSearchParams(location.search).get('probe')"
    await click()
    again = await c.until(none, 20)
    await click()
    await c.until("new URLSearchParams(location.search).get('probe')", 20)
    await c.js(
        f"{W}.dispatchEvent(new KeyboardEvent('keydown', {{key: 'Escape', bubbles: true}}))"
    )
    esc = await c.until(none, 20)
    await click()
    back = await c.until("new URLSearchParams(location.search).get('probe')",
                         20)
    check(
        bool(again) and bool(esc) and back == probe,
        f'the probed cell lets go on a second click and on Esc, and comes back on a third click (second click: '
        f'{bool(again)}, Esc: {bool(esc)}, third click: {back} for {probe}; the strips at {box[:2]}, then {boxes})'
    )
    # an option changed draws the open tab's charts again (the look: dark mode on, then off): the open tab stays. The
    # tab: Balance & power, whose live charts each change draws anew (proof that one happened); the conservation chart
    # among them (its log y axis)
    OPEN = "(t => t ? t.dataset.open : null)(__deep('.gkv-tabs')[0])"
    FRESH = (
        "(p => p.length >= 2 && p.every(d => !d.__old && d.querySelector('svg.main-svg')))"
        "(__deep('.gkv-live .js-plotly-plot'))")
    await c.tab('Balance & power')
    await c.until(f"{OPEN} === 'Balance & power' && {FRESH}", 120)
    kept = []
    for _ in range(2):
      await c.js(MARK_OLD)
      await c.js("__switch('dark mode').click()")
      redrawn = await c.until(FRESH, 120)
      await asyncio.sleep(1)
      kept.append((bool(redrawn), await c.js(OPEN)))
    axes = await c.js(
        "__deep('.gkv-live .js-plotly-plot').map(d => (d.layout && d.layout.yaxis || {}).type || '')"
    )
    check(
        kept == [(True, 'Balance & power')] * 2
        and 'tab=Balance' in await c.js('location.search')
        and 'log' in (axes or []),
        f'an option changed (dark mode on, then off) redraws the tab\'s charts and the open tab stays: {kept}; '
        f'its charts\' y axes {axes} (the conservation chart: log)')
    # Save figure from the Save & export tab writes its file
    import gkview as gv
    before = set(glob.glob(os.path.join(gv.RUNS, 'exports', '*.png')))
    await c.tab('Save & export')
    await c.until("!!__button('Save figure')", 30)
    await c.press("__button('Save figure')")
    new = None
    for _ in range(60):
      new = set(glob.glob(os.path.join(gv.RUNS, 'exports', '*.png'))) - before
      if new:
        break
      await asyncio.sleep(0.5)
    check(
        bool(new),
        f'Save figure writes {", ".join(os.path.basename(p) for p in new or [])}'
    )
    for p in new or []:
      os.remove(p)  # this check's own file
    # a reload comes back to the view in the address
    here = await c.js('location.search')
    await c.call('Page.reload')
    await asyncio.sleep(3)
    await c.js(DEEP)
    k2 = await c.until('window.__frame && __frame() !== null && __frame()', 120)
    check(
        k2 == f_scrub and 'probe=' in here and 'tab=Save' in here,
        f'a reload comes back to the view in the address (frame {k2}, the probe, the open tab)'
    )
    if shots:
      await c.shot(os.path.join(shots, 'reloaded.png'))


@contextlib.contextmanager
def served(chrome, args, env=None):
  """./view.sh args (OPEN=0, a port of its own, IDLE_STOP=0: stopped here, not when a page closes; env: more
  variables for it) and a headless Chrome to drive the page:
  yields (url, the DevTools port), url None when the server printed none in 60 s; both stopped by process group
  afterwards, whatever happens."""
  port, dbg = str(27300 + os.getpid() % 200), str(9500 + os.getpid() % 400)
  profile = tempfile.mkdtemp(prefix='check_viewer_chrome_')
  log = tempfile.NamedTemporaryFile('w+', suffix='.log', delete=False)
  srv = subprocess.Popen(['./view.sh'] + args,
                         cwd=HERE,
                         env=dict(os.environ,
                                  OPEN='0',
                                  PORT=port,
                                  IDLE_STOP='0',
                                  **(env or {})),
                         stdout=log,
                         stderr=subprocess.STDOUT,
                         start_new_session=True)
  chr_ = None
  try:
    url = None
    for _ in range(600):
      m = re.search(r'http://\S+access_token=[\w-]+', open(log.name).read())
      if m:
        url = m.group(0).replace('localhost', '127.0.0.1')
        break
      time.sleep(0.1)
    if url is not None:
      chr_ = subprocess.Popen([
          chrome, '--headless=new', '--no-sandbox', '--disable-gpu',
          f'--remote-debugging-port={dbg}', '--window-size=1680,1400',
          f'--user-data-dir={profile}', 'about:blank'
      ],
                              stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,
                              start_new_session=True)
    yield url, dbg
  finally:
    for p in (chr_, srv):
      if p is not None:
        try:
          os.killpg(p.pid, signal.SIGTERM)
          p.wait(timeout=20)
        except (ProcessLookupError, subprocess.TimeoutExpired):
          pass


def part_browser(chrome, shots):
  import gkview as gv
  lab, d, dflt, _ = gv.SIMS[0]
  fs = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab).frames()
  k0 = fs[len(fs) // 5]
  # the movie played, at 30 frames/s, for no more than half the frames left: at the last one it stops
  secs = min(3, 0.5 * (len(fs) - len(fs) // 5) / 30)
  with served(
      chrome,
      ['--sim', lab, '--run', dflt, '--frame',
       str(k0), '--qty', 'T_elc']) as (url, dbg):
    check(url is not None, 'view.sh serves the page')
    if url is not None:
      asyncio.run(drive(url, dbg, shots, k0, secs))


# ---------------------------------------------------------------------------------------------------- LivePlot alone
def in_chrome(chrome, page, drive):
  """drive(page, dbg) against a headless Chrome of its own (a static page: no server), stopped whatever happens."""
  dbg = str(9100 + os.getpid() % 300)
  chr_ = subprocess.Popen([
      chrome, '--headless=new', '--no-sandbox', '--disable-gpu',
      f'--remote-debugging-port={dbg}', '--window-size=1500,1400',
      f'--user-data-dir={tempfile.mkdtemp(prefix="check_viewer_chrome_")}',
      '--allow-file-access-from-files', 'about:blank'
  ],
                          stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL,
                          start_new_session=True)
  try:
    asyncio.run(drive(page, dbg))
  finally:
    try:
      os.killpg(chr_.pid, signal.SIGTERM)
      chr_.wait(timeout=20)
    except (ProcessLookupError, subprocess.TimeoutExpired):
      pass


async def drive_liveplot(page, dbg, n_ev=60):
  async with opened('file://' + page, dbg) as c:
    ready = await c.until('window.__ready', 60)
    send = lambda f: c.js(
        f"window.dispatchEvent(new CustomEvent('gkv:frame', {{detail: {{frame: {f}}}}}))"
    )
    L = await c.js('__L')
    op = lambda: c.js(
        "+getComputedStyle(document.getElementById('a').querySelector("
        "`.shapelayer path[data-index='${__lam}']`)).opacity")
    hole, K = L['hole'], L['K']
    drawn = lambda f: c.until(
        f"document.getElementById('a').dataset.frame === '{f}'", 10)
    await send(hole)
    await drawn(
        hole)  # the chart draws on the page's next frame: a busy page delays it
    svg_hidden = await op()
    await send(K)
    await drawn(K)
    svg_shown = await op()
    await send(hole)
    await asyncio.sleep(
        1.5)  # stopped there: plotly's own data and drawing (settle)
    plotly_hidden = await op()
    paths = await c.js(
        "['a', 'b'].map(i => document.getElementById(i).dataset.path)")
    out = [f for f, o in zip(L['frames'], L['over']) if o]
    note = lambda: c.js(
        "document.getElementById('a').querySelector('.gkv-live-note').textContent"
    )
    j_out = L['frames'].index(out[0]) if out else None
    playing = stopped = ''
    fits = False
    if out:
      await send(out[0])
      await drawn(out[0])
      playing = await note()
      await asyncio.sleep(
          1.5)  # stopped there: the page fits the y axes to the frame (settle)
      stopped = await note()
      fits = await c.js(
          f"Object.entries(__L.fit['{j_out}']).every(([k, r]) => {{ const a = document.getElementById('a')"
          f".querySelector('.js-plotly-plot').layout[k].range; return a[0] === r[0] && a[1] === r[1]; }})"
      )
    check(
        len(out) > 0 and bool(playing) and not stopped and fits,
        f'a frame past the y axes says so under the chart while the movie plays (frames {out} of Sim 2\'s heat '
        f'burst; at frame {out[0] if out else None}: "{playing[:60]}..."), and stopped there, the axes fit it '
        f'(ranges set: {fits}) and the note goes ({stopped!r})')
    check(
        bool(ready) and paths == ['svg', 'plotly'] and svg_hidden == 0
        and svg_shown == 1 and plotly_hidden == 0,
        f'a lambda_q line hides where lambda_q is undefined (frame {hole}: opacity {svg_hidden}, frame {K}: '
        f'{svg_shown}; after settling there, plotly\'s own drawing: {plotly_hidden})'
    )
    # the fallback (chart b): a burst of frames at 30 per second, the page's frame clock counted meanwhile
    ticks = await c.js(
        f"""(async () => {{ let n = 0, on = true; const tick = () => {{ n++; if (on) requestAnimationFrame(tick); }};
          requestAnimationFrame(tick); const t0 = performance.now();
          for (let i = 0; i < {n_ev}; i++) {{ window.dispatchEvent(new CustomEvent('gkv:frame', {{detail: {{frame: __L.frames[i % __L.frames.length]}}}}));
            await new Promise(r => setTimeout(r, 33)); }}
          on = false; return [n, performance.now() - t0]; }})()""")
    await asyncio.sleep(1.5)
    b = await c.js(
        "(e => [+e.dataset.frame, +e.dataset.updates, +e.dataset.ms, e.dataset.error || ''])(document.getElementById('b'))"
    )
    want = L['frames'][(n_ev - 1) % len(L['frames'])]
    fps = ticks[0] / ticks[1] * 1e3 if ticks else 0
    check(
        b[0] == want and b[1] >= 3 and not b[3] and fps >= 30,
        f'the plotly fallback follows the frames (at frame {b[0]} of {want}, {b[1]} updates of {b[2]:.0f} ms '
        f'for {n_ev} frames sent) and the page keeps {fps:.0f} frames/s')
    # chart c: plotly draws a line in pieces as one path per piece; at another frame, every piece is that frame's
    j1 = 1 if L['frames'][1] != want else 2
    f1 = L['frames'][j1]
    await send(f1)
    await c.until(f"document.getElementById('c').dataset.frame === '{f1}'", 10)
    pc = await c.js(f"""(() => {{
      const el = document.getElementById('c'), gd = el.querySelector('.js-plotly-plot'), ya = gd._fullLayout.yaxis;
      const want = __Yc[{j1}].filter(v => v !== null).map(v => ya.c2p(v));
      const got = [...gd.querySelectorAll('path.js-line')].flatMap(p => [...(p.getAttribute('d') || '')
        .matchAll(/[ML]([-\\d.e+]+),([-\\d.e+]+)/g)].map(m => +m[2]));
      const near = (a, B) => B.some(b => Math.abs(a - b) < 0.02);
      return {{path: el.dataset.path, got: got.length, want: want.length, pieces: gd.querySelectorAll('path.js-line').length,
              stray: got.filter(v => !near(v, want)).length, missing: want.filter(v => !near(v, got)).length}};
    }})()""") or {}
    check(
        pc.get('path') == 'svg' and pc.get('pieces', 0) > 1
        and pc.get('got') == pc.get('want') and pc.get('stray') == 0
        and pc.get('missing') == 0,
        f'a line in pieces follows the frames whole: at frame {f1}, each of its {pc.get("want")} points that '
        f'frame\'s, none left from the frame plotly drew ({pc})')
    # chart a: a curve clicked, its command in the box at the frame shown, then at the next frame shown; drawn again
    # into its element (marimo re-running the cell), a chart is seen at every animation frame meanwhile, and the
    # box stays open at the new chart's frame
    f2 = L['frames'][2]
    r = await c.js(r"""(async () => {
      const a = document.getElementById('a'), gd = a.querySelector('.js-plotly-plot');
      const i = gd.data.findIndex(t => t.meta && String(t.meta.pgkyl || '').includes('{frame}'));
      gd.emit('plotly_click', {points: [{curveNumber: i, pointIndex: 0, data: gd.data[i]}]});   // as plotly sends it
      const title = () => { const b = a.querySelector('.gkv-cmd.on'); return b ? b.querySelector('.hd .what').textContent : null; };
      const t0 = title();
      window.dispatchEvent(new CustomEvent('gkv:frame', {detail: {frame: __L.frames[2]}}));
      await new Promise(r => setTimeout(r, 400));
      const t1 = title();
      let blank = 0, ticks = 0, on = true;
      const seen = () => [...a.querySelectorAll('.gkv-wrap')].some(w => !w.classList.contains('gkv-under') && w.querySelector('.main-svg'));
      const tick = () => { ticks++; if (!seen()) blank++; if (on) requestAnimationFrame(tick); };
      requestAnimationFrame(tick);
      const r0 = a.dataset.render;
      await window.__again();
      await new Promise(r => setTimeout(r, 500));
      on = false;
      return {t0, t1, t2: title(), blank, ticks, wraps: a.querySelectorAll('.gkv-wrap').length,
              boxes: a.querySelectorAll('.gkv-cmd').length, again: a.dataset.render !== r0};
    })()""") or {}
    check(
        f'frame {f1}' in str(r.get('t0')) and f'frame {f2}' in str(r.get('t1'))
        and f'frame {K}' in str(r.get('t2')),
        f'a curve clicked: its pgkyl command at the frame shown ({r.get("t0")!r}), then at the next one '
        f'({r.get("t1")!r}); kept open when the chart is drawn again, at its frame ({r.get("t2")!r})'
    )
    check(
        r.get('again') and r.get('blank') == 0 and r.get('ticks', 0) > 3
        and r.get('wraps') == 1 and r.get('boxes') == 1,
        f'a chart drawn again into its element: the one shown stays until the new one is drawn ({r.get("blank")} of '
        f'{r.get("ticks")} animation frames without a chart), then only the new one ({r.get("wraps")} chart, '
        f'{r.get("boxes")} command box)')


def part_liveplot(chrome):
  """A LivePlot alone in a page (its esm under a stand-in model): Sim 2's targets figure with lambda_q undefined
    at one frame (chart a); the same figure with spline curves, which plotly's SVG path does not draw (chart b); a
    line in pieces, NaN between them as a box's edge values, which plotly draws as one path per piece (chart c)."""
  import plotly.graph_objects as go
  import plotly.offline
  import gkview as gv
  import movie_widget as mm
  import viewer_plots as vp
  lab, d, dflt, _ = gv.SIMS[1]
  run = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
  summ = dict(gv.summary(run))
  frames = [int(f) for f in summ['frames']]
  K, hole, tg = frames[-1], frames[len(frames) // 2], run.layout.targets[0]
  lam = np.array(summ[f'lam|{tg.name}'], dtype=float)
  lam[frames.index(hole)] = np.nan
  summ[f'lam|{tg.name}'] = lam
  w = mm.live_plot(vp.targets_figure(run, gv.frame(run, K), summ, run.time(K)),
                   summ, K)
  spline = json.loads(json.dumps(w.fig))
  for t in w.live['traces']:
    spline['data'][t['index']].setdefault('line', {})['shape'] = 'spline'
  i_lam = [
      i for i, sh in enumerate(w.fig['layout']['shapes'])
      if sh.get('name') == f'lam|{tg.name}'
  ][0]
  # chart c: four pieces of two points, each frame's apart from the others'
  q = np.arange(12)
  Y = np.array([
      np.where(q % 3 == 2, np.nan, 10.0 * (q // 3) + 3 * (n % 5) + q % 3)
      for n in range(len(frames))
  ])
  wc = mm.live_plot(
      go.Figure(
          go.Scatter(x=np.where(q % 3 == 2, np.nan, q // 3 + q % 3 / 2),
                     y=Y[-1],
                     mode='lines',
                     meta=dict(live='pieces',
                               pgkyl='pgkyl pieces -f {frame}'))),
      dict(summ, pieces=Y), K)
  tmp = tempfile.mkdtemp(prefix='check_viewer_liveplot_')
  page = os.path.join(tmp, 'liveplot.html')
  with open(page, 'w') as f:
    f.write(
        f"""<!doctype html><meta charset="utf-8"><body style="width: 1400px"><div id="a"></div><div id="b"></div><div id="c"></div>
<script>{plotly.offline.get_plotlyjs()}</script>
<script type="module">
window.__L = {json.dumps(dict(w.live, K=K, hole=hole))}; window.__lam = {i_lam};
const mod = await import(URL.createObjectURL(new Blob([{json.dumps(mm.LivePlot._esm)}], {{type: 'text/javascript'}})));
const model = fig => {{ const v = {{fig, live: window.__L, frame: {K}}};
  return {{get: k => v[k], on() {{}}, off() {{}}, set() {{}}, save_changes() {{}}}}; }};
let leaveA = await mod.default.render({{model: model({json.dumps(w.fig)}), el: document.getElementById('a')}});
await mod.default.render({{model: model({json.dumps(spline)}), el: document.getElementById('b')}});
const mc = {{get: k => ({{fig: {json.dumps(wc.fig)}, live: {json.dumps(wc.live)}, frame: {K}}})[k], on() {{}}, off() {{}},
  set() {{}}, save_changes() {{}}}};
await mod.default.render({{model: mc, el: document.getElementById('c')}});
window.__Yc = {json.dumps([[None if np.isnan(v) else float(v) for v in row] for row in Y])};
// chart a drawn again into its element, as marimo does when the notebook re-runs its cell: the view's cleanup, the
// element emptied, the new view rendered
window.__again = async () => {{
  const el = document.getElementById('a');
  leaveA();
  el.innerHTML = '';
  leaveA = await mod.default.render({{model: model({json.dumps(w.fig)}), el}});
}};
window.__ready = true;
</script>""")
  in_chrome(chrome, page, drive_liveplot)


PICKED = (['x', 'x2', 'x5'], [
    'x4'
])  # the sets of panels the kernel lays out in part_picks ('x3': it does not)


def part_picks(chrome, shots=None):
  """(2026-11-28) Ticking panels of a chart (the time traces of Sim 2: six panels) in a LivePlot alone in a page, its
    kernel stood in for by the replies LivePlot._picked makes to PICKED: a box in each panel's corner, the downloads
    as shown and for a slide taking the ticked panels as a chart of their own (none ticked: the whole chart), a box
    clicked, a toolbar button's file, a set the kernel does not lay out said under the chart."""
  import plotly.offline
  import gkview as gv
  import movie_widget as mm
  import viewer_plots as vp
  lab, d, dflt, _ = gv.SIMS[1]
  run = gv.open_run(os.path.join(gv.runs_root(d), dflt), lab)
  summ = gv.summary(run)
  frames = [int(f) for f in summ['frames']]
  K, pal = frames[-1], vp.LOOKS['light']
  fig = vp.timetraces_figure(run,
                             summ,
                             gv.dt_history(run),
                             gv.integrated(run),
                             gv.field_energy(run),
                             run.time(K),
                             pal=pal)
  w = mm.live_plot(fig, summ, K, frames, pal, 'checkpicks')
  answers, sent = {}, []
  w.send = sent.append  # what the kernel sends back, as LivePlot._picked makes it
  for refs in PICKED:
    w._picked(w, dict(kind='pick', key=','.join(refs), refs=refs), [])
    answers[','.join(refs)] = sent[-1]
  w._picked(w, dict(kind='pick', key='none', refs=['x99']), [])
  check(
      w.panels == vp.subplot_refs(fig) and len(w.panels) == 6
      and 'error' in sent[-1] and all('specs' in a for a in answers.values()),
      f'the kernel lays out ticked panels ({", ".join(answers)}) and says why it does not ({sent[-1].get("error")})'
  )
  tmp = tempfile.mkdtemp(prefix='check_viewer_picks_')
  page = os.path.join(tmp, 'picks.html')
  state = dict(fig=w.fig,
               live=w.live,
               frame=w.frame,
               slides=w.slides,
               name=w.name,
               panels=w.panels)
  with open(page, 'w') as f:
    f.write(
        f"""<!doctype html><meta charset="utf-8"><style>{mm.LivePlot._css}</style>
<body style="width: 1400px"><div id="a"></div>
<script>{plotly.offline.get_plotlyjs()}</script>
<script type="module">
const answers = {json.dumps(answers)}, state = {json.dumps(state)}, on = {{}};
window.__sent = []; window.__dl = [];
HTMLAnchorElement.prototype.click = function () {{ window.__dl.push({{file: this.download, n: this.href.length}}); }};
const model = {{get: k => state[k], on(ev, f) {{ on[ev] = f; }}, off() {{}}, set() {{}}, save_changes() {{}},
  send(msg) {{ window.__sent.push(msg); setTimeout(() => on['msg:custom'](answers[msg.key] ||
    {{kind: 'pick', key: msg.key, error: 'ValueError: not laid out here'}}), 100); }}}};
const mod = await import(URL.createObjectURL(new Blob([{json.dumps(mm.LivePlot._esm)}], {{type: 'text/javascript'}})));
await mod.default.render({{model, el: document.getElementById('a')}});
window.__ready = true;
</script>""")
  n_all = len(w.fig['data'])
  want = {
      k: (len(a['specs']['page']['indices']), a['specs']['page']['height'])
      for k, a in answers.items()
  }
  in_chrome(
      chrome, page,
      lambda page, dbg: drive_picks(page, dbg, w.name, n_all, want, shots))
  # the same in the viewer itself: the page's request through marimo to LivePlot._picked and back
  with served(chrome, ['--sim', lab, '--tab', 'Time traces']) as (url, dbg):
    check(url is not None, 'ticking panels: view.sh serves the page')
    if url is None:
      return
    r = asyncio.run(_drive_picks_served(url, dbg))
  page = r.get('page') or {}
  check(
      r.get('boxes', 0) >= 6
      and (page.get('n'), page.get('h')) == want['x,x2,x5']
      and page.get('xs') == ['x', 'x2', 'x3'] and r.get('px', [0])[0] == 3600,
      f'in the viewer ({r.get("name")}): {r.get("boxes")} boxes; panels 1, 2, 5 ticked, laid out by the kernel in '
      f'{r.get("ms", 0):.0f} ms: {page.get("n")} traces on {page.get("xs")}, {page.get("h")} px tall; full width '
      f'{r.get("px")} px')


# a figure's traces, its subplots' x axes, its height and width; a PNG's pixel size (part_picks)
PICK_FIG = "(f => ({n: f.data.length, xs: [...new Set(f.data.map(t => t.xaxis || 'x'))].sort(), " \
    "h: f.layout.height, w: f.layout.width}))"
PICK_PNG = "(async u => { const i = new Image(); i.src = u; await i.decode(); " \
    "return [i.naturalWidth, i.naturalHeight]; })"


async def _drive_picks_served(url, dbg):
  """The viewer's page on the time traces: panels 1, 2 and 5 of their chart ticked, then its downloads."""
  find = "Object.keys(window.__gkvPicks || {}).find(k => k.includes('_time_traces_'))"
  async with opened(url, dbg) as c:
    await asyncio.sleep(3)
    await c.js(DEEP)
    name = None
    for _ in range(90):
      name = await c.js(find)
      if name:
        break
      await asyncio.sleep(2)
    if not name:
      return {}
    P = f'window.__gkvPicks[{json.dumps(name)}]'
    await c.strict(f'{P}.set(["x", "x2", "x5"])')
    t0 = time.time()
    page = await c.strict(
        f'(async () => {PICK_FIG}(await {P}.figure("page")))()')
    ms = (time.time() - t0) * 1e3
    px = await c.strict(f'(async () => {PICK_PNG}(await {P}.image("full")))()')
    return dict(name=name,
                page=page,
                ms=ms,
                px=px,
                boxes=await c.js("__deep('.gkv-pick').length"))


async def drive_picks(page, dbg, name, n_all, want, shots):
  P = f'window.__gkvPicks[{json.dumps(name)}]'
  FIG, PNG = PICK_FIG, PICK_PNG
  NOTE = "document.querySelectorAll('#a .gkv-live-note')[1].textContent"
  async with opened('file://' + page, dbg) as c:
    await c.until('window.__ready', 60)
    await c.until("document.querySelector('#a .main-svg')", 30)
    await asyncio.sleep(1)
    boxes = await c.strict(
        """(() => { const d = document.querySelector('#a .js-plotly-plot'), fl = d._fullLayout;
      return [...document.querySelectorAll('#a .gkv-pick')].map(l => { const r = l.querySelector('input').dataset.ref,
        xa = fl['xaxis' + r.slice(1)], ya = fl['yaxis' + xa.anchor.slice(1)];
        return [r, l.offsetLeft - xa._offset, l.offsetTop - ya._offset, +getComputedStyle(l).opacity]; }); })()"""
    )
    titles = await c.js(
        "[...document.querySelectorAll('#a .modebar-btn')].map(b => b.getAttribute('data-title'))"
    )
    check(
        len(boxes) == 6 and all(
            abs(b[1] - 3) <= 1 and abs(b[2] - 3) <= 1 and b[3] == 0
            for b in boxes)
        and sum(str(t).startswith('Download') for t in titles) == 3
        and not any('plot as a png' in str(t) for t in titles),
        f'a box in each of the 6 panels\' top-left corner, hidden until the pointer is over the chart; the toolbar\'s '
        f'downloads: {[t for t in titles if str(t).startswith("Download")]}, plotly\'s own camera gone'
    )
    whole = {
        s: await c.strict(f'(async () => {FIG}(await {P}.figure({s!r})))()')
        for s in ('page', 'full')
    }
    width = await c.js(
        "document.querySelector('#a .js-plotly-plot')._fullLayout.width")
    check(
        whole['page']['n'] == n_all and whole['full']['n'] == n_all
        and whole['page']['w'] == width and not await c.js('__sent.length'),
        f'nothing ticked: the downloads take the whole chart ({n_all} traces; as shown at its {width} px), the '
        'kernel not asked')
    got = {}
    for refs in (['x', 'x2', 'x5'], ['x4']):
      key = ','.join(refs)
      if refs == ['x4']:  # a click on a box, the others cleared
        await c.strict(f'{P}.set([])')
        await c.strict(
            "document.querySelector('#a .gkv-pick input[data-ref=\"x4\"]').click()"
        )
      else:
        await c.strict(f'{P}.set({json.dumps(refs)})')
      note = await c.until(f"(t => t.includes('panel') ? t : null)({NOTE})", 10)
      fp = await c.strict(f'(async () => {FIG}(await {P}.figure("page")))()')
      ff = await c.strict(f'(async () => {FIG}(await {P}.figure("full")))()')
      px = await c.strict(f'(async () => {PNG}(await {P}.image("full")))()')
      got[key] = (note, fp, ff, px)
    sent = await c.js('__sent.map(m => m.key)')
    a, b = got['x,x2,x5'], got['x4']
    check(
        'panels 1, 2, 5' in a[0] and 'panel 4' in b[0]
        and (a[1]['n'], a[1]['h']) == want['x,x2,x5']
        and (b[1]['n'], b[1]['h']) == want['x4']
        and a[1]['xs'] == ['x', 'x2', 'x3'] and b[1]['xs'] == ['x']
        and a[1]['w'] == width and a[2]['n'] == a[1]['n'] and a[3][0] == 3600
        and b[3][0] == 3600 and sent == ['x,x2,x5', 'x4'],
        f'ticked panels 1, 2, 5 (set) and 4 (a click): "{a[0]}", "{b[0]}"; as shown {a[1]["n"]} and '
        f'{b[1]["n"]} traces, {a[1]["h"]:.0f} and {b[1]["h"]:.0f} px tall at the chart\'s width, on axes '
        f'{a[1]["xs"]} and {b[1]["xs"]}; full width {a[3][0]} x {a[3][1]} and {b[3][0]} x {b[3][1]} px; '
        f'the kernel asked once per set ({sent})')
    await c.strict(
        "[...document.querySelectorAll('#a .modebar-btn')].find(b => (b.getAttribute('data-title') || '')"
        ".startsWith('Download for a slide, full width')).click()")
    dl = await c.until('__dl.length && __dl', 10)
    await c.strict(f'{P}.set(["x3"])')
    await asyncio.sleep(0.5)
    await c.strict(
        "[...document.querySelectorAll('#a .modebar-btn')].find(b => (b.getAttribute('data-title') || '')"
        ".startsWith('Download as shown')).click()")
    bad = await c.until(
        f"(t => t.includes('Not downloaded') ? t : null)({NOTE})", 10)
    check(
        bool(dl) and len(dl) == 1
        and dl[0]['file'] == f'{name}_panels4_slide_full.png' and bool(bad)
        and 'not laid out here' in bad and await c.js('__dl.length') == 1,
        f'the toolbar\'s full-width button saves {dl and dl[0]["file"]}; a set the kernel does not lay out: '
        f'"{bad}", no file')
    if shots:  # the page with the pointer over the chart (panel 3 ticked), and panels 1, 2, 5 for a full slide
      await c.strict(f'{P}.set(["x3"])')
      await c.call('Input.dispatchMouseEvent', type='mouseMoved', x=700, y=300)
      await asyncio.sleep(0.5)
      shot = await c.call('Page.captureScreenshot', format='png')
      with open(os.path.join(shots, 'picks_page.png'), 'wb') as f:
        f.write(base64.b64decode(shot['data']))
      await c.strict(f'{P}.set(["x", "x2", "x5"])')
      url = await c.strict(f'{P}.image("full")')
      with open(os.path.join(shots, 'picks_panels1-2-5_slide_full.png'),
                'wb') as f:
        f.write(base64.b64decode(url.split(',', 1)[1]))


if __name__ == '__main__':
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--browser',
                  help='a Chrome / Chromium binary: also drive the page in it')
  ap.add_argument('--shots',
                  help='a directory for screenshots of the browser check')
  ap.add_argument(
      '--parts',
      help=
      'only these parts, comma-separated (e.g. blank,poloidal; default: every part)'
  )
  a = ap.parse_args()
  signal.signal(signal.SIGTERM, lambda *_:
                (_ for _ in ()).throw(KeyboardInterrupt()))
  parts = {
      'headless': part_headless,
      'thomson': part_thomson,
      'measured': part_measured,
      'exports': part_exports,
      'labels': part_labels,
      'pgkyl': part_pgkyl,
      'themes': part_themes,
      'devices': lambda: part_devices(a.browser, a.shots),
      'fonts': part_fonts,
      'sync': part_sync,
      'machine': part_machine,
      'poloidal': lambda: part_poloidal(a.browser),
      'lines': lambda: part_lines(a.browser, a.shots),
      'grid': lambda: part_grid(a.browser, a.shots),
      'blank': lambda: part_blank(a.browser, a.shots),
      'species': lambda: part_species(a.browser, a.shots),
      'dtlimits': part_dtlimits,
      'fluxsheath': part_fluxsheath,
      'path': lambda: part_path(a.browser),
      'discover': part_discover,
      'reader': part_reader,
      'screen': lambda: part_screen(a.browser, a.shots),
      'drifts': lambda: part_drifts(a.browser, a.shots),
      'zoom': lambda: part_zoom(a.browser, a.shots),
      'box': lambda: part_box(a.browser, a.shots),
      'charts': lambda: a.browser and part_charts(a.browser, a.shots),
      'browser': lambda: a.browser and part_browser(a.browser, a.shots),
      'layout': lambda: a.browser and part_layout(a.browser, a.shots),
      'liveplot': lambda: a.browser and part_liveplot(a.browser),
      'outliers': lambda: part_outliers(a.shots),
      'compare': lambda: part_compare(a.browser, a.shots),
      'picks': lambda: a.browser and part_picks(a.browser, a.shots),
  }
  chosen = a.parts.split(',') if a.parts else list(parts)
  unknown = [p for p in chosen if p not in parts]
  if unknown:
    ap.error(f'no part {unknown}: the parts are {", ".join(parts)}')
  for p in chosen:
    parts[p]()
  print(f'\n{len(fails)} failed' if fails else '\nall passed')
  sys.exit(len(fails))
