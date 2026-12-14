import marimo

__generated_with = "0.25.2"
# runs/viewer.css: the poster theme's font and dark-mode surfaces and the page's layout, written by view.sh from
# viewer_plots.page_css(). The cells that draw a part of the page are named at_<part>: the layout places them by it
# (viewer_plots.LAYOUT_CSS); a cell with no name shows only its progress bars and errors, over the movie
app = marimo.App(width="full",
                 app_title="Gkeyll run viewer",
                 css_file="runs/viewer.css")


@app.cell
def _():
  import dataclasses
  import glob
  import html
  import json
  import os
  import subprocess
  import sys
  import traceback

  import marimo as mo
  import numpy as np

  HERE = str(mo.notebook_dir())
  sys.path.insert(0, HERE)
  import gkview as gv
  import movie_widget as mm
  import pgkyl_cmd as pc
  import run_options as ro
  import sync
  import thomson
  import viewer_plots as vp
  import viewer_state as vs
  return HERE, dataclasses, glob, gv, html, json, mm, mo, np, os, pc, ro, subprocess, sync, sys, thomson, traceback, vp, vs


@app.cell
def _():
  import contextlib as _contextlib

  def _running():
    """The cell running now and marimo's registry of what each cell owns (closed when it runs again: a widget's
    link to the page, a file it serves, a thread's go-ahead); (None, None) outside marimo's kernel (app.run(): the
    checks)."""
    try:
      from marimo._runtime.context import get_context
      _ctx = get_context()
      return _ctx.cell_id, _ctx.cell_lifecycle_registry
    except Exception:  # (no kernel, or a marimo without these: what is made stays the running cell's)
      return None, None

  def this_cell():
    """The id of the cell running now (None outside marimo's kernel)."""
    return _running()[0]

  @_contextlib.contextmanager
  def owned_by(cell):
    """What is made inside belongs to cell, not to the cell running now: marimo closes a widget, or tells a thread to
    stop, when the cell that was running as it was made runs again."""
    _now, _reg = _running()
    _move = _reg is not None and None not in (_now, cell) and _now != cell
    _had = set(_reg.registry.get(_now, ())) if _move else set()
    try:
      yield
    finally:
      if _move:
        for _item in set(_reg.registry.get(_now, ())) - _had:
          _reg.registry[_now].discard(_item)
          _reg.inject(cell, _item)

  class Lazy:
    """What build() returns, built the first time it is asked for (a call), then kept: a tab's contents, a chart. A
    cell that makes one runs again when what it reads changes, making a new one (built when next asked for). What the
    build makes belongs to that cell (owned_by), not to the one that asked (at_charts, which runs again at each tab
    switch): a chart kept for its tab would stop following the movie."""

    def __init__(self, build):
      self._build, self._out, self.built = build, None, False
      self._cell = this_cell()

    def __call__(self):
      if not self.built:
        with owned_by(self._cell):
          self._out = self._build()
        self.built = True
      return self._out

  return Lazy, owned_by, this_cell


@app.cell
def at_shell_loaders(mm, mo):
  # plotly.js for the tabs' live charts, put into the page once (hidden): marimo does not expose its own copy; and
  # the themes' tracked fonts (fonts/), registered with the page; what the header's buttons do
  import plotly.offline as _po
  _loader = mo.ui.anywidget(mm.PlotlyLoader(src=_po.get_plotlyjs()))
  _fonts = mo.ui.anywidget(mm.font_loader())
  _shell = mo.ui.anywidget(mm.PageShell())
  mo.vstack([_loader, _fonts, _shell])
  return


@app.cell
def _(mo, vs):
  # where the viewer opens (viewer_state.py): a saved view (--state), then the launch command line, then the page's
  # address. prefs: the view keys, then the current choices (the widgets write them back: plain values, re-run
  # nothing). boot: notes about values that no longer fit, and the keys already resolved.
  boot = {'notes': [], 'done': set()}
  _state = {}
  _file = mo.cli_args().get('state')
  if _file:
    try:
      _state = vs.load_state(str(_file))
    except (OSError, ValueError) as _e:
      boot['notes'].append(f'state not restored: {_e}')
  _cli = {_k: mo.cli_args().get(_k) for _k in vs.KEYS}
  _qp = mo.query_params(
  )  # read once into plain values: writing the address later re-runs no cell
  _url = {_k: _qp.get(_k) for _k in vs.KEYS}
  prefs, _unknown = vs.merge(_state, _cli, _url)
  boot['notes'] += _unknown
  return boot, prefs


@app.cell
def _(mo, prefs, vs):
  dark_pick = mo.ui.switch(value=vs.as_bool(
      prefs.get('dark', vs.DEFAULTS['dark'])),
                           label='dark mode',
                           on_change=lambda v: prefs.update(dark=v))
  return (dark_pick, )


@app.cell
def _(gv, mo, prefs, sim_pick, vp, vs):
  # the look: a theme (viewer_plots.THEME_LOOKS: each a PowerPoint theme, or a device's brand) in its light or dark
  # mode. The theme chosen (a launch key, the address, a saved view, a click here: prefs) wins; else the shown
  # simulation's device's theme (viewer_plots.device_theme), so another simulation re-runs this cell
  _themes = list(vp.THEME_LOOKS)
  _chosen = next(
      (x for x in _themes
       if vs.norm_label(x) == vs.norm_label(prefs.get('theme') or '')), None)
  if _chosen is None:
    prefs.pop('theme', None)  # a name of no theme: none chosen
  _device = gv.sim_settings(
      sim_pick.value[0]).device if sim_pick.value else gv.DEVICE
  theme_pick = mo.ui.dropdown(_themes,
                              value=_chosen
                              or vp.device_theme(_device, gv.DEVICE),
                              label='theme',
                              full_width=True,
                              on_change=lambda v: prefs.update(theme=v))
  return (theme_pick, )


@app.cell
def at_shell_theme(dark_pick, json, mo, theme_pick, vp):
  pal = vp.look(theme_pick.value, dark_pick.value)
  # marimo takes its theme from <body data-vscode-theme-kind> before its own setting (useTheme.js, watched by a
  # MutationObserver), so setting it from this same-origin iframe re-themes the page live, without a reload; the
  # theme's CSS (fonts, surfaces) goes into one <style>, replaced on every change and kept the body's last element:
  # marimo puts runs/viewer.css (the first paint's, the same rules in DEFAULT_THEME) in the body, and of equal rules
  # the later wins (in the head, this style lost to it: every theme's page accents and dark surfaces were NSTX-U's)
  _kind = 'vscode-dark' if dark_pick.value else 'vscode-light'
  _css = json.dumps(vp.page_css(theme_pick.value))
  mo.iframe(
      "<script>const d = parent.document; d.body.dataset.vscodeThemeKind = '" +
      _kind + "'; "
      "let s = d.getElementById('gkv-theme'); if (!s) { s = d.createElement('style'); s.id = 'gkv-theme'; } "
      "d.body.appendChild(s); s.textContent = " + _css + ";</script>",
      height='0px')
  return (pal, )


@app.cell
def at_shell_title(boot, gv, json, mo):
  # the cluster this viewer serves from (gkview.this_cluster), named at the header's right end and in the browser tab's
  # title, so that two viewers open at once tell themselves apart
  try:
    cluster = gv.this_cluster()
  except ValueError as _e:
    cluster = None
    boot['notes'].append(f'no cluster badge: {_e}')
  _title = json.dumps('Gkeyll run viewer' +
                      (f' · {cluster.name}' if cluster else ''))
  mo.iframe(f'<script>parent.document.title = {_title};</script>', height='0px')
  return (cluster, )


@app.cell
def _(gv, mo, prefs):
  # the directory opened as a simulation of its own (--path, or typed here: Enter or leaving the field): a run, a
  # directory of runs, or a simulation's (its runs/). A directory that is one replaces the one before and opens; a
  # path that is none (the note beside the field says why) leaves the page as it is, but for the simulation of the
  # directory before, which goes (as when the field is emptied): the default simulation then
  def _set_path(v):
    v = v.strip()
    _fresh = dict(sim=None,
                  run=None,
                  frame=None,
                  probe=None,
                  box=None,
                  blocks=None)
    if v and gv.path_simulation(v)[0] is not None:
      prefs.update(path=v, **_fresh)
    elif str(prefs.get('sim') or '').endswith(' (--path)'):
      prefs.update(path=v, **_fresh)
    else:
      prefs.update(path=v)

  path_text = mo.ui.text(value=str(prefs.get('path') or ''),
                         placeholder='a run directory, or a directory of runs',
                         label='or a directory (--path)',
                         full_width=True,
                         on_change=_set_path)
  return (path_text, )


@app.cell
def at_note_sims(HERE, boot, gv, mo, os, path_text, prefs, vs):
  # each simulation's default run is opened once at start-up: its own geqdsk names the shot and time
  # the directory field's (--path): one more simulation, first, its directory's runs offered (path_simulation).
  # None to offer: the page opens anyway, every panel empty (gkview.empty_run), and says how to add one
  sim_info = {}
  boot['notes'] += gv.CONFIG_PROBLEMS
  _sims = [(_lab, gv.runs_root(_dir), _dflt, _desc)
           for _lab, _dir, _dflt, _desc in gv.SIMS]
  path_note = None
  if path_text.value.strip():
    _own, _why = gv.path_simulation(path_text.value.strip())
    if _own is None:
      path_note = mo.callout(mo.md(f'Not opened: {_why}.'), kind='warn')
    else:
      _sims.insert(0, _own)
      if prefs.get('sim') is None:
        prefs['sim'] = _own[0]
  for _lab, _root, _dflt, _desc in _sims:
    try:
      _r = gv.open_run(os.path.join(_root, _dflt), _lab)
    except (FileNotFoundError, ValueError) as _e:
      boot['notes'].append(f'{_lab}: skipped ({_e})')
      continue
    sim_info[f'{_r.title} · {_lab}'] = (_lab, _root, _dflt, _desc)
  _keys = list(sim_info)
  _pick = None
  if prefs.get('sim') is not None:
    _pick = next(
        (_k for _k in _keys
         if vs.norm_label(sim_info[_k][0]) == vs.norm_label(prefs['sim'])),
        None)
    if _pick is None:
      boot['notes'].append(
          f"no simulation {prefs['sim']!r} (offered: {', '.join(v[0] for v in sim_info.values())})"
      )
  if _pick is None and prefs.get('shot') is not None:
    _pick = next((_k for _k in _keys if f"#{prefs['shot']} " in _k), None)
    if _pick is None:
      boot['notes'].append(f"no simulation of shot {prefs['shot']}")
  if _keys and _pick is None:
    # none asked for: the simulation whose newest run began last (gkview.newest_run), on that run
    _newest = {_k: gv.newest_run(sim_info[_k][1]) for _k in _keys}
    _pick = max(_keys, key=lambda _k: _newest[_k][1])
    if prefs.get('run') is None:
      prefs['run'] = _newest[_pick][0]
  if _keys:
    prefs['sim'] = sim_info[_pick][0]
  # another simulation: its default run, from its last frame
  sim_pick = mo.ui.dropdown(
      sim_info,
      value=_pick,
      searchable=True,
      label='shot and simulation (type to search)',
      full_width=True,
      disabled=not _keys,
      on_change=lambda v: prefs.update(
          sim=v[0], run=None, frame=None, probe=None, box=None, blocks=None))
  _ex = os.path.join(HERE, 'viewer.example.json')
  _cfg = ('offers no simulation that can be read (the notes below say why)'
          if os.path.exists(gv.CONFIG_FILE) else 'does not exist')
  mo.callout(mo.md(
      f'**No simulation data yet: every panel below is empty** (the page\'s layout, no data). `{gv.CONFIG_FILE}` '
      f'{_cfg}. To add one: copy `{_ex}` to that file, set its `base` and list your simulations in `sims` '
      '(README: Setup), then restart `./view.sh`; or type a run directory in the settings (or launch '
      'with `gk-viewer --path DIR`).'),
             kind='info') if not _keys else None
  return path_note, sim_info, sim_pick


@app.cell
def _(boot, gv, mo, prefs, sim_pick):
  # no simulation offered: no run either
  _lab, _root, _dflt, _ = sim_pick.value or (None, None, None, None)
  _runs = gv.runs_in(_root) if _root else []
  _want = prefs.get('run')
  if _runs and _want not in (None, *_runs) and 'run' not in boot['done']:
    boot['notes'].append(f'{_lab} has no run {_want!r}: opened {_dflt}')
  boot['done'].add('run')
  _value = _want if _want in _runs else (
      _dflt if _dflt in _runs else _runs[-1]) if _runs else None
  prefs['run'] = _value
  run_pick = mo.ui.dropdown(
      _runs,
      value=_value,
      searchable=True,
      label='run',
      full_width=True,
      disabled=not _runs,
      on_change=lambda v: prefs.update(
          run=v, frame=None, probe=None, box=None, blocks=None))
  reload_btn = mo.ui.button(
      value=0,
      on_click=lambda v: v + 1,
      label='reload frames',
      tooltip='pick up frames written since the run was opened')
  return reload_btn, run_pick


@app.cell
def _(gv, os, run_pick, sim_pick):
  # the run shown; none to show: the empty run (no blocks, no frames), which every cell and chart below takes as it
  # takes a run, drawing its places with nothing in them
  if run_pick.value is None:
    run = gv.empty_run()
  else:
    _lab, _root, _, _ = sim_pick.value
    run = gv.open_run(os.path.join(_root, run_pick.value), _lab)
  return (run, )


@app.cell
def _(mo, sync):
  # a mirror (viewer.json "remote", sync.py): the sidebar's Sync button copies the open run's new frames, its cache
  # and its Thomson files from the machine that holds the runs (through ./view.sh --sync's login, SYNC_CM; else the
  # user's own ssh, never prompting)
  sync_from = sync.remote()
  sync_btn = mo.ui.run_button(
      label=f'sync from {sync_from[0]}',
      kind='neutral',
      tooltip=f"copy this run's new frames from {sync_from[0]}"
  ) if sync_from else None
  return sync_btn, sync_from


@app.cell
def _(HERE, html, mo, os, run_pick, sim_pick, subprocess, sync_btn, sync_from,
      sys):
  # one sync of the open run per click; the frames and the Thomson files are re-read after it
  sync_log, sync_note = None, mo.md('')
  if sync_btn is not None and sync_btn.value:
    with mo.status.spinner(
        title=f'Copying {run_pick.value} from {sync_from[0]}'):
      try:
        _p = subprocess.run([
            sys.executable,
            os.path.join(HERE, 'sync.py'), '--batch', '--sim',
            sim_pick.value[0], '--run', run_pick.value
        ],
                            capture_output=True,
                            text=True,
                            timeout=1800)
        sync_log = (_p.returncode, (_p.stdout + _p.stderr).strip())
      except subprocess.TimeoutExpired as _e:
        sync_log = (-1, f'timed out after {_e.timeout:.0f} s')
    _rc, _out = sync_log
    _tail = html.escape('\n'.join(_out.splitlines()[-4:]))
    sync_note = (mo.md(
        f'<small><pre>{_tail}</pre></small>'
    ) if _rc == 0 else mo.callout(mo.md(
        f'Sync from {sync_from[0]} failed (exit {_rc}). Without a login kept by `./view.sh --sync`, it uses your '
        f'own ssh and never asks for a password.<pre>{_tail}</pre>'),
                                  kind='warn'))
  return sync_log, sync_note


@app.cell
def _(boot, mo, prefs, run, vp, vs):
  # the blocks drawn (the movie, the maps, the cells table, the profiles' and targets' blocks): none chosen = all
  _role = {}
  for _st in run.layout.strips:
    for _b, _x0, _band in _st.items:
      _seg = next((lab for xa, xb, lab in _st.segments if xa == _x0), '')
      _role.setdefault(_b, _seg if _band != 'in' else f'under the {_seg}')
  _names = {
      _b:
      f"{_b} · {vp.REGION_NAME[run.layout.region[_b]]}" +
      (f' · {_role[_b]}' if _role.get(_b) else '')
      for _b in range(run.nb)
  }
  _want = None
  try:
    _want = vs.parse_blocks(prefs.get('blocks'), run.nb)
  except ValueError as _e:
    if 'blocks' not in boot['done']:
      boot['notes'].append(str(_e))
  boot['done'].add('blocks')
  blocks_pick = mo.ui.multiselect(
      {
          v: k
          for k, v in _names.items()
      },
      value=[_names[b] for b in sorted(_want or [])],
      label='blocks (none chosen: every block)',
      full_width=True,
      on_change=lambda v: prefs.update(blocks=vs.blocks_text(set(v))))
  return (blocks_pick, )


@app.cell
def _(blocks_pick, prefs, run, vs):
  # None: every block; else the chosen set (every block chosen is no choice)
  blocks = set(blocks_pick.value) or None
  if blocks is not None and len(blocks) == run.nb:
    blocks = None
  prefs['blocks'] = vs.blocks_text(blocks)
  return (blocks, )


@app.cell
def _(boot, gv, mo, os, prefs, sim_info):
  # a second run drawn over the first (the overlay): any run of any simulation offered, or a run directory
  _opts = {}
  for _lab, _root, _, _ in sim_info.values():
    for _r in gv.runs_in(_root):
      _opts[f'{_lab} / {_r}'] = (_lab, os.path.join(_root, _r))
  _want, _value = prefs.get('cmp'), None
  if _want:
    _w = str(_want)
    _value = next((k for k, (lab, path) in _opts.items()
                   if _w in (f'{lab}/{os.path.basename(path)}', k, path)), None)
    if _value is None and gv.is_run_dir(os.path.abspath(
        os.path.expanduser(_w))):
      _pth = os.path.abspath(os.path.expanduser(_w))
      _value = f'{os.path.basename(os.path.dirname(_pth))} / {os.path.basename(_pth)}'
      _opts[_value] = (os.path.basename(os.path.dirname(_pth)), _pth)
    if _value is None and 'cmp' not in boot['done']:
      boot['notes'].append(f'no run {_want!r} to compare with')
  boot['done'].add('cmp')
  cmp_pick = mo.ui.dropdown(
      {
          'none': None,
          **_opts
      },
      value=_value or 'none',
      searchable=True,
      label='run (type to search)',
      full_width=True,
      on_change=lambda v: prefs.update(cmp=f'{v[0]}/{os.path.basename(v[1])}'
                                       if v else None))
  return (cmp_pick, )


@app.cell
def _(cmp_pick, gv, mo):
  # the overlay run: opened, its frames summarised (cached like the first run's), its time histories
  cmp_run = cmp_summ = cmp_hist = cmp_err = None
  if cmp_pick.value:
    _lab, _path = cmp_pick.value
    try:
      cmp_run = gv.open_run(_path, _lab)
      cmp_summ = gv.summary(
          cmp_run,
          progress=lambda it, n: mo.status.progress_bar(
              it,
              total=n,
              title=f'Reading the frames of {cmp_run.name} (overlay)',
              subtitle=f'{n} frames not cached yet',
              remove_on_exit=True))
      cmp_hist = (gv.dt_history(cmp_run), gv.integrated(cmp_run),
                  gv.field_energy(cmp_run))
    except Exception as _e:  # a run that cannot be read: said in the settings, no overlay
      cmp_run = cmp_summ = cmp_hist = None
      cmp_err = f'{type(_e).__name__}: {_e}'
  return cmp_err, cmp_hist, cmp_run, cmp_summ


@app.cell
def _(gv, reload_btn, run, sync_log):
  reload_btn.value, sync_log  # re-list the frames (and re-read the time histories) when clicked, and after a sync
  frames = run.frames()
  dt_hist = gv.dt_history(run)
  integ = gv.integrated(run)
  fenergy = gv.field_energy(run)
  return dt_hist, fenergy, frames, integ


@app.cell
def _(mo, os):
  # Flux through ./view.sh --flux's login (FLUX_CM, its control socket; fetch_flux.sh): the profiles tab's Fetch button
  flux_cm = os.environ.get('FLUX_CM', '')
  fetch_btn = mo.ui.run_button(
      label='Fetch from Flux',
      kind='neutral',
      tooltip=
      "copy this shot's Thomson, EFIT01, CHERS, beam power and TRANSP run to runs/flux"
  )
  return fetch_btn, flux_cm


@app.cell
def _(HERE, fetch_btn, flux_cm, mo, os, run, subprocess):
  # one fetch per click, through the login view.sh holds (never a password prompt here: BatchMode in fetch_flux.sh)
  fetch_log = None
  if fetch_btn.value and flux_cm:
    with mo.status.spinner(title=f'Fetching shot {run.shot} from Flux'):
      try:
        _p = subprocess.run(
            ['bash', os.path.join(HERE, 'fetch_flux.sh'),
             str(run.shot)],
            capture_output=True,
            text=True,
            timeout=900,
            env=dict(os.environ, FLUX_CM=flux_cm))
        fetch_log = (_p.returncode, _p.stdout + _p.stderr)
      except subprocess.TimeoutExpired as _e:
        fetch_log = (-1, f'timed out after {_e.timeout:.0f} s')
  return (fetch_log, )


@app.cell
def _(fetch_log, mo, reload_btn, run, sync_log, thomson):
  # the measured profiles of the run's shot (thomson.py: Thomson, CHERS, TRANSP) and the frames to average: the window
  # snaps to the Thomson frames of the beam flattop (every frame when the file has no beam power) and opens on
  # thomson.default_window
  reload_btn.value, fetch_log, sync_log  # re-read after a fetch or a sync
  th, th_note, th_pick = None, '', None
  try:
    th = thomson.read(run.shot)
  except (OSError, KeyError, ValueError) as _e:
    th_note = f'{type(_e).__name__}: {_e}'
  if th is not None:
    _fr = th.t if th.flat is None else th.t[(th.t >= th.flat[0])
                                            & (th.t <= th.flat[1])]
    _ms = lambda t: round(float(t) * 1e3, 1)
    _t0, _t1 = thomson.default_window(th, run.eq_ms / 1e3)
    th_pick = mo.ui.range_slider(
        steps=[_ms(t) for t in _fr],
        value=[_ms(_t0), _ms(_t1)],
        show_value=True,
        label='Thomson frames to average (ms in the shot)',
        full_width=True)
  return th, th_note, th_pick


@app.cell
def _(
    boot,
    gv,
    mirror_on,
    mo,
    prefs,
    run,
    vp,
    vs,
):
  # every choice starts from prefs (the launch view, then the last choice) and writes itself back there
  def _first(key, options, default):
    v = prefs.get(key)
    if v is not None and v not in options and str(
        v) not in options and key not in boot['done']:
      boot['notes'].append(
          f'{key} {v!r} is not offered here: {default!r} instead')
    boot['done'].add(key)
    return v if v in options else (str(v) if str(v) in options else default)

  _qs = gv.quantities(run)
  _qlab = {
      k: f'{v[0]} ({vp.tl.plain("$" + v[1] + "$")})'
      for k, v in _qs.items()
  }
  _q = _first('qty', _qs, f'n_{run.species[0]}')
  qty_pick = mo.ui.dropdown({
      lab: k
      for k, lab in _qlab.items()
  },
                            value=_qlab[_q],
                            label='quantity',
                            on_change=lambda v: prefs.update(qty=v))
  _modes = {
      'value': 'value',
      'change since the first frame': 'change',
      'change since the previous frame': 'step'
  }
  _m = _first('mode', set(_modes.values()), 'change')
  mode_pick = mo.ui.dropdown(_modes,
                             value=next(lab for lab, v in _modes.items()
                                        if v == _m),
                             label='show',
                             on_change=lambda v: prefs.update(mode=v))
  scale_pick = mo.ui.dropdown(['this frame', 'whole run'],
                              value='this frame',
                              label='colour scale (the movie: '
                              'always over the frames it plays)')
  log_pick = mo.ui.switch(value=vs.as_bool(prefs.get('log', False)),
                          label='log',
                          on_change=lambda v: prefs.update(log=v))
  _views = list(vp.zoom_boxes(run, mirror=mirror_on))
  zoom_pick = mo.ui.dropdown(_views,
                             value=_first('zoom', _views, 'whole domain'),
                             label='view',
                             on_change=lambda v: prefs.update(zoom=v))
  _xs = {'distance from the separatrix': 'distance', 'R': 'R'}
  _x = _first('x', set(_xs.values()), 'distance')
  x_pick = mo.ui.dropdown(_xs,
                          value=next(lab for lab, v in _xs.items() if v == _x),
                          label='x',
                          on_change=lambda v: prefs.update(x=v))
  return log_pick, mode_pick, qty_pick, scale_pick, x_pick, zoom_pick


@app.cell
def _(mo, prefs, run, vp, vs):
  # the picture of the shown run's device behind the poloidal plane (viewer.json "devices" / "device_image",
  # viewer_plots.device_background): a switch in the sidebar when its device has one, a note when viewer.json names
  # one that cannot be used
  background, bg_note = None, mo.md('')
  try:
    background = vp.device_background(run.device)
  except (OSError, ValueError) as _e:
    bg_note = mo.callout(mo.md(f'No device background: {_e}'), kind='warn')
  _op = vs.as_float(prefs.get('opacity'),
                    background[2] if background is not None else 1.0)
  # steps at two decimals: a step of 0.05 added up showed 0.6000000000000001, too wide for the sidebar
  _steps = [round(0.05 * i, 2) for i in range(1, 21)]
  bg_opacity = mo.ui.slider(steps=_steps,
                            value=min(_steps, key=lambda v: abs(v - _op)),
                            label='background opacity',
                            show_value=True,
                            on_change=lambda v: prefs.update(opacity=v)
                            ) if background is not None else None
  return background, bg_note, bg_opacity


@app.cell
def _(background, dataclasses, gv, mo, prefs, run, vp, vs):
  # what the poloidal plane draws (viewer_plots.Layers, its defaults; view keys of the same names), one dropdown: the
  # quantity's cells, the grid, the block boundaries, and where the run has them, the separatrix, the wall and the
  # device picture behind the cells (off by default). Its choices start from prefs and write each key back there.
  # A half domain shown whole stays a switch of its own (mirror_pick): it remakes the movie, and every cell reading
  # this dropdown re-runs at each choice
  _offer = {
      'quantity': 'the plotted quantity',
      'grid': 'the grid (every cell edge)'
  }
  if vp.separatrix_rows(run):
    _offer['separatrix'] = 'the separatrix'
  if gv.wall(run) is not None:
    _offer['wall'] = 'the wall (limiter)'
  _offer['outlines'] = 'the block boundaries'
  if background is not None:
    _offer['background'] = 'the device background'
  _dflt = dict(dataclasses.asdict(vp.Layers()), background=False)
  layers_offer = tuple(_offer)
  layers_pick = mo.ui.multiselect(
      {
          _lab: _k
          for _k, _lab in _offer.items()
      },
      value=[
          _lab for _k, _lab in _offer.items()
          if vs.as_bool(prefs.get(_k, _dflt[_k]))
      ],
      label='drawn on it',
      full_width=True,
      on_change=lambda v: prefs.update({_k: _k in v
                                        for _k in layers_offer}))
  return layers_offer, layers_pick


@app.cell
def _(background, bg_opacity, layers_offer, layers_pick, vp):
  # what the poloidal views draw (a line the run lacks is not offered: there is nothing to draw), the picture behind
  # the cells at the slider's opacity (or nothing)
  _on = set(layers_pick.value)
  layers_shown = vp.Layers(
      **{
          _k: _k in _on or _k not in layers_offer
          for _k in vp.Layers.__dataclass_fields__
      })
  bg_shown = ((background[0], background[1],
               float(bg_opacity.value)) if 'background' in _on else None)
  return bg_shown, layers_shown


@app.cell
def _(gv, mo, prefs, run):
  # the drifts the poloidal plane draws as arrows of their sum (gkview.DRIFTS): none by default, added one by one,
  # and the species of those that depend on it (the ions by default). Their choices start from prefs and write back
  # there. None for a single-block run or the empty run (postgkyl's cell values read the block layout)
  _offer = {_lab: _k for _k, (_, _lab, _) in gv.DRIFTS.items()}
  _was = str(prefs.get('drifts') or '').split(',')
  drifts_pick = None if run.single or not run.frames() else mo.ui.multiselect(
      _offer,
      value=[_lab for _lab, _k in _offer.items() if _k in _was],
      label='drift arrows',
      on_change=lambda v: prefs.update(drifts=','.join(gv.drift_terms(v))))
  _sp = {gv.species_tag(_s)[0]: _s for _s in run.species}
  _s = prefs.get('drift_species')
  _s = _s if _s in run.species else 'ion' if 'ion' in run.species else (
      run.species[0] if run.species else None)
  drift_species_pick = mo.ui.dropdown(
      _sp,
      value=gv.species_tag(_s)[0],
      label='species of the ∇B, curvature and diamagnetic arrows',
      on_change=lambda v: prefs.update(drift_species=v)) if (
          drifts_pick is not None and _s) else None
  return drift_species_pick, drifts_pick


@app.cell
def _(blocks, drift_species_pick, drifts_pick, frames, gv, mirror_on, mo,
      movie_frames, run, vp):
  # the drifts' sum at the movie's frames (gkview.drift_cells: each drift by postgkyl's gk_cell_values in the pgkyl
  # environment, once per species and frame, cached in runs/cache; another choice adds the cached ones) and the
  # arrows' key in each view (viewer_plots.drift_layer); a failure is a note under the choice, and no arrows
  _ = frames  # new frames only on reload
  drift_terms = gv.drift_terms(
      drifts_pick.value) if drifts_pick is not None else ()
  # the species dropdown shows when a chosen drift depends on it
  drift_by_species = gv.drift_species(drift_terms, True) is not None
  drift_layer, drift_err = None, ''
  if drift_terms:
    try:
      _dc = gv.drift_cells(
          run,
          drift_terms,
          drift_species_pick.value if drift_species_pick is not None else None,
          movie_frames,
          progress=lambda it, n: mo.status.progress_bar(
              it,
              total=n,
              title='Computing the drifts with postgkyl (gk_cell_values)',
              subtitle=
              f'{n} calls of up to {gv.DRIFT_CHUNK} frames, {gv.DRIFT_WORKERS} at once: '
              'the drifts not cached yet',
              remove_on_exit=True))
      drift_layer = vp.drift_layer(run, _dc, movie_frames, blocks, mirror_on)
    except (RuntimeError, ValueError) as _e:
      drift_err = str(_e)
  return drift_by_species, drift_err, drift_layer, drift_terms


@app.cell
def _(mo, prefs, run, vs):
  # a half domain (a reflecting midplane) can be shown whole on the poloidal plane, its mirror image across Z = 0
  # drawn too (the data are up-down symmetric); the strips stay one half. A switch: it remakes the movie
  mirror_pick = mo.ui.switch(
      value=vs.as_bool(prefs.get('mirror', False)),
      label='show the full domain (mirror the half domain)',
      on_change=lambda v: prefs.update(mirror=v)) if run.layout.half else None
  return (mirror_pick, )


@app.cell
def _(mirror_pick):
  mirror_on = bool(mirror_pick is not None and mirror_pick.value)
  return (mirror_on, )


@app.cell
def _(mo, prefs, vp, vs):
  # which curves the line charts draw (viewer_plots.Curves, its defaults; view keys of the same names): one dropdown
  # of four choices, the electrons' and the ions' curves (a species by its charge's sign), the simulated ones and the
  # experiment's (measured and analysis profiles), all chosen by default; it starts from prefs and writes each key
  # back there
  _names = {_k.capitalize(): _k for _k in vp.CURVE_SWITCHES}
  curves_pick = mo.ui.multiselect(
      _names,
      value=[
          _n for _n, _k in _names.items()
          if vs.as_bool(prefs.get(_k, getattr(vp.Curves(), _k)))
      ],
      label='curves',
      on_change=lambda v: prefs.update(
          {_k: _k in v
           for _k in vp.CURVE_SWITCHES}))
  return (curves_pick, )


@app.cell
def _(curves_pick, vp):
  # the curves the line charts draw (viewer_plots.shown_curves): a key is on when chosen
  curves_shown = vp.Curves(
      **{_k: _k in curves_pick.value
         for _k in vp.CURVE_SWITCHES})
  return (curves_shown, )


@app.cell
def at_shell_background(background, mm, mo):
  # the picture put into the page once (hidden), for the movie (movie_widget.BackgroundLoader)
  mo.ui.anywidget(
      mm.background_loader(background)) if background is not None else mo.md('')
  return


@app.cell
def _(boot, frames, gv, mo, prefs, run, vp):
  # the shown frame and the probed cells (one, or several compared), shared by the sidebar and the movie: the launch
  # values on the launch run, else the last frame and no probe. now: the frame and probes the notebook shows and the
  # ones the push cell last saw (plain values: reading them re-runs nothing)
  def cell_of(text):
    """The cell index of 'block,i,j' (the file's indices) in this run, or -1."""
    try:
      b, i, j = (int(x) for x in str(text).replace(' ', '').split(','))
    except ValueError:
      return -1
    if not (0 <= b < run.nb and 0 <= i < run.nodes[b].shape[0] - 1
            and 0 <= j < run.nodes[b].shape[1] - 1):
      return -1
    return gv.cell_offsets(run)[b] + run.file_row(
        b, i) * (run.nodes[b].shape[1] - 1) + j

  def cells_of(text):
    """The cell indices of 'block,i,j; block,i,j' (each once, in order; viewer_plots.MAX_PICKS at most), the parts
      that are no cell of this run, and how many cells it names."""
    cs, bad = [], []
    for part in str(text).split(';'):
      if part.strip():
        c = cell_of(part)
        if c < 0:
          bad.append(part.strip())
        elif c not in cs:
          cs.append(c)
    return tuple(cs[:vp.MAX_PICKS]), bad, len(cs)

  _k = frames[-1] if frames else None  # no frame: the empty run
  if prefs.get('frame') is not None and prefs.get('run') == run.name:
    try:
      _sel = gv.select_frames(str(prefs['frame']), frames)
      if _sel and _sel[0] in frames:
        _k = _sel[0]
      elif 'frame' not in boot['done']:
        boot['notes'].append(
            f"{run.name} has no frame {prefs['frame']}: its last, {_k}")
    except ValueError as _e:
      boot['notes'].append(str(_e))
  boot['done'].add('frame')
  _c = ()
  if prefs.get('probe'):
    _c, _bad, _n = cells_of(prefs['probe'])
    if _bad and 'probe' not in boot['done']:
      boot['notes'].append(
          f"no cell {'; '.join(_bad)!r} in {run.name} (block,i,j)")
    if _n > vp.MAX_PICKS and 'probe' not in boot['done']:
      boot['notes'].append(
          f'{_n} probe cells: the first {vp.MAX_PICKS} kept (a colour each)')
  boot['done'].add('probe')
  get_k, set_k = mo.state(_k)
  get_probe, set_probe = mo.state(_c)
  now = {'k': _k, 'seen': _k, 'probe': _c, 'seen_probe': _c}
  return cell_of, cells_of, get_k, get_probe, now, set_k, set_probe


@app.cell
def _(boot, gv, mo, prefs, run, vp):
  # the boxes of cells (the Probe tab's profiles across them: one, or several compared), shared by the sidebar and
  # the movie: the launch value, else none. box_now: the page's last box gesture the notebook took (a plain value:
  # reading it re-runs nothing)
  _b = ()
  if prefs.get('box'):
    try:
      _b = gv.box_picks_of(run, prefs['box'])
      if len(_b) > vp.MAX_PICKS and 'box' not in boot['done']:
        boot['notes'].append(
            f'{len(_b)} boxes: the first {vp.MAX_PICKS} kept (a colour each)')
      _b = _b[:vp.MAX_PICKS]
    except ValueError as _e:
      if 'box' not in boot['done']:
        boot['notes'].append(f"no box {prefs['box']!r} in {run.name}: {_e}")
  boot['done'].add('box')
  get_box, set_box = mo.state(_b)
  box_now = {'page': {}}
  return box_now, get_box, set_box


@app.cell
def _(mo):
  # the poloidal plane's zoom on the page, as the movie reports it (Movie.rz_zoom: {'view', 'box'}; {} none). No inputs:
  # it outlives another run or simulation, as the page's zoom does (kept by view in the tab's sessionStorage)
  get_rz, set_rz = mo.state({})
  rz_seen = {'zoom': {}}
  return get_rz, rz_seen, set_rz


@app.cell
def _(get_rz, zoom_pick):
  # the box [R0, R1, Z0, Z1] the page shows the sidebar's view zoomed into, which the static figure, the figure export,
  # the movie export and the diffusivity map draw too (None: the view's own box)
  _z = get_rz()
  rz_box = tuple(_z['box']) if _z.get('box') and _z.get(
      'view') == zoom_pick.value else None
  return (rz_box, )


@app.cell
def _(mo, prefs):
  # static: the Midplane profiles and Targets charts draw every movie frame at once, each curve coloured by its time,
  # and the movie export is a picture of the shown quantity at the outboard midplane over them; dynamic (off): the
  # shown frame, the playback, the movie
  static_pick = mo.ui.switch(value=bool(prefs.get('static', False)),
                             label='all frames at once',
                             on_change=lambda v: prefs.update(static=v))
  # a static chart's species, told apart by dash: the electrons solid and the ions dashed, or (on) the other way round
  ions_solid_pick = mo.ui.switch(
      value=bool(prefs.get('ions_solid', False)),
      label='all frames at once: ions solid, electrons dashed',
      on_change=lambda v: prefs.update(ions_solid=v))
  return (ions_solid_pick, static_pick)


@app.cell
def _(frames, get_k, mo, set_k):
  # no frames (the empty run): the slider in its place, idle (a slider needs a step: 0, never read)
  # its number box shows the frame (marimo's value label beside the bar as well ran under the box at 4 digits)
  frame_pick = mo.ui.slider(steps=frames or [0],
                            value=get_k() if get_k() in frames else
                            (frames or [0])[-1],
                            show_value=False,
                            include_input=True,
                            label='frame' if frames else 'frame (no run)',
                            full_width=True,
                            disabled=not frames,
                            on_change=set_k)
  return (frame_pick, )


@app.cell
def _(cells_of, get_probe, mo, prefs, run, set_probe, vp):
  # the probed cells (the Probe tab): a click on the movie (Ctrl or Cmd: one more), or typed here, ';' between them
  # (text with a part that is no cell leaves them as they were)
  def _typed(text):
    cs, bad, _ = cells_of(text)
    if bad:
      return
    prefs['probe'] = vp.probe_cells_text(run, cs) or None
    set_probe(cs)

  probe_text = mo.ui.text(
      value=vp.probe_cells_text(run, get_probe()),
      label=
      'probe cells (block, i, j; several: ";" between; or click the movie, Ctrl-click / ⌘-click: one more; '
      'clear: none)',
      placeholder='10,0,15; 2,5,3',
      full_width=True,
      on_change=_typed)
  return (probe_text, )


@app.cell
def _(get_box, gv, mo, prefs, run, set_box, vp):
  # the boxes of cells (the Probe tab's profiles along psi and theta): an Alt-drag or Alt-click on the movie (Ctrl or
  # Cmd as well: one more), or typed here, ';' between them (text with a part that is no box leaves them as they were)
  def _typed(text):
    try:
      _ps = gv.box_picks_of(run, text)[:vp.MAX_PICKS]
    except ValueError:
      return
    prefs['box'] = gv.box_picks_text(_ps) or None
    set_box(_ps)

  box_text = mo.ui.text(
      value=gv.box_picks_text(get_box()),
      label=
      'cell boxes (b,i,j to b,i,j; b,:,j: its ψ line; b,i,:: its θ line; several: ";" between; or Alt-drag / '
      'Alt-click the movie, with Ctrl / ⌘: one more; clear: none)',
      placeholder='10,:,0; 11,:,0',
      full_width=True,
      on_change=_typed)
  return (box_text, )


@app.cell
def _(get_box, gv, mo, movie_frames, prefs, qty_pick, run):
  # postgkyl's profiles of the shown quantity across each box (gk_box_profiles at the movie's frames): (the
  # gkview.BoxTraces of the boxes postgkyl computed, in order: their letters and colours; what went wrong with the
  # others, each a str)
  _ps = get_box()
  prefs['box'] = gv.box_picks_text(_ps) or None
  _trs, _errs = [], []
  for _p in _ps:
    _title = f'postgkyl: the profiles across {gv.box_pick_text(_p)} at the movie\'s frames'
    try:
      with mo.status.spinner(title=_title):
        _trs.append(gv.box_traces(run, qty_pick.value, _p, movie_frames))
    except (ValueError, RuntimeError) as _e:
      _errs.append(f'{gv.box_pick_text(_p)}: {_e}')
  box_tr = (tuple(_trs), tuple(_errs))
  return (box_tr, )


@app.cell
def _(mm, mo, prefs, vs):
  # the flux surface of the movie's space-time panels (movie_widget.RINGS)
  _rings = {_lab: _n for _n, (_lab, _, _) in enumerate(mm.RINGS)}
  _want = vs.norm_label(prefs.get('ring') or '')
  ring_pick = mo.ui.dropdown(
      _rings,
      value=next((_lab for _lab in _rings if vs.norm_label(_lab) == _want),
                 list(_rings)[0]),
      label='space-time',
      on_change=lambda v: prefs.update(ring=list(_rings)[v]))
  return (ring_pick, )


@app.cell
def _(mo, prefs):
  frames_text = mo.ui.text(value=str(prefs.get('frames', '') or ''),
                           label='frames played',
                           placeholder='blank = all frames; or 0:20, ::5, -10:',
                           full_width=True,
                           on_change=lambda v: prefs.update(frames=v))
  return (frames_text, )


@app.cell
def _(frames, frames_text, gv, html, mo, vp):
  # the frames the movie plays and exports ('pgkyl load --frame' syntax). frames_help: a help icon beside the field
  # whose hover says what the entry selects, then how to write one;
  # frames_msg: why an entry selects nothing, else None
  try:
    movie_frames = [
        f for f in gv.select_frames(frames_text.value, frames)
        if f in set(frames)
    ]
    frames_msg = None if movie_frames or not frames else f'**{frames_text.value}** selects no frame: playing all'
  except ValueError as _e:
    movie_frames, frames_msg = [], f'{_e}: playing all'
  movie_frames = movie_frames or list(frames)
  frames_msg = frames_msg and mo.callout(mo.md(frames_msg), kind='warn')
  _tip = [
      f'The movie plays {len(movie_frames)} of {len(frames)} frames: {vp.frame_list(movie_frames)}'
      if frames else 'No frames to play', '', 'How to write it (frame numbers):'
  ] + [
      ' · '.join(f'{e} → {m}' for e, m in pair) for pair in (
          (('blank', 'every frame'), ('12', 'frame 12')),
          (('0:20', 'frames 0–19'), ('20:', 'frame 20 on')),
          (('::5', 'every 5th'), ('-10:', 'the last 10')),
          (('3,7,12', 'those'), ('0:60:5', 'every 5th of 0–59')),
      )
  ]
  frames_help = mo.md(
      vp.help_icon('&#10;'.join(html.escape(x, quote=True) for x in _tip)))
  return frames_help, frames_msg, movie_frames


@app.cell
def at_tools(drift_err, drifts_pick, log_pick, mo, mode_pick, qty_pick,
             ring_pick, static_pick, zoom_pick):
  # the line of controls under the header: what the movie shows, and (right) every frame of it at once in the charts
  _line = mo.hstack([
      mo.hstack([
          qty_pick, mode_pick, log_pick, zoom_pick,
          *([drifts_pick] if drifts_pick is not None else []), ring_pick
      ],
                justify='start',
                align='center',
                wrap=True,
                gap=0.8), static_pick
  ],
                    justify='space-between',
                    align='center',
                    gap=0.8)
  mo.vstack([
      _line,
      mo.callout(mo.md(f'No drift arrows: {drift_err}'), kind='warn')
  ]) if drift_err else _line
  return


@app.cell
def at_settings(
    bg_note,
    bg_opacity,
    blocks_pick,
    box_text,
    dark_pick,
    drift_by_species,
    drift_species_pick,
    frame_pick,
    frames_help,
    frames_msg,
    frames_text,
    ions_solid_pick,
    layers_pick,
    mirror_pick,
    mo,
    path_note,
    path_text,
    probe_text,
    reload_btn,
    run_pick,
    sim_pick,
    sync_btn,
    sync_note,
    theme_pick,
):
  # the settings drawer (the header's Settings): sections that fold
  def _section(title, items, shut=False):
    return (
        f'<details class="gkv-sec"{"" if shut else " open"}><summary>{title}</summary>'
        + mo.vstack([_x for _x in items if _x is not None]).text + '</details>')

  mo.Html(
      _section('Run', [
          sim_pick, run_pick, path_text, path_note,
          mo.hstack([reload_btn] + ([sync_btn] if sync_btn is not None else []),
                    justify='start'), sync_note
      ]) + _section('Movie', [
          frame_pick,
          mo.hstack([frames_text, frames_help], align='end', widths=[1, 0.05]),
          frames_msg, ions_solid_pick
      ]) + _section('Poloidal plane', [
          layers_pick, mirror_pick, blocks_pick,
          drift_species_pick if drift_by_species else None, bg_opacity, bg_note
      ]) + _section('Cells picked', [probe_text, box_text], shut=True) +
      _section('Look', [theme_pick, dark_pick]))
  return


@app.cell
def _(frame_pick, frames, gv, np, now, prefs, run):
  # the shown frame k, its fields (block -> quantity), the first and the previous frame's, its time; no frame (the
  # empty run): k None, no fields, no time
  k = int(frame_pick.value) if frames else None
  now['k'] = k
  prefs['frame'] = k
  fr, fr0, fr_prev, t_now = {}, {}, {}, np.nan
  if k is not None:
    fr = gv.frame(run, k)
    fr0 = gv.frame(run, frames[0])
    fr_prev = gv.frame(run, frames[max(frames.index(k) - 1, 0)])
    t_now = run.time(k)
  return fr, fr0, fr_prev, k, t_now


@app.cell
def _(cmp_hist, cmp_run, cmp_summ, gv, np, summ, vp):
  # the overlay: its frame nearest in time to each of the first run's (none where it has no frame within half a
  # frame spacing), and the first run's summary with its entries next to it ('cmp|<key>') for the live charts.
  # cmp_at(k): the overlay at frame k (None: no overlay)
  live_summ, _idx = summ, None
  if cmp_run is not None:
    _idx = gv.match_frames(summ['t'], cmp_summ['t'])
    live_summ = gv.Compared(summ, cmp_summ, _idx)

  def cmp_at(k):
    """The overlay (a viewer_plots.Cmp) at the first run's frame k: its matched frame, that frame's fields, the
    time between them."""
    if cmp_run is None:
      return None
    _row = [int(f) for f in summ['frames']].index(k)
    _j = int(_idx[_row])
    _kb = int(cmp_summ['frames'][_j]) if _j >= 0 else -1
    return vp.Cmp(cmp_run,
                  cmp_summ,
                  f'{cmp_run.sim} · {cmp_run.name}',
                  fr=gv.frame(cmp_run, _kb) if _kb >= 0 else None,
                  fr0=gv.frame(cmp_run, int(cmp_summ['frames'][0])),
                  k=_kb,
                  dt=float(cmp_summ['t'][_j] -
                           summ['t'][_row]) if _j >= 0 else np.nan,
                  hist=cmp_hist,
                  idx=_idx)

  return cmp_at, live_summ


@app.cell
def _(cmp_at, k):
  # the overlay at the shown frame (the header's numbers)
  cmp = cmp_at(k) if k is not None else None
  return (cmp, )


@app.cell
def at_note_boot(boot, cluster, frame_pick, mo, probe_text, qty_pick, run_pick,
                 sim_pick):
  # values from the launch view that no longer fit (after the cells that resolve them)
  _ = (sim_pick, run_pick, frame_pick, qty_pick, probe_text, cluster)
  mo.callout(mo.md('**Opened with changes:** ' + '; '.join(dict.fromkeys(boot['notes']))), kind='warn') \
      if boot['notes'] else None
  return


@app.cell
def at_header(blocks, cluster, cmp, cmp_err, cmp_pick, dt_hist, fr, frames, gv,
              html, k, mo, np, run, sim_pick, t_now, vp):
  # the header's line: the settings' button, what run this is, the shown frame's numbers (more under Details), a run to
  # draw over it, the cluster. Plain HTML: its buttons are movie_widget.PageShell's, its look viewer_plots.LAYOUT_CSS's
  def _pop(label, body, right=False):
    return (
        f'<details class="gkv-pop{" gkv-right" if right else ""}"><summary class="gkv-btn">{label}</summary>'
        f'<div class="gkv-panel">{body}</div></details>')

  def _head(name, numbers, compare):
    return mo.Html(
        '<div class="gkv-head"><button class="gkv-btn" data-gkv="settings" title="the run, the movie\'s frames, '
        'what the poloidal plane draws, the theme">☰ Settings</button>'
        '<span class="gkv-logo" role="img" aria-label="Gkeyll"></span>'
        f'<button class="gkv-name" data-gkv="settings" title="{html.escape(name)}: another run in the settings">'
        f'{html.escape(name)} ▾</button>{numbers}<span class="gkv-grow"></span>{compare}'
        '<button class="gkv-btn gkv-mid" data-gkv="link" title="the page\'s address, which reopens this view (without the '
        f'access token)">Copy link</button>{vp.cluster_badge(cluster) if cluster else ""}</div>'
    )

  # no frame shown (the empty run): the header's places, nothing in them
  mo.stop(k is None, _head('No simulation', '', ''))
  _, _, _, _desc = sim_pick.value
  _ts, _tu = vp.time_unit(run.time(frames[-1]))
  _ncell = sum(v.size
               for v in (fr[b][f'n_{run.species[0]}'] for b in range(run.nb)))
  _opt = run.options
  _bits = [
      f'run **{run.name}**',
      'half domain (reflecting midplane)' if run.layout.half else 'full domain',
      f'single-block run, {_ncell} cells'
      if run.single else f'{run.nb} blocks, {_ncell} cells',
      f'{len(frames)} frames, {run.time(frames[0]) * _ts:g}–{run.time(frames[-1]) * _ts:.4g} {_tu}'
  ]
  for _key in ('drifts', 'D_perp', 'D_profile_csv', 'D_edge', 'bgk_implicit'):
    if _key in _opt:
      _bits.append(f'{_key} = {_opt[_key].split("/")[-1]}')
  if run.flip:
    _bits.append('psi index grows inward in the files (rows shown inside out)')
  if run.contrary:
    _bits.append(
        f'blocks {vp.block_list(run.contrary)}: psi index against the topology (read reversed; Run tab)'
    )
  if blocks is not None:
    _bits.append(f'drawing blocks {vp.block_list(blocks)}')
  _td, _vd = dt_hist
  _dt_now = _vd[min(np.searchsorted(_td, t_now),
                    len(_vd) - 1)] if len(_vd) else np.nan
  _neg = int(
      sum((fr[b][f'n_{s}'] <= 0).sum() for b in range(run.nb)
          for s in run.species))
  _heat = [
  ]  # each target: its name, lambda_q and peak heat flux, the overlay's
  _cmp_tg = {
      t.name: t
      for t in cmp.run.layout.targets
  } if cmp is not None and cmp.fr is not None else {}
  for _tg in run.layout.targets:
    _q, _, _lam = gv.target_heat_flux(run, fr, _tg)
    _row = [
        _tg.name, f'{_lam:.2f} mm' if np.isfinite(_lam) else '–',
        f'{_q.max() / 1e6:.3g} MW/m²'
    ]
    if cmp is not None:
      _row.append('–')
      if _tg.name in _cmp_tg:
        _qb, _, _lb = gv.target_heat_flux(cmp.run, cmp.fr, _cmp_tg[_tg.name])
        if np.isfinite(_lb):
          _row[-1] = f'{_lb:.2f} mm, {_qb.max() / 1e6:.3g} MW/m²'
    _heat.append((float(_q.max()), _row))
  _over = []
  if cmp is not None:
    _ts2, _tu2 = vp.time_unit(run.time(frames[-1]))
    _over.append(
        mo.md(f'Drawn over it, in long dashes: {cmp.label}, ' + (
            f'its frame {cmp.k} at {(t_now + cmp.dt) * _ts2:.4g} {_tu2} ({cmp.dt * _ts2:+.3g} {_tu2} from '
            'the shown time)' if cmp.k >= 0 else
            f'no frame near {t_now * _ts2:.4g} {_tu2} (it spans {cmp.summ["t"][0] * _ts2:.4g}–'
            f'{cmp.summ["t"][-1] * _ts2:.4g} {_tu2}): nothing of it drawn at this frame'
        )))
  _files = f'{run.stem}-<what>_<frame>.gkyl' if run.single else f'{run.stem}_b<block>-<what>_<frame>.gkyl'
  _where = [f'**Simulation output:** `{run.path}/` (files `{_files}`)']
  # the geqdsk (shot, time, wall): the run's own, else viewer.json's for its simulation (gkview.geqdsk_path)
  _dis = gv.geqdsk_disagreement(run)
  if _dis is not None:
    _where.append(
        f"**geqdsk:** the run's own, `{_dis[0]}`; viewer.json names `{_dis[1]}` for {run.sim}: not used"
    )
  elif run.geqdsk and gv.geqdsk_named(run.path, run.options) is None:
    _where.append(
        f"**geqdsk:** `{run.geqdsk}`, viewer.json's for {run.sim} (the run's files name none)"
        + ('' if gv.geqdsk_path(run) else ': not found'))
  if cmp is not None:
    _where.append(f'**Overlay output:** `{cmp.run.path}/`')
  _cells = ['target', 'λq', 'peak heat flux'
            ] + (['the other run\'s'] if cmp is not None else [])
  _tr = lambda row, tag: '<tr>' + ''.join(  # noqa: E731
      f'<{tag}>{html.escape(_c)}</{tag}>' for _c in row) + '</tr>'
  _table = ('<table>' + _tr(_cells, 'th') +
            ''.join(_tr(_row, 'td')
                    for _, _row in _heat) + '</table>') if _heat else ''
  _details = (mo.md(
      f'**{run.title} · {run.sim}: {_desc}**\n\n' + ' · '.join(_bits)
  ).text + _table + mo.md(
      f'Cells with n ≤ 0 (all blocks, both species): {_neg}. Time step: {vp.small_time(_dt_now)}'
      + (f', latest {vp.small_time(_vd[-1])}' if len(_vd) else '') + '.').text +
              mo.md('<small>' + '<br>'.join(_where) + '</small>').text)
  _top = max(_heat) if _heat else None
  _numbers = (
      f'<span class="gkv-wide">Δt <b>{vp.small_time(_dt_now)}</b></span>' +
      (f'<span class="gkv-mid">peak heat flux <b>{_top[1][2]}</b> '
       f'{html.escape(_top[1][0].removesuffix(" target"))}</span>'
       if _top else '') +
      (f'<span class="gkv-warn" title="cells with n ≤ 0, all blocks, both species: hatched on the maps">{_neg} '
       f'cell{"s" if _neg != 1 else ""} n ≤ 0</span>' if _neg else '') +
      _pop('Details&nbsp;▾', _details))
  _compare = _pop(
      ('Compared with ' +
       html.escape(cmp.run.name)) if cmp is not None else '+ Compare a run',
      mo.vstack([
          mo.md('Draw another run over this one, in the charts:'), cmp_pick,
          *_over, *([mo.callout(mo.md(f'Not drawn: {cmp_err}'), kind='warn')]
                    if cmp_err else [])
      ]).text,
      right=True)
  _head(f'{run.title} · {run.sim}', _numbers, _compare)
  return


@app.cell
def at_movie(
    blocks,
    box_now,
    log_pick,
    mirror_on,
    mm,
    mo,
    mode_pick,
    movie_frames,
    now,
    pal,
    qty_pick,
    run,
    summ,
    zoom_pick,
):
  # the movie: every frame it plays sent to the page once, animated there (movie_widget.py)
  movie = mo.ui.anywidget(
      mm.Movie(run=run,
               data=mm.movie_data(run,
                                  summ,
                                  qty_pick.value,
                                  mode_pick.value,
                                  log_pick.value,
                                  movie_frames,
                                  blocks=blocks,
                                  mirror=mirror_on),
               look=mm.movie_look(pal),
               zoom=zoom_pick.value,
               frame=now['k'],
               probes=list(now['probe']),
               box_pick=box_now['page']))
  movie
  return (movie, )


@app.cell
def _(box_tr, movie):
  # the boxes' cells drawn over the movie (a rebuilt movie too), each box's in its colour; none: no box, or ones
  # postgkyl refused
  movie.widget.box_cells = [list(_bt.cells) for _bt in box_tr[0]]
  return


@app.cell
def _(bg_shown, mm, movie):
  # the device picture behind the movie, set on the widget: the switch and the opacity slider redraw it, no rebuild
  movie.widget.background = mm.background_ref(bg_shown)
  return


@app.cell
def _(movie, ring_pick):
  # the space-time panels' surface, set on the widget: a choice redraws them, no rebuild
  movie.widget.ring = int(ring_pick.value)
  return


@app.cell
def _(layers_shown, mm, movie):
  # the lines over the movie's cells, set on the widget: their switches redraw it, no rebuild
  movie.widget.layers = mm.layer_kinds(layers_shown)
  return


@app.cell
def _(drift_layer, movie, movie_frames):
  # the drift arrows over the movie's cells, set on the widget: a choice redraws it, no rebuild
  movie.widget.show_drifts(drift_layer, movie_frames)
  return


@app.cell
def _(
    box_now,
    get_box,
    movie,
    now,
    run,
    rz_seen,
    set_box,
    set_k,
    set_probe,
    set_rz,
    vp,
):
  # the page wrote its frame (playback paused, a scrub or a step), picked a cell or a box of cells or zoomed the
  # poloidal plane: the notebook follows
  if movie.widget.frame != now['k'] and movie.widget.frame in movie.widget.data[
      'frames']:
    set_k(movie.widget.frame)
  if tuple(movie.widget.probes) != now['probe']:
    now['probe'] = tuple(movie.widget.probes)[:vp.MAX_PICKS]
    set_probe(now['probe'])
  if dict(movie.widget.box_pick or {}) != box_now['page']:
    box_now['page'] = dict(movie.widget.box_pick or {})
    set_box(vp.page_boxes(run, get_box(), box_now['page']))
  if (movie.widget.rz_zoom or {}) != rz_seen['zoom']:
    rz_seen['zoom'] = dict(movie.widget.rz_zoom or {})
    set_rz(rz_seen['zoom'])
  return


@app.cell
def _(get_probe, k, movie, now, prefs, run, vp):
  # the notebook's slider moved or a cell was typed: the movie follows. Only on a change of the notebook's value:
  # this cell also re-runs when the page writes, before the notebook has taken the page's value (k still the old
  # one: pushing it would send the movie back)
  if now['seen'] != k:
    now['seen'] = k
    if movie.widget.frame != k:
      movie.widget.frame = k
  _p = get_probe()
  prefs['probe'] = vp.probe_cells_text(run, _p) or None
  if now['seen_probe'] != _p:
    now['seen_probe'] = now['probe'] = _p
    if tuple(movie.widget.probes) != _p:
      movie.widget.probes = list(_p)
  return


@app.cell
def _(frames, gv, mo, run):
  _ = frames  # rebuilt (new frames only) on reload
  summ = gv.summary(
      run,
      progress=lambda it, n: mo.status.progress_bar(
          it,
          total=n,
          title='Reading frames for the movie and the time traces',
          subtitle=f'{n} frames not cached yet',
          remove_on_exit=True))
  return (summ, )


@app.cell
def _(frames, gv, mo, owned_by, run, this_cell):
  # what sets the time step (gkview.dt_limits: postgkyl's gk_dt_limits), rebuilt in the background once the Time
  # traces tab asks for it (dt_start), the other tabs working meanwhile: get_dtlim() -> {'why': ..., 'running':
  # (done, total) or None} while there are none, then the limits. A new run, or new frames on reload: a new job (the
  # old one stops after its chunk; the frames done stay in its cache file)
  _ = frames
  _kept = gv.dt_kept(run)  # every frame already kept: no job
  get_dtlim, set_dtlim = mo.state(_kept or {
      'why': 'not rebuilt yet',
      'running': (0, len(frames))
  })
  _job, _cell = {'thread': None} if _kept else {}, this_cell()

  def _work():
    _me = mo.current_thread()

    def _progress(done, total):
      if done < total and not _me.should_exit:
        set_dtlim({
            'why': f'rebuilding: {done} of {total} frames',
            'running': (done, total)
        })

    try:
      _lim = gv.dt_limits(run, progress=_progress, stop=lambda: _me.should_exit)
    except Exception as _e:
      _lim = {'why': f'{type(_e).__name__}: {_e}', 'running': None}
    if not _me.should_exit:
      set_dtlim(_lim)

  def dt_start():
    """The rebuild started, once: its thread belongs to this cell, which runs again only for a new run or new frames
    (not to the tab that asked, made again as the rebuild goes)."""
    if 'thread' not in _job:
      with owned_by(_cell):
        _job['thread'] = mo.Thread(target=_work, daemon=True)
      _job['thread'].start()

  return dt_start, get_dtlim


@app.cell
def at_tabs(mm, mo, prefs):
  # the charts' tabs and menus; the open one is prefs['tab']'s at first, then the last clicked (the tabs' cell never
  # runs again: tab_bar.value changes)
  MENUS = [('Run', ['Options', 'Cells', 'Run']),
           ('Export', ['Static figure', 'Save & export'])]
  _tabs = [
      'Midplane profiles', 'Targets', 'Time traces', 'Probe', 'Balance & power',
      'Diffusivity'
  ]
  TABS = _tabs + [_t for _, _names in MENUS for _t in _names]
  prefs['tab'] = prefs['tab'] if prefs.get('tab') in TABS else TABS[0]
  tab_bar = mo.ui.anywidget(
      mm.TabBar(tabs=_tabs,
                menus=[list(_m) for _m in MENUS],
                value=prefs['tab']))
  tab_bar
  return TABS, tab_bar


@app.cell
def _(TABS, prefs, tab_bar):
  # the open tab
  _ = tab_bar.value
  open_tab = tab_bar.widget.value if tab_bar.widget.value in TABS else TABS[0]
  prefs['tab'] = open_tab
  return (open_tab, )


@app.cell
def _(
    bg_opacity,
    bg_shown,
    blocks,
    cmp_pick,
    curves_shown,
    dark_pick,
    dataclasses,
    drift_species_pick,
    drift_terms,
    drifts_pick,
    frames_text,
    get_box,
    get_probe,
    gv,
    k,
    layers_offer,
    layers_shown,
    log_pick,
    mirror_on,
    mirror_pick,
    mo,
    mode_pick,
    open_tab,
    os,
    path_text,
    prefs,
    qty_pick,
    ring_pick,
    run,
    run_pick,
    sim_pick,
    theme_pick,
    vp,
    vs,
    x_pick,
    zoom_pick,
):
  # the current view, also written to the page's address (a reload or a bookmark comes back to it)
  _p = get_probe()
  view = dict(
      sim=sim_pick.value[0] if sim_pick.value else None,
      run=run_pick.value,
      frame=k,
      qty=qty_pick.value,
      mode=mode_pick.value,
      log=bool(log_pick.value),
      zoom=zoom_pick.value,
      x=x_pick.value,
      theme=theme_pick.value
      if prefs.get('theme') else '',  # only a theme chosen: else the device's
      dark=bool(dark_pick.value),
      opacity=float(bg_opacity.value) if bg_opacity is not None else None,
      # what the poloidal plane draws: a key the run is not offered is None (nothing to draw)
      **{
          _k: _v if _k in layers_offer else None
          for _k, _v in dict(dataclasses.asdict(layers_shown),
                             background=bg_shown is not None).items()
      },
      mirror=mirror_on if mirror_pick is not None else None,
      # the drift arrows: None where the run is offered none
      drifts=','.join(drift_terms) if drifts_pick is not None else None,
      drift_species=drift_species_pick.value
      if drift_species_pick is not None and drift_terms else None,
      **dataclasses.asdict(curves_shown),
      tab=open_tab,
      ring=ring_pick.selected_key,
      frames=frames_text.value.strip(),
      probe=vp.probe_cells_text(run, _p),
      box=gv.box_picks_text(get_box()),
      blocks=vs.blocks_text(blocks),
      cmp=f'{cmp_pick.value[0]}/{os.path.basename(cmp_pick.value[1])}'
      if cmp_pick.value else '',
      path=path_text.value.strip())
  _qp = mo.query_params()  # a local: writing it re-runs no cell
  for _key, _v in view.items():
    _s = '' if _v is None else str(_v).lower() if isinstance(_v,
                                                             bool) else str(_v)
    if _s and _qp.get(_key) != _s:
      _qp[_key] = _s
    elif not _s and _key in _qp:
      del _qp[_key]
  return (view, )


@app.cell
def _(
    bg_shown,
    blocks,
    drift_layer,
    fr,
    fr0,
    fr_prev,
    k,
    layers_shown,
    log_pick,
    mirror_on,
    mode_pick,
    pal,
    qty_pick,
    run,
    rz_box,
    scale_pick,
    summ,
    vp,
    zoom_pick,
):

  def static_figure(title='', slide=None):
    """The map of the shown frame as a matplotlib figure (the Static figure tab, the figure export; slide: laid
        out for a slide, viewer_plots.SLIDE_SIZES), in the sidebar's view as the page shows it (zoomed: rz_box)."""
    _whole = scale_pick.value == 'whole run'
    return vp.map_figure(run,
                         fr,
                         fr0,
                         qty_pick.value,
                         mode_pick.value,
                         _whole,
                         log_pick.value,
                         summ if _whole else None,
                         zoom_pick.value,
                         pal=pal,
                         fr_prev=fr_prev,
                         title=title,
                         blocks=blocks,
                         box=rz_box,
                         slide=slide,
                         background=bg_shown,
                         mirror=mirror_on,
                         layers=layers_shown,
                         drifts=None if drift_layer is None else
                         (drift_layer, k))

  return (static_figure, )


@app.cell
def _(frames, mo):
  # Save & export: the view (a state file), the shown figure, a movie of the movie's frames (no frames, the empty
  # run: the figure and the movie buttons idle)
  state_name = mo.ui.text(label='save the view as',
                          placeholder='my_view (runs/states/<name>.json)',
                          full_width=True)
  save_view_btn = mo.ui.run_button(label='Save view')
  fig_name = mo.ui.text(label='figure file',
                        placeholder='automatic (runs/exports/<name>)',
                        full_width=True)
  fig_fmt = mo.ui.dropdown(['png', 'pdf', 'svg'], value='png', label='format')
  save_fig_btn = mo.ui.run_button(label='Save figure', disabled=not frames)
  movie_name = mo.ui.text(label='movie file',
                          placeholder='automatic (runs/exports/<name>.mp4)',
                          full_width=True)
  movie_fps = mo.ui.number(start=1, stop=60, step=1, value=10, label='frames/s')
  make_movie_btn = mo.ui.run_button(label='Make movie', disabled=not frames)
  static_btn = mo.ui.run_button(label='Make the static picture',
                                disabled=not frames)
  # the figure and the movie laid out for the page or for a slide (viewer_plots.SLIDE_SIZES: text >= 16 pt there)
  export_size = mo.ui.dropdown(
      {
          'the page': 'page',
          'a slide, full width': 'full',
          'a slide, half width (the poloidal plane)': 'half'
      },
      value='the page',
      label='laid out for')
  return (export_size, fig_fmt, fig_name, make_movie_btn, movie_fps, movie_name,
          save_fig_btn, save_view_btn, state_name, static_btn)


@app.cell
def _(gv, k, mode_pick, os, qty_pick, run):
  EXPORTS = os.path.join(gv.RUNS, 'exports')

  def out_path(name, default, ext, folder=EXPORTS):
    """A file name typed on the page: blank = default; relative = under folder; the extension added if missing."""
    name = (name or '').strip() or default
    if not name.lower().endswith('.' + ext):
      name += '.' + ext
    path = os.path.expanduser(name)
    return path if os.path.isabs(path) else os.path.join(folder, path)

  base_name = f"{run.sim.replace(' ', '').lower()}_{run.name}_{qty_pick.value}_{mode_pick.value}_frame{k}"
  return EXPORTS, base_name, out_path


@app.cell
def _(gv, mo, os, out_path, save_view_btn, state_name, view, vs):
  _cmd = vs.command_line(view)
  view_msg = mo.md('')
  if save_view_btn.value:
    _path = out_path(state_name.value,
                     'view',
                     'json',
                     folder=os.path.join(gv.RUNS, 'states'))
    try:
      vs.save_state(_path, view)
      view_msg = mo.callout(
          mo.md(f'Saved `{_path}`. Reopen with `./view.sh --state {_path}`'),
          kind='success')
    except OSError as _e:
      view_msg = mo.callout(mo.md(f'Not saved: {_e}'), kind='danger')
  view_cmd = mo.md(
      f'This view from the command line (in the study directory):\n\n```bash\n{_cmd}\n```\n\nThe '
      "page's address holds it too (a reload or a bookmark reopens it; the address also carries the "
      'access token, so do not share it while the server runs).')
  return view_cmd, view_msg


@app.cell
def _(base_name, export_size, fig_fmt, fig_name, k, mo, os, out_path,
      save_fig_btn, static_figure, traceback, vp):
  _slide = None if export_size.value == 'page' else export_size.value
  _stem = base_name + (f'_slide_{_slide}' if _slide else '')

  def _render(path=None):
    # save_figure either way: a slide's PNG dpi, the SVG naming the theme's fonts
    _fig = static_figure(slide=_slide)
    try:
      if path:
        return vp.save_figure(_fig, path)
      import tempfile
      with tempfile.TemporaryDirectory() as _d:
        return open(
            vp.save_figure(_fig, os.path.join(_d, f'figure.{fig_fmt.value}')),
            'rb').read()
    finally:
      vp.plt.close(_fig)

  fig_msg = mo.md('')
  if save_fig_btn.value:
    _path = out_path(fig_name.value, _stem, fig_fmt.value)
    try:
      os.makedirs(os.path.dirname(_path), exist_ok=True)
      fig_msg = mo.callout(mo.md(f'Saved `{_render(_path)}`'), kind='success')
    except Exception as _e:
      fig_msg = mo.callout(mo.md(
          f'**{type(_e).__name__}:** {_e}\n\n```\n{traceback.format_exc()}\n```'
      ),
                           kind='danger')
  fig_download = mo.download(data=lambda: _render(),
                             filename=f'{_stem}.{fig_fmt.value}',
                             disabled=k is None,
                             label=f'Download the figure ({fig_fmt.value})')
  return fig_download, fig_msg


@app.cell
def _(mo, run):
  # the picture of the run's grid (postgkyl's gk_tokamak_grid): every n-th flux surface and theta line. A dense grid
  # (a block over 40 flux surfaces) starts thinned to 30 or fewer in its densest block, at a round stride (the 2025
  # poster drew every ~10th), every theta line.
  _rows = max((nd.shape[0] - 1 for nd in run.nodes.values()), default=1)
  _psi = 1 if _rows <= 40 else next(
      (n for n in (2, 5, 10, 20, 50) if _rows <= 30 * n), 100)
  grid_psi = mo.ui.number(start=1,
                          stop=max(_rows, 1),
                          step=1,
                          value=_psi,
                          label='every n-th flux surface')
  grid_theta = mo.ui.number(start=1,
                            stop=64,
                            step=1,
                            value=1,
                            label='every n-th θ line')
  grid_fmt = mo.ui.dropdown(['png', 'pdf', 'svg'], value='png', label='format')
  grid_zoom = mo.ui.checkbox(value=True, label='zoomed as the poloidal plane')
  return grid_fmt, grid_psi, grid_theta, grid_zoom


@app.cell
def _(export_size, grid_fmt, grid_psi, grid_theta, grid_zoom, mo, pc, run,
      rz_box, vp):
  # postgkyl draws it (pgkyl_cmd.grid_image runs the command shown) when the button is clicked: a few seconds. Laid
  # out as export_size says: for a slide, postgkyl fits it in the slide's room (vp.SLIDE_SIZES) with text at SLIDE_PT
  _stride = (int(grid_psi.value), int(grid_theta.value))
  _box = rz_box if grid_zoom.value else None
  _title = f'{run.title} · {run.sim} · {run.name}'
  _slide = None if export_size.value == 'page' else export_size.value
  _size = {} if _slide is None else dict(figsize=vp.SLIDE_SIZES[_slide],
                                         fontsize=vp.SLIDE_PT)
  _file = (
      f"{run.sim.replace(' ', '').lower()}_{run.name}_grid_{_stride[0]}x{_stride[1]}"
      + ('_zoom' if _box is not None else '') +
      (f'_slide_{_slide}' if _slide else '') + f'.{grid_fmt.value}')
  grid_download = mo.download(data=lambda: pc.grid_image(
      run, _stride, _box, _title, grid_fmt.value, **_size),
                              filename=_file,
                              disabled=not run.nb,
                              label=f'Download the grid ({grid_fmt.value}, '
                              f'{vp.EXPORT_NAMES[export_size.value]})')
  grid_export = mo.vstack([
      mo.hstack([grid_psi, grid_theta, grid_fmt] +
                ([grid_zoom] if rz_box is not None else []),
                align='end',
                justify='start'),
      mo.
      md("_Each block in its region's colour (core, SOL, private flux) and labelled b<k>, a list of the blocks "
         "and their ψ × θ cells beside it; the separatrix dashed, the target plates heavy, a half domain's "
         "reflecting midplane dotted, the wall of the run's geqdsk. Flux surfaces are counted from the "
         "separatrix; block edges are always drawn. 1 and 1: every cell edge. For a slide, the legends go "
         "beside or under the plane, wherever the plane comes out largest; the list of blocks is left out "
         "when it would cost the plane over 30 % of its size (each block keeps its label)._"
         + (f' _{vp.zoom_note(_box)}_' if _box is not None else '')),
      grid_download,
      mo.md('The same picture from the command line:\n\n```bash\n' +
            pc.grid(run, _stride, _box, _title, _file, **_size) + '\n```'),
  ],
                          gap=0.4)
  return (grid_export, )


@app.cell
def _(
    base_name,
    bg_shown,
    blocks,
    drift_layer,
    export_size,
    fig_fmt,
    layers_shown,
    log_pick,
    make_movie_btn,
    mirror_on,
    mo,
    mode_pick,
    movie_fps,
    movie_frames,
    movie_name,
    os,
    out_path,
    pal,
    qty_pick,
    run,
    rz_box,
    static_btn,
    static_pick,
    summ,
    traceback,
    vp,
    x_pick,
    zoom_pick,
):
  movie_msg = mo.md(
      f'_{len(movie_frames)} frames (the settings\' movie frames), {movie_fps.value} frames/s: '
      f'{len(movie_frames) / max(movie_fps.value, 1):.1f} s; about '
      f'{0.3 * len(movie_frames):.0f} s to render._' +
      ('' if rz_box is None else f' _{vp.zoom_note(rz_box)}_'))
  if static_pick.value:  # the static picture: the shown quantity's values at the outboard midplane, by time
    _st = vp.static_frames(summ, movie_frames)
    _label = vp.gv.quantities(run)[qty_pick.value][0]
    movie_msg = mo.md(
        f'_{_label} at the outboard midplane (its values, whatever the mode), {vp.static_note(_st)}; as '
        f'{fig_fmt.value}, {vp.EXPORT_NAMES[export_size.value]}._')
  if static_pick.value and static_btn.value:
    _slide = None if export_size.value == 'page' else export_size.value
    _path = out_path(
        movie_name.value,
        base_name.rsplit('_frame', 1)[0] +
        f'_static_{movie_frames[0]}-{movie_frames[-1]}' +
        (f'_slide_{_slide}' if _slide else ''), fig_fmt.value)
    try:
      os.makedirs(os.path.dirname(_path), exist_ok=True)
      _fig = vp.static_profile_figure(
          run,
          _st,
          qty_pick.value,
          x_pick.value,
          pal,
          slide=_slide,
          title=f'{run.title} · {run.sim} · {run.name}')
      vp.save_figure(_fig, _path)
      vp.plt.close(_fig)
      _data = open(_path, 'rb').read()
      movie_msg = mo.vstack([
          mo.callout(mo.md(f'Saved `{_path}`'), kind='success'),
          mo.image(_data) if fig_fmt.value == 'png' else mo.md(''),
          mo.download(data=_data,
                      filename=os.path.basename(_path),
                      label='Download the picture')
      ])
    except Exception as _e:
      movie_msg = mo.callout(mo.md(
          f'**{type(_e).__name__}:** {_e}\n\n```\n{traceback.format_exc()}\n```'
      ),
                             kind='danger')
  if make_movie_btn.value and not static_pick.value:
    _slide = None if export_size.value == 'page' else export_size.value
    _path = out_path(
        movie_name.value,
        base_name.rsplit('_frame', 1)[0] +
        f'_{movie_frames[0]}-{movie_frames[-1]}' +
        (f'_slide_{_slide}' if _slide else ''), 'mp4')
    try:
      os.makedirs(os.path.dirname(_path), exist_ok=True)
      _label, _sym = vp.gv.quantities(run)[qty_pick.value][:2]
      vp.render_movie(
          run,
          summ,
          movie_frames,
          qty_pick.value,
          mode_pick.value,
          log_pick.value,
          zoom_pick.value,
          pal,
          _path,
          fps=int(movie_fps.value),
          blocks=blocks,
          box=rz_box,
          slide=_slide,
          background=bg_shown,
          mirror=mirror_on,
          layers=layers_shown,
          drifts=drift_layer,
          title=f'{run.title} · {run.sim} · {run.name} · {_label}',
          progress=lambda it, n: mo.status.progress_bar(
              it, total=n, title='Rendering the movie', remove_on_exit=True))
      _size = os.path.getsize(_path)
      _parts = [
          mo.callout(mo.md(f'Saved `{_path}` ({_size / 1e6:.1f} MB)'),
                     kind='success')
      ]
      if _size < 40e6:
        _data = open(_path, 'rb').read()
        _parts += [
            mo.video(_data, controls=True, loop=True),
            mo.download(data=_data,
                        filename=os.path.basename(_path),
                        mimetype='video/mp4',
                        label='Download the movie')
        ]
      movie_msg = mo.vstack(_parts)
    except Exception as _e:
      movie_msg = mo.callout(mo.md(
          f'**{type(_e).__name__}:** {_e}\n\n```\n{traceback.format_exc()}\n```'
      ),
                             kind='danger')
  return (movie_msg, )


@app.cell
def _(cmp_at, curves_shown, frames, gv, html, live_summ, mm, mo, movie_frames,
      now, np, pal, run, static_pick, summ, traceback, vp):
  # what the tabs are made of. Their charts follow the movie in the page, so each is built at the frame shown when it
  # is made (shown_now, read from `now`: no cell here re-runs when the frame changes) and kept while the movie moves;
  # only what shows one frame alone (the sheath, the cells' table, the static figure, a note on the frame) is made
  # again for a new frame, in the cells that read k
  def tab_row(*parts):
    """A tab's line of controls: UI elements and folds (tab_fold), side by side."""
    return mo.Html('<div class="gkv-row">' +
                   ''.join(_x if isinstance(_x, str) else mo.as_html(_x).text
                           for _x in parts) + '</div>')

  def tab_fold(label, body, about=False):
    """A chip that opens what it holds, across the line."""
    return (
        f'<details class="gkv-fold{" gkv-about" if about else ""}"><summary class="gkv-chip">{label}</summary>'
        f'{mo.as_html(body).text}</details>')

  def tab_about(text):
    return tab_fold('about', mo.md(f'<small>{text}</small>'), True)

  def tab_safe(build):
    """build, but a tab that fails says why, the traceback folded away, instead of breaking the page."""

    def _run_it():
      try:
        return build()
      except Exception as _e:
        return mo.vstack([
            mo.callout(mo.md(f'**{type(_e).__name__}:** {_e}'), kind='warn'),
            mo.accordion(
                {'traceback': mo.md(f'```\n{traceback.format_exc()}\n```')})
        ])

    return _run_it

  def clickable(fig, cmd):
    """A matplotlib figure that, clicked, shows its pgkyl command under it (no script: a <details>, the image its
    summary; one click on the command selects all of it). The image is a file the page fetches once (at_charts sends
    the tabs again as they change: their pictures stay where they are)."""
    _png, _w = vp.page_png(fig)
    _img = mo.image(_png, width=_w).text
    return mo.Html(
        '<details class="gkv-pg"><summary style="list-style: none; cursor: pointer" title="click: the pgkyl '
        f'command for this figure">{_img}</summary><div style="margin: 6px 0; font-size: 12px; opacity: 0.85">'
        '<b>pgkyl</b> (click the figure again to hide; one click on the command selects it)</div><pre style="'
        'white-space: pre; overflow-x: auto; font-size: 11.5px; padding: 6px 8px; border-radius: 4px; border: 1px '
        f'solid var(--border, #8888); user-select: all">{html.escape(cmd)}</pre></details>'
    )

  def shown_now():
    """(k, its fields, the first frame's, its time, the overlay there): the frame the notebook shows now, which a
    chart is drawn at first (it follows the movie after)."""
    _k = now['k']
    if _k is None:  # the empty run
      return None, {}, {}, np.nan, None
    return _k, gv.frame(run, _k), gv.frame(run,
                                           frames[0]), run.time(_k), cmp_at(_k)

  def live_chart(fig, chart, extra=None):
    """A chart that follows the movie in the page (its profiles, target curves and time cursors), the kernel idle;
    its y axes span the movie's frames; its toolbar downloads it for a slide (<run>_<chart>_frame<k>_slide_*.png,
    k the frame it shows); a zoom on it is kept by the next chart of its kind (chart). Its curves: those the
    settings' switches show (viewer_plots.shown_curves), the slides too; none, a note. extra: per-frame entries the
    summary does not hold (the box's profiles), on its frames."""
    _shown = vp.shown_curves(fig, curves_shown)
    if _shown is None:
      return mo.callout(mo.md(
          f'Nothing to draw here: {vp.hidden_note(fig, curves_shown)} among the curves.'
      ),
                        kind='neutral')
    _name = f"{run.sim.replace(' ', '').lower()}_{run.name}_{chart}_frame{{frame}}"
    _summ = gv.WithEntries(live_summ, extra) if extra else live_summ
    return mo.ui.anywidget(
        mm.live_plot(_shown, _summ, now['k'], movie_frames, pal, _name, chart))

  # static (the settings' switch): the profile charts draw every movie frame (the summary's), coloured by time
  over_frames = vp.static_frames(summ,
                                 movie_frames) if static_pick.value else None
  static_note = [
      mo.md(f'<small>Static: {vp.static_note(over_frames)}.</small>')
  ] if over_frames is not None else []
  # each tab's contents last shown (tab name -> HTML), for at_charts to keep in its place while it is made again
  tab_kept = {}
  return (clickable, live_chart, over_frames, shown_now, static_note, tab_about,
          tab_fold, tab_kept, tab_row, tab_safe)


@app.cell
def _(fetch_btn, fetch_log, flux_cm, gv, HERE, mo, os, run, subprocess, th,
      th_note):

  def fetch_items():
    """The Fetch button where the shot has no Flux copy yet (no data, the workflow's copy without beam power, or a
    copy fetched before TRANSP was added)."""
    _items = []
    if fetch_log is not None:
      _rc, _out = fetch_log
      _items.append(
          mo.accordion({
              f'fetch {"done" if _rc == 0 else f"FAILED (exit {_rc})"}: log':
              mo.plain_text(_out)
          }))
    if (th is not None and th.pnb is not None
        and th.transp_why is not None) or not run.shot:
      return _items  # (no shot, as the empty run's: nothing to fetch)
    _why = (
        f'No Thomson data for shot {run.shot} here{f" ({th_note})" if th_note else ""}.'
        if th is None else
        f'Shot {run.shot}: the workflow\'s copy, without beam power (no flattop) or TRANSP.'
        if th.pnb is None else
        f'Shot {run.shot}: fetched before TRANSP was added to the fetch.')
    if flux_cm and subprocess.run([
        'bash', os.path.join(HERE, 'fetch_flux.sh'), '--check', flux_cm
    ]).returncode == 0:
      return _items + [
          mo.hstack([mo.md(_why), fetch_btn], justify='start', align='center')
      ]
    _how = (
        'The Flux login has closed (the laptop\'s connection dropped?): restart `./view.sh --flux`.'
        if flux_cm else
        'Start the viewer with `./view.sh --flux` (one Flux login, password + Duo) to fetch it from '
        f'here, or on the laptop: `GK_VIEWER_DATA={gv.DATA} bash <(ssh perlmutter cat {HERE}/fetch_flux.sh) '
        f'{run.shot}`.')
    return _items + [mo.callout(mo.md(f'{_why} {_how}'), kind='neutral')]

  return (fetch_items, )


@app.cell
def _(th, th_pick):
  # the measured profiles' window: (th, t0, t1) on the times th_pick gives; none without measured profiles
  measured = None
  if th is not None:
    _t0, _t1 = (th.frame_time(v / 1e3) for v in th_pick.value)
    measured = (th, _t0, _t1)
  return (measured, )


@app.cell
def _(Lazy, live_chart, measured, pal, run, vp):

  def _build():
    _th, _t0, _t1 = measured
    return live_chart(
        vp.thomson_timeline(_th, _t0, _t1, run.eq_ms / 1e3, pal=pal), 'thomson')

  chart_thomson = Lazy(_build)
  return (chart_thomson, )


@app.cell
def _(blocks, ions_solid_pick, Lazy, live_chart, measured, over_frames, pal,
      run, shown_now, vp, x_pick):

  def _build():
    _k, _fr, _fr0, _, _cmp = shown_now()
    return live_chart(
        vp.profiles_figure(run,
                           _fr,
                           _fr0,
                           f'frame {_k}',
                           x_pick.value,
                           pal=pal,
                           measured=measured,
                           cmp=_cmp,
                           blocks=blocks,
                           static=over_frames,
                           ions_solid=ions_solid_pick.value),
        'midplane_profiles')

  chart_profiles = Lazy(_build)
  return (chart_profiles, )


@app.cell
def _(Lazy, live_chart, mode_pick, pal, qty_pick, run, shown_now, summ, vp,
      x_pick):

  def _build():
    return live_chart(
        vp.history_figure(run,
                          summ,
                          qty_pick.value,
                          mode_pick.value,
                          shown_now()[3],
                          x_pick.value,
                          pal=pal), 'midplane_history')

  chart_history = Lazy(_build)
  return (chart_history, )


@app.cell
def _(chart_history, chart_profiles, chart_thomson, curves_pick, fetch_items,
      Lazy, measured, mo, run, shown_now, static_note, tab_about, tab_fold,
      tab_row, tab_safe, th_pick, vp, x_pick):

  def _build():
    _chips = [curves_pick, x_pick]
    if measured is not None:  # the measured profiles: on the settings' experiment switch, as every curve of theirs
      _th, _t0, _t1 = measured
      _chips = [
          tab_fold(f'measured: {_t0 * 1e3:.0f}–{_t1 * 1e3:.0f} ms',
                   mo.vstack([th_pick, chart_thomson()])), *_chips,
          tab_about(vp.measured_note(run,
                                     shown_now()[1], _th, _t0, _t1))
      ]
    return mo.vstack(fetch_items() + [
        tab_row(*_chips),
        chart_profiles(),
        *static_note,
        chart_history(),
    ])

  tab_profiles = Lazy(tab_safe(_build))
  return (tab_profiles, )


@app.cell
def _(blocks, Lazy, live_chart, over_frames, pal, run, shown_now, summ, vp):

  def _build():
    _, _fr, _, _t, _cmp = shown_now()
    return live_chart(
        vp.targets_figure(run,
                          _fr,
                          summ,
                          _t,
                          pal=pal,
                          cmp=_cmp,
                          blocks=blocks,
                          static=over_frames), 'targets')

  chart_targets = Lazy(_build)
  return (chart_targets, )


@app.cell
def _(blocks, chart_targets, curves_pick, gv, k, Lazy, live_chart, mo, pal, run,
      static_note, tab_about, tab_row, tab_safe, vp):
  # the sheath entrance is of one frame (the shown one's, or the last before it with the files): made again for each
  def _build():
    _sh = gv.sheath_profiles(
        run,
        k)  # the sheath entrance at the plates (Churchill 2017, Figs. 5 and 6)
    _sheath = [
        live_chart(vp.sheath_figure(run, _sh, pal=pal, blocks=blocks),
                   'sheath'),
        mo.md(vp.sheath_note(run, _sh))
    ] if _sh['frame'] is not None else [
        mo.callout(mo.md(vp.sheath_note(run, _sh)), kind='neutral')
    ]
    return mo.vstack([
        tab_row(
            curves_pick,
            tab_about(
                'λq: the midplane width holding 63 % of the parallel heat flux reaching the target, each SOL '
                'flux surface placed at its midplane radius (DPP 2025 definition, as on the progress posters). '
                'Heat flux: q_par = sum over species of m (M3par + M3perp) / 2, cell average in the plate cell. '
                'The total power to each target: the Balance & power tab.' +
                (' Where a leg\'s SOL never reaches Z = 0, its surfaces sit at their distance along the plate from '
                 'its inner corner (no λq there).' if vp.
                 targets_along(run, blocks) else ''))),
        chart_targets(),
        *static_note,
        mo.md('#### The sheath entrance'),
        *_sheath,
    ])

  tab_targets = Lazy(tab_safe(_build))
  return (tab_targets, )


@app.cell
def _(blocks, dt_hist, fenergy, integ, Lazy, live_chart, pal, run, shown_now,
      summ, vp):

  def _build():
    _, _, _, _t, _cmp = shown_now()
    return live_chart(
        vp.timetraces_figure(run,
                             summ,
                             dt_hist,
                             integ,
                             fenergy,
                             _t,
                             pal=pal,
                             cmp=_cmp,
                             blocks=blocks), 'time_traces')

  chart_traces = Lazy(_build)
  return (chart_traces, )


@app.cell
def _(dt_hist, get_dtlim, Lazy, live_chart, pal, run, shown_now, vp):

  def _build():
    return live_chart(
        vp.dtlimits_figure(run, get_dtlim(), dt_hist, shown_now()[3], pal=pal),
        'dt_limits')

  chart_dtlim = Lazy(_build)
  return (chart_dtlim, )


@app.cell
def _(chart_dtlim, chart_traces, curves_pick, dt_start, get_dtlim, k, Lazy, mo,
      run, tab_about, tab_row, tab_safe, vp):
  # the note on what sets the step is of the shown frame: made again for each; the limits, rebuilt in the background
  # (dt_start), as they come
  def _build():
    dt_start()
    _lim = get_dtlim()
    if not _lim['why']:
      _dt = [chart_dtlim(), mo.md(vp.dtlimits_note(run, _lim, k))]
    elif _lim['running'] is not None:
      _dt = [
          mo.callout(mo.md(
              f'Rebuilding what sets the time step at each frame (postgkyl\'s gk_dt_limits), in the background: '
              f'{_lim["running"][0]} of {_lim["running"][1]} frames so far, kept for the next time. The other '
              'tabs work meanwhile.'),
                     kind='neutral')
      ]
    else:
      _dt = [mo.callout(mo.md(f'Not rebuilt: {_lim["why"]}.'), kind='neutral')]
    return mo.vstack([
        tab_row(
            curves_pick,
            tab_about(
                'Region changes, relative to the first frame: the density\'s volume mean over the region, and the '
                'temperature\'s mean over its particles.')),
        chart_traces(),
        mo.md('#### What sets the time step'),
        *_dt,
    ])

  tab_traces = Lazy(tab_safe(_build))
  return (tab_traces, )


@app.cell
def _(box_tr, curves_pick, get_probe, gv, Lazy, live_chart, mo, over_frames,
      pal, run, shown_now, static_note, summ, tab_row, tab_safe, vp):

  def _box():
    # the boxes of cells' profiles along psi and theta (postgkyl's: one box, or several compared), over the probed
    # cells' time traces
    _trs, _errs = box_tr
    _out = [
        mo.callout(mo.md('No box profiles for ' + '; '.join(_errs)),
                   kind='warn')
    ] if _errs else []
    if not _trs:
      return _out
    _note = mo.md(vp.box_note(run, _trs, pal))
    if all(_bt.shape == (1, 1) for _bt in _trs):
      return _out + [
          _note,
          mo.callout(mo.md(
              'A box of one cell has no profile: click the cell for its time traces.'
          ),
                     kind='neutral')
      ]
    _extra = {}
    for _n, _bt in enumerate(_trs):
      _extra.update(_bt.on(summ['frames'], gv.box_tag(_n)))
    return _out + [
        _note,
        live_chart(vp.box_figure(
            run, _trs, shown_now()[0], pal=pal, static=over_frames),
                   'box',
                   extra=_extra), *static_note
    ]

  def _build():
    _cs = get_probe()
    _, _, _, _t, _cmp = shown_now()
    if not _cs:
      return mo.vstack(_box() + [
          mo.callout(mo.md(
              'Click a cell in the movie (poloidal plane, strips or the space-time strip), or '
              'type block,i,j in the settings; Ctrl-click (⌘-click) another to compare them. A box of cells: '
              'Alt-drag from a cell to another, Alt-click a cell for its whole ψ line (Alt-Shift-click: its θ '
              'line), or type it in the settings; with Ctrl (⌘) as well, one more box to compare.'
          ),
                     kind='neutral')
      ])
    return mo.vstack([tab_row(curves_pick)] + _box() + [
        mo.md(vp.probe_note(run, _cs, _cmp, pal)),
        live_chart(vp.probe_figure(run, summ, _cs, _t, pal=pal, cmp=_cmp),
                   'probe')
    ])

  tab_probe = Lazy(tab_safe(_build))
  return (tab_probe, )


@app.cell
def _(curves_pick, gv, Lazy, live_chart, mo, pal, run, shown_now, summ, tab_row,
      tab_safe, vp):

  def _build():
    _, _, _, _t, cmp = shown_now()
    try:
      _B = gv.balance(run, summ['t'])
      _Bb = gv.balance(cmp.run, cmp.summ['t']) if cmp is not None else None
    except RuntimeError as _e:
      return mo.callout(mo.md(str(_e)), kind='warn')
    if _B is None:
      return mo.callout(mo.md(
          'This run wrote no integrated diagnostics (no fdot_integrated_HamiltonianMoments or '
          'fdot_integrated_moms).'),
                        kind='neutral')
    _cfig, _cnotes = vp.conservation_figure(run,
                                            _B,
                                            _t,
                                            pal=pal,
                                            cmp=cmp,
                                            B_cmp=_Bb)
    _fig = vp.balance_figure(run, _B, _t, pal=pal, cmp=cmp, B_cmp=_Bb)[0]
    # the last sample (none: the empty run, no numbers to give)
    _i = len(_B['E']['t']) - 1
    _tg = ', '.join(f"{name} {v['power'][-1] * 2 * vp.np.pi / 1e6:.3g} MW"
                    for name, v in _B['targets'].items())
    _share = sum(v['power'][-1] for v in _B['targets'].values()
                 ) / _B['E']['out'][_i] * 100 if _i >= 0 else vp.np.nan
    return mo.vstack([
        tab_row(curves_pick),
        mo.
        md('#### Conservation: the particle and energy budgets over each interval between frames'
           ),
        live_chart(_cfig, 'conservation'),
        mo.
        md(f"Imbalance (sources − boundary losses − content gained, of the largest), typical (median, signed) "
           f"and largest over the run: {'; '.join(_cnotes)}.")
        if _cnotes else mo.md(''),
        mo.md('#### The budgets\' terms, and the power to each target'),
        live_chart(_fig, 'balance'),
        mo.
        md(f"At {_B['E']['t'][_i] * vp.time_unit(_B['t'])[0]:.4g} {vp.time_unit(_B['t'])[1]}: source "
           f"{_B['E']['src'][_i] * gv.full_device(run) / 1e6:.3g} MW (whole device); targets: {_tg} "
           f"({_share:.0f} % of all boundary energy losses; the rest leaves through the radial walls)."
           ) if _i >= 0 else mo.md(''),
        mo.callout(mo.md(
            '**Reading the conservation chart.** Each point is one interval between output frames: what the '
            'sources put in, less what left the simulated region, less what the content gained, as a share of '
            'the largest of the three (log axis). Dotted: machine precision, the most that rounding alone can '
            'leave; a budget on it or below conserves exactly. Dashed, where it shows: the part lost between '
            'the blocks. What leaves a block through a face it shares with another should enter that other '
            'one. Particles do, to rounding, with drifts off; not with them on, as each block has its own '
            'potential on the face. The rest of the particles\' imbalance is the collision operator\'s, from '
            'cells whose density or temperature goes negative (2026-12-10). Spikes mark events (Sim 2\'s heat '
            'burst at 85 µs). Energy closes in the 2025 re-run\'s prod (−0.04 % typical, at most 6 %), not in '
            'Sim 1\'s production (+9 %), Sim 2\'s (−41 %) or the 2025 coll_c runs (−21 %); the field-energy '
            'term is not why (≤ 1e3 W/rad against residuals of 1e4–1e5). Not understood yet; do not read it as '
            'a physical loss. Definitions: source energy '
            '= Σ m M2 / 2 of the source (this driver integrates the source\'s M0M1M2 moments; postgkyl\'s '
            'gk_balance takes the same, with --source_moments M0M1M2 for an older library\'s file, whose name '
            'does not say which moments it holds); '
            'losses and rate of change = the Hamiltonian moments of the boundary fluxes and of ∂f/∂t, minus the '
            'field-energy rate. The diagnostics are per radian: ×2π for each target\'s ring, ×2π×2 for a half '
            'domain\'s whole device (checked on Sim 2: its source × 4π is its set particle rate).'
        ),
                   kind='neutral'),
    ])

  tab_balance = Lazy(tab_safe(_build))
  return (tab_balance, )


@app.cell
def _(bg_shown, blocks, clickable, curves_pick, gv, layers_shown, Lazy,
      live_chart, mirror_on, mo, pal, pc, run, rz_box, shown_now, tab_row,
      tab_safe, vp, x_pick, zoom_pick):

  def _build():
    # the anomalous diffusivity the run used (gkview.diffusivity): at the midplane, and in every cell
    cmp = shown_now()[4]
    _D = gv.diffusivity(run)
    _Db = gv.diffusivity(cmp.run) if cmp is not None else None
    _items = [
        tab_row(curves_pick, x_pick),
        mo.
        md(f'**{run.name}:** {"D from " if _D["kind"] == "file" else "a uniform D, from " if _D["kind"] else ""}'
           f'{_D["source"]}.')
    ] if run.nb else []  # (the empty run: no D, the chart's places below)
    if _Db is not None:
      _items.append(
          mo.
          md(f'**{cmp.label}** (overlay): {"D from " if _Db["kind"] == "file" else "a uniform D, from " if _Db["kind"] else ""}{_Db["source"]}.'
             ))
    if run.nb and not _D['kind'] and not (_Db and _Db['kind']):
      return mo.vstack(_items + [
          mo.callout(mo.md(
              'Nothing to draw. A driver that writes the diffusivity (`anomalous_diffusion.write_diagnostics = '
              'true`: one `<species>_anom_diff_0.gkyl` per block) puts the D it used in the run\'s own files.'
          ),
                     kind='neutral')
      ])
    try:
      _items.append(
          live_chart(
              vp.diffusivity_figure(run,
                                    _D,
                                    x_pick.value,
                                    pal=pal,
                                    cmp=cmp,
                                    D_cmp=_Db,
                                    blocks=blocks), 'diffusivity'))
    except ValueError as _e:
      _items.append(mo.callout(mo.md(str(_e)), kind='neutral'))
    if _D['kind']:
      for _s in (list(_D['species'])[:1]
                 if _D['same'] else list(_D['species'])):
        _fig = vp.diffusivity_map(run,
                                  _D,
                                  zoom_pick.value,
                                  pal=pal,
                                  blocks=blocks,
                                  box=rz_box,
                                  species=_s,
                                  background=bg_shown,
                                  mirror=mirror_on,
                                  layers=layers_shown)
        _items.append(
            clickable(
                _fig,
                pc.diffusivity_maps(run, _s, blocks)
                if _D['kind'] == 'file' else
                f'# no pgkyl equivalent: no anom_diff file, a uniform D ({_D["source"]})'
            ))
        vp.plt.close(_fig)
    _items.append(
        mo.
        md('<small>D is the driver\'s `D_profile` at each cell corner (a node), as the solver used it. Where the run '
           'wrote `anom_diff` (D × gˣˣJ, the library\'s product of the two p = 1 expansions), it is divided back per '
           'cell here; the corner values then agree between neighbouring cells '
           + (f'(largest disagreement {_D["gap"]:.1e} of D)' if _D['kind'] ==
              'file' else '') +
           '. The midplane curve: those node values at Z = 0, core then SOL; the map: cell averages.</small>'
           ))
    return mo.vstack(_items)

  tab_diffusivity = Lazy(tab_safe(_build))
  return (tab_diffusivity, )


@app.cell
def _(Lazy, mo, os, pal, ro, run, shown_now, tab_safe, vp):

  def _build():
    # the options the run was started with, read with the driver's own source (run_options.py)
    if not run.path:  # the empty run: no files to read
      return mo.callout(mo.md(
          'No run. Here: the options a run was started with (its driver\'s sections, what each is and its '
          'default), every other option the driver reads, the files it was given, the overlay\'s options side '
          'by side, its jobs and what the driver reported while setting it up.'
      ),
                        kind='neutral')
    cmp = shown_now()[4]
    _v = ro.options_view(run)
    _items = []
    _bin = _v['binary']
    _src = ', '.join(f'`{os.path.basename(p)}`' for p in _v['sources'])
    _items.append(
        mo.
        md((f'**Driver:** `{_bin}`' +
            (f' on {_v["ranks"].group(1)} ranks' if _v['ranks'] else '') +
            f' (built {ro.when(_bin)}). '
            if _bin else '**Driver:** not found in the run\'s command file. ') +
           (f'What each option is and its default: the driver\'s source {_src} in '
            f'`{os.path.dirname(_v["sources"][0])}` (its struct comments and designated defaults)'
            +
            (', **edited after this binary was built** (its defaults may not be the run\'s; '
             'the values the run set are its own)' if _v['stale'] else '') +
            '.' if _v['sources'] else
            'No driver source next to the binary or in its package: the options without descriptions.'
            )))
    _set = [r for r in _v['rows'] if r['value']]
    _row = lambda r: dict(
        section=ro.short_section(r['section']),
        option=r['key'],
        value=ro.shown_value(r['value']),  # noqa: E731
        default=ro.shown_value(r['default']) if r['default'] else '–',
        meaning=r['what'] or '–')
    _set_rows = [
        dict(_row(r),
             note='= the default' if r['value'] == r['default'] else '')
        for r in _set
    ]
    _set_rows += [
        dict(section='(not read by this source)' if _v['sources'] else '–',
             option=k,
             value=ro.shown_value(v),
             default='–',
             meaning='set at launch; the driver source here does not read it'
             if _v['sources'] else '–',
             note='') for k, v in _v['unknown'].items()
    ]
    _items.append(
        mo.md(f'#### What this run set at launch ({len(_set_rows)} options)'))
    _items.append(
        mo.ui.table(
            _set_rows,
            selection=None,
            page_size=max(len(_set_rows), 1),
            show_column_summaries=False,
            # widths that fit the charts' column, the text wrapping in them: sized to their content, the last
            # two ran off its edge
            wrapped_columns=['section', 'value', 'default', 'meaning', 'note'],
            column_widths=dict(section=95,
                               option=120,
                               value=125,
                               default=95,
                               meaning=230,
                               note=95)) if _set_rows else mo.
        md('_No options recorded (no options_used.txt or command file)._'))
    _paths = [
        dict(option=k, path=v, exists='yes' if os.path.exists(v) else 'no')
        for k, v in _v['launch'].items() if str(v).startswith('/')
    ]
    if cmp is not None:  # side by side with the overlay run: what each used (set, else the default)
      _vb = ro.options_view(cmp.run)
      _side = vp.options_side_by_side(ro, _v, _vb)
      _nd = sum(r['compare'] == 'differs' for r in _side)
      _items.append(
          mo.md(
              f'#### Side by side with the overlay, {cmp.label}: {_nd} differ, '
              f'{len(_side) - _nd} the same'))
      _items.append(mo.md(vp.compare_legend(pal)))
      _items.append(
          mo.ui.table(
              _side,
              selection=None,
              page_size=max(len(_side), 1),
              show_column_summaries=False,
              wrapped_columns=['this_run', 'overlay', 'set_by'],
              column_widths=dict(
                  compare=75, option=130, this_run=200, overlay=200, set_by=120
              ),
              style_cell=vp.compare_style(pal)) if _side else mo.
          md('_Neither run records an option._'))
    _jobs = ro.jobs(run)
    _acc = {}
    if _v['rows']:
      _secs = {}
      for r in _v['rows']:
        _secs.setdefault(ro.short_section(r['section']), []).append(
            dict(
                option=r['key'],
                value=ro.shown_value(r['value']) if r['value'] else '(default)',
                default=ro.shown_value(r['default']) if r['default'] else '–',
                type=r['kind'],
                meaning=r['what'] or '–'))
      _acc[
          f'Every option the driver reads ({len(_v["rows"])}), by its own sections'] = mo.vstack(
              [
                  _x for _sec, _rs in _secs.items()
                  for _x in (mo.md(f'**{_sec}**'),
                             mo.ui.table(_rs,
                                         selection=None,
                                         page_size=len(_rs),
                                         wrapped_columns=['meaning']))
              ])
    if _paths:
      _acc[f'Files and directories it was given ({len(_paths)})'] = mo.ui.table(
          _paths, selection=None, page_size=len(_paths))
    if _jobs:
      _acc[f'Its jobs ({len(_jobs)}, restarts.log)'] = mo.ui.table(
          _jobs, selection=None, page_size=len(_jobs))
    _log, _rep, _tagged = ro.startup_report(run)
    if _rep:
      _acc[f'What the driver reported while setting up ({_log}, every line once' +
           (f'; {_tagged} tagged library diagnostics left out' if _tagged else '') + ')'] = \
          mo.plain_text('\n'.join(_rep))
    if _acc:
      _items.append(mo.accordion(_acc, multiple=True))
    return mo.vstack(_items)

  tab_options = Lazy(tab_safe(_build))
  return (tab_options, )


@app.cell
def _(glob, gv, Lazy, mo, os, run, tab_safe, vp):

  def _build():
    if not run.path:  # the empty run: no files to read
      return mo.callout(mo.md(
          'No run. Here: its directory, block layout (each block\'s region, role, cells, R and Z), targets, '
          'options_used.txt, command.txt, restarts.log and the end of its slurm output.'
      ),
                        kind='neutral')
    _lay = run.layout
    _role = {}
    for _st in _lay.strips:  # each item's segment: a SOL block's own, the block under it 'under the ...'
      for _b, _x0, _band in _st.items:
        _seg = next((lab for xa, xb, lab in _st.segments if xa == _x0), '')
        _role.setdefault(_b, f'under the {_seg}' if _band == 'in' else _seg)
    _rows = [
        dict(
            block=b,
            region=' and '.join(vp.REGION_NAME[g] for g in ('core', 'sol', 'pf')
                                if gv.region_rows(run, b, g).stop >
                                gv.region_rows(run, b, g).start),
            role=_role.get(b, ''),
            cells=
            f'{run.nodes[b].shape[0] - 1} psi × {run.nodes[b].shape[1] - 1} theta',
            R=
            f'{run.nodes[b][..., 0].min():.3f}–{run.nodes[b][..., 0].max():.3f} m',
            Z=f'{run.nodes[b][..., 1].min():.3f}–{run.nodes[b][..., 1].max():.3f} m'
        ) for b in range(run.nb)
    ]
    _items = [
        mo.md(f'**{run.path}**'),
        mo.ui.table(_rows, selection=None, page_size=run.nb)
    ]
    _items.append(
        mo.md('Targets: ' + (', '.join(
            f'{t.name} (block {t.leg}, plate cell j = {t.j}, ' +
            (f'midplane radii from block {t.mid})' if t.
             mid is not None else 'placed along the plate: its chain never '
             'reaches Z = 0)')
            for t in _lay.targets) or 'none (no physical theta face off Z = 0)')
              ))
    _notes = []
    if run.single:
      _notes.append(
          'Single-block run: the gyrokinetic app\'s own files (no _b<k>, no topology), every face '
          'taken as physical' +
          (', theta closing on itself' if run.layout.region[0] == 'core' else ''
           ) + '.')
    if run.flip:
      _notes.append(
          'The files\' psi index grows inward: every block\'s rows are shown inside out (row 0 '
          'innermost); the cell table and the probe give the files\' own i.')
    if run.contrary:
      _notes.append(
          f'Blocks {vp.block_list(run.contrary)}: each one\'s psi index runs against the topology file: the '
          'block it names across a psi face lies against the block\'s other psi face, so the written '
          'topology joins faces that do not touch. Their rows are shown reversed, so that each '
          'lies where its nodes put it; the cell table and the probe give the files\' own i.'
      )
    for _b, _m in _lay.lcfs.items():
      _notes.append(
          f'Block {_b} holds closed and open field lines: rows 0-{_m - 1} close on themselves '
          f'(core), rows {_m}-{run.nodes[_b].shape[0] - 2} end on the sheath at its theta ends (the '
          'range its sheath boundary condition\'s files cover: SOL, its two targets).'
      )
    if _notes:
      _items.append(mo.md(' '.join(_notes)))
    if run.options:
      _items.append(
          mo.accordion({
              'options_used.txt':
              mo.ui.table(
                  [dict(option=a, value=b) for a, b in run.options.items()],
                  selection=None,
                  page_size=40)
          }))
    _logs = {}
    for _name in ('command.txt', 'restarts.log'):
      _p = os.path.join(run.path, _name)
      if os.path.exists(_p):
        _logs[_name] = mo.plain_text(open(_p).read())
    _outs = sorted(glob.glob(os.path.join(run.path, 'slurm-*.out')),
                   key=os.path.getmtime)
    if _outs:
      _tail = open(_outs[-1], errors='replace').read().splitlines()[-30:]
      _logs[f'{os.path.basename(_outs[-1])} (last 30 lines)'] = mo.plain_text(
          '\n'.join(_tail))
    if _logs:
      _items.append(mo.accordion(_logs))
    return mo.vstack(_items)

  tab_run = Lazy(tab_safe(_build))
  return (tab_run, )


@app.cell
def _(blocks, fr, fr0, Lazy, mo, qty_pick, run, tab_safe, vp):
  # the cells' table is of the shown frame: made again for each
  def _build():
    return mo.ui.table(vp.cell_rows(run, fr, fr0, qty_pick.value,
                                    blocks=blocks),
                       page_size=20,
                       selection=None)

  tab_cells = Lazy(tab_safe(_build))
  return (tab_cells, )


@app.cell
def _(blocks, clickable, frames, k, Lazy, mo, mode_pick, pc, qty_pick, run,
      rz_box, scale_pick, static_figure, tab_safe, vp):
  # the static figure is of the shown frame: made again for each
  def _build():
    _fig = static_figure()
    _m = mode_pick.value
    _ref = None if _m == 'value' or k is None else frames[
        0] if _m == 'change' else frames[max(frames.index(k) - 1, 0)]
    _out = clickable(
        _fig,
        pc.blocks_maps(run, qty_pick.value, k, blocks, _m, _ref)
        if run.nb else '# no run: no files to load')
    vp.plt.close(_fig)
    return mo.vstack([
        scale_pick,
        mo.md('<small>Click the figure for its pgkyl command.' +
              ('' if rz_box is None else ' ' + vp.zoom_note(rz_box)) +
              '</small>'), _out
    ])

  tab_static = Lazy(tab_safe(_build))
  return (tab_static, )


@app.cell
def _(export_size, fig_download, fig_fmt, fig_msg, fig_name, grid_export, Lazy,
      make_movie_btn, mo, movie_fps, movie_msg, movie_name, save_fig_btn,
      save_view_btn, state_name, static_btn, static_pick, tab_safe, view_cmd,
      view_msg):
  # Save & export shows the view (its command line) and the shown frame's figure: made again as they change
  def _build():
    return mo.vstack([
        mo.md('#### The view'),
        view_cmd,
        mo.hstack([state_name, save_view_btn], align='end', justify='start'),
        view_msg,
        mo.
        md('#### The figure, the grid and a movie, laid out for the page or a slide'
           ),
        export_size,
        mo.
        md('_A slide: 16:9, text 16 pt or more and lines 2 pt or more at the size given (full width 12 in, half '
           'width 6.2 in: the figure\'s poloidal plane alone, the grid\'s plane and its key); PNG at 300 dpi; an '
           'SVG names the theme\'s fonts. The charts of the other tabs: the two slide buttons in each chart\'s '
           'toolbar (top right)._'),
        mo.
        md('#### The figure (the Static figure tab\'s map of the shown frame)'),
        mo.hstack(
            [fig_name, fig_fmt, save_fig_btn], align='end', justify='start'),
        fig_msg,
        fig_download,
        mo.md(
            "#### The grid (the run's cells, each block in its region's colour)"
        ),
        grid_export,
        mo.
        md('#### The static picture (the shown quantity at the outboard midplane over the settings\' movie '
           'frames, coloured by time; the toolbar\'s static switch)'
           if static_pick.value else
           '#### A movie (the map over the settings\' movie frames, one colour scale)'
           ),
        mo.hstack([movie_name, static_btn] if static_pick.value else
                  [movie_name, movie_fps, make_movie_btn],
                  align='end',
                  justify='start'),
        movie_msg,
    ],
                     gap=0.6)

  tab_export = Lazy(tab_safe(_build))
  return (tab_export, )


@app.cell
def _(tab_balance, tab_cells, tab_diffusivity, tab_export, tab_options,
      tab_probe, tab_profiles, tab_run, tab_static, tab_targets, tab_traces):
  # each tab's contents (a Lazy: built the first time the tab is opened, then kept until what it shows changes, when
  # its cell makes a new one)
  tab_pages = {
      'Midplane profiles': tab_profiles,
      'Targets': tab_targets,
      'Time traces': tab_traces,
      'Probe': tab_probe,
      'Balance & power': tab_balance,
      'Diffusivity': tab_diffusivity,
      'Options': tab_options,
      'Cells': tab_cells,
      'Static figure': tab_static,
      'Save & export': tab_export,
      'Run': tab_run
  }

  def tab_page(name):
    """The contents of the tab of that name (built now if they are not yet)."""
    return tab_pages[name]()

  return tab_page, tab_pages


@app.cell
def at_charts(html, json, mo, open_tab, tab_kept, tab_page, tab_pages, TABS):
  # every tab built so far, each in its place, the open one shown: the tab bar shows a tab at once (it sets the page's
  # data-gkv-tab, which the rule here follows), with no kernel work and nothing sent for one built before. A tab whose
  # contents are made again (what it shows changed) keeps its last ones, dimmed, until it is opened and built anew:
  # the page leaves the parts that are the same as they are (its charts are not drawn again). A tab opened for the
  # first time is built here, its place saying so meanwhile
  tab_page(open_tab)
  _css = (
      '.gkv-tabpage { display: none; } .gkv-tabpage.gkv-stale { opacity: 0.5; }'
      + ''.join(
          f'html[data-gkv-tab={json.dumps(_t)}] .gkv-tabpage[data-gkv-page={json.dumps(_t)}] {{ display: block; }}'
          for _t in TABS))
  _slots = []
  for _t in TABS:
    _old = not tab_pages[_t].built
    if not _old:
      tab_kept[_t] = mo.as_html(tab_pages[_t]()).text
    _slots.append(
        f'<div class="gkv-tabpage{" gkv-stale" if _old else ""}" data-gkv-page="{html.escape(_t)}">'
        + tab_kept.get(
            _t,
            f'<p class="gkv-building"><small>Drawing the {html.escape(_t)} tab…</small></p>'
        ) + '</div>')
  mo.Html(f'<style>{_css}</style>' + ''.join(_slots))
  return


if __name__ == "__main__":
  app.run()
