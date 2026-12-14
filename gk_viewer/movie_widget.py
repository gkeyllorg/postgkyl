"""Browser-side movie of one run (gk_viewer.py). Every frame of one quantity is sent to the page once, as 8-bit colour
indices on a colour scale fixed over the whole run, and the page animates it on canvases: playback makes no kernel
round trips. (Stepping the notebook's own frame re-runs its cells, a PNG every ~0.3 s, and marimo dims the stale
outputs meanwhile: the fade between frames.)

Panels: the poloidal plane; every cell unrolled (the posters' strips); one flux surface of each strip against time
(space-time: a disturbance running along the field is a slanted streak, its slope the speed). The page writes its
frame back to the notebook when playback pauses or the frame is scrubbed or stepped, so the header and the charts
follow; the notebook's frame slider moves the movie too.

The data: the per-frame cache (gkview.summary, 'fld|<qty>' = every cell's cell average). 'Interpolate' blends
neighbouring frames for display only (it is labelled on the page).

Also the page's other parts drawn in the browser: the charts (LivePlot), the tabs' bar (TabBar), the header's buttons
(PageShell) and what the page loads once (PlotlyLoader, FontLoader, BackgroundLoader).
"""
import base64
import hashlib
import io

import anywidget
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import traitlets

import gkview as gv
import pgkyl_cmd as pc
import texlabel as tl
import viewer_plots as vp

NAN = 255  # colour index of a cell with no value (a temperature where n <= 0, 0/0 in a relative change)
# flux surfaces offered for the space-time panel: (label, region of the strip, position across it: 0 = its inner edge)
RINGS = [('SOL, next to the separatrix', 'sol', 0.0),
         ('SOL, middle', 'sol', 0.5), ('SOL, outermost', 'sol', 1.0),
         ('core / PF, next to the separatrix', 'in', 1.0),
         ('core / PF, innermost', 'in', 0.0)]


def _b64(a):
  return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode('ascii')


def _f4(o):
  """The page's copy of a figure's JSON (plotly's: numpy arrays as {'dtype', 'bdata'}), each float64 array as
    float32 where float32 holds every value to its full 7 digits (each finite one 0 or within float32's normal
    range): half the bytes, more digits than a chart or its 4-digit hover shows."""
  if isinstance(o, list):
    return [_f4(v) for v in o]
  if not isinstance(o, dict):
    return o
  if o.get('dtype') == 'f8' and isinstance(o.get('bdata'), str):
    a = np.frombuffer(base64.b64decode(o['bdata']), '<f8')
    m, f4 = np.abs(a[np.isfinite(a) & (a != 0)]), np.finfo(np.float32)
    if len(m) and (m.min() < f4.tiny or m.max() > f4.max):
      return o
    return dict(o, dtype='f4', bdata=_b64(a.astype('<f4')))
  return {k: _f4(v) for k, v in o.items()}


# The pgkyl box (pgkyl_cmd.py): under a chart or the movie, the commands for what was clicked, each with a Copy
# button; shared by Movie and LivePlot. Colours from marimo's own variables, so it follows the page's theme.
CMD_CSS = """
.gkv-cmd { display: none; margin: 8px 0 2px; border: 1px solid var(--border, #8888); border-radius: 6px;
  padding: 6px 10px 8px; font-size: 12px; background: var(--card, transparent); color: var(--foreground, inherit); }
.gkv-cmd.on { display: block; }
.gkv-cmd .hd { display: flex; align-items: center; gap: 8px; margin-top: 4px; }
.gkv-cmd .hd .what { flex: 1; opacity: 0.85; }
.gkv-cmd.folded > :not(:first-child) { display: none; }
.gkv-cmd button { cursor: pointer; border-radius: 4px; border: 1px solid var(--border, #8888); padding: 1px 8px;
  background: transparent; color: inherit; font: inherit; font-size: 11px; }
.gkv-cmd pre { margin: 3px 0 2px; padding: 6px 8px; overflow-x: auto; white-space: pre; font-size: 11.5px;
  line-height: 1.35; border-radius: 4px; background: var(--muted, #8881); user-select: all; }
"""
CMD_JS = r"""
// folds: with a button that folds it to its one title line (the movie's, which lies over the page: kept folded or not
// for the next ones, in this tab's sessionStorage)
function cmdBox(parent, folds) {
  const box = document.createElement('div');
  box.className = 'gkv-cmd';
  parent.append(box);
  const FOLD = 'gkv-cmd-folded';
  const fold = on => { box.classList.toggle('folded', on);
    try { sessionStorage.setItem(FOLD, on ? '1' : ''); } catch (e) { /* no storage here: open on a reload */ } };
  try { if (folds) box.classList.toggle('folded', sessionStorage.getItem(FOLD) === '1'); } catch (e) { /* none */ }
  async function copy(text, btn) {
    try { await navigator.clipboard.writeText(text); }
    catch (e) {   // no clipboard API (an http page that is not localhost): select and copy
      const ta = document.createElement('textarea'); ta.value = text; document.body.append(ta); ta.select();
      try { document.execCommand('copy'); } catch (e2) {} ta.remove();
    }
    btn.textContent = 'copied'; setTimeout(() => { btn.textContent = 'copy'; }, 1200);
  }
  return {
    // items: [{name, text}]; commands that are the same are shown once, their names joined
    show(items, title) {
      const merged = [];
      for (const it of items) { const m = merged.find(x => x.text === it.text);
        if (m) { if (!m.names.includes(it.name)) m.names.push(it.name); } else merged.push({ names: [it.name], text: it.text }); }
      box.innerHTML = '';
      const top = document.createElement('div'); top.className = 'hd';
      top.innerHTML = `<span class="what"><b>pgkyl</b> ${title || ''}</span>${folds ? '<button class="f"></button>' : ''}` +
        '<button class="x" title="close">close</button>';
      const f = top.querySelector('.f');
      if (f) { const name = () => { f.textContent = box.classList.contains('folded') ? 'show' : 'fold'; };
        f.onclick = () => { fold(!box.classList.contains('folded')); name(); }; name(); }
      top.querySelector('.x').onclick = () => box.classList.remove('on');
      box.append(top);
      for (const m of merged) {
        const hd = document.createElement('div'); hd.className = 'hd';
        const what = document.createElement('span'); what.className = 'what'; what.textContent = m.names.filter(Boolean).join(', ');
        const b = document.createElement('button'); b.textContent = 'copy'; b.onclick = () => copy(m.text, b);
        const pre = document.createElement('pre'); pre.textContent = m.text;
        hd.append(what, b); box.append(hd, pre);
      }
      box.classList.toggle('on', merged.length > 0);
    },
    hide() { box.classList.remove('on'); },
    isOn() { return box.classList.contains('on'); },
    el: box,
  };
}
"""

# the page fits the window here (viewer_plots.page_css): no scrolling but inside its columns
ONE_JS = r"""
const onePage = () => getComputedStyle(document.documentElement).getPropertyValue('--gkv-one').trim() === '1';
"""


def _hexes(cmap, n=255):
  return [
      '#%02x%02x%02x' %
      tuple(int(round(255 * c)) for c in cmap(i / (n - 1))[:3])
      for i in range(n)
  ]


def movie_look(pal):
  """Colours and font of the page for one look (light / dark): inks, accent, both colour tables."""
  div = LinearSegmentedColormap.from_list(f'div_{pal.name}', pal.div)
  return dict(surf=pal.surf,
              ink=pal.ink,
              ink2=pal.ink2,
              muted=pal.muted,
              grid=pal.grid,
              axis=pal.axis,
              accent=pal.accent or vp.tone('hlink'),
              elc=pal.elc,
              ion=pal.ion,
              font=vp.css_font(vp.theme_fonts(pal.theme)[0]),
              lut_seq=_hexes(colormaps[vp.SEQ]),
              lut_div=_hexes(div),
              nan=pal.grid,
              picks=[vp.pick_colour(pal, n) for n in range(vp.MAX_PICKS)])


def movie_data(run,
               summ,
               qty,
               mode='value',
               log=False,
               frames=None,
               blocks=None,
               mirror=False):
  """Everything the page needs for one quantity and mode (sent once; JSON with base64 arrays). frames: the frame
    numbers to play (default: all); changes stay relative to the run's first / the previous written frame. blocks:
    draw only these (None: all): the colour scale, the poloidal view and the strips are theirs. mirror: a half domain
    shown whole on the poloidal plane (viewer_plots.z_signs: the page draws each cell's mirror image too)."""
  label, _, _, scale, kind = gv.quantities(run)[qty]
  allf = [int(k) for k in summ['frames']]
  have = set(allf)
  frames = allf if frames is None else [
      int(k) for k in frames if int(k) in have
  ]
  if not frames and allf:  # (a run with no frame, the empty run, plays none)
    raise ValueError('no frame to play')
  rows = np.array([allf.index(k) for k in frames], int)
  V = vp.mode_values(summ[f'fld|{qty}'].astype(np.float64), rows, mode, kind,
                     scale)
  shown = vp.shown_blocks(run, blocks)
  sel = None if len(shown) == run.nb else set(shown)
  keep = gv.region_cells(run, shown)  # the drawn cells
  # one colour scale over the frames played (a per-frame scale would make colours jump between frames), and over
  # the drawn cells
  sc = vp.fixed_scale(run,
                      V[:, keep] if sel else V,
                      qty,
                      mode,
                      log,
                      step_first=(mode == 'step' and rows[0] == 0))
  norm, ticks, fmt, cblabel, cmap = (sc[x] for x in ('norm', 'ticks', 'fmt',
                                                     'label', 'cmap'))
  with np.errstate(invalid='ignore'):
    tt = np.ma.filled(norm(np.ma.masked_invalid(V)), np.nan)
  none = gv.unusable(qty, summ[f'fld|{qty}'][rows])
  idx = np.where(
      np.isfinite(tt) & ~none, np.clip(np.round(tt * 254), 0, 254),
      NAN).astype(np.uint8)
  extend = sc['extend']

  # geometry: every cell's four corners (cell_offsets order), lines, views
  off = gv.cell_offsets(run)
  quads = np.concatenate([np.zeros((0, 8))] + [
      np.stack([nd[:-1, :-1], nd[1:, :-1], nd[1:, 1:], nd[:-1, 1:]],
               axis=2).reshape(-1, 8)
      for nd in (run.nodes[b] for b in range(run.nb))
  ]).astype(np.float32)
  rnd = lambda a: [round(float(x), 5)
                   for x in np.asarray(a).ravel()]  # noqa: E731
  # cells as the regions their curved edges bound, where the run gives the curves (gkview.cell_polygons; else the
  # quadrilaterals): every cell's points, cell_offsets order; lines along cell edges, as curves (gkview.cell_edges):
  # the grid (every node row and column), the outlines, the separatrix
  edges = gv.cell_edges(run)
  poly = np.concatenate([
      p.reshape(-1, 2 * p.shape[2])
      for p in (gv.cell_polygons(run, b) for b in range(run.nb))
  ]).astype(np.float32) if edges[
      'curved'] and run.nb else None  # no block (the empty run): the quadrilaterals
  lines = [
      dict(kind='grid', pts=rnd(p)) for b in shown
      for p in (*edges['rows'][b], *edges['cols'][b])
  ]
  for b in shown:
    r, c = edges['rows'][b], edges['cols'][b]
    lines.append(
        dict(kind='outline',
             pts=rnd(np.concatenate([r[0], c[-1], r[-1][::-1], c[0][::-1]]))))
  for b, row in vp.separatrix_rows(run, blocks):  # its inner edge, or its LCFS
    lines.append(dict(kind='sep', pts=rnd(edges['rows'][b][row])))
  w = gv.wall(run)
  if w is not None:
    lines.append(dict(kind='wall', pts=rnd(w)))

  # strips: one rectangle per cell (x in cells, y in 0..8: core/PF 0-4, SOL 4-8), and the space-time rings
  strips, rings = [], [dict(label=lab, strips=[]) for lab, _, _ in RINGS]
  for st in gv.select_strips(run.layout, sel):
    rects, cells = [], []
    cols = [np.full(st.width, -1, np.int32) for _ in RINGS]
    for b, x0, band in st.items:
      nr, nt = run.nodes[b].shape[0] - 1, run.nodes[b].shape[1] - 1
      y0, h = gv.BANDS[band]
      for i in range(nr):
        for j in range(nt):
          rects += [x0 + j, y0 + h * i / nr, h / nr, 1.0 if nr <= 8 else 0.0]
          cells.append(off[b] + i * nt + j)
      m = run.layout.lcfs.get(b)
      for r, (_, rreg, frac) in enumerate(RINGS):
        # a ring's band: SOL rings on the SOL band (and on a one-band strip), core/PF rings on the band under it; a
        # block holding closed and open field lines: SOL rings on its rows from its LCFS on, the others under it
        if m is not None:
          lo, hi = (m, nr - 1) if rreg == 'sol' else (0, m - 1)
          row = lo + int(round(frac * (hi - lo)))
        elif (band in ('sol', 'all')) == (rreg == 'sol'):
          row = int(round(frac * (nr - 1)))
        else:
          continue
        cols[r][x0:x0 + nt] = off[b] + row * nt + np.arange(nt)
        rings[r].setdefault(
            'rows', {})[f'{len(strips)}:{x0}'] = [y0 + h * row / nr, h / nr]
    strips.append(
        dict(title=st.title,
             width=st.width,
             mirror_x=st.mirror_x,
             segments=st.segments,
             under=st.under,
             ylabels=[[lab, y] for lab, y in st.ylabels],
             sep=st.sep,
             rects=_b64(np.array(rects, np.float32)),
             cells=_b64(np.array(cells, np.int32))))
    for r in range(len(RINGS)):
      rings[r]['strips'].append(cols[r].tolist())

  # cells with n <= 0 (any species) or no usable value, per frame: hatched
  bad = none.copy()
  for s in run.species:
    bad |= summ[f'fld|n_{s}'][rows] <= 0
  if sel:
    drawn = np.zeros(bad.shape[1], bool)
    drawn[keep] = True
    bad &= drawn
  ts, tu = vp.time_unit(summ['t'])
  # pgkyl commands (pgkyl_cmd) for a click on a cell: the page fills in the block, the file's indices, the frame
  # and the frame a change is taken from ({ref}: the run's first frame, or the previous written one)
  pg = dict(blocks=[[
      int(off[b]),
      int(run.nodes[b].shape[0] - 1),
      int(run.nodes[b].shape[1] - 1)
  ] for b in range(run.nb)],
            flip=[run.reversed(b) for b in range(run.nb)],
            ref=None if mode == 'value' else [
                allf[0] if mode == 'change' else allf[max(r - 1, 0)]
                for r in rows.tolist()
            ],
            cell=pc.cell_value(run, '{b}', '{i}', '{j}', qty, '{frame}'),
            map=pc.block_map(run, '{b}', qty, '{frame}', mode,
                             None if mode == 'value' else '{ref}'),
            hist=pc.cell_history(run, '{b}', '{i}', '{j}', qty))
  return dict(
      frames=frames,
      tnum=[round(float(t) * ts, 6) for t in summ['t'][rows]],
      tunit=tu,
      ncell=int(V.shape[1]),
      idx=_b64(idx),
      cmap=cmap,
      cbar=dict(label=tl.plain(cblabel),
                ticks=[[float(norm(t)), fmt(t)] for t in ticks],
                extend=extend),
      quads=_b64(quads),
      lines=lines,
      grid_note=edges['note'],
      poly=_b64(poly) if poly is not None else '',
      poly_n=poly.shape[1] // 2 if poly is not None else 4,
      boxes={
          k: None if v is None else list(v)
          for k, v in vp.zoom_boxes(run, sel, mirror).items()
      },
      mirror=len(vp.z_signs(run, mirror)) == 2,
      rz=_b64(keep.astype(np.int32)),
      rz_note='' if sel is None else f' (blocks {vp.block_list(shown)})',
      st_caption=(
          'cell along the strip (θ): its SOL rows end on the sheath at both ends'
          if run.layout.lcfs else
          'cell along the strip: target → X point → … → target'
          if run.layout.targets else 'cell along the strip (θ)'),
      strips=strips,
      rings=rings,
      bad=[np.nonzero(r)[0].tolist() for r in bad],
      bad_note=vp.hatch_note(qty),
      title=f'{label}' +
      ('' if mode == 'value' else f', change since {vp.SINCE[mode]}'),
      pg=pg)


def layer_kinds(layers):
  """The Movie's layers for the switches layers (viewer_plots.Layers): what the poloidal plane draws, 'quantity'
    (the cells) and the kinds of movie_data's lines."""
  return [
      k for k, on in (('quantity', layers.quantity), ('grid', layers.grid),
                      ('outline', layers.outlines), ('sep', layers.separatrix),
                      ('wall', layers.wall)) if on
  ]


def drift_view(run, layer, frames):
  """The Movie's drifts, small (sent at every choice of drifts or species): the drifts of a viewer_plots.DriftLayer of
    run by their tags (gkview.drift_tag; the page asks for the arrays of those it lacks once, drift_part, and adds them
    up), the frames it plays that the layer has, the key's speed and text in each view (the sum's), the label, the
    drawing's sizes (viewer_plots.DRIFT_*) and the pgkyl commands of the sum (pgkyl_cmd.drift_cells; the page fills
    in the frame); {} for no layer."""
  if layer is None:
    return {}
  dc = layer.cells
  have = set(int(k) for k in dc.frames)
  return dict(tags=[
      gv.drift_tag(t, dc.species if gv.DRIFTS[t][2] else None) for t in dc.terms
  ],
              frames=[int(k) for k in frames if int(k) in have],
              keys={
                  z: [sp, vp.speed_text(sp)]
                  for z, sp in layer.speeds.items()
              },
              label=layer.label,
              px=vp.DRIFT_PX,
              bin=vp.DRIFT_BIN,
              min=vp.DRIFT_MIN,
              count=vp.DRIFT_COUNT,
              shaft=vp.DRIFT_SHAFT,
              cap=vp.DRIFT_CAP,
              cmd=pc.drift_cells(run, dc.terms, dc.species))


def drift_part(run, tag, frames):
  """One drift's arrays for the page (a reply to its ask, Movie._page_asks), from the drift's cache (gkview.
    drift_cells, which the choice filled): every cell's (v_R, v_Z) at frames as int16 of each frame's largest
    |component| (scale; -32768: none), base64."""
  term, _, species = tag.partition('_')
  dc = gv.drift_cells(run, [term], species or None, frames)
  v = dc.v.astype(np.float64)
  big = np.where(np.isfinite(v), np.abs(v), 0.0).max(
      axis=(1, 2)) if len(v) else np.zeros(0)
  big = np.where(big > 0, big, 1.0)
  q = np.where(np.isfinite(v),
               np.round(np.nan_to_num(v) / big[:, None, None] * 32767), -32768)
  return dict(kind='drift',
              tag=tag,
              frames=[int(k) for k in dc.frames],
              ncell=int(v.shape[1]),
              v=_b64(q.astype('<i2')),
              scale=_b64(big.astype('<f4')))


def drift_key(layer, box):
  """The key of the drift arrows in a box zoomed into on the page (a reply to its ask, Movie._page_asks): box
    (R0, R1, Z0, Z1) and its key [speed, text] (viewer_plots.key_speed over layer's speeds), None for no layer or no
    cell in it (the page keeps its view's key)."""
  sp = None if layer is None else vp.key_speed(layer.shown, box)
  return dict(kind='key',
              box=list(box),
              key=None if sp is None else [sp, vp.speed_text(sp)])


class Movie(anywidget.AnyWidget):
  """The page-side player: data (movie_data), look (movie_look), zoom (a key of data['boxes']), ring (which of RINGS the
    space-time panel draws), frame (the frame
    number shown; the page sets it on pause / scrub / step, the notebook sets it from its slider), probes (the cells
    clicks picked, Ctrl or Cmd adding one; a click on the space-time strip also moves to that time), box_pick and
    box_cells (boxes of cells: the page's gesture, the notebook's boxes; several of either: each in its colour,
    look['picks'], and letter), background (background_ref: the device
    picture BackgroundLoader put into the page and where it goes; {} for none), layers (layer_kinds: what the poloidal
    plane draws: 'quantity', the cells, and the kinds of data['lines']), drifts (drift_view: the drift arrows on
    the poloidal plane, their sum; {} for none: set with show_drifts), rz_zoom (the page's: the box the poloidal
    plane is zoomed into, {'view': the sidebar's view, 'box': [R0, R1, Z0, Z1] in metres}; {} for none: the exports
    draw it). run: the run, whose drifts' arrays the page asks for (_page_asks), as it asks for the key of a box it
    zoomed into."""
  data = traitlets.Dict().tag(sync=True)
  look = traitlets.Dict().tag(sync=True)
  zoom = traitlets.Unicode('whole domain').tag(sync=True)
  ring = traitlets.Int(0).tag(
      sync=True)  # the space-time panel's surface (RINGS)
  background = traitlets.Dict({}).tag(sync=True)
  layers = traitlets.List(layer_kinds(vp.Layers())).tag(sync=True)
  drifts = traitlets.Dict({}).tag(sync=True)
  rz_zoom = traitlets.Dict({}).tag(sync=True)
  # the frame shown; None: no frame (the empty run)
  frame = traitlets.Int(0, allow_none=True).tag(sync=True)
  # the probed cells (cell_offsets order; several compared, in order), set by clicks on the page
  probes = traitlets.List([]).tag(sync=True)
  # the page's last box gesture (an Alt-drag: {'a': a cell, 'b': the opposite cell}; an Alt-click: {'a', 'line': 'psi'
  # | 'theta'}; Esc: no 'a'; 'add': Ctrl or Cmd held, a box more), each with its own 'n' (a repeat is a new gesture);
  # the notebook makes them boxes (viewer_plots.page_boxes). box_cells: each box's cells (cell_offsets order), drawn
  # over the movie's
  box_pick = traitlets.Dict({}).tag(sync=True)
  box_cells = traitlets.List([]).tag(sync=True)

  def __init__(self, *, run=None, **traits):
    super().__init__(**traits)
    self._run, self._sent, self._layer = run, set(), None
    self.on_msg(self._page_asks)

  def show_drifts(self, layer, frames):
    """The arrows of the viewer_plots.DriftLayer layer (None: none) over the frames the movie plays."""
    self._layer = layer
    self.drifts = drift_view(self._run, layer, frames)

  def _send_drifts(self, tags):
    """Each drift of tags among the chosen ones sent on its own (drift_part), or what went wrong."""
    d = self.drifts or {}
    for tag in tags:
      if tag not in (d.get('tags') or ()) or self._run is None:
        continue
      try:
        self.send(drift_part(self._run, tag, d['frames']))
        self._sent.add(tag)
      except Exception as e:
        self.send(dict(kind='drift', tag=tag, error=f'{type(e).__name__}: {e}'))

  @traitlets.observe('drifts')
  def _drifts_chosen(self, change):
    """A new choice: the drifts not sent to this movie yet go at once, before the notebook's later cells run (the page's
      own ask, _page_asks, would wait for them)."""
    self._send_drifts([
        t for t in (change['new'] or {}).get('tags') or ()
        if t not in self._sent
    ])

  def _page_asks(self, _, content, buffers):
    """The page asks for the arrays of drifts it lacks (content: kind 'drift', their tags: a page drawn anew, a
      reload, has none of those sent before), or for the key of the arrows in a box it zoomed into (kind 'key', its
      box: drift_key)."""
    del buffers
    if not isinstance(content, dict):
      return
    if content.get('kind') == 'drift':
      self._send_drifts(content.get('tags') or ())
    elif content.get('kind') == 'key' and len(content.get('box') or ()) == 4:
      self.send(drift_key(self._layer, [float(v) for v in content['box']]))

  _css = CMD_CSS + """
.gkv-movie { font-family: var(--nm-font); color: var(--nm-ink); background: var(--nm-surf); padding: 4px 0 0;
  outline: none; box-sizing: border-box; width: 100%; }
.gkv-movie .bar { display: flex; align-items: center; gap: 10px; font-size: 13px; z-index: 40; white-space: nowrap;
  position: fixed; left: 0; right: 0; bottom: 0; height: var(--gkv-bar, 52px); box-sizing: border-box; padding: 0 16px;
  background: var(--nm-surf); border-top: 1px solid var(--nm-axis); }
/* (the z-index: over the cells marimo raises; the script raises the movie's marimo cell to it) */
.gkv-movie .help { display: none; position: fixed; right: 16px; bottom: calc(var(--gkv-bar, 52px) + 10px); z-index: 41;
  width: min(34rem, calc(100vw - 32px)); max-height: 70vh; overflow-y: auto; box-sizing: border-box; padding: 10px 16px;
  font-size: 13px; line-height: 1.45; border: 1px solid var(--nm-axis); border-radius: 8px; background: var(--nm-surf);
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.3); }
.gkv-movie .help.on { display: block; }
.gkv-movie .help dl { display: grid; grid-template-columns: auto 1fr; gap: 3px 14px; margin: 0; }
.gkv-movie .help dt { color: var(--nm-ink2); }
.gkv-movie .help dd { margin: 0; }
/* a click's pgkyl commands: over the movie, above the bar */
.gkv-movie .gkv-cmd { position: fixed; left: 16px; bottom: calc(var(--gkv-bar, 52px) + 10px); z-index: 41; margin: 0;
  width: min(54rem, calc(100vw - 32px)); max-height: max(12rem, 32vh); overflow: auto; box-sizing: border-box;
  background: var(--nm-surf); box-shadow: 0 6px 24px rgba(0, 0, 0, 0.3); }
.gkv-movie button { display: inline-flex; align-items: center; justify-content: center; width: 32px; height: 28px;
  border-radius: 6px; border: 1px solid var(--nm-axis); background: var(--nm-grid); color: var(--nm-ink); cursor: pointer;
  padding: 0; }
.gkv-movie button.play { width: 40px; background: var(--nm-accent); border-color: var(--nm-accent); color: #fff; }
.gkv-movie input[type=range] { flex: 1 1 200px; accent-color: var(--nm-accent); min-width: 120px; }
.gkv-movie select { background: var(--nm-grid); color: var(--nm-ink); border: 1px solid var(--nm-axis);
  border-radius: 6px; padding: 3px 6px; font: inherit; }
.gkv-movie .time { font-variant-numeric: tabular-nums; min-width: 17em; color: var(--nm-ink); }
.gkv-movie label { display: inline-flex; gap: 4px; align-items: center; color: var(--nm-ink2); }
.gkv-movie .grid { display: flex; gap: 16px; align-items: flex-start; }
.gkv-movie canvas { display: block; cursor: crosshair; }
.gkv-movie canvas.rz { touch-action: none; }
.gkv-movie .left { position: relative; }
/* back to the toolbar's view, at the right end of the poloidal plane's title while it is zoomed */
.gkv-movie button.unzoom { position: absolute; top: 2px; transform: translateX(-100%); width: auto; height: 20px;
  padding: 0 8px; font-size: 12px; white-space: nowrap; }
.gkv-movie button.unzoom[hidden] { display: none; }
"""

  _esm = ONE_JS + CMD_JS + r"""
const ICON = {
  play: '<svg viewBox="0 0 16 16" width="15" height="15"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>',
  pause: '<svg viewBox="0 0 16 16" width="15" height="15"><path d="M4 2.5h3v11H4zM9 2.5h3v11H9z" fill="currentColor"/></svg>',
  prev: '<svg viewBox="0 0 16 16" width="14" height="14"><path d="M3 2.5h2v11H3zM13 2.5v11L6 8z" fill="currentColor"/></svg>',
  next: '<svg viewBox="0 0 16 16" width="14" height="14"><path d="M11 2.5h2v11h-2zM3 2.5v11L10 8z" fill="currentColor"/></svg>',
};
function bytes(s) { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; }
const f32 = s => new Float32Array(bytes(s).buffer);
const i32 = s => new Int32Array(bytes(s).buffer);
const i16 = s => new Int16Array(bytes(s).buffer);
function rgb(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
function niceStep(span, n) { const raw = span / n, e = Math.pow(10, Math.floor(Math.log10(raw)));
  for (const m of [1, 2, 2.5, 5, 10]) if (raw <= m * e) return m * e; return 10 * e; }
function fmt(v) { const a = Math.abs(v); return (a !== 0 && (a < 1e-3 || a >= 1e5)) ? v.toExponential(1) : +v.toPrecision(4) + ''; }
// round tick values over [lo, hi], about n of them
function ticks(lo, hi, n) { const step = niceStep((hi - lo) || 1, Math.max(1, n)), out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toPrecision(12));
  return out; }

function render({ model, el }) {
  // for the checks: this render's number in the page (marimo may render a new movie into the same element)
  el.dataset.render = window.__gkvMovies = (window.__gkvMovies || 0) + 1;
  const D = model.get('data');
  const n = D.frames.length, nc = D.ncell, idx = bytes(D.idx), quads = f32(D.quads);
  // the drawn cells (the chosen blocks'; every cell without a choice)
  const rzc = D.rz ? i32(D.rz) : Int32Array.from({ length: nc }, (_, c) => c), drawn = new Uint8Array(nc);
  rzc.forEach(c => { drawn[c] = 1; });
  const strips = D.strips.map(s => {
    const rects = f32(s.rects), cells = i32(s.cells), where = new Int32Array(nc).fill(-1);
    cells.forEach((c, r) => { where[c] = r; });
    return { ...s, rects, cells, where };
  });
  let L = model.get('look'), lut = [], lutRGB = [];
  let pos = Math.max(0, D.frames.indexOf(model.get('frame'))); if (D.frames.indexOf(model.get('frame')) < 0) pos = n - 1;
  let playing = false, raf = 0, last = 0, lastSent = null;
  const ring = () => Math.min(Math.max(model.get('ring') || 0, 0), D.rings.length - 1);   // the space-time surface
  // the poloidal plane zoomed on the page (a box dragged on it, then panned): zbox, its [R0, R1, Z0, Z1] in metres; null:
  // the box of the view chosen in the sidebar. Each view keeps its own zoom until it is reset (a double-click, the
  // reset button): it outlives the player as the options do (a sidebar change makes a new movie: another quantity,
  // show, colour scale, frames, blocks, the half domain shown whole, another run) and another view chosen and then this
  // one again, while its box still overlaps the view's box. Kept in this tab's sessionStorage, by view; the kernel is
  // told the one shown (model 'rz_zoom'), so the static figure and the exports draw the same box
  const ZOOM = 'gkv-rz-zoom', viewBox = () => D.boxes[model.get('zoom')] || D.boxes['whole domain'] || null;
  const overlaps = (a, b) => a[0] < b[1] && b[0] < a[1] && a[2] < b[3] && b[2] < a[3];
  const kept = () => {   // view -> its zoomed box
    try { const z = JSON.parse(sessionStorage.getItem(ZOOM) || '{}'); return (z && z.views) || {}; }
    catch (e) { return {}; }   // none kept, or no storage here: the views' boxes
  };
  let zbox = null, band = null;   // band: the box being dragged, [x0, y0, x1, y1] in CSS px; null: none
  // boxDrag: a box of cells being dragged (Alt), [its first cell, the cell under the pointer] (-1: none there); null: none
  let boxDrag = null;
  // the probed cells and the boxes' cells (one list per box), several of either compared: each its colour (look.picks,
  // viewer_plots.pick_colour) and letter; one alone: the accent
  const probes = () => model.get('probes') || [];
  const boxSets = () => model.get('box_cells') || [];
  const boxCount = () => boxSets().reduce((n, b) => n + b.length, 0);
  const pickCol = (m, of) => (of > 1 && L.picks && L.picks.length ? L.picks[m % L.picks.length] : L.accent);
  const pickTag = (x, m, X, Y, col) => {   // a pick's letter by its cell, haloed to read over any colour
    x.font = `bold 11px ${L.font}`; x.textAlign = 'left'; x.textBaseline = 'bottom';
    x.lineWidth = 3; x.strokeStyle = L.surf; x.strokeText(String.fromCharCode(65 + m), X, Y);
    x.fillStyle = col; x.fillText(String.fromCharCode(65 + m), X, Y);
  };
  function keptZoom() {   // the chosen view's kept zoom, if its box still overlaps the view's
    const b = kept()[model.get('zoom')], base = viewBox();
    return b && b.length === 4 && base && overlaps(b, base) ? b : null;
  }
  zbox = keptZoom();
  function tellZoom() {   // the kernel's copy (Movie.rz_zoom), when it differs
    const v = zbox ? { view: model.get('zoom'), box: zbox } : {};
    if (JSON.stringify(model.get('rz_zoom') || {}) !== JSON.stringify(v)) { model.set('rz_zoom', v); model.save_changes(); }
  }
  const keepZoom = () => {
    try {
      const v = kept();
      if (zbox) v[model.get('zoom')] = zbox; else delete v[model.get('zoom')];
      sessionStorage.setItem(ZOOM, JSON.stringify({ views: v }));
    } catch (e) { /* no storage here: the next movie shows the view's box */ }
    tellZoom();
  };
  // the drift arrows (model 'drifts', movie_widget.drift_view): the drifts summed, by tag, and each drift's arrays
  // (DT, kept for this movie: per frame played, every cell's (v_R, v_Z)), asked of the kernel once (drift_part)
  let DR = null;
  const DT = new Map(), asked = new Set();
  // the key in the zoomed box (zbox): [speed, text], the kernel's (drift_key: the rule of the sidebar's views, over
  // the arrows' speeds there); asked once a zoom or a pan ends, the view's key until it comes
  let zkey = null;
  function askKey() { if (DR && zbox) model.send({ kind: 'key', box: zbox }); }
  function readDrifts() {
    const d = model.get('drifts') || {};
    DR = d.tags && d.tags.length ? d : null;
    const lack = DR ? DR.tags.filter(t => !DT.has(t) && !asked.has(t)) : [];
    if (lack.length) { lack.forEach(t => asked.add(t)); model.send({ kind: 'drift', tags: lack }); }
    // for the checks: what the arrows are, once all of their arrays are here
    el.dataset.drifts = DR && DR.tags.every(t => DT.has(t)) ? DR.label : '';
  }
  function onMsg(msg) {   // a drift asked for, or sent with a new choice (before it, maybe); a zoomed box's key
    if (msg && msg.kind === 'key') {
      if (JSON.stringify(msg.box) === JSON.stringify(zbox)) { zkey = msg.key; if (!playing) draw(); }
      return;
    }
    if (!msg || msg.kind !== 'drift') return;
    asked.delete(msg.tag);
    if (msg.error) { el.dataset.driftError = msg.error; return; }
    DT.set(msg.tag, { q: i16(msg.v), sc: f32(msg.scale), ncell: msg.ncell,
                      at: new Map(msg.frames.map((k, j) => [k, j])) });
    readDrifts();
    if (!playing) draw();
  }
  model.on('msg:custom', onMsg);
  readDrifts(); askKey(); tellZoom();

  el.classList.add('gkv-movie'); el.tabIndex = 0;
  el.innerHTML = `<div class="bar">
      <button class="play" title="play / pause (space)"></button>
      <button class="prev" title="previous frame (left arrow)">${ICON.prev}</button>
      <button class="next" title="next frame (right arrow)">${ICON.next}</button>
      <input class="scrub" type="range" min="0" max="${n - 1}" step="1">
      <span class="time"></span>
      <label>speed <select class="fps">${[2, 5, 10, 20, 30, 60].map(f => `<option value="${f}"${f === 10 ? ' selected' : ''}>${f} frames/s</option>`).join('')}</select></label>
      <label><input type="checkbox" class="loop"> loop</label>
      <label title="blend neighbouring frames for display: smoother motion, but the in-between images are not simulation output"><input type="checkbox" class="interp"> interpolate</label>
      <button class="ask" title="what the mouse and the keys do here">?</button>
    </div>
    <div class="grid"><div class="left"><canvas class="rz"></canvas>
      <button class="unzoom" hidden title="back to the view chosen in the toolbar (or double-click the plane)">reset zoom</button></div>
      <div class="right"><canvas class="strips"></canvas>
        <canvas class="st"></canvas></div></div>
    <div class="help"></div>`;
  const $ = s => el.querySelector(s);
  const cmd = cmdBox(el, true);
  // the click's pgkyl commands: a cell (its value, its block's map at the frame, its history), a midplane profile
  const fillT = (t, vals) => t.replace(/\{(\w+)\}/g, (m, k) => (k in vals ? String(vals[k]) : m));
  function cellOf(c) {
    const P = D.pg.blocks; let b = 0;
    for (let k = 0; k < P.length; k++) if (P[k][0] <= c) b = k;
    const [o, nr, nt] = P[b], iv = Math.floor((c - o) / nt);
    return { b, i: D.pg.flip[b] ? nr - 1 - iv : iv, j: (c - o) % nt };
  }
  function showCell(c) {
    if (!D.pg || c < 0 || !probes().includes(c)) { cmd.hide(); return; }
    const { b, i, j } = cellOf(c), f = Math.min(n - 1, Math.floor(pos + 1e-9));
    const v = { b, i, j, frame: D.frames[f], ref: D.pg.ref ? D.pg.ref[f] : '' };
    cmd.show([{ name: `the cell at frame ${v.frame}`, text: fillT(D.pg.cell, v) },
              { name: `block ${b} at frame ${v.frame}` + (D.pg.ref ? ` (change since frame ${v.ref})` : ''), text: fillT(D.pg.map, v) },
              { name: 'the cell at every frame', text: fillT(D.pg.hist, v) }]
               .concat(DR ? [{ name: `the drift arrows at frame ${v.frame}`, text: fillT(DR.cmd, v) }] : []),
             `· block ${b}, cell i = ${i} (psi, the file's), j = ${j} (theta)`);
  }
  const bar = $('.bar');
  function ancestors() {   // the movie's elements in the page, innermost first, across the shadow root
    const out = [];
    for (let n = el.parentNode || el.host; n && n !== document; n = n.parentNode || n.host) if (n.nodeType === 1) out.push(n);
    return out;
  }
  // the bar's z-index holds only inside its nearest stacking context. marimo raises a cell to z-index 30 under the
  // pointer and to 20 with the focus in it (a click on the bar or the movie puts it there), each then a stacking
  // context: the movie's cell at 20 held the bar under any other cell the pointer was over (30), which painted over
  // it, so the bar vanished while the pointer was over the tabs. The movie's cell takes the bar's z-index (CSS: .bar),
  // over every cell marimo raises (inline: over marimo's rules); the render that set it clears it
  const me = el.dataset.render, cell = ancestors().find(n => n.classList.contains('marimo-cell'));
  if (cell) { cell.style.setProperty('z-index', getComputedStyle(bar).zIndex); cell.dataset.gkvBar = me; }
  const btn = $('.play'), scrub = $('.scrub'), tlab = $('.time'), fpsSel = $('.fps'), loop = $('.loop'),
        interp = $('.interp'), help = $('.help');
  // the player's options outlive the player: a change in the sidebar makes a new movie, which starts with the speed,
  // loop and interpolation of the one before (kept in this tab's sessionStorage, so a reload keeps them too)
  const OPTIONS = 'gkv-movie-options';
  try {
    const o = JSON.parse(sessionStorage.getItem(OPTIONS) || '{}');
    if ([...fpsSel.options].some(x => x.value === o.fps)) fpsSel.value = o.fps;
    loop.checked = !!o.loop; interp.checked = !!o.interp;
  } catch (e) { /* none kept, or no storage here: the defaults */ }
  const keepOptions = () => {
    try {
      sessionStorage.setItem(OPTIONS, JSON.stringify({ fps: fpsSel.value, loop: loop.checked, interp: interp.checked }));
    } catch (e) { /* no storage here: the next movie starts with the defaults */ }
  };
  for (const c of [fpsSel, loop, interp]) c.addEventListener('change', keepOptions);
  const cv = { rz: $('.rz'), strips: $('.strips'), st: $('.st') }, unzoom = $('.unzoom');
  btn.innerHTML = ICON.play;
  let ctx = {}, geo = {};

  function applyLook() {
    L = model.get('look');
    for (const [k, v] of Object.entries({ surf: L.surf, ink: L.ink, ink2: L.ink2, axis: L.axis, grid: L.grid,
                                          accent: L.accent, font: L.font })) el.style.setProperty('--nm-' + k, v);
    lut = (D.cmap === 'seq' ? L.lut_seq : L.lut_div).concat([L.nan]);
    lutRGB = lut.map(rgb);
  }

  function setup(c, w, h) {
    const r = window.devicePixelRatio || 1;
    c.width = Math.round(w * r); c.height = Math.round(h * r); c.style.width = w + 'px'; c.style.height = h + 'px';
    const x = c.getContext('2d'); x.setTransform(r, 0, 0, r, 0, 0); return x;
  }

  // ------------------------------------------------------------------------------------------------- layout
  function layout() {
    // two columns, the poloidal plane | the strips over the space-time panels. Where the page fits the window (its CSS:
    // --gkv-one), both as tall as the movie's cell, the plane's column as wide as the whole domain takes at that height;
    // else the sizes below, one column under 900 px. Never wider than the page
    const one = cell && onePage();
    const W = Math.max(320, Math.floor(el.clientWidth)), stack = !one && W < 900, GAP = 16, ns = strips.length;
    const room = one ? Math.max(360, cell.clientHeight - 12) : 0;
    // ST_UNDER: under a strip, its lower band's regions (s.under); the plane's margins (its axes and title): RZ
    const ST_TOP = 42, ST_UNDER = 18, ST_GAP = 10, CB = 58, T_TOP = 34, ST_END = 30, RZ = { ml: 42, mr: 8, mt: 24, mb: 34 };
    let LW = stack ? W : Math.round(W * 0.28), SH = ns === 1 ? 170 : ns === 2 ? 128 : 100, TH = ns === 1 ? 150 : ns === 2 ? 104 : 80;
    if (one) {
      const b = D.boxes['whole domain'], wide = b ? (room - RZ.mt - RZ.mb) * (b[1] - b[0]) / (b[3] - b[2]) + RZ.ml + RZ.mr : 0;
      LW = Math.round(Math.min(Math.max(wide, 0.25 * W), 0.5 * W));
      const left = room - ns * (ST_TOP + ST_UNDER + T_TOP) - (ns - 1) * (ST_GAP + 10) - CB - ST_END;
      SH = Math.max(56, Math.floor(left / ns * 0.55)); TH = Math.max(44, Math.floor(left / ns * 0.45));
    }
    const RW = stack ? W : W - LW - GAP;
    const stripsH = ns * (ST_TOP + SH + ST_UNDER) + (ns - 1) * ST_GAP + CB;
    const stH = ns * (T_TOP + TH) + (ns - 1) * 10 + ST_END;
    const rzH = one ? Math.max(room, 300) : stack ? Math.max(300, Math.min(560, Math.round(0.8 * W))) : Math.max(300, stripsH + stH);
    ctx.strips = setup(cv.strips, RW, stripsH); ctx.st = setup(cv.st, RW, stH);
    ctx.rz = setup(cv.rz, LW, rzH);
    geo = { W, LW, RW, ns, SH, ST_TOP, ST_UNDER, ST_GAP, CB, TH, T_TOP, rzH, stripsH, stH, RZ, ML: 82, MR: 10 };
    buildRZ(); buildST();
  }

  // the poloidal plane: one Path2D per cell in pixels, for the chosen view (zoomed on the page: zbox)
  function buildRZ() {
    const base = viewBox(), zoomed = !!(zbox && base), b = zoomed ? zbox : base;
    const { ml, mr, mt, mb } = geo.RZ, pw = geo.LW - ml - mr, ph = geo.rzH - mt - mb;
    unzoom.hidden = !zoomed; unzoom.style.left = `${ml + pw}px`;
    if (!b) {   // nothing to frame (the empty run): the plot area with its titles, no cell, no axis values
      geo.rz = { b, paths: [], mpaths: [], lines: [], ml, mt, mb, pw, ph, view: model.get('zoom') }; return; }
    const s = Math.min(pw / (b[1] - b[0]), ph / (b[3] - b[2]));
    // the view's box centred in the plot area, but never so far right that the area shows R < 0 (nothing is there)
    const ox = Math.min(ml + (pw - s * (b[1] - b[0])) / 2, Math.max(ml, ml + b[0] * s)),
          oy = mt + (ph - s * (b[3] - b[2])) / 2;
    const X = R => ox + (R - b[0]) * s, Y = Z => oy + (b[3] - Z) * s;
    // each cell the region its edges bound: curves (D.poly, D.poly_n points a cell), else its quadrilateral
    const V = D.poly_n || 4, cp = D.poly ? f32(D.poly) : quads;
    const outline = (c, sz) => { const q = cp.subarray(2 * V * c, 2 * V * (c + 1)), p = new Path2D();
      p.moveTo(X(q[0]), Y(sz * q[1])); for (let v = 1; v < V; v++) p.lineTo(X(q[2 * v]), Y(sz * q[2 * v + 1]));
      p.closePath(); return p; };
    const paths = [], cen = new Float32Array(2 * nc);
    for (let c = 0; c < nc; c++) {
      const q = quads.subarray(8 * c, 8 * c + 8);
      paths.push(outline(c, 1));
      cen[2 * c] = X((q[0] + q[2] + q[4] + q[6]) / 4); cen[2 * c + 1] = Y((q[1] + q[3] + q[5] + q[7]) / 4);
    }
    const trace = (p, l, sz) => { for (let i = 0; i < l.pts.length; i += 2)
      (i ? p.lineTo(X(l.pts[i]), Y(sz * l.pts[i + 1])) : p.moveTo(X(l.pts[i]), Y(sz * l.pts[i + 1])));
      return p; };
    const line = (l, sz) => ({ kind: l.kind, p: trace(new Path2D(), l, sz) });
    // the grid (every cell edge) in one path, stroked once, under the other lines
    const grid = { kind: 'grid', p: new Path2D() }, lines = [grid];
    for (const l of D.lines) if (l.kind === 'grid') trace(grid.p, l, 1); else lines.push(line(l, 1));
    // a half domain shown whole (D.mirror): each cell, block outline and separatrix again, mirrored across Z = 0 (the
    // wall is the whole vessel already); a mirrored cell is drawn, marked and probed as its original
    const mpaths = [], mcen = new Float32Array(D.mirror ? 2 * nc : 0);
    if (D.mirror) {
      for (let c = 0; c < nc; c++) {
        const q = quads.subarray(8 * c, 8 * c + 8);
        mpaths.push(outline(c, -1));
        mcen[2 * c] = cen[2 * c]; mcen[2 * c + 1] = Y(-(q[1] + q[3] + q[5] + q[7]) / 4);
      }
      for (const l of D.lines) if (l.kind === 'grid') trace(grid.p, l, -1); else if (l.kind !== 'wall') lines.push(line(l, -1));
    }
    // the plot area shows more than the view's box where their shapes differ: the R and Z it spans
    const vis = [b[0] + (ml - ox) / s, b[0] + (ml + pw - ox) / s, b[3] - (mt + ph - oy) / s, b[3] - (mt - oy) / s];
    // R and Z at a point of the canvas (CSS px): X and Y backwards
    const R = px => b[0] + (px - ox) / s, Z = py => b[3] - (py - oy) / s;
    geo.rz = { b, vis, X, Y, R, Z, cp, V, paths, cen, mpaths, mcen, lines, ml, mt, mb, pw, ph, s, ox, oy, zoomed,
               view: model.get('zoom') };
  }

  // space-time: one offscreen image per strip (x = cell along the strip, y = frame, time upward)
  function buildST() {
    const r = D.rings[ring()];
    geo.st = strips.map((s, k) => {
      const off = document.createElement('canvas'); off.width = s.width; off.height = n;
      const o = off.getContext('2d'), im = o.createImageData(s.width, n), cols = r.strips[k];
      for (let f = 0; f < n; f++) for (let x = 0; x < s.width; x++) {
        const c = cols[x], px = 4 * ((n - 1 - f) * s.width + x), v = c < 0 ? rgb(L.surf) : lutRGB[idx[f * nc + c]];
        im.data[px] = v[0]; im.data[px + 1] = v[1]; im.data[px + 2] = v[2]; im.data[px + 3] = 255;
      }
      o.putImageData(im, 0, 0); return off;
    });
  }

  // ----------------------------------------------------------------------------------------------- drawing
  function ci(c, i0, i1, a) {
    const v0 = idx[i0 * nc + c]; if (!a) return v0;
    const v1 = idx[i1 * nc + c]; if (v0 === 255 || v1 === 255) return a < 0.5 ? v0 : v1;
    return Math.round(v0 + (v1 - v0) * a);
  }
  function text(x, s, X, Y, o = {}) {
    x.font = `${o.bold ? 'bold ' : ''}${o.size || 11}px ${L.font}`; x.fillStyle = o.color || L.ink2;
    x.textAlign = o.align || 'left'; x.textBaseline = o.base || 'alphabetic'; x.fillText(s, X, Y);
  }
  // the first of the candidate texts that fits maxW at that size; else the last one shortened with an ellipsis
  // ('' if not even one letter fits)
  function fitText(x, candidates, maxW, size = 11) {
    x.font = `${size}px ${L.font}`;
    for (const c of candidates) if (x.measureText(c).width <= maxW) return c;
    let c = candidates[candidates.length - 1];
    while (c.length > 1 && x.measureText(c + '…').width > maxW) c = c.slice(0, -1);
    return c.length > 1 ? c + '…' : '';
  }
  function cross(x, X, Y) {
    x.lineWidth = 3; x.strokeStyle = L.surf; x.beginPath(); x.moveTo(X - 3, Y - 3); x.lineTo(X + 3, Y + 3);
    x.moveTo(X + 3, Y - 3); x.lineTo(X - 3, Y + 3); x.stroke(); x.lineWidth = 1.2; x.strokeStyle = L.ink; x.stroke();
  }
  // the hatch over cells with no usable value: dark lines on wider light ones, so that they show on every colour
  // (a tile of it in device px, drawn at the canvas's scale)
  function hatch(x) {
    const N = 6, k = window.devicePixelRatio || 1, t = document.createElement('canvas'); t.width = t.height = N * k;
    const c = t.getContext('2d'); c.scale(k, k); c.lineCap = 'square';
    for (const [col, w] of [[L.surf, 2.2], [L.ink, 0.9]]) { c.strokeStyle = col; c.lineWidth = w; c.beginPath();
      for (const d of [0, N, 2 * N]) { c.moveTo(d - N - 1, N + 1); c.lineTo(d + 1, -1); } c.stroke(); }
    const p = x.createPattern(t, 'repeat'); p.setTransform(new DOMMatrix().scale(1 / k)); return p;
  }

  // the arrows' anchors (viewer_plots.arrow_anchors, the static figure's): a grid of points DR.bin px apart, centred
  // in the plot area, each with the drawn cell it falls in, whose average its arrow shows (a large cell has several,
  // a cell smaller than the spacing maybe none; a point in no drawn cell, or in a mirrored half, none): the same
  // spread in every view. For the view as laid out (buildRZ starts them over)
  function arrowAnchors(g) {
    const V = g.V, xs = new Float64Array(V), ys = new Float64Array(V);
    const outline = c => {   // cell c in px: its points in xs, ys, and its bounding box
      let xa = Infinity, xb = -Infinity, ya = Infinity, yb = -Infinity;
      for (let v = 0; v < V; v++) {
        xs[v] = g.X(g.cp[2 * V * c + 2 * v]); ys[v] = g.Y(g.cp[2 * V * c + 2 * v + 1]);
        xa = Math.min(xa, xs[v]); xb = Math.max(xb, xs[v]); ya = Math.min(ya, ys[v]); yb = Math.max(yb, ys[v]);
      }
      return [xa, xb, ya, yb];
    };
    // the spacing (viewer_plots.arrow_spacing): about DR.count arrows over the drawn cells' area in the plot area
    // (each cell's area times its bounding box's share in it), DR.min to DR.bin px apart; the key in proportion
    let area = 0;
    for (const c of rzc) {
      const [xa, xb, ya, yb] = outline(c);
      let a = 0;
      for (let v = 0, w = V - 1; v < V; w = v++) a += xs[w] * ys[v] - xs[v] * ys[w];
      const share = Math.max(0, Math.min(xb, g.ml + g.pw) - Math.max(xa, g.ml)) *
                    Math.max(0, Math.min(yb, g.mt + g.ph) - Math.max(ya, g.mt)) / Math.max((xb - xa) * (yb - ya), 1e-300);
      area += Math.abs(a) / 2 * share;
    }
    const bin = Math.min(DR.bin, Math.max(DR.min, Math.sqrt(area / DR.count)));
    g.keyPx = DR.px * bin / DR.bin;
    const ni = Math.floor(g.pw / bin), nj = Math.floor(g.ph / bin);
    const x0 = g.ml + (g.pw - ni * bin + bin) / 2, y0 = g.mt + (g.ph - nj * bin + bin) / 2;
    const owner = new Int32Array(ni * nj).fill(-1);
    for (const c of rzc) {
      const [xa, xb, ya, yb] = outline(c);
      const i0 = Math.max(0, Math.ceil((xa - x0) / bin)), i1 = Math.min(ni - 1, Math.floor((xb - x0) / bin));
      const j0 = Math.max(0, Math.ceil((ya - y0) / bin)), j1 = Math.min(nj - 1, Math.floor((yb - y0) / bin));
      for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) {
        if (owner[i * nj + j] >= 0) continue;
        const px = x0 + i * bin, py = y0 + j * bin;
        let inside = false;   // a ray to the right crosses the outline an odd number of times
        for (let v = 0, w = V - 1; v < V; w = v++)
          if ((ys[v] > py) !== (ys[w] > py) && px < xs[w] + (xs[v] - xs[w]) * (py - ys[w]) / (ys[v] - ys[w]))
            inside = !inside;
        if (inside) owner[i * nj + j] = c;
      }
    }
    const out = [];
    for (let i = 0; i < ni; i++) for (let j = 0; j < nj; j++)
      if (owner[i * nj + j] >= 0) out.push([x0 + i * bin, y0 + j * bin, owner[i * nj + j]]);
    return out;
  }

  // the drift arrows at frame i0 from each anchor: the key's length (g.keyPx) per the view's key speed, capped at DR.cap
  // keys, ink over a halo of the surface; the key in the upper right, the label in the lower left. Returns the
  // number drawn
  function drawDrifts(x, g, i0) {
    if (!DR || !n || !g.b) return 0;
    // each summed drift's row at the frame shown: none (a drift not here yet, or without the frame), no arrows
    const parts = DR.tags.map(t => DT.get(t)).map(p => p && p.at.has(D.frames[i0]) ? p : null);
    if (parts.some(p => !p)) return 0;
    if (!g.anchors) g.anchors = arrowAnchors(g);
    const [speed, stext] = (g.zoomed && zkey) || DR.keys[g.view] || DR.keys['whole domain'] || [1, '1 m/s'];
    el.dataset.key = stext;   // for the checks
    const key = g.keyPx, per = key / speed, cap = DR.cap * key;
    const rows = parts.map(p => { const j = p.at.get(D.frames[i0]); return [p.q, 2 * j * p.ncell, p.sc[j] / 32767]; });
    const arrows = [];
    let capped = false;
    for (const [ax, ay, c] of g.anchors) {
      // the drifts added (the page's sum of what postgkyl computed for each; the static figure's is gkview.drift_cells')
      let vr = 0, vz = 0, none = false;
      for (const [q, base, s] of rows) {
        const qr = q[base + 2 * c], qz = q[base + 2 * c + 1];
        if (qr === -32768 || qz === -32768) { none = true; break; }
        vr += qr * s; vz += qz * s;
      }
      if (none) continue;
      const sp = Math.hypot(vr, vz);
      let len = sp * per;
      if (len < 0.5) continue;
      if (len > cap) { len = cap; capped = true; }
      arrows.push([ax, ay, vr / sp, -vz / sp, len]);
    }
    const arrow = (X0, Y0, ux, uy, len) => {
      const h = Math.min(5, 0.45 * len), w = 0.6 * h, X1 = X0 + ux * len, Y1 = Y0 + uy * len;
      x.beginPath(); x.moveTo(X0, Y0); x.lineTo(X1 - ux * h * 0.8, Y1 - uy * h * 0.8); x.stroke();
      x.beginPath(); x.moveTo(X1, Y1); x.lineTo(X1 - ux * h - uy * w, Y1 - uy * h + ux * w);
      x.lineTo(X1 - ux * h + uy * w, Y1 - uy * h - ux * w); x.closePath(); x.fill();
    };
    const keyX = g.ml + g.pw - 8 - key, keyY = g.mt + 12;
    for (const pass of [0, 1]) {   // the halo under every arrow, then the arrows
      x.strokeStyle = x.fillStyle = pass ? L.ink : L.surf; x.lineWidth = pass ? DR.shaft : DR.shaft + 2;
      x.lineJoin = 'round'; x.lineCap = 'round';
      for (const a of arrows) arrow(...a);
      arrow(keyX, keyY, 1, 0, key);
    }
    text(x, stext, keyX - 6, keyY, { align: 'right', base: 'middle', size: 11 });
    const lab = DR.label + (capped ? ` (capped at ${DR.cap} keys)` : '');
    text(x, fitText(x, [lab, DR.label], g.pw - 8, 10), g.ml + 4, g.mt + g.ph - 6, { size: 10 });
    return arrows.length;
  }

  function drawRZ(i0, i1, a) {
    const x = ctx.rz, g = geo.rz;
    x.fillStyle = L.surf; x.fillRect(0, 0, geo.LW, geo.rzH);
    // the plane inside its plot area, whole: a zoomed view's cells and wall run on past it (they covered the title
    // and the axes) and the picture fills it (it stopped at the view's box)
    x.save(); x.beginPath(); x.rect(g.ml, g.mt, g.pw, g.ph); x.clip();
    // the device picture (BackgroundLoader), on the R-Z axes by its extent, under the cells
    const bd = model.get('background') || {}, bim = bd.key && (window.__gkvBackground || {})[bd.key];
    if (bim && bim.complete && bim.naturalWidth && g.b) {
      const e = bd.extent;
      x.globalAlpha = bd.opacity ?? 1;
      x.drawImage(bim, g.X(e[0]), g.Y(e[3]), (e[1] - e[0]) * g.s, (e[3] - e[2]) * g.s);
      x.globalAlpha = 1;
    }
    const on = model.get('layers') || [];   // what the sidebar's switches leave drawn (mirrored too)
    const cells = on.includes('quantity');
    if (cells) for (const c of rzc) { x.fillStyle = lut[ci(c, i0, i1, a)]; x.fill(g.paths[c]); if (D.mirror) x.fill(g.mpaths[c]); }
    for (const l of g.lines) {
      if (!on.includes(l.kind)) continue;
      x.setLineDash(l.kind === 'sep' ? [4, 2] : []);
      x.globalAlpha = l.kind === 'outline' ? 0.6 : l.kind === 'grid' ? 0.45 : 1;
      x.lineWidth = l.kind === 'grid' ? 0.5 : l.kind === 'outline' ? 0.4 : l.kind === 'sep' ? 0.9 : 1.1;
      x.strokeStyle = l.kind === 'outline' ? L.muted : l.kind === 'sep' ? L.ink : L.ink2; x.stroke(l.p);
    }
    x.setLineDash([]); x.globalAlpha = 1;
    if (cells && (D.bad[i0] || []).length) {   // hatched; an x on each crowd of them (they can be too small to see)
      x.fillStyle = hatch(x); for (const c of D.bad[i0]) { x.fill(g.paths[c]); if (D.mirror) x.fill(g.mpaths[c]); }
      for (const m of D.mirror ? [g.cen, g.mcen] : [g.cen]) { const put = [];
        for (const c of D.bad[i0]) { const X = m[2 * c], Y = m[2 * c + 1];
          if (put.every(q => Math.hypot(q[0] - X, q[1] - Y) >= 9)) { put.push([X, Y]); cross(x, X, Y); } } }
    }
    if (on.includes('grid') && D.grid_note)   // the grid's edges as chords: said on the plane (above the drifts')
      text(x, fitText(x, [D.grid_note, D.grid_note.split(':')[0]], g.pw - 8, 10), g.ml + 4,
           g.mt + g.ph - (DR ? 20 : 6), { size: 10 });
    el.dataset.arrows = drawDrifts(x, g, i0);
    const bs = boxSets();   // the boxes of cells, shaded; while one is dragged, its two corner cells outlined
    if (bs.length) { x.globalAlpha = 0.32;
      bs.forEach((cs, m) => { x.fillStyle = pickCol(m, bs.length);
        for (const c of cs) if (c < nc && drawn[c]) { x.fill(g.paths[c]); if (D.mirror) x.fill(g.mpaths[c]); } });
      x.globalAlpha = 1; }
    if (boxDrag) { x.setLineDash([3, 2]); x.lineWidth = 1.6; x.strokeStyle = L.accent;
      for (const c of boxDrag) if (c >= 0 && c < nc && drawn[c]) { x.stroke(g.paths[c]); if (D.mirror) x.stroke(g.mpaths[c]); }
      x.setLineDash([]); }
    el.dataset.boxCells = boxCount();
    const prs = probes();
    prs.forEach((pr, m) => {
      if (!(pr >= 0 && pr < nc && drawn[pr])) return;
      for (const p of D.mirror ? [g.paths[pr], g.mpaths[pr]] : [g.paths[pr]]) {
        x.lineWidth = 2.5; x.strokeStyle = L.surf; x.stroke(p); x.lineWidth = 1.5; x.strokeStyle = pickCol(m, prs.length); x.stroke(p); }
      if (prs.length > 1) pickTag(x, m, g.cen[2 * pr] + 5, g.cen[2 * pr + 1] - 3, pickCol(m, prs.length));
    });
    if (bs.length > 1) bs.forEach((cs, m) => {   // each box's letter by its first cell drawn
      const c = cs.find(c => c < nc && drawn[c]);
      if (c !== undefined) pickTag(x, m, g.cen[2 * c] + 5, g.cen[2 * c + 1] - 3, pickCol(m, bs.length));
    });
    if (band) {   // the box being dragged (plotly's zoom box): the plane outside it dimmed, its edge drawn
      const [x0, y0, x1, y1] = band, bx = Math.min(x0, x1), by = Math.min(y0, y1), bw = Math.abs(x1 - x0), bh = Math.abs(y1 - y0);
      x.fillStyle = L.ink; x.globalAlpha = 0.18; x.beginPath(); x.rect(g.ml, g.mt, g.pw, g.ph); x.rect(bx, by, bw, bh);
      x.fill('evenodd'); x.globalAlpha = 1; x.lineWidth = 1; x.strokeStyle = L.ink; x.strokeRect(bx + 0.5, by + 0.5, bw, bh);
    }
    x.restore();
    // fitted to the canvas (a narrow column, a zoomed view and a block choice ran past its edge; zoomed on the page,
    // the reset button at the title's right end)
    const view = g.view === 'whole domain' ? '' : g.view, note = D.rz_note || '', z = g.zoomed ? ', zoomed' : '';
    const head = view ? 'poloidal plane: ' + view : 'poloidal plane';
    const tt = fitText(x, [head + z + note, (view || 'poloidal plane') + z + note, head + z, (view || 'poloidal plane') + z],
                       geo.LW - g.ml - 4 - (g.zoomed ? unzoom.offsetWidth + 8 : 0), 13);
    text(x, tt, g.ml, 16, { size: 13, color: L.ink });
    // axes: a few round R and Z values over the whole plot area (the step from the view's box)
    const b = g.b, v = g.vis;
    if (b) {   // (no box, the empty run: no axis values)
      const sr = niceStep(b[1] - b[0], 4), sz = niceStep(b[3] - b[2], 6);
      for (let R = Math.ceil(v[0] / sr) * sr; R <= v[1] + 1e-9; R += sr)
        text(x, fmt(+R.toFixed(6)), g.X(R), geo.rzH - g.mb + 16, { align: 'center' });
      for (let Z = Math.ceil(v[2] / sz) * sz; Z <= v[3] + 1e-9; Z += sz)
        text(x, fmt(+Z.toFixed(6)), g.ml - 6, g.Y(Z), { align: 'right', base: 'middle' });
    }
    text(x, 'R (m)', g.ml + g.pw / 2, geo.rzH - 6, { align: 'center' });
    x.save(); x.translate(11, g.mt + g.ph / 2); x.rotate(-Math.PI / 2); text(x, 'Z (m)', 0, 0, { align: 'center' }); x.restore();
  }

  function stripArea(k) { const top = k * (geo.ST_TOP + geo.SH + geo.ST_UNDER + geo.ST_GAP) + geo.ST_TOP;
    return { top, pw: geo.RW - geo.ML - geo.MR }; }

  function drawStrips(i0, i1, a) {
    const x = ctx.strips; x.fillStyle = L.surf; x.fillRect(0, 0, geo.RW, geo.stripsH);
    const rr = D.rings[ring()].rows || {};
    strips.forEach((s, k) => {
      // reflected left-right (the strip's first cell at the right): a quarter turn lays it as the poloidal plane does
      const { top, pw } = stripArea(k), X = v => geo.ML + (1 - v / s.width) * pw, Y = v => top + (8 - v) / 8 * geo.SH;
      text(x, fitText(x, [s.title, s.title.replace('every cell, ', '')], geo.RW - geo.ML - 4, 13), geo.ML, top - 26,
           { size: 13, color: L.ink });
      for (const [xa, xb, lab] of s.segments) {   // shorter forms ('inner leg', 'leg') where the segment is narrow
        const words = lab.replace('\n', ' ').split(' '), w = Math.abs(X(xb) - X(xa)) - 4;
        const t = fitText(x, words.map((_, i) => words.slice(i).join(' ')), w);
        if (!t) continue;
        const half = x.measureText(t).width / 2, cx = Math.min(Math.max(X((xa + xb) / 2), half + 2), geo.RW - half - 2);
        text(x, t, cx, top - 7, { align: 'center' });
      }
      for (const [xa, xb, lab] of s.under || []) {   // the lower band's regions, under it ('PF' where narrow)
        const t = fitText(x, lab.endsWith('private flux') ? [lab, lab.replace('private flux', 'PF'), 'PF'] : [lab],
                          Math.abs(X(xb) - X(xa)) - 4);
        if (!t) continue;
        const half = x.measureText(t).width / 2, cx = Math.min(Math.max(X((xa + xb) / 2), half + 2), geo.RW - half - 2);
        text(x, t, cx, Y(0) + 14, { align: 'center' });
      }
      const R = s.rects;
      for (let r = 0; r < s.cells.length; r++) {
        const xa_ = X(R[4 * r]), xb_ = X(R[4 * r] + 1), x0 = Math.min(xa_, xb_), x1 = Math.max(xa_, xb_);
        const y1 = Y(R[4 * r + 1]), y0 = Y(R[4 * r + 1] + R[4 * r + 2]);
        x.fillStyle = lut[ci(s.cells[r], i0, i1, a)];
        if (R[4 * r + 3]) x.fillRect(x0 + 0.4, y0 + 0.4, x1 - x0 - 0.8, y1 - y0 - 0.8);
        else x.fillRect(Math.floor(x0), Math.floor(y0), Math.ceil(x1) - Math.floor(x0), Math.ceil(y1) - Math.floor(y0));
      }
      if (s.sep !== null && s.sep !== undefined) {   // the separatrix, between a strip's two bands
        x.strokeStyle = L.ink; x.lineWidth = 0.9; x.setLineDash([4, 2]);
        x.beginPath(); x.moveTo(X(0), Y(s.sep)); x.lineTo(X(s.width), Y(s.sep)); x.stroke(); x.setLineDash([]); }
      x.strokeStyle = L.muted; x.lineWidth = 0.6;
      for (const [xa] of s.segments) if (xa > 0) { x.beginPath(); x.moveTo(X(xa), Y(8)); x.lineTo(X(xa), Y(0)); x.stroke(); }
      if (s.mirror_x !== null) { x.strokeStyle = L.ink; x.lineWidth = 1.4; x.beginPath(); x.moveTo(X(s.mirror_x), Y(8));
        x.lineTo(X(s.mirror_x), Y(0)); x.stroke(); }
      // the space-time ring: its row outlined in every segment
      x.strokeStyle = L.accent; x.lineWidth = 1.2;
      for (const [xa, xb] of s.segments) { const q = rr[`${k}:${xa}`]; if (!q) continue;
        x.strokeRect(Math.min(X(xa), X(xb)), Y(q[0] + q[1]), Math.abs(X(xb) - X(xa)), Y(q[0]) - Y(q[0] + q[1])); }
      for (const [lab, v] of (s.ylabels || [['separatrix', 4], ['SOL', 6]]))
        text(x, lab, geo.ML - 8, Y(v), { align: 'right', base: 'middle' });
      const cellRect = r => { const xa_ = X(R[4 * r]), xb_ = X(R[4 * r] + 1), y0 = Y(R[4 * r + 1] + R[4 * r + 2]);
        return [Math.min(xa_, xb_), y0, Math.abs(xb_ - xa_), Y(R[4 * r + 1]) - y0]; };
      x.fillStyle = hatch(x);
      for (const c of D.bad[i0]) { const r = s.where[c]; if (r >= 0) x.fillRect(...cellRect(r)); }
      const bxs = boxSets();   // the boxes of cells, shaded; the dragged corners outlined
      if (bxs.length) { x.globalAlpha = 0.32;
        bxs.forEach((cs, m) => { x.fillStyle = pickCol(m, bxs.length);
          for (const c of cs) { const r = s.where[c]; if (r >= 0) x.fillRect(...cellRect(r)); } });
        x.globalAlpha = 1; }
      if (boxDrag) { x.setLineDash([3, 2]); x.lineWidth = 1.6; x.strokeStyle = L.accent;
        for (const c of boxDrag) { const r = c >= 0 ? s.where[c] : -1; if (r >= 0) x.strokeRect(...cellRect(r)); }
        x.setLineDash([]); }
      const prs = probes();
      prs.forEach((pr, m) => {
        const q = pr >= 0 ? s.where[pr] : -1;
        if (q < 0) return;
        x.lineWidth = 2; x.strokeStyle = prs.length > 1 ? pickCol(m, prs.length) : L.ink;
        x.strokeRect(Math.min(X(R[4 * q]), X(R[4 * q] + 1)) - 1, Y(R[4 * q + 1] + R[4 * q + 2]) - 1,
                     Math.abs(X(R[4 * q] + 1) - X(R[4 * q])) + 2, Y(R[4 * q + 1]) - Y(R[4 * q + 1] + R[4 * q + 2]) + 2);
        if (prs.length > 1) pickTag(x, m, Math.max(X(R[4 * q]), X(R[4 * q] + 1)) + 2, Y(R[4 * q + 1] + R[4 * q + 2]) - 1,
                                    pickCol(m, prs.length));
      });
    });
    // colour bar
    const top = geo.stripsH - geo.CB + 8, pw = geo.RW - geo.ML - geo.MR, h = 12;
    for (let p = 0; p < pw; p++) { x.fillStyle = lut[Math.min(254, Math.floor(p / pw * 255))]; x.fillRect(geo.ML + p, top, 1.5, h); }
    x.fillStyle = L.ink2;
    if (D.cbar.extend[0]) { x.beginPath(); x.moveTo(geo.ML - 2, top); x.lineTo(geo.ML - 10, top + h / 2); x.lineTo(geo.ML - 2, top + h); x.fill(); }
    if (D.cbar.extend[1]) { const e = geo.ML + pw; x.beginPath(); x.moveTo(e + 2, top); x.lineTo(e + 10, top + h / 2); x.lineTo(e + 2, top + h); x.fill(); }
    for (const [f, lab] of D.cbar.ticks) text(x, lab, geo.ML + f * pw, top + h + 14, { align: 'center' });
    text(x, D.cbar.label + (D.bad.some(b => b.length) ? `   (${D.bad_note})` : ''), geo.ML + pw / 2, top + h + 30, { align: 'center' });
  }

  function drawST(pos) {
    const x = ctx.st; x.fillStyle = L.surf; x.fillRect(0, 0, geo.RW, geo.stH);
    const pw = geo.RW - geo.ML - geo.MR;
    strips.forEach((s, k) => {
      const top = k * (geo.T_TOP + geo.TH + 10) + geo.T_TOP, X = v => geo.ML + (1 - v / s.width) * pw;   // as the strips
      const ttl = fitText(x, [`${s.title.replace('every cell, unrolled', 'along the field')}: ${D.rings[ring()].label}, ` +
                                `time upward`, `along the field: ${D.rings[ring()].label}, time upward`,
                                `${D.rings[ring()].label}, time upward`], geo.RW - geo.ML - 4, 12);
      text(x, ttl, geo.ML, top - 10, { size: 12, color: L.ink });
      x.imageSmoothingEnabled = false;   // the image's columns in strip order, drawn reflected as the strips
      x.save(); x.translate(geo.ML + pw, top); x.scale(-1, 1); x.drawImage(geo.st[k], 0, 0, pw, geo.TH); x.restore();
      x.strokeStyle = L.muted; x.lineWidth = 0.6;
      for (const [xa] of s.segments) if (xa > 0) { x.beginPath(); x.moveTo(X(xa), top); x.lineTo(X(xa), top + geo.TH); x.stroke(); }
      if (s.mirror_x !== null) { x.strokeStyle = L.ink; x.lineWidth = 1.4; x.beginPath(); x.moveTo(X(s.mirror_x), top);
        x.lineTo(X(s.mirror_x), top + geo.TH); x.stroke(); }
      const prs = probes();
      prs.forEach((pr, m) => {
        const pc = D.rings[ring()].strips[k].indexOf(pr);
        if (pc < 0) return;
        x.fillStyle = prs.length > 1 ? pickCol(m, prs.length) : L.ink; const px = X(pc + 0.5);
        x.beginPath(); x.moveTo(px - 5, top - 2); x.lineTo(px + 5, top - 2); x.lineTo(px, top + 5); x.fill();
      });
      const y = top + geo.TH * (1 - (n > 1 ? pos / (n - 1) : 0));
      x.strokeStyle = L.ink; x.lineWidth = 1.2; x.beginPath(); x.moveTo(geo.ML - 4, y); x.lineTo(geo.ML + pw + 2, y); x.stroke();
      text(x, `${fmt(D.tnum[0])} ${D.tunit}`, geo.ML - 8, top + geo.TH, { align: 'right', base: 'bottom' });
      text(x, `${fmt(D.tnum[n - 1])} ${D.tunit}`, geo.ML - 8, top, { align: 'right', base: 'top' });
    });
    text(x, fitText(x, [D.st_caption, 'cell along the strip'].filter(Boolean), pw + 2 * geo.MR),
         geo.ML + pw / 2, geo.stH - 8, { align: 'center' });
  }

  function draw() {
    const i0 = Math.min(n - 1, Math.floor(pos + 1e-9)), i1 = Math.min(n - 1, i0 + 1);
    const a = interp.checked && playing ? pos - i0 : 0;
    drawRZ(i0, i1, a); drawStrips(i0, i1, a); drawST(i0 + a);
    scrub.value = i0;
    if (!n) { tlab.textContent = 'no frames (no run)'; return; }   // the empty run: nothing to play
    if (D.frames[i0] !== lastSent) {   // the tabs' live charts (LivePlot) follow, in the page
      lastSent = window.__gkvFrame = D.frames[i0];   // (__gkvFrame: for a chart drawn later, to start from)
      window.dispatchEvent(new CustomEvent('gkv:frame', { detail: { frame: lastSent } }));
    }
    const t = D.tnum[i0] + (a ? (D.tnum[i1] - D.tnum[i0]) * a : 0);
    tlab.textContent = `t = ${fmt(t)} ${D.tunit}   frame ${D.frames[i0]}${a ? ' (interpolated)' : ''} of ${D.frames[0]}–${D.frames[n - 1]}`;
  }

  // ---------------------------------------------------------------------------------------------- playback
  function sync() { if (!n) return; const k = D.frames[Math.min(n - 1, Math.floor(pos + 1e-9))];
    if (model.get('frame') !== k) { model.set('frame', k); model.save_changes(); } }
  function tick(ts) {
    if (!playing) return;
    const dt = last ? Math.min((ts - last) / 1000, 0.25) : 0; last = ts;
    pos += dt * (+fpsSel.value);
    if (pos >= n - 1) { if (loop.checked) pos -= n - 1; else { pos = n - 1; pause(); return; } }
    draw(); raf = requestAnimationFrame(tick);
  }
  function play() { if (n < 2) return; if (pos >= n - 1) pos = 0; playing = true; last = 0; btn.innerHTML = ICON.pause;
    raf = requestAnimationFrame(tick); }
  function pause() { playing = false; cancelAnimationFrame(raf); btn.innerHTML = ICON.play; pos = Math.floor(pos + 1e-9);
    draw(); sync(); }
  function step(d) { if (playing) { playing = false; cancelAnimationFrame(raf); btn.innerHTML = ICON.play; }
    pos = Math.max(0, Math.min(n - 1, Math.floor(pos + 1e-9) + d)); draw(); sync(); }

  // pick a cell: it alone is probed, and with toggle, picking the only probed cell again lets it go; with add (Ctrl or
  // Cmd held), it joins the probed cells (look.picks of them at most: the earliest goes), or leaves them if it is one.
  // c < 0: none (with add: they stay)
  function setProbe(c, { toggle = true, add = false } = {}) {
    const cur = probes(), max = (L.picks || []).length || 1;
    const next = add ? (c < 0 ? cur : cur.includes(c) ? cur.filter(x => x !== c) : cur.concat([c]).slice(-max))
                     : (c < 0 || (toggle && cur.length === 1 && cur[0] === c) ? [] : [c]);
    if (next.length !== cur.length || next.some((x, k) => x !== cur[k])) { model.set('probes', next); model.save_changes(); }
    draw(); }
  const adds = e => !!(e && (e.ctrlKey || e.metaKey));   // Ctrl or Cmd held: a pick that adds
  const dpr = () => window.devicePixelRatio || 1;
  const inArea = (g, X, Y) => X >= g.ml && X <= g.ml + g.pw && Y >= g.mt && Y <= g.mt + g.ph;
  function rzCellAt(X, Y) {   // the cell at a point of the poloidal plane's canvas (CSS px); -1: the background or a
    const g = geo.rz, x = X * dpr(), y = Y * dpr();   // margin (what is drawn there is cut off)
    if (!inArea(g, X, Y)) return -1;
    for (const c of rzc) if (ctx.rz.isPointInPath(g.paths[c], x, y) || (D.mirror && ctx.rz.isPointInPath(g.mpaths[c], x, y)))
      return c;
    return -1;
  }
  function probeAt(X, Y, add) {   // the cell at a point of the canvas (CSS px) probed; none there: no probe (add: as they are)
    const c = rzCellAt(X, Y);
    if (c >= 0) { setProbe(c, { add }); showCell(c); } else if (!add) { setProbe(-1); cmd.hide(); }
  }
  // a box of cells (the Probe tab's profiles across it), Alt held: a drag from one cell to another, the box between
  // them; a click, the cell's whole psi line (Alt-Shift: its theta line); a click on the background, no box; with Ctrl
  // or Cmd as well, a box more (add). The notebook makes them boxes (viewer_plots.page_boxes) and sends their cells
  // back (box_cells)
  function setBox(p) { model.set('box_pick', Object.assign({ n: Date.now() }, p)); model.save_changes(); }
  function boxGesture(start, end, moved) {   // start: {a: the first cell, line, add}; end: the cell the drag ended on
    boxDrag = null;
    const add = !!start.add;
    if (moved && start.a >= 0 && end >= 0) setBox({ a: start.a, b: end, add });
    else if (!moved) setBox(start.a >= 0 ? { a: start.a, line: start.line, add } : { add });
    if (!playing) draw();
  }
  // zoom as on the tabs' charts (plotly's gestures): drag a box on the plot area to zoom into it (the box fitted to the
  // area, R and Z on one scale), Shift-drag to pan, double-click (or the reset button) for the sidebar's view again. A
  // click that drags less than DRAG_PX is a click: it probes a cell (zoomed, after DBL_MS, unless it is the first of a
  // double-click). The zoom never goes past ZOOM_MAX times the view's box
  const DRAG_PX = 5, DBL_MS = 300, ZOOM_MAX = 1000;
  function setZoom(box, keep = true) {
    const base = viewBox();
    if (box && base) {   // no smaller than the view's box / ZOOM_MAX, about the same centre
      const big = Math.max(base[1] - base[0], base[3] - base[2]) / ZOOM_MAX, cr = (box[0] + box[1]) / 2, cz = (box[2] + box[3]) / 2;
      if (Math.max(box[1] - box[0], box[3] - box[2]) < big) box = [cr - big / 2, cr + big / 2, cz - big / 2, cz + big / 2];
    }
    zbox = box && base ? box : null;
    if (!zbox) zkey = null;
    if (keep) { keepZoom(); askKey(); }
    buildRZ(); if (!playing) draw();
  }
  let drag = null, dragged = false, clickTimer = 0, panRaf = 0;
  cv.rz.addEventListener('pointerdown', e => {
    const g = geo.rz;
    dragged = false;
    if (e.button !== 0 || !g.b || !inArea(g, e.offsetX, e.offsetY)) return;
    drag = { x: e.offsetX, y: e.offsetY, pan: e.shiftKey && !e.altKey, b: g.b.slice(), moved: false,
             box: e.altKey ? { a: rzCellAt(e.offsetX, e.offsetY), line: e.shiftKey ? 'theta' : 'psi', add: adds(e) } : null };
    cv.rz.setPointerCapture(e.pointerId);
  });
  cv.rz.addEventListener('pointermove', e => {
    if (!drag) return;
    const g = geo.rz;
    if (!drag.moved && Math.hypot(e.offsetX - drag.x, e.offsetY - drag.y) < DRAG_PX) return;
    drag.moved = true;
    if (drag.box) { boxDrag = [drag.box.a, rzCellAt(e.offsetX, e.offsetY)]; if (!playing) draw(); }
    else if (drag.pan) {   // the box the drag began with, moved with the pointer (metres per px: that box's scale)
      const d = drag, dR = (e.offsetX - d.x) / g.s, dZ = (e.offsetY - d.y) / g.s;
      d.to = [d.b[0] - dR, d.b[1] - dR, d.b[2] + dZ, d.b[3] + dZ];
      if (!panRaf) panRaf = requestAnimationFrame(() => { panRaf = 0; if (d.to) setZoom(d.to, false); });
    } else {
      band = [drag.x, drag.y, Math.max(g.ml, Math.min(g.ml + g.pw, e.offsetX)), Math.max(g.mt, Math.min(g.mt + g.ph, e.offsetY))];
      if (!playing) draw();
    }
  });
  function endDrag(e) {   // e: the pointerup (none: the gesture was cancelled)
    const d = drag, g = geo.rz, bd = band;
    drag = null; band = null;
    if (d && d.box) {   // a box gesture: never a probe or a zoom (the click that follows picks nothing)
      if (e) boxGesture(d.box, d.moved ? rzCellAt(e.offsetX, e.offsetY) : -1, d.moved);
      else { boxDrag = null; if (!playing) draw(); }
      return true;
    }
    if (!d || !d.moved) return false;
    if (d.pan) { cancelAnimationFrame(panRaf); panRaf = 0; if (d.to) setZoom(d.to); }
    else if (bd && Math.max(Math.abs(bd[2] - bd[0]), Math.abs(bd[3] - bd[1])) >= DRAG_PX)
      setZoom([g.R(Math.min(bd[0], bd[2])), g.R(Math.max(bd[0], bd[2])), g.Z(Math.max(bd[1], bd[3])), g.Z(Math.min(bd[1], bd[3]))]);
    else if (!playing) draw();
    return true;
  }
  cv.rz.addEventListener('pointerup', e => { dragged = endDrag(e); });   // the click that follows a drag picks nothing
  cv.rz.addEventListener('pointercancel', () => { endDrag(); dragged = false; if (!playing) draw(); });
  cv.rz.onclick = e => {
    if (dragged) { dragged = false; return; }   // the end of a zoom or a pan
    if (e.detail > 1) return;   // a double-click's second click: dblclick has it
    clearTimeout(clickTimer);
    const X = e.offsetX, Y = e.offsetY, add = adds(e);
    if (geo.rz.zoomed) clickTimer = setTimeout(() => probeAt(X, Y, add), DBL_MS); else probeAt(X, Y, add);
  };
  cv.rz.ondblclick = e => {
    clearTimeout(clickTimer);
    if (geo.rz.zoomed && inArea(geo.rz, e.offsetX, e.offsetY)) setZoom(null);
  };
  unzoom.onclick = () => setZoom(null);
  function stripCellAt(X, Y) {   // the cell at a point of the strips' canvas (CSS px); -1: outside every cell
    for (const [k, s] of strips.entries()) {
      const { top, pw } = stripArea(k), v = (1 - (X - geo.ML) / pw) * s.width, y8 = 8 - (Y - top) / geo.SH * 8;
      if (y8 < 0 || y8 > 8 || v < 0 || v > s.width) continue;
      const R = s.rects;
      for (let r = 0; r < s.cells.length; r++)
        if (R[4 * r] <= v && v < R[4 * r] + 1 && R[4 * r + 1] <= y8 && y8 < R[4 * r + 1] + R[4 * r + 2]) return s.cells[r];
    }
    return -1;
  }
  let sdrag = null;   // a box gesture on the strips (Alt held), as on the poloidal plane
  cv.strips.addEventListener('pointerdown', e => {
    if (e.button !== 0 || !e.altKey) return;
    sdrag = { x: e.offsetX, y: e.offsetY, a: stripCellAt(e.offsetX, e.offsetY), line: e.shiftKey ? 'theta' : 'psi',
              add: adds(e), moved: false };
    cv.strips.setPointerCapture(e.pointerId);
  });
  cv.strips.addEventListener('pointermove', e => {
    if (!sdrag || (!sdrag.moved && Math.hypot(e.offsetX - sdrag.x, e.offsetY - sdrag.y) < DRAG_PX)) return;
    sdrag.moved = true; boxDrag = [sdrag.a, stripCellAt(e.offsetX, e.offsetY)]; if (!playing) draw();
  });
  cv.strips.addEventListener('pointerup', e => {
    const d = sdrag; sdrag = null;
    if (d) boxGesture(d, d.moved ? stripCellAt(e.offsetX, e.offsetY) : -1, d.moved);
  });
  cv.strips.addEventListener('pointercancel', () => { sdrag = null; boxDrag = null; if (!playing) draw(); });
  cv.strips.onclick = e => {
    if (e.altKey) return;   // a box gesture (pointerup has it)
    const c = stripCellAt(e.offsetX, e.offsetY), add = adds(e);
    if (c >= 0) { setProbe(c, { add }); showCell(c); } else if (!add) { setProbe(-1); cmd.hide(); } };   // outside every cell: no probe
  cv.st.onclick = e => { const pw = geo.RW - geo.ML - geo.MR; strips.forEach((s, k) => {
    const top = k * (geo.T_TOP + geo.TH + 10) + geo.T_TOP,
          col = Math.min(s.width - 1, Math.floor((1 - (e.offsetX - geo.ML) / pw) * s.width));   // reflected
    if (e.offsetY < top || e.offsetY > top + geo.TH || col < 0 || col >= s.width) return;
    if (playing) { playing = false; cancelAnimationFrame(raf); btn.innerHTML = ICON.play; }
    pos = Math.round((1 - (e.offsetY - top) / geo.TH) * (n - 1)); sync();
    // here a click picks a time too: it never lets a probe go (with add, a cell probed already stays)
    const c = D.rings[ring()].strips[k][col], add = adds(e);
    if (!(add && probes().includes(c))) setProbe(c, { toggle: false, add });
    showCell(c);
  }); };
  btn.onclick = () => (playing ? pause() : play());
  for (const c of [btn, $('.prev'), $('.next'), scrub]) c.disabled = !n;   // the empty run: the controls, idle
  $('.prev').onclick = () => step(-1); $('.next').onclick = () => step(1);
  scrub.oninput = () => { if (playing) { playing = false; cancelAnimationFrame(raf); btn.innerHTML = ICON.play; }
    pos = +scrub.value; draw(); };
  scrub.onchange = () => sync();
  model.on('change:ring', () => { buildST(); draw(); });
  el.addEventListener('keydown', e => {
    if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
    if (e.key === ' ') { e.preventDefault(); playing ? pause() : play(); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); step(1); }
    else if (e.key === 'Escape') { setProbe(-1); if (boxSets().length) setBox({}); }
  });
  model.on('change:frame', () => { if (playing) return; const j = D.frames.indexOf(model.get('frame'));
    if (j >= 0 && j !== Math.floor(pos + 1e-9)) { pos = j; draw(); } });
  // another view chosen in the sidebar (this movie's trait; the notebook makes a new movie for it): its kept zoom, if any
  model.on('change:zoom', () => { zbox = keptZoom(); zkey = null; tellZoom(); askKey(); buildRZ(); if (!playing) draw(); });
  model.on('change:background', () => { if (!playing) draw(); });
  model.on('change:layers', () => { if (!playing) draw(); });
  model.on('change:drifts', () => { readDrifts(); zkey = null; askKey(); if (!playing) draw(); });
  const onBackground = () => { if (!playing) draw(); };   // the picture arrived (BackgroundLoader)
  window.addEventListener('gkv:background', onBackground);
  model.on('change:probes', () => { if (!playing) draw(); if (!probes().length) cmd.hide(); });
  model.on('change:box_cells', () => { if (!playing) draw(); });
  model.on('change:look', () => { applyLook(); buildST(); draw(); });
  // the keys and the mouse, under the bar's ? (until 2026-12-10 a paragraph under the movie)
  help.innerHTML = '<dl>' + [
    ['Space, ← →', 'play or pause, step (after a click on the movie)'],
    ['click a cell', 'probe it: its time traces (the Probe tab) and its pgkyl commands. Again, on the background, or Esc: no probe'],
    ['Ctrl / ⌘ click', 'one more cell, or box, to compare; again: takes it away'],
    ['Alt-drag', 'a box of cells: its profiles along ψ and θ (the Probe tab), on the plane or the strips'],
    ['Alt-click', "the cell's whole ψ line; with Shift, its θ line; on the background: no box"],
    ['drag the plane', 'zoom into a box; Shift-drag: pan; double-click: back'],
    ['click the space-time panel', 'that cell at that time'],
    ['click a curve', 'in any chart: the pgkyl command that gives it. So does a click on a map figure'],
  ].map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('') + '</dl><p>One colour scale over the frames played. The charts follow ' +
    'the movie; the rest of the page when it pauses.</p>';
  $('.ask').onclick = () => help.classList.toggle('on');

  let draws = 0; const _draw = draw;   // data-draws: frames drawn so far (the playback test reads it)
  draw = () => { _draw(); el.dataset.draws = ++draws; };
  // for the checks: the canvas pixel of a point (R, Z) on the poloidal plane and back, the box shown [R0, R1, Z0, Z1]
  // (zoomed: the page's), whether it is zoomed
  el.__rz = { px: (R, Z) => [geo.rz.X(R) * dpr(), geo.rz.Y(Z) * dpr()], box: () => geo.rz.b,
              at: (x, y) => [geo.rz.R(x / dpr()), geo.rz.Z(y / dpr())], zoomed: () => !!geo.rz.zoomed,
              area: () => [geo.rz.ml, geo.rz.mt, geo.rz.ml + geo.rz.pw, geo.rz.mt + geo.rz.ph].map(v => v * dpr()),
              lines: () => model.get('layers') || [], view: () => geo.rz.view };
  applyLook(); layout(); draw();
  // re-laid out on a change of its width or (the page fitted to the window) its cell's height, on the next animation
  // frame (not inside the observer's callback)
  const size = () => [el.clientWidth, cell ? cell.clientHeight : 0];
  let was = size(), pending = 0;
  const ro = new ResizeObserver(() => {
    const now = size();
    if (pending || now.every((v, i) => Math.abs(v - was[i]) <= 4)) return;
    pending = requestAnimationFrame(() => { pending = 0; was = size(); layout(); draw(); });
  });
  if (cell) ro.observe(cell);
  ro.observe(el);
  return () => { ro.disconnect(); cancelAnimationFrame(raf); cancelAnimationFrame(pending); playing = false;
    cancelAnimationFrame(panRaf); clearTimeout(clickTimer);
    model.off('msg:custom', onMsg);
    window.removeEventListener('gkv:background', onBackground);
    if (cell && cell.dataset.gkvBar === me) { cell.style.removeProperty('z-index'); delete cell.dataset.gkvBar; } };
}
export default { render };
"""


class PageShell(anywidget.AnyWidget):
  """What the header's buttons do (gk_viewer.py's header, plain HTML; viewer_plots.page_css draws it): once per page,
    on the document. [data-gkv=settings]: the settings drawer opens or closes (<html data-gkv-settings>, kept in this
    tab's sessionStorage); [data-gkv=link]: the page's address copied, without its access token. A panel of the header
    (details.gkv-pop) closes on a click outside it; Esc closes it and the drawer. A fold opened (another details): a
    resize, for the charts in it. Hidden."""
  _esm = r"""
function render({ el }) {
  el.style.display = 'none';
  if (window.__gkvShell) return;
  window.__gkvShell = true;
  const root = document.documentElement, KEY = 'gkv-settings';
  const keep = v => { try { sessionStorage.setItem(KEY, v); } catch (e) { /* no storage here: closed on a reload */ } };
  const settings = on => { if (on) root.dataset.gkvSettings = 'open'; else delete root.dataset.gkvSettings; keep(on ? 'open' : ''); };
  try { if (sessionStorage.getItem(KEY) === 'open') settings(true); } catch (e) { /* no storage here */ }
  const pops = () => [...document.querySelectorAll('details.gkv-pop[open]')];
  const hit = (path, sel) => path.find(n => n.matches && n.matches(sel));
  async function copyLink(btn) {
    const u = new URL(location.href);
    u.searchParams.delete('access_token');
    let ok = true;
    try { await navigator.clipboard.writeText(u.href); }
    catch (e) {   // no clipboard API (an http page that is not localhost): select and copy
      const ta = document.createElement('textarea'); ta.value = u.href; document.body.append(ta); ta.select();
      try { ok = document.execCommand('copy'); } catch (e2) { ok = false; }
      ta.remove();
    }
    btn.dataset.said = ok ? 'copied' : 'not copied';
    setTimeout(() => { delete btn.dataset.said; }, 1500);
  }
  document.addEventListener('click', e => {
    const path = e.composedPath(), b = hit(path, '[data-gkv]');
    // a dropdown's list is drawn in the body: a click in it is one in the panel that holds the dropdown
    if (!hit(path, '[data-radix-popper-content-wrapper], [role=listbox], [role=dialog]'))
      for (const d of pops()) if (!path.includes(d)) d.open = false;
    if (!b) return;
    if (b.dataset.gkv === 'settings') settings(root.dataset.gkvSettings !== 'open');
    else if (b.dataset.gkv === 'link') copyLink(b);
  }, true);
  document.addEventListener('keydown', e => {
    // (the movie's own Esc: no probe; an open dropdown's: its list shut)
    if (e.key !== 'Escape' || e.defaultPrevented || hit(e.composedPath(), '.gkv-movie')) return;
    if (pops().length) pops().forEach(d => { d.open = false; }); else settings(false);
  });
  // a panel of the header that would reach past the window's right edge: moved left, to end 16 px from it
  function place(d) {
    const panel = d.querySelector('.gkv-panel');
    if (!panel || d.classList.contains('gkv-right')) return;
    panel.style.left = '0px';
    panel.style.left = Math.min(0, innerWidth - 16 - panel.getBoundingClientRect().right) + 'px';
  }
  document.addEventListener('toggle', e => {
    if (!e.target.open) return;
    if (e.target.matches('.gkv-pop')) place(e.target); else window.dispatchEvent(new Event('resize'));
  }, true);
}
export default { render };
"""


class TabBar(anywidget.AnyWidget):
  """The charts' tabs: tabs (names, side by side), menus ([label, names]: each a button at the right end that drops its
    names down), value (the open one; a click sets it, the notebook draws it). The button of the menu that holds the
    open one names it. [data-tab=<name>]: each one's element, a menu's too."""
  tabs = traitlets.List().tag(sync=True)
  menus = traitlets.List().tag(sync=True)
  value = traitlets.Unicode('').tag(sync=True)
  _css = """
.gkv-tabs { display: flex; align-items: center; gap: 2px; flex-wrap: wrap; padding: 3px; border-radius: 8px;
  background: var(--gkv-strip, var(--muted)); font-family: var(--marimo-text-font, inherit); font-size: 13px; line-height: 1.2; }
.gkv-tabs button { border: 0; background: transparent; color: var(--muted-foreground); font: inherit; cursor: pointer;
  padding: 6px 7px; border-radius: 6px; white-space: nowrap; }
.gkv-tabs button:hover { color: var(--foreground); }
.gkv-tabs button:focus-visible { outline: 2px solid var(--ring, currentColor); outline-offset: -2px; }
.gkv-tabs button.on { background: var(--background); color: var(--foreground); box-shadow: 0 1px 2px rgba(0, 0, 0, 0.15); }
.gkv-tabs .gap { flex: 1; }
.gkv-tabs .menu { position: relative; }
.gkv-tabs .list { display: none; position: absolute; right: 0; top: calc(100% + 5px); z-index: 60; min-width: 10rem;
  padding: 4px; border: 1px solid var(--border); border-radius: 8px; background: var(--background);
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.25); }
.gkv-tabs .menu.open .list { display: block; }
.gkv-tabs .list button { display: block; width: 100%; text-align: left; }
.gkv-tabs .list button.on { background: var(--muted); box-shadow: none; }
"""
  _esm = r"""
function render({ model, el }) {
  el.classList.add('gkv-tabs');
  el.setAttribute('role', 'tablist');
  const all = [], menus = [];
  const close = () => menus.forEach(m => { m.box.classList.remove('open'); m.head.setAttribute('aria-expanded', 'false'); });
  function pick(name) { close(); if (model.get('value') !== name) { model.set('value', name); model.save_changes(); } show(); }
  function button(name, to, role) {
    const b = document.createElement('button');
    b.type = 'button'; b.textContent = name; b.dataset.tab = name; b.setAttribute('role', role);
    b.onclick = () => pick(name);
    to.append(b); all.push(b);
  }
  for (const name of model.get('tabs')) button(name, el, 'tab');
  const gap = document.createElement('span'); gap.className = 'gap'; el.append(gap);
  for (const [label, names] of model.get('menus')) {
    const box = document.createElement('div'), head = document.createElement('button'), list = document.createElement('div');
    box.className = 'menu'; list.className = 'list'; list.setAttribute('role', 'menu');
    head.type = 'button'; head.setAttribute('aria-haspopup', 'menu'); head.setAttribute('aria-expanded', 'false');
    head.onclick = () => { const open = !box.classList.contains('open'); close();
      box.classList.toggle('open', open); head.setAttribute('aria-expanded', String(open)); };
    for (const name of names) button(name, list, 'menuitem');
    box.append(head, list); el.append(box); menus.push({ box, head, label, names });
  }
  // the open tab, on the page as well (html[data-gkv-tab]): the tabs' column (the notebook's at_charts) holds every
  // tab built so far, and shows the one it names at once, before the kernel has heard of the click; each tab keeps
  // its own scroll in that column; 'gkv:tab' tells the charts of a tab shown again to catch up
  const scrolls = {};
  const column = () => document.querySelector('.marimo-cell[data-cell-name=at_charts]');
  function show() {
    const now = model.get('value'), root = document.documentElement, was = root.dataset.gkvTab, col = column();
    for (const b of all) { const on = b.dataset.tab === now; b.classList.toggle('on', on); b.setAttribute('aria-selected', String(on)); }
    for (const m of menus) { const on = m.names.includes(now);
      m.head.textContent = `${on ? now : m.label} ▾`; m.head.classList.toggle('on', on); }
    el.dataset.open = now;   // for the checks
    if (was === now) return;
    if (col && was !== undefined) scrolls[was] = col.scrollTop;
    root.dataset.gkvTab = now;
    if (col) col.scrollTop = scrolls[now] || 0;
    window.dispatchEvent(new CustomEvent('gkv:tab', { detail: { tab: now } }));
  }
  const outside = e => { if (!e.composedPath().some(n => menus.some(m => m.box === n))) close(); };
  const esc = e => { if (e.key === 'Escape') close(); };
  document.addEventListener('click', outside, true);
  el.addEventListener('keydown', esc);
  model.on('change:value', show);
  show();
  return () => { document.removeEventListener('click', outside, true); model.off('change:value', show); };
}
export default { render };
"""


class BackgroundLoader(anywidget.AnyWidget):
  """The device picture behind the poloidal plane (viewer_plots.device_background) for the page: sent once per
    page load and kept as window.__gkvBackground[key], an image the movie draws (Movie.background names its key and
    where it goes). Hidden."""
  key = traitlets.Unicode('').tag(sync=True)
  src = traitlets.Unicode('').tag(sync=True)
  _esm = r"""
function render({ model, el }) {
  el.style.display = 'none';
  const key = model.get('key'), all = window.__gkvBackground = window.__gkvBackground || {};
  if (!key || all[key]) return;
  const im = new Image();
  im.onload = () => window.dispatchEvent(new Event('gkv:background'));
  im.src = model.get('src'); all[key] = im;
}
export default { render };
"""


def _background_key(bg):
  """A name for the picture's pixels (the same picture: the same name, loaded once)."""
  return hashlib.sha1(np.ascontiguousarray(bg[0]).tobytes()).hexdigest()[:16]


_PNG = {}  # picture key -> its data URL (encoding the PNG takes ~1.4 s)


def background_loader(bg):
  """A BackgroundLoader with viewer_plots.device_background()'s picture bg, as a PNG (encoded once per picture)."""
  key = _background_key(bg)
  if key not in _PNG:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(bg[0]).save(buf, 'PNG', optimize=True)
    _PNG[key] = 'data:image/png;base64,' + base64.b64encode(
        buf.getvalue()).decode()
  return BackgroundLoader(key=key, src=_PNG[key])


def background_ref(bg):
  """The Movie's background for picture bg ((pixels, extent, opacity): viewer_plots.device_background's, its opacity
  the page's slider; None: {})."""
  if bg is None:
    return {}
  return dict(key=_background_key(bg), extent=list(bg[1]), opacity=float(bg[2]))


class PlotlyLoader(anywidget.AnyWidget):
  """Puts plotly.js (the copy plotly.py ships, the version its figures are written for) into the page once, for
    the LivePlots: marimo bundles its own plotly but does not expose it. Hidden; ~5 MB, sent once per page load."""
  src = traitlets.Unicode('').tag(sync=True)
  _esm = r"""
function render({ model, el }) {
  el.style.display = 'none';
  if (window.Plotly || window.__gkvPlotlyLoading) return;
  window.__gkvPlotlyLoading = true;
  const s = document.createElement('script');
  s.textContent = model.get('src');   // plotly.min.js: a UMD bundle, sets window.Plotly
  document.head.appendChild(s);
  window.dispatchEvent(new Event('gkv:plotly'));
}
export default { render };
"""


class FontLoader(anywidget.AnyWidget):
  """The tracked stand-in fonts (fonts/, viewer_plots.FONT_FILES; upright faces) for the page: registered with
    FontFace, so the page and its charts draw a theme's fonts where the real ones are not installed, and kept as
    @font-face rules (window.__gkvFontCSS) for the charts' slide downloads, which draw in an image that sees no font
    of the page. Hidden; ~2.9 MB (Merriweather 1.2 MB of it), sent once per page load."""
  faces = traitlets.List().tag(sync=True)
  _esm = r"""
async function render({ model, el }) {
  el.style.display = 'none';
  if (window.__gkvFontCSS !== undefined) return;
  window.__gkvFontCSS = '';
  const rules = [];
  for (const f of model.get('faces')) {
    try {
      const face = new FontFace(f.family, bytes(f.b64), { weight: String(f.weight), style: 'normal' });
      document.fonts.add(await face.load());
    } catch (e) { console.warn('gkv: font', f.family, e); }
    rules.push(`@font-face { font-family: '${f.family}'; font-weight: ${f.weight}; font-style: normal; ` +
               `src: url(data:${f.mime};base64,${f.b64}); }`);
  }
  window.__gkvFontCSS = rules.join('\n');
  window.dispatchEvent(new Event('gkv:fonts'));
}
function bytes(s) { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; }
export default { render };
"""


def font_loader():
  """A FontLoader with the upright faces of every tracked font (family and weight from the files themselves)."""
  from matplotlib.ft2font import FT2Font
  faces = []
  for p in vp.FONT_FILES:
    ft = FT2Font(p)
    if 'Italic' in ft.style_name:
      continue
    faces.append(
        dict(family=ft.family_name,
             weight=700 if 'Bold' in ft.style_name else 400,
             mime='font/otf' if p.endswith('.otf') else 'font/ttf',
             b64=base64.b64encode(open(p, 'rb').read()).decode()))
  return FontLoader(faces=faces)


class LivePlot(anywidget.AnyWidget):
  """A plotly figure that follows the movie in the page: on each 'gkv:frame' event (the movie draws a frame) its
    tagged traces take that frame's y and its tagged shapes that frame's position (viewer_plots.live_spec), without
    the kernel. While the movie plays it rewrites plotly's own SVG (the line paths, markers and shape lines, through
    plotly's axis maps: ~1 ms a frame); when playback stops it hands plotly the shown frame (Plotly.restyle /
    relayout), so hover and a resize agree with the drawing (a line in pieces, NaN between them: drawn whole into
    plotly's first path of it, the others emptied). Where plotly's SVG is not laid out as expected it uses those calls
    throughout, at most a third of the time. A chart marimo renders again into the same element (the cell re-ran)
    does not blink: the one shown is put back and held while the new one is drawn hidden over it, then they swap. A
    click on a curve: its pgkyl commands (meta.pgkyl) in a box under the chart at the frame shown, following it, kept
    across such a rebuild. fig: the figure's JSON; frame: the notebook's frame.
    slides: viewer_plots.slide_spec for each of viewer_plots.EXPORT_NAMES: buttons in the chart's toolbar download it as
    shown or laid out for a slide, as a PNG of the frame it shows, its fonts embedded (window.__gkvSlides[name](size):
    the same image as a data URL; (size, true): the figure drawn). panels: the chart's subplots (viewer_plots.
    subplot_refs; none for a single plot), each with a box to tick: with any ticked, the buttons download those panels
    as a chart of their own, laid out by the kernel when the boxes change (_picked; source and pal: the chart and its
    look, kept for it; window.__gkvPicks[name]: set(refs), figure(size), image(size), for the checks). The zoom: an
    axis zoomed or panned on the page keeps its range in a new chart of the same kind (chart: its kind, e.g.
    'midplane_profiles') whose axis is titled the same (titles: viewer_plots.axis_titles), until reset (a
    double-click, plotly's reset button); kept in this tab's sessionStorage ('gkv-chart-zoom'), so a sidebar change, a
    frame chosen or a reload keep it. The downloads draw it, a slide's and the ticked panels' too (their specs' axes:
    their axes' keys -> the chart's). width0: the width (px) the chart's layout was made for (viewer_plots.
    SCREEN_WIDTH); drawn narrower, its columns keep the gaps they have there in px (columnFit)."""
  fig = traitlets.Dict().tag(sync=True)
  slides = traitlets.Dict().tag(sync=True)
  name = traitlets.Unicode('chart').tag(sync=True)
  chart = traitlets.Unicode('').tag(sync=True)
  titles = traitlets.Dict({}).tag(sync=True)
  live = traitlets.Dict().tag(sync=True)
  frame = traitlets.Int(-1).tag(sync=True)
  panels = traitlets.List().tag(sync=True)
  width0 = traitlets.Int(vp.SCREEN_WIDTH).tag(sync=True)

  def __init__(self, *, source=None, pal=None, **traits):
    super().__init__(**traits)
    self._source, self._pal = source, pal
    self.on_msg(self._picked)

  def _picked(self, _, content, buffers):
    """The page's ticked panels (content: kind 'pick', a key, their x axis refs): their downloads
      (viewer_plots.selection_spec), sent back under the key, or what went wrong (said under the chart)."""
    del buffers
    if not isinstance(content, dict) or content.get('kind') != 'pick':
      return
    refs = [x for x in self.panels if x in (content.get('refs') or ())]
    try:
      if not refs or self._source is None:
        raise ValueError('no panel of this chart is ticked')
      out = dict(
          specs=vp.selection_spec(self._source, refs, self._pal, self.name))
    except Exception as e:
      out = dict(error=f'{type(e).__name__}: {e}')
    self.send(dict(out, kind='pick', key=content.get('key')))

  _css = CMD_CSS + """.gkv-live { width: 100%; position: relative; }
.gkv-live .gkv-wrap.gkv-under { position: absolute; left: 0; right: 0; top: 0; visibility: hidden; opacity: 0;
  pointer-events: none; }
.gkv-live .gkv-live-note { min-height: 1.3em; font-size: 12px; opacity: 0.75; padding-left: 60px; }
.gkv-live .gkv-wrap { position: relative; margin-top: 26px; }
.gkv-live .modebar-container { top: -26px !important; }   /* a band of its own: on the plot it hid the legend's end */
.gkv-live .gkv-picks { position: absolute; inset: 0; pointer-events: none; }
.gkv-live .gkv-pick { position: absolute; pointer-events: auto; line-height: 0; padding: 2px; border-radius: 3px;
  background: rgba(127, 127, 127, 0.15); opacity: 0; transition: opacity 0.15s; cursor: pointer; }
.gkv-live .gkv-pick input { margin: 0; width: 13px; height: 13px; cursor: pointer; }
.gkv-live:hover .gkv-pick, .gkv-live .gkv-picks.any .gkv-pick { opacity: 0.85; }
.gkv-live .gkv-pick.on { opacity: 1; }"""
  _esm = ONE_JS + CMD_JS + r"""
function plotlyReady() {
  return new Promise((ok, fail) => {
    if (window.Plotly) return ok(window.Plotly);
    const t0 = Date.now(), poll = setInterval(() => {
      if (window.Plotly) { clearInterval(poll); ok(window.Plotly); }
      else if (Date.now() - t0 > 30000) { clearInterval(poll); fail(new Error('plotly.js did not load')); }
    }, 50);
  });
}
function bytes(s) { const b = atob(s), a = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; }
const LINE = /^M([-\d.e+]+),([-\d.e+]+)L([-\d.e+]+),([-\d.e+]+)$/;

// What a frame changes in plotly's SVG, and the pixel maps: null when it is not laid out as expected
function bind(div, traces, shapes) {
  const fl = div._fullLayout;
  if (!fl) return null;
  const axis = ref => (/^[xy]\d*$/.test(ref || '') ? fl[ref[0] + 'axis' + ref.slice(1)] : null);   // 'y3' -> yaxis3
  const groups = new Map();
  for (const g of div.querySelectorAll('g.trace.scatter')) {
    const cd = g.__data__, t = cd && cd[0] && cd[0].trace;
    if (t) groups.set(t.index, [g, cd, t]);
  }
  const T = [], S = [];
  for (const tr of traces) {
    const [g, cd, t] = groups.get(tr.index) || [];
    if (!g || cd.length !== tr.n || (t.line && t.line.shape !== 'linear')) return null;
    const xa = axis(t.xaxis), ya = axis(t.yaxis);
    // plotly draws a line with gaps (NaN between pieces: a box's edge values) as one path per piece
    const lines = Array.from(g.querySelectorAll('path.js-line'));
    if (!xa || !ya || !xa.c2p || !ya.c2p || (!lines.length && String(t.mode).includes('lines'))) return null;
    const xs = Float64Array.from(cd, c => xa.c2p(c.x));   // x is the same at every frame
    const pts = Array.from(g.querySelectorAll('.points path.point'), p => [p, p.__data__ && p.__data__.i]);
    if (pts.some(([, i]) => !(i >= 0 && i < tr.n))) return null;
    T.push({ tr, lines, xs, ya, pts });
  }
  for (const sh of shapes) {
    const p = div.querySelector(`.shapelayer path[data-index="${sh.index}"]`), fs = fl.shapes && fl.shapes[sh.index];
    const m = p && LINE.exec(p.getAttribute('d') || ''), a = fs && axis(sh.axis === 'x' ? fs.xref : fs.yref);
    if (!m || !a || !a.c2p) return null;
    S.push({ sh, p, a, keep: sh.axis === 'x' ? [m[2], m[4]] : [m[1], m[3]] });   // the other axis's ends stay
  }
  return { T, S };
}
function drawSVG(F, j) {
  for (const { tr, lines, xs, ya, pts } of F.T) {
    const y = tr.y, o = j * tr.n;
    if (lines.length) {   // the whole line, its pieces too, in plotly's first path; its other paths empty
      let d = '', pen = 'M';
      for (let k = 0; k < tr.n; k++) {
        const v = y[o + k];
        if (!isFinite(v)) { pen = 'M'; continue; }
        d += pen + xs[k].toFixed(2) + ',' + ya.c2p(v).toFixed(2); pen = 'L';
      }
      lines[0].setAttribute('d', d);
      for (let q = 1; q < lines.length; q++) lines[q].setAttribute('d', '');
    }
    for (const [p, i] of pts) {
      const v = y[o + i];
      if (isFinite(v)) { p.setAttribute('transform', `translate(${xs[i].toFixed(2)},${ya.c2p(v).toFixed(2)})`); p.style.display = ''; }
      else p.style.display = 'none';
    }
  }
  for (const { sh, p, a, keep } of F.S) {
    const v = sh.v[j];
    p.style.opacity = v === null ? 0 : sh.op;
    if (v === null) continue;
    const q = (a._offset + a.c2p(v)).toFixed(2);
    p.setAttribute('d', sh.axis === 'x' ? `M${q},${keep[0]}L${q},${keep[1]}` : `M${keep[0]},${q}L${keep[1]},${q}`);
  }
}

// A chart for a slide (viewer_plots.slide_spec): the page's current traces (the frame shown) in the slide's styles,
// the slide's layout with the cursors where they are now, drawn by plotly as SVG, the tracked fonts embedded (an
// image sees no font of the page), then rasterized at the spec's dpi. Returns a PNG data URL.
function merge(a, b) {
  for (const [k, v] of Object.entries(b)) a[k] = (v && typeof v === 'object' && !Array.isArray(v) && a[k] && typeof a[k] === 'object')
    ? merge(a[k], v) : v;
  return a;
}
function slideFigure(gd, spec) {
  // spec.indices / spec.shapes: the page's traces and shapes it draws (a whole chart, or one subplot of it); spec.axes:
  // its axes -> the page's, whose zoom it takes (gd.__gkvZoomed: the axes zoomed or panned on the page)
  const data = spec.indices.map((i, k) => merge(structuredClone(gd.data[i]), spec.traces[k] || {}));
  const layout = Object.assign(structuredClone(spec.layout), { width: spec.width, height: spec.height });
  (layout.shapes || []).forEach((s, k) => { const c = (gd.layout.shapes || [])[spec.shapes[k]]; if (c) for (const q of ['x0', 'x1', 'y0', 'y1']) s[q] = c[q]; });
  const z = gd.__gkvZoomed ? gd.__gkvZoomed() : {};
  for (const [k, pk] of Object.entries(spec.axes || {}))
    if (z[pk]) {   // the page's zoom: plotly's own ticks over it (nticks: as many as the layout chose for its range)
      layout[k] = Object.assign(layout[k] || {}, { range: z[pk].slice(), autorange: false });
      for (const q of ['dtick', 'tick0', 'tickvals']) delete layout[k][q];
    }
  return { data, layout };
}
function pick(spec, gd) {   // a half-width spec of several subplots: the one last pointed at
  return spec.panels ? (spec.panels[gd.__gkvPanel] || spec.panels[spec.first]) : spec;
}
async function slideImage(gd, spec) {
  const url = await Plotly.toImage(slideFigure(gd, spec), { format: 'svg', width: spec.width, height: spec.height });
  let svg = decodeURIComponent(url.slice(url.indexOf(',') + 1));
  svg = svg.replace(/<svg[^>]*>/, m => `${m}<style>${window.__gkvFontCSS || ''}</style>`);
  const img = new Image(), src = URL.createObjectURL(new Blob([svg], { type: 'image/svg+xml' }));
  try {
    img.src = src; await img.decode();
    const k = spec.dpi / 96, c = document.createElement('canvas'), g = c.getContext('2d');
    c.width = Math.round(spec.width * k); c.height = Math.round(spec.height * k);
    // the image's own fonts (the embedded @font-face) load once it is first drawn, its text invisible until then:
    // draw, let them load, draw again
    g.drawImage(img, 0, 0, c.width, c.height);
    await new Promise(ok => setTimeout(ok, 300));
    g.clearRect(0, 0, c.width, c.height);
    g.drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL('image/png');
  } finally { URL.revokeObjectURL(src); }
}
// A layout drawn width px wide, its columns keeping the gaps between them as wide in px as at width0, the width it
// was made for (the tick labels and titles in them would run into the next plot): the plots give way, and paper
// annotations (subplot titles) move with their columns. A column: an x domain holding no other (one spanning several
// columns keeps its ends on theirs). Returns plotly relayout updates: x domains and annotations' x, as made at width0
// and wider (or with no columns side by side); the gaps at most half the row. An axis title longer than its axis is
// written smaller, as is a panel's title wider than its column, at least TITLE_MIN px. The same for a layout drawn height px tall and its rows, made for height0
// (rowFit: its y domains; a text above or below all the plots stays as far from them): between two rows as much as
// the texts there take (tick labels and titles under the upper one, subplot titles over the lower one).
const TITLE_MIN = 10;
const columnFit = (layout, width, width0) => gapFit(layout, width, width0, 'x');
const rowFit = (layout, height, height0) => gapFit(layout, height, height0, 'y');
function gapFit(layout, width, width0, x_) {
  const m = layout.margin || {}, side = v => (v == null ? 80 : v), out = {};
  const ends = x_ === 'x' ? side(m.l) + side(m.r) : side(m.t) + side(m.b), P = width - ends, P0 = width0 - ends;
  const xs = Object.keys(layout).filter(k => k.startsWith(x_ + 'axis') && !(layout[k] || {}).overlaying);
  const doms = xs.map(k => (layout[k] || {}).domain || [0, 1]);
  const uniq = [...new Map(doms.map(d => [d.map(v => v.toFixed(4)).join(), d])).values()];
  const cols = uniq.filter(d => !uniq.some(e => e !== d && e[0] >= d[0] - 1e-6 && e[1] <= d[1] + 1e-6)).sort((a, b) => a[0] - b[0]);
  const apart = cols.length > 1 && cols.every((c, i) => !i || c[0] >= cols[i - 1][1] - 1e-6);
  let map = v => v;
  if (apart && P > 0 && P < P0) {
    let gaps = cols.slice(1).map((c, i) => { const g = c[0] - cols[i][1];
      return x_ === 'x' ? g * P0 / P : Math.max(g, Math.min(g * P0, rowTexts(layout, cols[i][1], c[0])) / P); });
    const lo = cols[0][0], hi = cols[cols.length - 1][1], sum = a => a.reduce((x, y) => x + y, 0);
    gaps = gaps.map(g => g * Math.min(1, 0.5 * (hi - lo) / (sum(gaps) || 1)));
    const ws = cols.map(c => c[1] - c[0]), room = hi - lo - sum(gaps), from = [], to = [];
    let x = lo;
    cols.forEach((c, i) => { const w = ws[i] / sum(ws) * room; from.push(c[0], c[1]); to.push(x, x + w); x += w + (gaps[i] || 0); });
    map = v => {   // piecewise linear over the columns' edges; outside them as made
      if (v <= from[0] || v >= from[from.length - 1]) return v;
      let i = 1;
      while (from[i] < v) i++;
      return to[i - 1] + (v - from[i - 1]) * (to[i] - to[i - 1]) / ((from[i] - from[i - 1]) || 1);
    };
  }
  const outside = v => (x_ === 'x' || P >= P0 ? v : v < 0 ? v * P0 / P : v > 1 ? 1 + (v - 1) * P0 / P : map(v));
  xs.forEach((k, i) => {
    const d = doms[i].map(map), t = (layout[k] || {}).title || {};
    out[`${k}.domain`] = d;
    const ax = layout[k] || {};   // a shorter row: no more ticks than its labels have room for
    const room = Math.max(2, Math.floor((d[1] - d[0]) * P / ((ax.type === 'log' ? 3 : 2) * ((ax.tickfont || {}).size || 12))));
    if (x_ === 'y' && ax.dtick == null && !ax.tickvals) out[`${k}.nticks`] = P < P0 && room < 5 ? room : ax.nticks || 0;   // (5: plotly's own fewest)
    if (!t.text) return;
    const size = (t.font || {}).size || 14, long = textPx(t.text, size, (layout.font || {}).family);
    out[`${k}.title.font.size`] = Math.min(size, Math.max(TITLE_MIN, Math.floor(size * (d[1] - d[0]) * P / long)));   // (whole px: a browser draws no other)
  });
  (layout.annotations || []).forEach((a, i) => {
    const v = a[x_];
    if (a[x_ + 'ref'] !== 'paper' || typeof v !== 'number') return;
    out[`annotations[${i}].${x_}`] = x_ === 'x' ? map(v) : outside(v);
    if (x_ === 'x' && a.yref === 'paper' && !a.showarrow && !a.textangle && (a.xanchor || 'center') === 'center') {   // a panel's title: over its column, inside the figure
      const X = side(m.l) + map(v) * P, size = (a.font || {}).size || 12;
      const wide = doms.filter(d => d[0] <= v && v <= d[1]).map(d => (map(d[1]) - map(d[0])) * P);
      const room = Math.min(2 * Math.min(X, width - X) - 6, ...wide);
      out[`annotations[${i}].font.size`] =
        Math.min(size, Math.max(TITLE_MIN, Math.floor(size * room / textPx(a.text, size, (a.font || {}).family || (layout.font || {}).family))));
    }
  });
  return out;
}
function rowTexts(layout, lo, hi) {   // the height (px) of the texts between the row whose plots end at lo (paper) and the next, from hi
  const near = (a, b) => Math.abs(a - b) < 1e-3, line = (f, or) => 1.3 * ((f || {}).size || or) + 5;
  let under = 0, over = 0;
  for (const [k, ax] of Object.entries(layout)) {
    if (!/^xaxis\d*$/.test(k) || !ax) continue;
    const row = layout[String(ax.anchor || 'y').replace('y', 'yaxis')];
    if (!row || !row.domain || !near(row.domain[0], hi)) continue;
    under = Math.max(under, (ax.showticklabels === false ? 0 : line(ax.tickfont, 12)) + (ax.title && ax.title.text ? line(ax.title.font, 14) : 0));
  }
  for (const a of layout.annotations || []) if (a.yref === 'paper' && near(a.y, lo)) over = Math.max(over, line(a.font, 13));
  return under + over;
}
let textPen = null;
function textPx(s, size, family) {   // the width (px) of a chart's text (its markup dropped; a <sub> counted as full size)
  textPen = textPen || document.createElement('canvas').getContext('2d');
  textPen.font = `${size}px ${family || 'sans-serif'}`;
  return Math.max(...String(s).split(/<br\s*\/?>/).map(l => textPen.measureText(l.replace(/<[^>]*>/g, '')).width), 1);
}
function setPath(o, key, v) {   // a relayout update ('xaxis2.domain', 'annotations[3].x') written into a layout
  const p = key.replace(/\[(\d+)\]/g, '.$1').split('.');
  for (const q of p.slice(0, -1)) o = o[q] = o[q] || {};
  o[p[p.length - 1]] = v;
}
function sized(spec, gd) {   // a download as shown: the chart's width on the page; no layout of its own: the page's
  const fl = gd._fullLayout;
  if (spec.layout) {   // the ticked panels': laid out for width0, drawn the page's width (columnFit)
    if (spec.width) return spec;
    const layout = structuredClone(spec.layout);
    for (const [k, v] of Object.entries(columnFit(spec.layout, fl.width, gd.__gkvWidth0 || fl.width))) setPath(layout, k, v);
    return { ...spec, layout, width: fl.width };
  }
  return { ...spec, layout: gd.layout, traces: [], indices: gd.data.map((_, i) => i),
           shapes: (gd.layout.shapes || []).map((_, i) => i), width: fl.width, height: fl.height };
}
const within = (p, ms, what = 'update timed out') =>
  Promise.race([p, new Promise((_, no) => setTimeout(() => no(new Error(what)), ms))]);
const SLIDE_ICON = {   // a slide (outlined), the figure filling all of it or its left half
  full: { width: 24, height: 24, path: 'M1 4H23V20H1Z M3 6V18H21V6Z M5 8H19V16H5Z' },
  half: { width: 24, height: 24, path: 'M1 4H23V20H1Z M3 6V18H21V6Z M5 8H11V16H5Z' },
};
// the toolbar's downloads (model 'slides', viewer_plots.EXPORT_NAMES): as shown (in place of plotly's own camera),
// then for a slide; each takes the ticked panels if any (picks.spec)
function exportButtons(model, gd, picks) {
  const sl = model.get('slides') || {};
  return Object.entries(sl).map(([size, spec]) => ({
    name: size === 'page' ? 'gkv-snapshot' : `gkv-slide-${size}`,
    title: `Download ${spec.label} (PNG, ${spec.dpi} dpi)` + (picks.n ? '; tick panels to take only those' : ''),
    icon: size === 'page' ? (window.Plotly.Icons || {}).camera || SLIDE_ICON.full : SLIDE_ICON[size],
    click: async () => {
      try {
        const a = document.createElement('a'), sp = sized(await picks.spec(size, spec), gd);
        a.href = await slideImage(gd, sp); a.download = sp.file.replaceAll('{frame}', String(gd.__gkvShown ?? ''));
        document.body.appendChild(a); a.click(); a.remove();
      } catch (e) { picks.say(`Not downloaded: ${(e && e.message) || e}`); console.error('gkv: download', e); }
    },
  }));
}
// A box to tick in each subplot's top-left corner (model 'panels', viewer_plots.subplot_refs order; shown while the
// pointer is over the chart, or all of them once one is ticked). With any ticked, the downloads take those panels as
// a chart of their own, laid out by the kernel (LivePlot._picked: viewer_plots.selection_spec), asked for as the boxes
// change and kept per set; none ticked: the whole chart (half width: the panel pointed at).
function picker(model, div, wrap) {
  const refs = model.get('panels') || [], note = document.createElement('div');
  note.className = 'gkv-live-note';
  const box = document.createElement('div');
  box.className = 'gkv-picks';
  if (refs.length) wrap.append(box);
  const asked = new Map(), waiting = new Map();
  const picked = () => boxes.filter(b => b.cb.checked).map(b => b.ref);
  function ask(list) {   // the downloads of a set of panels: asked of the kernel once
    const key = list.join(',');
    if (!asked.has(key))
      asked.set(key, new Promise((ok, no) => { waiting.set(key, { ok, no }); model.send({ kind: 'pick', key, refs: list }); }));
    return asked.get(key);
  }
  function changed() {
    const list = picked();
    for (const b of boxes) b.lab.classList.toggle('on', b.cb.checked);
    box.classList.toggle('any', list.length > 0);
    note.textContent = list.length ? `The downloads take panel${list.length > 1 ? 's' : ''} `
      + `${list.map(r => refs.indexOf(r) + 1).join(', ')} (untick them all for the whole chart).` : '';
    if (list.length) ask(list).catch(e => { note.textContent = `The ticked panels were not laid out: ${e.message}`; });
  }
  const boxes = refs.map((ref, k) => {
    const lab = document.createElement('label'), cb = document.createElement('input');
    lab.className = 'gkv-pick';
    lab.title = `Panel ${k + 1}: tick panels to download only those (the toolbar's buttons)`;
    cb.type = 'checkbox'; cb.dataset.ref = ref;
    cb.addEventListener('change', changed);
    lab.append(cb); box.append(lab);
    return { ref, lab, cb };
  });
  const onMsg = msg => {
    const w = msg && msg.kind === 'pick' && waiting.get(msg.key);
    if (!w) return;
    waiting.delete(msg.key);
    if (msg.error) { asked.delete(msg.key); w.no(new Error(msg.error)); } else w.ok(msg.specs);
  };
  model.on('msg:custom', onMsg);
  return {
    n: refs.length, note,
    place() {   // each box at its subplot's top-left corner, inside the plot (plotly's axis offsets, px)
      const fl = div._fullLayout;
      for (const { ref, lab } of boxes) {
        const xa = fl && fl['xaxis' + ref.slice(1)], ya = xa && fl['yaxis' + String(xa.anchor || 'y').slice(1)];
        lab.style.display = xa && ya ? '' : 'none';
        if (xa && ya) { lab.style.left = `${xa._offset + 3}px`; lab.style.top = `${ya._offset + 3}px`; }
      }
    },
    async spec(size, whole) {   // what a button downloads: the ticked panels at that size, else the whole chart's
      const list = picked();
      if (!list.length) return pick(whole, div);
      return (await within(ask(list), 30000, 'the kernel did not answer within 30 s'))[size];
    },
    set(list) { for (const b of boxes) b.cb.checked = list.includes(b.ref); changed(); },
    say(text) { note.textContent = text; },
    dispose() { model.off('msg:custom', onMsg); },
  };
}

async function render({ model, el }) {
  // marimo renders a re-run cell's chart into the same element (the notebook rebuilds its tabs when the page writes
  // its frame, on a step or a pause, and on a sidebar change), emptying it first. The chart shown there is put back
  // at once (before the page paints), held at its frame, while this one is drawn hidden over it; then they swap, so
  // the place never stands empty. A chart still being drawn there when another comes is dropped. The open pgkyl box
  // goes over to the new chart if its curves are there.
  if (el.__gkvDrawing) el.__gkvDrawing();
  const before = el.__gkvDone || null;
  if (before) { before.hold(); before.restore(); }
  for (const k of ['frame', 'updates', 'path', 'ms', 'error', 'zoomed']) delete el.dataset[k];
  el.dataset.render = window.__gkvLives = (window.__gkvLives || 0) + 1;   // for the checks: this render's number
  el.classList.add('gkv-live');
  const wrap = document.createElement('div'), div = document.createElement('div'), note = document.createElement('div');
  wrap.className = before ? 'gkv-wrap gkv-under' : 'gkv-wrap';
  note.className = 'gkv-live-note';
  wrap.append(div);
  const picks = picker(model, div, wrap);
  el.append(wrap);
  // clicked: the curves last clicked ({name, pgkyl: its command's template, pf: the clicked point's frame}), whose
  // commands at the frame shown the box holds while it is open
  let cmd = null, clicked = [], gone = false, held = false, stop = () => {};
  const done = () => {
    if (gone) return;
    gone = true; stop(); picks.dispose();
    if (el.__gkvDone === done) el.__gkvDone = null;
    if (el.__gkvDrawing === done) el.__gkvDrawing = null;
    if (window.Plotly) window.Plotly.purge(div);
    wrap.remove(); note.remove(); picks.note.remove(); if (cmd) cmd.el.remove();
  };
  done.hold = () => { held = true; stop(); };   // another chart is being drawn for its place: it stops following
  done.restore = () => { for (const n of [wrap, note, picks.note, cmd && cmd.el]) if (n && n.parentNode !== el) el.append(n); };
  done.clicked = () => (cmd && cmd.isOn() ? clicked : []);
  // marimo's cleanup, when this view goes (the cell re-ran, or its output is gone): held and kept, for the chart
  // marimo renders here next to take its place; gone at once when the element has left the page
  const leave = () => {
    if (gone) return;
    done.hold();
    if (!el.isConnected) done();
    else requestAnimationFrame(() => { if (!el.isConnected) done(); });
  };
  el.__gkvDrawing = done;
  const takePlace = () => {   // drawn (or failed to): in the place of the chart shown before, taking its open box
    const was = before ? before.clicked() : [];
    if (before) before();
    wrap.classList.remove('gkv-under');
    el.append(note, picks.note);
    cmd = cmdBox(el);
    if (el.__gkvDrawing === done) el.__gkvDrawing = null;
    el.__gkvDone = done;
    return was;
  };
  let Plotly;
  try { Plotly = await plotlyReady(); }
  catch (e) {
    if (!gone) { takePlace(); div.textContent = 'This chart needs plotly.js, which did not load: ' + e.message; }
    return leave;
  }
  if (gone) return leave;
  const Fg = model.get('fig'), L = model.get('live');
  const traces = L.traces.map(t => ({ index: t.index, n: t.n, y: new Float32Array(bytes(t.y).buffer) }));
  const idxs = traces.map(t => t.index);
  // the axes' frame: fit (live_spec) holds the frame it names (j), base those spanning the movie's frames
  let fitted = -1;
  const tell = j => {   // a frame running past the y axes says so (they span the movie's frames, far-out ones left out)
    note.textContent = L.over && L.over[j] && fitted !== j ? 'This frame runs past the y axes: they span the movie\'s frames, leaving out '
      + 'the few far from the rest (pause here to see all of it).' : '';
  };
  // plotted: the frame plotly's own data holds; shown: the frame drawn; last: the frame last asked for.
  // data-frame / data-updates / data-path (svg | plotly) / data-ms / data-error: for the tests
  let plotted = model.get('frame'), shown = plotted, last = plotted, want = null;
  fitted = L.frames.indexOf(shown);   // (the kernel drew the axes for it)
  Object.defineProperty(div, '__gkvShown', { get: () => shown, configurable: true });   // (the downloads' names)
  // a chart in a tab not shown follows nothing (the frame it is asked for is kept) until its tab is shown: 'gkv:tab'
  const hidden = () => !el.getClientRects().length;
  let F = null, sched = false, busy = false, updates = 0, nextOK = 0, idle = null;
  async function plotlyTo(j, frame) {   // plotly's own data and drawing to frame j
    plotted = frame;
    if (traces.length) {
      const ys = traces.map(t => Array.from(t.y.subarray(j * t.n, (j + 1) * t.n), v => (isFinite(v) ? v : null)));
      await within(Plotly.restyle(div, { y: ys }, idxs), 3000);
    }
    const lay = {};
    for (const sh of L.shapes) {
      const v = sh.v[j], key = `shapes[${sh.index}]`;
      lay[`${key}.opacity`] = v === null ? 0 : sh.op;
      if (v !== null) { lay[`${key}.${sh.axis}0`] = v; lay[`${key}.${sh.axis}1`] = v; }
    }
    if (L.shapes.length) await within(Plotly.relayout(div, lay), 3000);
  }
  const schedule = () => { if (!sched && !busy && !gone) { sched = true; requestAnimationFrame(apply); } };
  function request(frame) { if (held) return; want = last = frame; schedule(); }
  async function apply() {   // on the page's next animation frame, after the movie has drawn
    sched = false;
    if (held || hidden()) return;
    if (want === null || want === shown) return;
    const wait = nextOK - performance.now();
    if (!F && wait > 0) { sched = true; setTimeout(() => requestAnimationFrame(apply), wait); return; }
    const frame = want, j = L.frames.indexOf(frame);
    want = null;
    if (j < 0) return;
    const t0 = performance.now();
    try {
      if (F) drawSVG(F, j);
      else { busy = true; await plotlyTo(j, frame); }
      tell(j);
      shown = frame; el.dataset.frame = frame; el.dataset.updates = ++updates;
      if (cmd && cmd.isOn()) showCmd();   // the open box: the commands for the frame now shown
    } catch (e) { el.dataset.error = String((e && e.message) || e); }
    finally {
      busy = false;
      const ms = performance.now() - t0;
      el.dataset.ms = ms.toFixed(1); nextOK = performance.now() + 2 * ms;   // the plotly path: a third of the time
      if (want !== null && want !== shown) schedule();
      clearTimeout(idle); idle = setTimeout(settle, 600);
    }
  }
  async function settle() {   // playback stopped: plotly's data to the shown frame (hover, resize), its axes (fit)
    if (gone || held || busy || hidden() || (shown === plotted && fitted === L.frames.indexOf(shown))) return;
    const j = L.frames.indexOf(shown);
    if (j < 0) return;
    busy = true;
    try { if (shown !== plotted) await plotlyTo(j, shown); await fit(j); tell(j); }
    catch (e) { el.dataset.error = String((e && e.message) || e); }
    finally { busy = false; if (want !== null && want !== shown) schedule(); }
  }
  // paused at frame j: the y axes to its ranges (live_spec's fit[j] where it runs past them, else base), but an
  // axis zoomed or panned on the page; BASE then names them, so that they are not taken for a zoom
  async function fit(j) {
    if (!L.base || fitted === j) return;
    const z = div.__gkvZoomed(), to = { ...L.base, ...((L.fit || {})[j] || {}) }, lay = {};
    for (const [k, r] of Object.entries(to)) {
      if (z[k] || !BASE[k] || (BASE[k][0] === r[0] && BASE[k][1] === r[1])) continue;
      BASE[k] = r.slice(); lay[`${k}.range`] = r;
    }
    fitted = j;
    if (Object.keys(lay).length) await within(Plotly.relayout(div, lay), 3000);
  }
  const sl = model.get('slides') || {};
  // each axis's range as the kernel drew it (plotly takes Fg.layout itself and changes it as the page zooms), or as
  // fit set it since: an axis with a range of its own is zoomed while its range differs; one plotly ranges itself,
  // while it does not
  const AXES = Object.keys(Fg.layout).filter(k => /^[xy]axis\d*$/.test(k));
  const BASE = Object.fromEntries(AXES.map(k => { const a = Fg.layout[k] || {};
    return [k, Array.isArray(a.range) && a.autorange !== true ? a.range.slice() : null]; }));
  div.__gkvZoomed = () => {   // the page's zoomed or panned axes: layout key -> range
    const out = {};
    for (const k of AXES) {
      const a = div.layout[k], b = BASE[k];
      if (!a || !Array.isArray(a.range)) continue;
      const moved = b ? Math.abs(a.range[0] - b[0]) + Math.abs(a.range[1] - b[1]) > 1e-9 * (Math.abs(b[1] - b[0]) || 1)
                      : a.autorange === false;
      if (moved) out[k] = a.range.slice();
    }
    return out;
  };
  // the columns' gaps as wide as at width0 (columnFit), from the layout as made; again as the chart's width changes
  const W0 = model.get('width0'), made = structuredClone({ margin: Fg.layout.margin, annotations: Fg.layout.annotations,
    font: Fg.layout.font,
    ...Object.fromEntries(AXES.map(k => [k, Object.fromEntries(['domain', 'title', 'overlaying', 'anchor', 'showticklabels',
      'tickfont', 'type', 'dtick', 'tickvals', 'nticks'].map(p => [p, (Fg.layout[k] || {})[p]]))])) });
  let fitW = div.clientWidth;
  div.__gkvWidth0 = W0;
  // where the page fits the window, a chart taller than the column it scrolls in shows is drawn as tall as that (the
  // first one: as what its tab's controls leave of it), so that all its panels are seen at once, if that leaves
  // FIT_MIN of its height; its legend stays as far above the plots (px)
  const FIT_MIN = 0.45, H0 = Fg.layout.height, mg = Fg.layout.margin || {}, P0 = H0 - (mg.t || 0) - (mg.b || 0);
  const LY = (Fg.layout.legend || {}).y;
  function column() {
    for (let n = el.parentNode || el.host; n && n !== document; n = n.parentNode || n.host)
      if (n.nodeType === 1 && /(auto|scroll)/.test(getComputedStyle(n).overflowY)) return n;
    return null;
  }
  const col = H0 ? column() : null;
  function heightFit() {
    let H = H0;
    if (col && onePage()) {
      const at = wrap.getBoundingClientRect().top - col.getBoundingClientRect().top + col.scrollTop;
      const room = Math.floor(col.clientHeight - 30 - Math.max(26, at < col.clientHeight / 3 ? at : 0));   // (30: the note under it; 26: its toolbar)
      if (room < H0 && room >= FIT_MIN * H0) H = room;
    }
    const P = H - (H0 - P0), out = { height: H };
    if (typeof LY === 'number' && LY > 1) out['legend.y'] = 1 + (LY - 1) * P0 / P;
    return Object.assign(out, rowFit(made, H, H0));
  }
  let fitH = H0;
  if (H0) {
    const f = heightFit();
    fitH = f.height;
    for (const [k, v] of Object.entries(f)) setPath(Fg.layout, k, v);
    for (const tr of Fg.data) {   // a colour bar under the plots: as far under them
      const b = (tr.marker || {}).colorbar;
      if (b && b.y < 0) b.y *= P0 / (fitH - H0 + P0);
    }
  }
  if (fitW) for (const [k, v] of Object.entries(columnFit(made, fitW, W0))) setPath(Fg.layout, k, v);
  const widened = () => {   // plotly made the side margins wider (a colour bar's labels): the columns fitted to what is left
    const s = (div._fullLayout || {})._size, m = made.margin || {};
    if (!s || Math.abs(s.l - m.l) + Math.abs(s.r - m.r) < 1) return false;
    made.margin = { ...m, l: s.l, r: s.r };
    return true;
  };
  await Plotly.newPlot(div, Fg.data, Fg.layout, { responsive: true, displaylogo: false,
                                                   modeBarButtonsToAdd: exportButtons(model, div, picks),
                                                   modeBarButtonsToRemove: sl.page ? ['toImage'] : [] });
  if (fitW && widened()) { try { await within(Plotly.relayout(div, columnFit(made, fitW, W0)), 3000); } catch (e) { /* as drawn */ } }
  // the zoom kept for this kind of chart (sessionStorage, by axis, its title and type): set again after the first
  // drawing, so that a double-click still goes back to the kernel's ranges
  const ZOOMS = 'gkv-chart-zoom', kind = model.get('chart') || model.get('name'), titles = model.get('titles') || {};
  el.dataset.chart = kind;   // for the checks
  const ident = k => `${k}|${titles[k] || ''}|${(div._fullLayout[k] || {}).type || ''}`;
  const keptZooms = () => { try { return JSON.parse(sessionStorage.getItem(ZOOMS) || '{}') || {}; } catch (e) { return {}; } };
  const saveZoom = () => {
    try {
      const all = keptZooms(), mine = all[kind] || {}, z = div.__gkvZoomed();
      for (const k of AXES) { if (z[k]) mine[ident(k)] = z[k]; else delete mine[ident(k)]; }
      all[kind] = mine;
      sessionStorage.setItem(ZOOMS, JSON.stringify(all));
    } catch (e) { /* no storage here: the next chart shows the kernel's ranges */ }
    el.dataset.zoomed = JSON.stringify(div.__gkvZoomed());   // for the checks
  };
  {
    const mine = keptZooms()[kind] || {}, want = {};
    for (const k of AXES) { const r = mine[ident(k)]; if (Array.isArray(r) && r.length === 2) { want[`${k}.range`] = r; want[`${k}.autorange`] = false; } }
    if (Object.keys(want).length) { try { await within(Plotly.relayout(div, want), 3000); } catch (e) { el.dataset.error = String((e && e.message) || e); } }
  }
  if (gone) return leave;
  const was = takePlace();
  div.on('plotly_relayout', saveZoom);
  el.dataset.zoomed = JSON.stringify(div.__gkvZoomed());
  // the subplot last pointed at (hover or click): what a half-width download takes
  const point = ev => { const p = ev && ev.points && ev.points[0]; if (p) div.__gkvPanel = p.data.xaxis || 'x'; };
  div.on('plotly_hover', point);
  div.on('plotly_click', point);
  // window.__gkvSlides[name](size, figure, panel): the PNG's data URL, or (figure) the slide figure itself; panel: an
  // x axis ref to take instead of the one last pointed at (checks)
  (window.__gkvSlides = window.__gkvSlides || {})[model.get('name')] = (size, figure, panel) => {
    if (panel) div.__gkvPanel = panel;
    const sp = sized(pick(sl[size], div), div);
    return figure ? slideFigure(div, sp) : slideImage(div, sp);
  };
  // window.__gkvPicks[name]: tick a set of panels (set), then what a button downloads (figure / image of a size)
  const picked = async size => sized(await picks.spec(size, sl[size]), div);
  (window.__gkvPicks = window.__gkvPicks || {})[model.get('name')] = {
    set: list => picks.set(list),
    figure: async size => slideFigure(div, await picked(size)),
    image: async size => slideImage(div, await picked(size)),
  };
  if (gone) return leave;
  const rebind = () => {   // every redraw by plotly (a resize, settle) draws plotly's data: bind again, redraw ours
    if (held) return;
    const w = div._fullLayout && div._fullLayout.width;
    if (w && Math.abs(w - fitW) > 0.5) {   // a new width: the columns fitted to it (its redraw binds)
      fitW = w;
      widened();
      Plotly.relayout(div, columnFit(made, w, W0)).catch(e => { el.dataset.error = String((e && e.message) || e); });
      return;
    }
    picks.place();
    F = bind(div, traces, L.shapes);
    el.dataset.path = F ? 'svg' : 'plotly';
    shown = plotted;
    if (last !== shown) request(last);
  };
  rebind();
  div.on('plotly_afterplot', rebind);
  // a click on a chart: the pgkyl commands of the curves under it (traces' meta.pgkyl, pgkyl_cmd.py), at the frame
  // the chart shows; '{cmp_frame}': the overlay's frame matched to it; '{point_frame}': the clicked point's own frame
  function showCmd() {   // the box: the clicked curves' commands at the frame shown
    const j = L.frames.indexOf(shown), items = [];
    for (const it of clicked) {
      let t = String(it.pgkyl).replaceAll('{frame}', String(shown));
      if (t.includes('{cmp_frame}')) {
        const cf = L.cmp_frames && j >= 0 ? L.cmp_frames[j] : -1;
        t = cf >= 0 ? t.replaceAll('{cmp_frame}', String(cf)) : '# the overlay has no frame near this time';
      }
      if (t.includes('{point_frame}') && it.pf != null) t = t.replaceAll('{point_frame}', String(it.pf));
      items.push({ name: it.name, text: t });
    }
    if (items.length) cmd.show(items, `· frame ${shown}`);
  }
  div.on('plotly_click', ev => {
    const got = [], seen = new Set();
    for (const p of (ev && ev.points) || []) {
      const tr = Fg.data[p.curveNumber], m = tr && tr.meta;
      if (!m || typeof m !== 'object' || !m.pgkyl || seen.has(p.curveNumber)) continue;
      seen.add(p.curveNumber);
      const fl = m.pgkyl_frames;
      got.push({ name: String(tr.name || '').replace(/<[^>]+>/g, ''), pgkyl: m.pgkyl,
                 pf: fl && fl[p.pointIndex] != null ? fl[p.pointIndex] : null });
    }
    if (got.length) { clicked = got; showCmd(); }
  });
  // the box open on the chart this one replaced: kept, for the curves this chart has too
  const mine = new Set(Fg.data.map(t => t.meta && typeof t.meta === 'object' ? t.meta.pgkyl : null).filter(Boolean));
  clicked = was.filter(it => mine.has(it.pgkyl));
  const onFrame = e => request(e.detail.frame);
  window.addEventListener('gkv:frame', onFrame);
  model.on('change:frame', () => request(model.get('frame')));
  // its tab shown again: its width as the column's now (the window may have changed meanwhile), then the frame it
  // was asked for while hidden
  const onTab = () => {
    if (gone || held || hidden()) return;
    const w = div._fullLayout && div._fullLayout.width;
    if (w && Math.abs(div.clientWidth - w) > 0.5) Plotly.Plots.resize(div).catch(() => {});
    schedule();
  };
  window.addEventListener('gkv:tab', onTab);
  el.dataset.frame = shown;
  tell(L.frames.indexOf(shown));
  // drawn after the movie moved on (the notebook's frame is set when it stops): to the movie's frame
  if (window.__gkvFrame != null && window.__gkvFrame !== shown) request(window.__gkvFrame);
  let heightRaf = 0;
  const colRO = H0 && col ? new ResizeObserver(() => {
    cancelAnimationFrame(heightRaf);
    heightRaf = requestAnimationFrame(() => {
      const f = heightFit();
      if (gone || held || Math.abs(f.height - fitH) <= 4) return;
      fitH = f.height;
      Plotly.relayout(div, f).catch(e => { el.dataset.error = String((e && e.message) || e); });
    });
  }) : null;
  if (colRO) colRO.observe(col);
  stop = () => { clearTimeout(idle); cancelAnimationFrame(heightRaf); if (colRO) colRO.disconnect();
    window.removeEventListener('gkv:frame', onFrame); window.removeEventListener('gkv:tab', onTab); };
  if (clicked.length) showCmd();
  return leave;
}
export default { render };
"""


def live_plot(fig, summ, frame, frames=None, pal=None, name='chart', chart=''):
  """A LivePlot of a plotly figure built by viewer_plots: its tagged parts follow the movie in the page (the y
    axes they move on fixed to their span over frames, the movie's: viewer_plots.live_spec, on a copy of fig), and it
    downloads as shown or for a slide, whole or the panels ticked (pal: its look, none: plotly's own camera only;
    name: the files' stem; chart: its kind, whose zoom a new chart of it keeps: none, name's)."""
  import json
  import plotly.graph_objects as go
  fig = go.Figure(fig)
  live = vp.live_spec(fig, summ, frames, shown=frame)
  slides = {} if pal is None else {
      size: vp.slide_spec(fig, size, pal, name)
      for size in vp.EXPORT_NAMES
  }
  refs = vp.subplot_refs(fig)
  return LivePlot(fig=_f4(json.loads(fig.to_json())),
                  live=live,
                  frame=-1 if frame is None else int(frame),
                  slides=slides,
                  name=name,
                  chart=chart or name,
                  titles=vp.axis_titles(fig),
                  panels=refs if slides and len(refs) > 1 else [],
                  source=fig,
                  pal=pal)
