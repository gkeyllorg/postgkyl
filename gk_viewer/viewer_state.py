"""Where the Gkeyll run viewer (gk_viewer.py) opens: a saved view (./view.sh --state <file>), then the launch
command line (./view.sh --shot 203899 --frame 30 ...), then the page's address (the viewer writes the view there, so
a reload or a bookmark comes back to it), each overriding the one before; the defaults under all three. One set of
keys everywhere. A state file is versioned JSON (runs/states/*.json). A value that no longer fits (a run removed, a
quantity the run lacks) falls back to the default, with a note on the page.
"""
import json
import os
import shlex

STATE_VERSION = 1
# key: (what it sets, example)
KEYS = {
    'shot': ('the shot (the first simulation of that shot)', '203899'),
    'sim':
    ("the simulation, by its label ('Sim 1', 'Sim 2', '2025 re-run'; case and spaces ignored)",
     'sim2'),
    'run': ('the run directory of that simulation', 'prod_th02q4_coll'),
    'frame': ('the frame shown (negative: from the last)', '30'),
    'qty': ("the quantity (its key: n_elc, T_ion, phi, q_par, mach, ...)",
            'T_elc'),
    'mode':
    ('value | change | step (change since the first / the previous frame)',
     'change'),
    'log': ('log colour scale for positive values', 'true'),
    'zoom': ("the poloidal view ('whole domain', 'lower divertor', ...)",
             "'lower divertor'"),
    'background':
    ('the picture of the run\'s device behind the poloidal plane (viewer.json "devices" / "device_image")',
     'true'),
    'opacity': ("that picture's opacity, 0.05 to 1 (blank: viewer.json's)",
                '0.6'),
    'mirror':
    ('a half domain shown whole on the poloidal plane (its mirror image across Z = 0 too)',
     'true'),
    'drifts':
    ("the drifts drawn as arrows of their sum on the poloidal plane, a list of ExB, gradB, curv, diamag "
     "(blank: none)", 'ExB,gradB'),
    'drift_species':
    ('the species of the drifts that depend on it (gradB, curv, diamag): elc | ion',
     'ion'),
    'quantity':
    ("the quantity's cells drawn on the poloidal plane (false: the grid and lines alone)",
     'false'),
    'grid': ('every cell edge drawn on the poloidal plane (the grid)', 'true'),
    'separatrix': ('the separatrix drawn on the poloidal plane (dashed)',
                   'false'),
    'wall': ("the wall drawn on the poloidal plane (the geqdsk's limiter)",
             'false'),
    'outlines':
    ("the block boundaries drawn on the poloidal plane (every block's outline)",
     'false'),
    'electrons':
    ("the electrons' curves on the line charts (a species by its charge's sign)",
     'false'),
    'ions': ("the ions' curves on the line charts", 'false'),
    'simulation':
    ("the simulated curves on the line charts (the run's and the overlay's)",
     'false'),
    'experiment':
    ('the measured and analysis profiles on the line charts (Thomson, CHERS, TRANSP)',
     'false'),
    'x': ('profile x axis: distance | R', 'distance'),
    'ring':
    ("the flux surface of the movie's space-time panels ('SOL, next to the separatrix', 'SOL, middle', ...)",
     "'SOL, middle'"),
    'theme':
    ("the look: a theme of the sidebar's (NSTX-U, PPPL, ...); left out, the shown simulation's device's",
     'PPPL'),
    'dark': ('dark mode (left out: light)', 'true'),
    'tab': ("the open tab ('Probe', 'Balance & power', ...)", "'Time traces'"),
    'frames':
    ("the frames the movie plays ('pgkyl load --frame' syntax: ':', '::2', '-50:', '0:60')",
     "'0:60'"),
    'probe':
    ("the probed cells: block,i,j (several compared: ';' between them)",
     "'10,0,15; 2,5,3'"),
    'box':
    ("the boxes of cells whose profiles along psi and theta the Probe tab shows: 'b,i,j to b,i,j' (its corner "
     "cells), 'b,:,j' (the psi line through a cell), 'b,i,:' (its theta line); several compared: ';' between them",
     "'10,200,0 to 2,10,3; 11,:,0'"),
    'blocks': ('the blocks drawn: a list or ranges (blank: every block)',
               "'1-3,10'"),
    'cmp':
    ("a run drawn over this one: '<simulation>/<run>', or a run directory",
     "'Sim 1/prod_coll'"),
    'path':
    ('a run directory to open: any run, multiblock or single-block (offered as its own simulation)',
     'runs/my_single_block_run'),
}
TRUE = {'1', 'true', 'yes', 'on'}


def as_float(v, default):
  """v as a number, else default (blank, missing or not a number)."""
  try:
    return float(v)
  except (TypeError, ValueError):
    return default


def as_bool(v):
  return v if isinstance(v, bool) else str(v).strip().lower() in TRUE


def load_state(path):
  """The view a state file holds. Raises OSError (unreadable) or ValueError (not a state file of this version)."""
  with open(os.path.expanduser(path)) as f:
    try:
      data = json.load(f)
    except json.JSONDecodeError as e:
      raise ValueError(f'{path} is not a viewer state file: {e}') from None
  tag = data.get(
      'gk_viewer_state', data.get('nstxu_viewer_state')
  ) if isinstance(
      data, dict
  ) else None  # nstxu_viewer_state: the tag before the viewer's rename (2026-11-14)
  if not (tag == STATE_VERSION and isinstance(data.get('view'), dict)):
    raise ValueError(
        f'{path} is not a version-{STATE_VERSION} viewer state file')
  return data['view']


def save_state(path, view):
  """Write the view to path (its directory made if needed); returns the path."""
  os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
  with open(path, 'w') as f:
    json.dump({'gk_viewer_state': STATE_VERSION, 'view': view}, f, indent=2)
    f.write('\n')
  return path


def merge(*sources):
  """One dict of view keys from the sources in increasing precedence (missing or None values skipped), and notes
    about keys this viewer does not know."""
  prefs, notes = {}, []
  for src in sources:
    for k, v in (src or {}).items():
      if v is None or v == '':
        continue
      if k not in KEYS:
        notes.append(f'unknown view key {k!r} ignored')
        continue
      prefs[k] = v
  return prefs, notes


# the viewer's own choice when a key is not given (left out of the command line)
DEFAULTS = {
    'mode': 'change',
    'log': False,
    'zoom': 'whole domain',
    'background': False,
    'opacity': '',
    'mirror': False,
    'drifts': '',
    'drift_species': '',
    'quantity': True,
    'grid': False,
    'separatrix': True,
    'wall': True,
    'outlines': True,
    'electrons': True,
    'ions': True,
    'simulation': True,
    'experiment': True,
    'x': 'distance',
    'ring': 'SOL, next to the separatrix',
    'theme':
    '',  # the shown simulation's device's theme (viewer_plots.device_theme)
    'dark': False,
    'tab': 'Midplane profiles',
    'frames': '',
    'probe': '',
    'box': '',
    'blocks': '',
    'cmp': '',
    'path': ''
}


def parse_blocks(text, nb):
  """The block numbers a 'blocks' value names ('1-3,10', '7'; blank: None = every block), within 0..nb-1.
    Raises ValueError for anything else."""
  text = str(text or '').replace(' ', '')
  if not text:
    return None
  out = set()
  for part in text.split(','):
    a, _, b = part.partition('-')
    if not a.isdigit() or (b and not b.isdigit()):
      raise ValueError(
          f'blocks {text!r}: not a list of block numbers or ranges (1-3,10)')
    lo, hi = int(a), int(b or a)
    if lo > hi or hi >= nb:
      raise ValueError(f'blocks {text!r}: this run has blocks 0-{nb - 1}')
    out.update(range(lo, hi + 1))
  return out


def blocks_text(blocks):
  """The 'blocks' value of a set of block numbers ('' for None: every block)."""
  if not blocks:
    return ''
  b, out, i = sorted(blocks), [], 0
  while i < len(b):
    j = i
    while j + 1 < len(b) and b[j + 1] == b[j] + 1:
      j += 1
    out.append(f'{b[i]}' if i == j else f'{b[i]}-{b[j]}')
    i = j + 1
  return ','.join(out)


def command_line(view):
  """The ./view.sh command that opens this view (keys at their defaults left out)."""
  parts = ['./view.sh']
  for k in KEYS:
    v = view.get(k)
    if k == 'shot' or v is None or v == '' or (k in DEFAULTS
                                               and v == DEFAULTS[k]):
      continue
    parts += [
        f'--{k}',
        shlex.quote(str(v).lower() if isinstance(v, bool) else str(v))
    ]
  return ' '.join(parts)


def norm_label(s):
  return ''.join(str(s).lower().split())
