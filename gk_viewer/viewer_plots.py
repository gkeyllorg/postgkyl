"""Figures of the Gkeyll run viewer (gk_viewer.py), light or dark. The poloidal plane and the unrolled strips are
drawn with matplotlib (the cells are curvilinear quadrilaterals); profiles, target heat flux and time traces with
plotly (hover readouts, zoom).

Colours and font: the theme of the APS DPP 2025 poster (its .pptx slide-master theme, read here as
gyro_grid_20261018/poster/plot_suite_poster.py reads it; that module imports scipy, which this venv does not have),
in PowerPoint's tone steps (L10 = lighter 10 %, D25 = darker 25 %, ...). As on the posters: inferno for magnitudes
(the DPP poster's n_e and T_e maps), the progress posters' slate-blue <-> crimson map for signed values and changes,
the theme's orange and teal for the targets. The dark look is the same theme on its slate (dk2 D50).

Validated with the data-viz validator on each look's surface (white; #1B262B):
- targets: hue = side (outer accent2 D25, inner hlink), line style = upper (dashed, squares) or lower (solid,
  circles). Two hues: all-pairs CVD dE 19.0, normal 26.6 in both looks. Four theme hues fail all-pairs (accent2 and
  accent3 coincide under CVD, dE 0.6; the theme's blues read gray), so the near-symmetric upper/lower pair shares a hue;
- species: electrons hlink, ions accent1 (dark: accent1 L10): all-pairs CVD 11.0 / 9.2, normal 29.7 / 28.3;
- regions: core accent1, SOL accent3 D50 (dark: D40), private flux hlink: dark passes all-pairs; light has
  crimson/gold at CVD 7.9 (the 6-8 band), so the region lines also carry direct end labels.
"""
import base64
import colorsys
import functools
import html
import itertools
import json
import mimetypes
import os
import re
import threading
import zipfile
from dataclasses import dataclass

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib import cbook, font_manager, ft2font, patheffects  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize  # noqa: E402
from matplotlib.textpath import text_to_path  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

import gkview as gv  # noqa: E402
import pgkyl_cmd as pc  # noqa: E402
import texlabel as tl  # noqa: E402
import thomson  # noqa: E402


def read_theme(pptx):
  """Colour scheme {slot: hex} and body (minor) font of the poster's slide-master theme."""
  with zipfile.ZipFile(pptx) as z:
    rels = z.read('ppt/slideMasters/_rels/slideMaster1.xml.rels').decode()
    xml = z.read('ppt/' + re.search(r'Target="\.\./(theme/theme\d+\.xml)"',
                                    rels).group(1)).decode()
  scheme = re.search(r'<a:clrScheme.*?</a:clrScheme>', xml, re.S).group(0)
  colours = dict(
      re.findall(
          r'<a:(\w+)><a:(?:srgbClr val|sysClr [^>]*lastClr)="([0-9A-Fa-f]{6})"',
          scheme))
  return colours, re.search(r'<a:minorFont><a:latin typeface="([^"]+)"',
                            xml).group(1)


def read_theme_json(path):
  """Colour scheme {slot: hex} and text font of a theme built from an institution's brand guidelines and website,
    where no PowerPoint template is public: a JSON file of the same slots, each colour with its source (document and
    page, or stylesheet and selector)."""
  with open(path) as f:
    d = json.load(f)
  return {
      slot: c['hex']
      for slot, c in d['colours'].items()
  }, d['fonts']['text']['typeface']


def read_theme_file(path):
  """The colour scheme and text font a theme's source file holds: a PowerPoint file (read_theme) or a brand
    theme's JSON (read_theme_json)."""
  return (read_theme_json if path.endswith('.json') else read_theme)(path)


# the page's themes: each a PowerPoint file's slide-master theme (colour scheme and body font, as read_theme reads it),
# or for a device whose institution publishes no template, the same form built from its brand guidelines and website
# (a JSON file citing each colour's source, read_theme_json); kept here so the viewer needs none of the files;
# check_viewer.py re-reads those viewer.json's "theme_files" names.
# NSTX-U: the DPP 2025 poster; PPPL: the lab's 2025 slide template; DIII-D: the DIII-D talks (negD_CEDA_aug28.pptx;
# bernard_poster_aps25.pdf, the same Office scheme), plus 'navy': their title bar's colour, which the slides set
# directly, not a scheme slot. TCV: EPFL's brand guidelines and www.epfl.ch; ASDEX Upgrade: the Max Planck Society's
# logo guide and the stylesheet of www.mpg.de / www.ipp.mpg.de; STEP: stepfusion.com's stylesheet (research
# tokamak/viewer_themes_20261117: the sources, their terms, why no template).
THEME_SOURCES = {
    'NSTX-U': 'aps_dpp_2025_poster_jjosephyzack.pptx',
    'PPPL': 'PPPL Powerpoint Slide Template.pptx',
    'DIII-D': 'negD_CEDA_aug28.pptx',
    'TCV': 'tcv_epfl.json',
    'ASDEX Upgrade': 'asdex_upgrade_mpg.json',
    'STEP': 'step_ukifs.json'
}
SCHEMES = {
    'NSTX-U': (dict(dk1='000000',
                    lt1='FFFFFF',
                    dk2='364C56',
                    lt2='E8E8E8',
                    accent1='C63264',
                    accent2='F57F24',
                    accent3='FFDC00',
                    accent4='364C56',
                    accent5='698E9F',
                    accent6='8DBBCF',
                    hlink='009AAD',
                    folHlink='C95773'), 'Arial'),
    'PPPL': (dict(dk1='FFFFFF',
                  lt1='212121',
                  dk2='29404B',
                  lt2='98B8C7',
                  accent1='F58025',
                  accent2='008C99',
                  accent3='7AE68C',
                  accent4='E7FF37',
                  accent5='AE2659',
                  accent6='FFDD00',
                  hlink='4DD0E1',
                  folHlink='4DD0E1'), 'Arial'),
    'DIII-D': (dict(dk1='000000',
                    lt1='FFFFFF',
                    dk2='1F497D',
                    lt2='EEECE1',
                    accent1='4F81BD',
                    accent2='C0504D',
                    accent3='9BBB59',
                    accent4='8064A2',
                    accent5='4BACC6',
                    accent6='F79646',
                    hlink='0000FF',
                    folHlink='800080',
                    navy='00217B'), 'Century Gothic'),
    # EPFL: Taupe, Perle and the four corporate hues (Rouge, Groseille, Canard, Leman); the site's text, greys, links
    'TCV': (dict(dk1='212121',
                 lt1='FFFFFF',
                 dk2='413D3A',
                 lt2='E6E6E6',
                 accent1='FF0000',
                 accent2='B51F1F',
                 accent3='007480',
                 accent4='00A79F',
                 accent5='707070',
                 accent6='CAC7C7',
                 hlink='212121',
                 folHlink='212121'), 'Arial'),
    # MPG: MPG_green, the site's palette (orange, warm blue, purple, warm green, deep blue), its header grey and
    # side-menu slate
    'ASDEX Upgrade': (dict(dk1='000000',
                           lt1='FFFFFF',
                           dk2='263238',
                           lt2='EEEEEE',
                           accent1='006C66',
                           accent2='BF5300',
                           accent3='00819D',
                           accent4='873B8F',
                           accent5='96BE2D',
                           accent6='00445F',
                           hlink='006C66',
                           folHlink='455A64'), 'Roboto'),
    # STEP: the site's space blues, plasma lavenders and fusion pinks, its text and page, and its one amber
    'STEP': (dict(dk1='0F172A',
                  lt1='F8FAFC',
                  dk2='040740',
                  lt2='D7DBFF',
                  accent1='F246D2',
                  accent2='003991',
                  accent3='F5A800',
                  accent4='A0A9FF',
                  accent5='FF72E0',
                  accent6='022566',
                  hlink='FFADED',
                  folHlink='BCC2FF'), 'Neue Haas Grotesk Display'),
}
THEME = SCHEMES['NSTX-U'][0]
# the viewer's own theme: an unknown theme's, and the theme of a device that has none while the default device has
# none either (device_theme)
DEFAULT_THEME = 'NSTX-U'

# Each theme's fonts: text in its slide master's body font (SCHEMES), titles too except PPPL's (Roboto Condensed, the
# template's 'Fonts in Use') and ASDEX Upgrade's (Merriweather, the MPG site's headings). Arial, Century Gothic and
# Neue Haas Grotesk are proprietary: where one is not installed it is drawn in a free stand-in tracked in fonts/
# (README there: Liberation Sans = Arial's metrics, and Helvetica's design for Neue Haas Grotesk; TeX Gyre Adventor,
# a Century Gothic look-alike); Roboto and Merriweather are free and tracked themselves. All are registered with
# matplotlib here and with the page by movie_widget.FontLoader.
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fonts')
FONT_FILES = sorted(
    os.path.join(FONT_DIR, f) for f in os.listdir(FONT_DIR)
    if f.endswith(('.ttf', '.otf')))
# The tracked files win over a system copy of the same family (Perlmutter's /usr/share/fonts has Liberation Sans
# 1.07.4, without the thin space of \,): of equal matches matplotlib takes the first, and the system's come first
_TRACKED = {
    font_manager.ttfFontProperty(ft2font.FT2Font(p)).name
    for p in FONT_FILES
}
font_manager.fontManager.ttflist = [
    f for f in font_manager.fontManager.ttflist if f.name not in _TRACKED
]
for _path in FONT_FILES:
  font_manager.fontManager.addfont(_path)
STANDIN = {
    'Arial': 'Liberation Sans',
    'Helvetica': 'Liberation Sans',
    'Neue Haas Grotesk Display': 'Liberation Sans',
    'Century Gothic': 'TeX Gyre Adventor'
}
TITLE_FONT = {'PPPL': 'Roboto Condensed', 'ASDEX Upgrade': 'Merriweather'}
FALLBACK = 'DejaVu Sans'  # matplotlib: the glyphs a theme font lacks (fonts/README.md)
SYMBOLS = 'Viewer Symbols'  # the page and its charts: the same, a few symbols cut from DejaVu Sans (fonts/)
_INSTALLED = {f.name for f in font_manager.fontManager.ttflist}


def theme_fonts(theme):
  """(text, titles): a theme's fonts by name (an unknown theme: DEFAULT_THEME's)."""
  text = SCHEMES.get(theme, SCHEMES[DEFAULT_THEME])[1]
  return text, TITLE_FONT.get(theme, text)


def render_font(name):
  """The font matplotlib draws `name` in: itself where installed, else its tracked stand-in."""
  return name if name in _INSTALLED else STANDIN.get(name, FALLBACK)


def css_font(name):
  """A CSS font stack: the font, its stand-in (in the page: movie_widget.FontLoader), the symbols they lack
    (SYMBOLS), then the generic family."""
  return ', '.join(f"'{f}'" for f in dict.fromkeys(
      [name, STANDIN.get(name, name), SYMBOLS])) + ', sans-serif'


STEPS = {
    '': (1, 0),
    'L60': (0.4, 0.6),
    'L40': (0.6, 0.4),
    'L20': (0.8, 0.2),
    'L10': (0.9, 0.1),
    'D10': (0.9, 0),
    'D25': (0.75, 0),
    'D40': (0.6, 0),
    'D50': (0.5, 0),
    'D75': (0.25, 0)
}


def tone(slot, step='', theme='NSTX-U'):
  """A theme colour, or a PowerPoint colour-picker step of it (HLS lightness scaled, as plot_suite_poster.tone)."""
  mod, off = STEPS[step]
  h, l, s = colorsys.rgb_to_hls(*(int(SCHEMES[theme][0][slot][i:i + 2], 16) /
                                  255 for i in (0, 2, 4)))
  return '#' + ''.join(
      f'{round(255 * c):02X}'
      for c in colorsys.hls_to_rgb(h, min(1.0, l * mod + off), s))


@dataclass(frozen=True)
class Look:
  name: str
  surf: str
  ink: str
  ink2: str
  muted: str
  grid: str
  axis: str
  outer: str  # outer targets
  inner: str  # inner targets
  elc: str
  ion: str
  core: str
  sol: str
  pf: str
  div: tuple  # diverging steps, negative pole -> neutral -> positive pole
  theme: str = 'NSTX-U'
  mode: str = ''  # 'light' | 'dark' ('' : the name)
  accent: str = ''  # the page's controls (the movie's play button, its ring outline, the probe); '': hlink

  @property
  def dark(self):
    return (self.mode or self.name) == 'dark'

  @property
  def plotly_template(self):
    return 'plotly_dark' if self.dark else 'plotly_white'


LOOKS = {
    # the posters: white page, black ink, lt2 grays; the progress posters' diverging map
    'light':
    Look('light', '#FFFFFF', tone('dk1'), tone('lt2', 'D50'),
         tone('lt2', 'D25'), tone('lt2'), tone('lt2', 'D25'),
         tone('accent2', 'D25'), tone('hlink'), tone('hlink'), tone('accent1'),
         tone('accent1'), tone('accent3', 'D50'), tone('hlink'),
         (tone('accent4', 'D25'), tone('accent6', 'D25'), tone(
             'accent6', 'L40'), tone('lt2', 'L40'), tone(
                 'accent1', 'L60'), tone('accent1'), tone('accent1', 'D50'))),
    # the same theme on its slate: dk2 D50 surface, lt2 inks, poles light and the neutral dark
    'dark':
    Look('dark', tone('dk2', 'D50'), tone('lt2'), tone('lt2', 'D25'),
         tone('lt2', 'D50'), tone('dk2', 'D25'), tone('dk2'),
         tone('accent2', 'D25'), tone('hlink'), tone('hlink'),
         tone('accent1', 'L10'), tone('accent1', 'L10'), tone('accent3', 'D40'),
         tone('hlink'),
         (tone('accent6', 'L40'), tone('accent6', 'D25'), tone(
             'accent6', 'D50'), tone('lt2', 'D75'), tone(
                 'accent1', 'D25'), tone('accent1'), tone('accent1', 'L60'))),
}
if 'PPPL' in SCHEMES:

  def _p(slot, step=''):
    return tone(slot, step, 'PPPL')

  # The PPPL 2025 template ('Simple Dark': text dk1 white on slate dk2, titles accent1 orange; its 'White' slides
  # the light look). The poster looks' roles: targets orange (outer) / teal (inner), electrons and private flux
  # teal, ions and core crimson, SOL olive (accent6 D40 in both looks); diverging teal <-> orange about a gray.
  # Validated (data-viz validator, all pairs, each on its surface): targets CVD dE 16.5, species and regions 8.1
  # dark / 10.2 light, normal vision >= 18.7, every mark >= 3:1. The slides' own slate (dk2) is too light a
  # surface for marks inside the dark lightness band to reach 3:1: the dark charts sit on dk2 D25 (the slides'
  # gradient at its dark end), with dk2 for the cards.
  LOOKS['pppl-light'] = Look(
      'pppl-light',
      '#FFFFFF',
      _p('lt1'),
      _p('dk2'),
      _p('lt2', 'D25'),
      _p('lt2', 'L60'),
      _p('lt2'),
      _p('accent1', 'D25'),
      _p('accent2'),
      _p('accent2'),
      _p('accent5'),
      _p('accent5'),
      _p('accent6', 'D40'),
      _p('accent2'),
      (_p('accent2', 'D50'), _p('accent2'), _p('hlink', 'L40'), '#F3F3F3',
       _p('accent1', 'L40'), _p('accent1'), _p('accent1', 'D50')),
      theme='PPPL',
      mode='light',
      accent=_p('accent1', 'D25'))
  LOOKS['pppl-dark'] = Look(
      'pppl-dark',
      _p('dk2', 'D25'),
      _p('dk1'),
      _p('lt2'),
      _p('lt2', 'D40'),
      _p('dk2'),
      _p('dk2', 'L20'),
      _p('accent1', 'D25'),
      _p('accent2'),
      _p('accent2'),
      _p('accent5', 'L20'),
      _p('accent5', 'L20'),
      _p('accent6', 'D40'),
      _p('accent2'), (_p('hlink', 'L40'), _p('accent2'), _p(
          'accent2', 'D50'), _p('lt1', 'L10'), _p(
              'accent1', 'D50'), _p('accent1'), _p('accent1', 'L60')),
      theme='PPPL',
      mode='dark',
      accent=_p('accent1'))
if 'DIII-D' in SCHEMES:

  def _d(slot, step=''):
    return tone(slot, step, 'DIII-D')

  # The DIII-D talks: Office 2007 scheme, Century Gothic, white slides under a navy title bar (white titles; body
  # text tx2 = dk2), red / blue for the two cases compared, orange for what a slide stresses. The poster looks'
  # roles: targets orange (outer) / blue (inner), electrons and private flux blue, ions and core red, SOL green;
  # diverging blue <-> red about a gray. Validated (data-viz validator, all pairs, each on its surface): light
  # targets CVD dE 21.8, species 20.0, regions 15.1; dark 21.8 / 18.5 / 8.3 (its red one step lighter, accent2
  # D10); normal vision >= 20.6; every mark >= 3:1. The dark look sits on the title bar's navy at D50 (no passing
  # set on its lighter steps), the cards on D25.
  LOOKS['diii-d-light'] = Look(
      'diii-d-light',
      '#FFFFFF',
      _d('dk1'),
      _d('dk2'),
      _d('dk2', 'L60'),
      _d('lt2'),
      _d('lt2', 'D10'),
      _d('accent6', 'D25'),
      _d('accent1'),
      _d('accent1'),
      _d('accent2', 'D25'),
      _d('accent2', 'D25'),
      _d('accent3', 'D25'),
      _d('accent1'),
      (_d('dk2'), _d('accent1'), _d('dk2', 'L60'), _d('lt1', 'D10'),
       _d('accent2', 'L60'), _d('accent2'), _d('accent2', 'D50')),
      theme='DIII-D',
      mode='light',
      accent=_d('navy'))
  LOOKS['diii-d-dark'] = Look(
      'diii-d-dark',
      _d('navy', 'D50'),
      _d('lt1'),
      _d('dk2', 'L60'),
      _d('dk2', 'L20'),
      _d('dk2', 'D25'),
      _d('dk2'),
      _d('accent6', 'D25'),
      _d('accent1'),
      _d('accent1'),
      _d('accent2', 'D10'),
      _d('accent2', 'D10'),
      _d('accent3', 'D25'),
      _d('accent1'),
      (_d('dk2', 'L60'), _d('accent1'), _d('dk2', 'D25'), _d('lt1', 'D75'),
       _d('accent2', 'D50'), _d('accent2'), _d('accent2', 'L60')),
      theme='DIII-D',
      mode='dark',
      accent=_d('accent6'))


# The brand themes (no PowerPoint file: SCHEMES' comments), with the poster looks' roles: targets warm outer / cool
# inner, electrons and private flux the cool hue, ions and core the warm one, SOL a third hue; diverging cool <-> warm
# about a gray. Validated with the data-viz validator (all pairs; protan / deutan dE, normal vision, contrast against
# each look's own surface; tone steps where a brand colour fails): every set CVD >= 10.0, normal >= 19.3, every mark
# >= 3:1.
def _e(slot, step=''):
  return tone(slot, step, 'TCV')


# TCV (EPFL): the site's white page and near-black text, Swiss red for emphasis (the logo). Targets red (outer) / Canard
# (inner), ions and core Groseille, SOL Leman D10, private flux Canard D50 (EPFL has no third hue: its two teals apart
# in lightness); light 14.2 / 14.5 / 10.2, normal >= 27.3. Dark on Taupe D50: targets Rouge L10 / Leman, ions and core
# Rouge L20, SOL Leman L40, private flux Canard L20; 16.2 / 15.2 / 19.1, normal >= 19.3. Diverging Canard <-> red.
LOOKS['tcv-light'] = Look('tcv-light',
                          surf=_e('lt1'),
                          ink=_e('dk1'),
                          ink2=_e('dk2'),
                          muted=_e('accent5'),
                          grid=_e('lt2'),
                          axis=_e('accent6'),
                          outer=_e('accent1'),
                          inner=_e('accent3'),
                          elc=_e('accent3'),
                          ion=_e('accent2'),
                          core=_e('accent2'),
                          sol=_e('accent4', 'D10'),
                          pf=_e('accent3', 'D50'),
                          div=(_e('accent3',
                                  'D50'), _e('accent3'), _e('accent4',
                                                            'L60'), _e('lt2'),
                               _e('accent1',
                                  'L60'), _e('accent1'), _e('accent2', 'D25')),
                          theme='TCV',
                          mode='light',
                          accent=_e('accent1'))
LOOKS['tcv-dark'] = Look('tcv-dark',
                         surf=_e('dk2', 'D50'),
                         ink=_e('lt1'),
                         ink2=_e('accent6'),
                         muted=_e('accent5', 'L20'),
                         grid=_e('dk2'),
                         axis=_e('dk2', 'L20'),
                         outer=_e('accent1', 'L10'),
                         inner=_e('accent4'),
                         elc=_e('accent4'),
                         ion=_e('accent1', 'L20'),
                         core=_e('accent1', 'L20'),
                         sol=_e('accent4', 'L40'),
                         pf=_e('accent3', 'L20'),
                         div=(_e('accent4',
                                 'L60'), _e('accent4'), _e('accent3',
                                                           'D50'), _e('dk2'),
                              _e('accent2',
                                 'D25'), _e('accent1'), _e('accent1', 'L60')),
                         theme='TCV',
                         mode='dark',
                         accent=_e('accent1'))


def _a(slot, step=''):
  return tone(slot, step, 'ASDEX Upgrade')


# ASDEX Upgrade (MPG): white page, black text, MPG green headings and controls. Targets orange (outer) / MPG green
# (inner), ions and core orange, SOL purple L20, private flux green; light 10.5 / 10.5 / 10.5, normal >= 22.3. Dark on
# the site's dark slate (dk2) D25: the same hues lighter (orange L20, green L40, purple L40); 25.1 / 25.1 / 21.6,
# normal >= 22.5. Diverging green <-> orange.
LOOKS['aug-light'] = Look('aug-light',
                          surf=_a('lt1'),
                          ink=_a('dk1'),
                          ink2=_a('dk2'),
                          muted=_a('lt2', 'D50'),
                          grid=_a('lt2'),
                          axis=_a('lt2', 'D25'),
                          outer=_a('accent2'),
                          inner=_a('accent1'),
                          elc=_a('accent1'),
                          ion=_a('accent2'),
                          core=_a('accent2'),
                          sol=_a('accent4', 'L20'),
                          pf=_a('accent1'),
                          div=(_a('accent1',
                                  'D50'), _a('accent1'), _a('accent1',
                                                            'L60'), _a('lt2'),
                               _a('accent2',
                                  'L60'), _a('accent2'), _a('accent2', 'D50')),
                          theme='ASDEX Upgrade',
                          mode='light',
                          accent=_a('accent1'))
LOOKS['aug-dark'] = Look('aug-dark',
                         surf=_a('dk2', 'D25'),
                         ink=_a('lt1'),
                         ink2=_a('lt2'),
                         muted=_a('lt2', 'D40'),
                         grid=_a('dk2'),
                         axis=_a('folHlink'),
                         outer=_a('accent2', 'L20'),
                         inner=_a('accent1', 'L40'),
                         elc=_a('accent1', 'L40'),
                         ion=_a('accent2', 'L20'),
                         core=_a('accent2', 'L20'),
                         sol=_a('accent4', 'L40'),
                         pf=_a('accent1', 'L40'),
                         div=(_a('accent1', 'L60'), _a('accent1', 'L20'),
                              _a('accent1',
                                 'D25'), _a('lt2', 'D75'), _a('accent2', 'D25'),
                              _a('accent2', 'L20'), _a('accent2', 'L60')),
                         theme='ASDEX Upgrade',
                         mode='dark',
                         accent=_a('accent1', 'L40'))


def _s(slot, step=''):
  return tone(slot, step, 'STEP')


# STEP: the site's pale page (base-3) and deep-space text, pink for emphasis. Targets pink D10 (outer) / space blue
# (inner), ions and core pink D25, SOL amber D40, private flux blue; light 16.1 / 10.7 / 10.7, normal >= 30.6. Dark on
# the site's header navy (dk2): inner lavender (plasma-02: the brand's pink and darker lavender meet under CVD, dE 7.6),
# pink D10, amber; 16.0 / 16.0 / 16.0, normal >= 25.0. Diverging blue <-> pink.
LOOKS['step-light'] = Look('step-light',
                           surf=_s('lt1'),
                           ink=_s('dk2'),
                           ink2=_s('dk1', 'L40'),
                           muted=_s('dk1', 'L60'),
                           grid=_s('lt2'),
                           axis=_s('accent4'),
                           outer=_s('accent1', 'D10'),
                           inner=_s('accent2'),
                           elc=_s('accent2'),
                           ion=_s('accent1', 'D25'),
                           core=_s('accent1', 'D25'),
                           sol=_s('accent3', 'D40'),
                           pf=_s('accent2'),
                           div=(_s('accent6'), _s('accent2'), _s('accent4'),
                                _s('lt1', 'D10'), _s('hlink'), _s('accent1'),
                                _s('accent1', 'D50')),
                           theme='STEP',
                           mode='light',
                           accent=_s('accent1', 'D25'))
LOOKS['step-dark'] = Look('step-dark',
                          surf=_s('dk2'),
                          ink=_s('lt1'),
                          ink2=_s('lt2'),
                          muted=_s('folHlink', 'D25'),
                          grid=_s('accent6'),
                          axis=_s('accent2'),
                          outer=_s('accent1', 'D10'),
                          inner=_s('folHlink'),
                          elc=_s('folHlink'),
                          ion=_s('accent1', 'D10'),
                          core=_s('accent1', 'D10'),
                          sol=_s('accent3'),
                          pf=_s('folHlink'),
                          div=(_s('lt2'), _s('accent4'), _s('accent2'),
                               _s('dk1'), _s('accent1', 'D50'), _s('accent1'),
                               _s('hlink')),
                          theme='STEP',
                          mode='dark',
                          accent=_s('accent1'))
THEME_LOOKS = {
    name: {
        'light': LOOKS[f'{key}-light' if key else 'light'],
        'dark': LOOKS[f'{key}-dark' if key else 'dark']
    }
    for name, key in (('NSTX-U', ''), ('PPPL', 'pppl'), ('DIII-D', 'diii-d'),
                      ('TCV', 'tcv'), ('ASDEX Upgrade', 'aug'), ('STEP',
                                                                 'step'))
    if name in SCHEMES
}


def look(theme=DEFAULT_THEME, dark=True):
  """The look of a theme (THEME_LOOKS; an unknown one: DEFAULT_THEME's), light or dark."""
  return THEME_LOOKS.get(
      theme, THEME_LOOKS[DEFAULT_THEME])['dark' if dark else 'light']


def device_theme(device, default_device):
  """The theme a device's runs open in: the theme of the device's own name, else the default device's (viewer.json's
    "device"), else DEFAULT_THEME."""
  return next((d for d in (device, default_device) if d in THEME_LOOKS),
              DEFAULT_THEME)


SEQ = 'inferno'
REGION_NAME = {'core': 'core', 'sol': 'SOL', 'pf': 'private flux'}


def _dark_page(d, card, muted, border, input, accent, link):
  """The dark mode's marimo surfaces of a theme whose dark look is d: its surface, ink and accent, and the rest."""
  return dict(background=d.surf,
              card=card,
              popover=card,
              muted=muted,
              border=border,
              input=input,
              foreground=d.ink,
              muted_foreground=d.ink2,
              primary=d.accent,
              accent=accent,
              link=link)


# Each theme's page beyond its fonts: the light mode's accents (primary: the controls; link), the headings' style in
# each mode (h2: a level-2 heading's own, '' = as the others), and the dark mode's surfaces (marimo's CSS variables).
PAGES = {
    'NSTX-U':
    dict(light=dict(primary=tone('hlink', 'D25'), link=tone('hlink', 'D25')),
         h_light='color: inherit;',
         h_dark='color: inherit;',
         h2='',
         dark=dict(_dark_page(LOOKS['dark'], tone('dk2', 'D25'),
                              tone('dk2', 'D50'), tone('dk2'),
                              tone('accent5', 'D25'), tone('dk2'),
                              tone('hlink', 'L20')),
                   primary=tone('hlink'))),
    # PPPL: titles in its orange
    'PPPL':
    dict(light=dict(primary=LOOKS['pppl-light'].accent,
                    link=LOOKS['pppl-light'].inner),
         h_light=f"color: {LOOKS['pppl-light'].accent};",
         h_dark=f"color: {LOOKS['pppl-dark'].accent};",
         h2='',
         dark=_dark_page(LOOKS['pppl-dark'], LOOKS['pppl-dark'].grid,
                         LOOKS['pppl-dark'].surf, LOOKS['pppl-dark'].axis,
                         tone('dk2', 'L10', 'PPPL'), LOOKS['pppl-dark'].grid,
                         tone('hlink', '', 'PPPL'))),
    # DIII-D: a level-2 heading as the slides' title bar: the navy gradient of the rendered deck (darker at its ends)
    'DIII-D':
    dict(
        light=dict(primary=LOOKS['diii-d-light'].accent, link='#0070C0'),
        h_light='color: inherit;',
        h_dark='color: inherit;',
        h2=
        ('background: linear-gradient(90deg, #172250, #21409A 50%, #172250); '
         f'color: {tone("lt1", "", "DIII-D")}; padding: 0.2em 0.6em; border-radius: 2px;'
         ),
        dark=_dark_page(LOOKS['diii-d-dark'], tone('navy', 'D25', 'DIII-D'),
                        LOOKS['diii-d-dark'].surf, LOOKS['diii-d-dark'].axis,
                        tone('navy', '',
                             'DIII-D'), tone('navy', 'D25', 'DIII-D'),
                        LOOKS['diii-d-dark'].ink2)),
    # TCV: as www.epfl.ch, black headings, the controls in Swiss red, links in Groseille
    'TCV':
    dict(light=dict(primary=LOOKS['tcv-light'].accent, link=_e('accent2')),
         h_light='color: inherit;',
         h_dark='color: inherit;',
         h2='',
         dark=_dark_page(LOOKS['tcv-dark'], _e('dk2', 'D25'),
                         LOOKS['tcv-dark'].surf, _e('dk2'), _e('dk2', 'L10'),
                         _e('dk2', 'D25'), _e('accent1', 'L40'))),
    # ASDEX Upgrade: as www.ipp.mpg.de, headings (Merriweather) and controls in MPG green, the side menu's slate
    'ASDEX Upgrade':
    dict(light=dict(primary=LOOKS['aug-light'].accent, link=_a('hlink')),
         h_light=f'color: {_a("accent1")};',
         h_dark=f"color: {LOOKS['aug-dark'].accent};",
         h2='',
         dark=_dark_page(LOOKS['aug-dark'], _a('dk2'), LOOKS['aug-dark'].surf,
                         _a('folHlink'), _a('dk2', 'L10'), _a('dk2'),
                         _a('accent1', 'L60'))),
    # STEP: as stepfusion.com, headings in capitals; a level-2 heading as its header bar (space-03 navy)
    'STEP':
    dict(
        light=dict(primary=LOOKS['step-light'].accent, link=_s('accent2')),
        h_light='color: inherit; text-transform: uppercase;',
        h_dark='color: inherit; text-transform: uppercase;',
        h2=(f'background: {_s("dk2")}; color: {_s("lt1")}; padding: 0.2em 0.6em; '
            'border-radius: 2px; text-transform: uppercase;'),
        dark=_dark_page(LOOKS['step-dark'], _s('accent6'),
                        LOOKS['step-dark'].surf, _s('accent2'), _s('accent2'),
                        _s('accent6'), _s('accent4'))),
}


def _page(theme):
  """The page's look in a theme: its source, fonts (text, headings: theme_fonts) and PAGES entry."""
  text, head = (css_font(f) for f in theme_fonts(theme))
  return dict(src=THEME_SOURCES[theme], text=text, head=head, **PAGES[theme])


# Every property PAGES' heading styles (h_light, h_dark, h2) set, at its plain value: each heading rule of page_css
# starts from these, so a heading property of another theme's sheet cannot outlive it under the same rule.
HEADING_RESET = 'color: inherit; background: none; padding: 0; border-radius: 0; text-transform: none;'

# The Gkeyll logo in the header (gk_viewer.py), black on a light page and white on a dark one
LOGO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logo')


@functools.cache
def image_uri(path):
  """An image file as a data URI (its type from its extension), so the page carries it without a file server."""
  with open(path, 'rb') as f:
    raw = f.read()
  kind = mimetypes.guess_type(path)[0] or 'application/octet-stream'
  return f'data:{kind};base64,' + base64.b64encode(raw).decode('ascii')


@functools.cache
def logo(colour):
  """The logo in black or white (logo/gkeyll_<colour>.png): (its data URI, width, height in pixels)."""
  path = os.path.join(LOGO_DIR, f'gkeyll_{colour}.png')
  with open(path, 'rb') as f:
    png = f.read(24)
  w, h = int.from_bytes(png[16:20],
                        'big'), int.from_bytes(png[20:24],
                                               'big')  # the IHDR chunk
  return image_uri(path), w, h


def cluster_badge(cluster):
  """The header's badge at its right end (gk_viewer.py) naming the cluster the viewer serves from (gkview.Cluster): its
  logo when it has one, else its name as text; the host on hover."""
  name, host = html.escape(cluster.name), html.escape(cluster.host)
  mark = (
      f'<img class="gkv-cluster-logo" src="{image_uri(cluster.logo)}" alt="{name}">'
      if cluster.logo else f'<span class="gkv-cluster-name">{name}</span>')
  return (
      f'<div class="gkv-cluster" title="This viewer serves from {host} ({name})">{mark}</div>'
  )


def help_icon(tip):
  """A help icon for the sidebar (a ? in a circle, drawn by CSS: no glyph a font may lack) whose hover shows tip,
    marimo's tooltip (data-tooltip: plain text, a line per '&#10;'; tip already escaped for an attribute)."""
  return (
      f'<span data-tooltip="{tip}" style="cursor: help; display: inline-flex; align-items: center; '
      'justify-content: center; width: 1.15rem; height: 1.15rem; border: 1.5px solid currentColor; '
      'border-radius: 50%; font-size: 0.75rem; font-weight: 700; line-height: 1; opacity: 0.7; '
      'text-decoration: none">?</span>')


# The page's layout (gk_viewer.py's cells named at_..., told apart by marimo's data-cell-name; .published: the app, not
# the notebook view): the header's line, a line of controls, then the movie beside the charts, the movie's play bar along
# the window's bottom (movie_widget.Movie) and the settings a drawer at the left. Where the window is ONE_SCREEN or
# larger, all of it is in view at once (--gkv-one: 1, which the movie and the charts read: they size themselves to
# their columns, and the charts' column scrolls on its own); under that, one above the other, the page scrolling. A cell
# with no name draws nothing but its progress bars and errors: a row of its own over the movie.
ONE_SCREEN = (
    1180, 680
)  # px, the window's least width and height: what the movie's panels take at their smallest
_AT = '.marimo-cell.published[data-cell-name'
LAYOUT_CSS = f"""
:root {{ --gkv-bar: 52px; --gkv-edge: 16px; --gkv-strip: color-mix(in srgb, var(--foreground) 5%, var(--background)); }}
#App:has({_AT}=at_header]) {{ padding: 0; }}
#App:has({_AT}=at_header]) > div, #App > div > div:has({_AT}=at_header]) {{ padding: 0; margin: 0; max-width: none; }}
#App > div:has({_AT}=at_header]) {{ padding: 0 var(--gkv-edge) calc(var(--gkv-bar) + 12px) !important; }}
div:has(> {_AT}=at_header]) {{ isolation: isolate; }}
{_AT}^=at_] {{ width: auto; margin: 0; border-radius: 0; }}
{_AT}^=at_] .output-area {{ overflow: visible; max-height: none; padding: 0; margin: 0; }}
{_AT}^=at_] .output-area > .output {{ margin: 0; }}
{_AT}^=at_note_] .output-area > .output {{ margin: 8px 0 0; }}
{_AT}^=at_shell] {{ position: absolute; width: 0; height: 0; overflow: hidden; }}
{_AT}=at_header] {{ order: -3; position: sticky; top: 0; z-index: 50 !important; min-width: 0; box-sizing: border-box;
  margin: 0 calc(-1 * var(--gkv-edge)); padding: 0 62px 0 var(--gkv-edge); background: var(--background);
  border-bottom: 1px solid var(--border); }}
{_AT}=at_tools] {{ order: -2; margin: 0 calc(-1 * var(--gkv-edge)); padding: 5px var(--gkv-edge); background: var(--gkv-strip) !important;
  border-bottom: 1px solid var(--border); min-width: 0; }}
{_AT}=at_tabs] {{ margin-top: 8px; z-index: 45 !important; min-width: 0; }}
{_AT}=at_charts] {{ min-width: 0; padding-top: 6px; }}
{_AT}=at_charts] .markdown.prose {{ font-size: 14px; line-height: 1.5; }}
{_AT}=at_settings] {{ position: fixed; z-index: 60 !important; left: 0; top: 48px; bottom: var(--gkv-bar); width: 22rem;
  max-width: 92vw; box-sizing: border-box; overflow: hidden auto; padding: 0 16px 16px; background: var(--background);
  border-right: 1px solid var(--border); box-shadow: 4px 0 18px rgba(0, 0, 0, 0.15); visibility: hidden;
  transform: translateX(-104%); transition: transform 0.16s, visibility 0.16s; }}
:root[data-gkv-settings=open] {_AT}=at_settings] {{ visibility: visible; transform: none; }}
@media screen and (min-width: {ONE_SCREEN[0]}px) and (min-height: {ONE_SCREEN[1]}px) {{
  :root {{ --gkv-one: 1; }}
  #App > div:has({_AT}=at_header]) {{ padding-bottom: 0 !important; }}
  div:has(> {_AT}=at_header]) {{ display: grid; height: calc(100vh - var(--gkv-bar)); column-gap: 18px;
    grid-template-columns: minmax(0, 52fr) minmax(0, 48fr);
    grid-template-rows: auto auto auto auto auto auto minmax(0, 1fr); }}
  .marimo-cell.published {{ grid-column: 1 / -1; grid-row: 5; min-width: 0; }}
  {_AT}=at_header] {{ grid-row: 1; }}
  {_AT}=at_tools] {{ grid-row: 2; }}
  {_AT}=at_note_sims] {{ grid-row: 3; }}
  {_AT}=at_note_boot] {{ grid-row: 4; }}
  {_AT}=at_movie] {{ grid-column: 1; grid-row: 6 / span 2; min-height: 0; padding-top: 8px; overflow: hidden auto; }}
  {_AT}=at_tabs] {{ grid-column: 2; grid-row: 6; }}
  {_AT}=at_charts] {{ grid-column: 2; grid-row: 7; min-height: 0; overflow: hidden auto; padding-right: 4px; }}
}}
/* marimo's own menu, in the header's line; none of its outline of the page's headings (ticks at the right edge) */
[data-testid=notebook-actions-dropdown] {{ margin: 9px 16px; }}
#App [class*='top-[25vh]'] {{ display: none; }}
/* the controls, smaller than marimo's (in their shadow roots too, which take this sheet from runs/viewer.css) */
.mo-label :is(label, .markdown) {{ font-size: 13px; }}
.mo-label {{ white-space: var(--gkv-label, normal); }}
.mo-label select, .mo-label [data-slot=select-root] > button {{ margin-bottom: 0; font-size: 13px; }}
.mo-label select {{ field-sizing: content; max-width: var(--gkv-select, 100%); }}
.mo-label [data-slot=select-root] > button {{ max-width: var(--gkv-multi, 100%); }}
.mo-label button[role=switch] {{ zoom: 0.75; }}
[data-testid=marimo-plugin-button], [data-testid=marimo-plugin-button] .markdown {{ font-size: 13px; }}
{_AT}=at_tools], {_AT}=at_charts] {{ --gkv-select: 13rem; --gkv-multi: 8rem; --gkv-label: nowrap; }}
/* a table's wrapped columns as narrow as they are asked to be (marimo: 200 px or more, cut off) */
td [class*='min-w-[200px]'] {{ min-width: 0; overflow-wrap: anywhere; }}
/* the header's line */
.gkv-head {{ display: flex; align-items: center; gap: 14px; height: 48px; white-space: nowrap; font-size: 13px;
  color: var(--muted-foreground); }}
.gkv-head b {{ font-size: 15px; color: var(--foreground); }}
.gkv-head .gkv-grow {{ flex: 1 1 0; }}
.gkv-btn {{ display: inline-flex; align-items: center; border: 1px solid var(--border); border-radius: 6px;
  padding: 4px 10px; background: var(--background); color: var(--foreground); cursor: pointer; font-size: 13px;
  line-height: 1.4; list-style: none; white-space: nowrap; }}
.gkv-btn:hover, details[open] > .gkv-btn {{ background: var(--muted); }}
.gkv-btn::-webkit-details-marker, .gkv-chip::-webkit-details-marker {{ display: none; }}
.gkv-btn[data-said]::after {{ content: ': ' attr(data-said); }}
.gkv-name {{ flex: 0 1 auto; min-width: 7rem; overflow: hidden; text-overflow: ellipsis; padding: 3px 0; border: 0;
  background: none; cursor: pointer; font-size: 16px; font-weight: 700; color: var(--foreground); }}
.gkv-warn {{ border: 1px solid #e8b4b0; background: #fdf3f2; color: #b3261e; border-radius: 999px; padding: 3px 11px;
  font-weight: 700; }}
body.dark .gkv-warn {{ border-color: #7d3a35; background: #3a1f1d; color: #ffb4ab; }}
.gkv-pop {{ position: relative; }}
.gkv-panel {{ position: absolute; top: calc(100% + 8px); left: 0; z-index: 61; width: min(44rem, 80vw); max-height: 70vh;
  overflow-y: auto; white-space: normal; box-sizing: border-box; padding: 12px 16px; border: 1px solid var(--border);
  border-radius: 10px; background: var(--background); color: var(--foreground); box-shadow: 0 8px 28px rgba(0, 0, 0, 0.25); }}
.gkv-pop.gkv-right .gkv-panel {{ left: auto; right: 0; width: min(30rem, 80vw); }}
.gkv-panel .markdown {{ font-size: 13px; line-height: 1.5; }}
.gkv-panel .markdown :is(p, small) {{ font-size: inherit; margin: 4px 0; }}
.gkv-panel table {{ border-collapse: collapse; margin: 8px 0; }}
.gkv-panel :is(td, th) {{ text-align: left; padding: 3px 24px 3px 0; font-weight: 400; border: 0; }}
.gkv-panel th {{ color: var(--muted-foreground); }}
.gkv-panel code {{ overflow-wrap: anywhere; }}
@media (max-width: 1599px) {{ .gkv-head .gkv-wide {{ display: none; }} }}
@media (max-width: 1299px) {{ .gkv-head .gkv-mid {{ display: none; }} }}
/* the settings' sections, a tab's line of controls */
.gkv-sec {{ border-bottom: 1px solid var(--border); padding: 10px 0; }}
.gkv-sec > summary {{ font-weight: 700; cursor: pointer; padding: 2px 0; }}
.gkv-sec[open] > summary {{ margin-bottom: 8px; }}
.gkv-row {{ display: flex; align-items: center; flex-wrap: wrap; gap: 4px 9px; }}
.gkv-chip {{ display: inline-block; border: 1px solid var(--border); border-radius: 999px; padding: 3px 11px; cursor: pointer;
  list-style: none; font-size: 13px; }}
.gkv-chip::after {{ content: ' ▾'; color: var(--muted-foreground); }}
.gkv-fold {{ flex: none; }}
.gkv-fold[open] {{ flex: 1 0 100%; order: 9; }}
.gkv-fold[open] > .gkv-chip {{ margin-bottom: 6px; background: var(--muted); }}
.gkv-fold.gkv-about:not([open]) {{ margin-left: auto; }}
"""


def page_css(theme=DEFAULT_THEME):
  """CSS for the marimo page in a theme (_page): its fonts and headings, its light-mode accents, and in dark mode
    its surfaces (body.dark is marimo's); the header's logo, black or white by the mode (logo), and cluster badge
    (cluster_badge); the page's layout (LAYOUT_CSS). The page puts the chosen theme's into the document at run time
    (gk_viewer.py); view.sh writes DEFAULT_THEME's to runs/viewer.css, the first paint, which stays in the page.
    Every theme sets every rule, and every heading rule every heading property (HEADING_RESET), so neither that
    sheet nor a theme switched from leaves anything behind."""
  t = _page(theme if theme in SCHEMES else DEFAULT_THEME)
  var = lambda d: '\n'.join(f'  --{k.replace("_", "-")}: {v};'
                            for k, v in d.items())  # noqa: E731
  head = lambda style: f'{HEADING_RESET} {style}'  # noqa: E731
  dark = dict(t['dark'])
  dark['card_foreground'] = dark['popover_foreground'] = dark['foreground']
  black, white = logo('black'), logo('white')
  return f"""/* Gkeyll run viewer, {theme} theme ({os.path.basename(t['src'])}), written by viewer_plots.page_css */
:root {{
  --marimo-text-font: {t['text']};
  --marimo-heading-font: {t['head']};
}}
.markdown :is(h1, h2, h3, h4) {{ font-family: {t['head']}; }}
:root:has(body:not(.dark)) {{
{var(t['light'])}
}}
:root:has(body:not(.dark)) .markdown :is(h1, h3) {{ {head(t['h_light'])} }}
:root:has(body:not(.dark)) .markdown h2 {{ {head(t['h2'] or t['h_light'])} }}
:root:has(body.dark) {{
{var(dark)}
}}
:root:has(body.dark) .markdown :is(h1, h3) {{ {head(t['h_dark'])} }}
:root:has(body.dark) .markdown h2 {{ {head(t['h2'] or t['h_dark'])} }}
.gkv-logo {{ flex: none; width: 6.4rem; aspect-ratio: {black[1]} / {black[2]};
  background: url({black[0]}) left bottom / contain no-repeat; }}
:root:has(body.dark) .gkv-logo {{ background-image: url({white[0]}); }}
.gkv-cluster {{ flex: none; display: flex; align-items: center; color: var(--foreground); }}
.gkv-cluster-logo {{ display: block; height: 2rem; width: auto; }}
.gkv-cluster-name {{ font-family: {t['head']}; font-size: 0.95rem; font-weight: 700; line-height: 1; white-space: nowrap;
  padding: 0.28rem 0.5rem; border: 2px solid currentColor; border-radius: 0.4rem; }}
{LAYOUT_CSS}"""


def species_colour(pal, s):
  return {'elc': pal.elc, 'ion': pal.ion}.get(s, pal.ink2)


def target_style(pal, tg):
  """Hue by side (outer / inner), dash and marker by upper / lower."""
  up = tg.updown == 'upper'
  return dict(color=pal.outer if tg.side == 'outer' else pal.inner,
              dash='dash' if up else 'solid',
              symbol='square' if up else 'circle',
              lam_dash='dashdot' if up else 'dot')


# A slide: 16:9 (13.33 x 7.5 in). Laid out at the size a figure takes there (inches; full: the width less margins,
# half: two side by side), every text at SLIDE_PT or more and every data line at SLIDE_LW pt or more at that size.
SLIDE_SIZES = {
    'full': (12.0, 6.8),
    'half': (6.2, 6.8)
}  # width, the most height (a chart: by its rows)
SLIDE_PT = 16
SLIDE_LW = 2.0
SLIDE_DPI = 300
PAGE_DPI = 192  # a chart downloaded as shown: the page's pixels, twice over
# a chart's downloads, in its toolbar's order: as shown on the page, then laid out for a slide (SLIDE_SIZES)
EXPORT_NAMES = {
    'page': 'as shown',
    'full': 'for a slide, full width',
    'half': 'for a slide, half width'
}


def mpl_fonts(pal):
  """(text, titles) as matplotlib font families: the theme's (render_font), then FALLBACK for missing glyphs."""
  return tuple([render_font(f), FALLBACK] for f in theme_fonts(pal.theme))


def mpl_style(pal, slide=None):
  """rc of a matplotlib figure in a look; slide: text sizes for a slide (SLIDE_PT and up)."""
  return {
      'figure.facecolor': pal.surf,
      'axes.facecolor': pal.surf,
      'savefig.facecolor': pal.surf,
      'text.color': pal.ink,
      'axes.labelcolor': pal.ink2,
      'xtick.color': pal.ink2,
      'ytick.color': pal.ink2,
      'axes.edgecolor': pal.axis,
      'font.family': mpl_fonts(pal)[0],
      'font.size': SLIDE_PT if slide else 10.5,
      'axes.titlesize': SLIDE_PT + 2 if slide else 12,
      'axes.titlecolor': pal.ink,
      # the labels' math (texlabel.py) in the theme's text font, as LaTeX sets it: italic symbols
      'mathtext.fontset': 'custom',
      'mathtext.rm': mpl_fonts(pal)[0][0],
      'mathtext.it': mpl_fonts(pal)[0][0] + ':italic',
      'mathtext.bf': mpl_fonts(pal)[0][0] + ':bold',
      'mathtext.cal': mpl_fonts(pal)[0][0]
  }


def _scale(steps):
  return [[i / (len(steps) - 1), c] for i, c in enumerate(steps)]


def time_unit(t):
  """(scale, label) of the time axes over the times t (a run's last time, or all of them): us for runs shorter than
  1 ms (and for no time at all)."""
  return (1e6, 'µs') if np.max(t, initial=0.0) < 1e-3 else (1e3, 'ms')


def small_time(t):
  """A time t (s) far under a run's, in words, e.g. a time step's '0.563 ns' ('–': none)."""
  if not np.isfinite(t):
    return '–'
  for unit, label in ((1e-3, 'ms'), (1e-6, 'µs'), (1e-9, 'ns')):
    if abs(t) >= unit:
      break
  return f'{t / unit:.3g} {label}'


# ------------------------------------------------------------------------- static: every movie frame at once
# The sidebar's static switch draws a profile at each of the movie frames on one plot, each curve coloured by its
# time: viridis from its dark blue end up to its green, TIME_CUT of the way (its yellow end left out), early to late.
# A chart draws at most STATIC_MOST curves a profile: the movie frames evenly thinned, the first and last kept.
TIME_CUT = 0.82
STATIC_MOST = 40
# a static chart's species (time takes the colour), where it draws both; a species drawn alone: solid
SPECIES_DASH = {'elc': 'solid', 'ion': 'dash'}
# a static chart's targets (time takes the colour): a dash each, in every panel of the Targets tab
TARGET_DASH = {
    ('lower', 'outer'): 'solid',
    ('upper', 'outer'): 'dash',
    ('lower', 'inner'): 'dot',
    ('upper', 'inner'): 'dashdot'
}
MPL_DASH = {'solid': '-', 'dash': (0, (5, 2.5)), 'dot': ':', 'dashdot': '-.'}


@dataclass(frozen=True)
class StaticFrames:
  """What a static chart draws: summ (gkview.summary) and its rows to draw (time order), their frames and times
    (s); of: how many movie frames the summary holds, the rows taken from those."""
  summ: dict
  rows: tuple
  frames: tuple
  t: tuple
  of: int


def static_frames(summ, movie_frames, most=STATIC_MOST):
  """The summary rows of the movie frames: at most `most`, evenly thinned (the first and last kept)."""
  want = {int(f) for f in movie_frames}
  rows = [i for i, f in enumerate(np.asarray(summ['frames'])) if int(f) in want]
  of = len(rows)
  if len(rows) > most:
    rows = [
        rows[i] for i in np.unique(
            np.round(np.linspace(0,
                                 len(rows) - 1, most)).astype(int))
    ]
  return StaticFrames(summ, tuple(rows),
                      tuple(int(summ['frames'][i]) for i in rows),
                      tuple(float(summ['t'][i]) for i in rows), of)


def static_note(st, brief=False):
  """What a static chart draws, in words; brief: for a figure's title (its colour bar says the rest)."""
  if not st.rows:
    return 'no movie frame has been read yet'
  ts, tu = time_unit(np.array(st.t))
  span = f't\u00a0=\u00a0{st.t[0] * ts:.4g}–{st.t[-1] * ts:.4g}\u00a0{tu}'  # one word to wrap_text
  thinned = len(st.rows) < st.of
  if brief:
    return (f'{len(st.rows)} of {st.of}'
            if thinned else f'{st.of}') + f' movie frames, {span}'
  part = f', {len(st.rows)} of the {st.of} drawn (evenly spaced)' if thinned else ''
  return (f'every movie frame{part}: frames {st.frames[0]}–{st.frames[-1]}, '
          f'{span}, coloured by time')


def time_colour(st, t):
  """The colour of the curve at time t (s) among st's times."""
  t0, t1 = st.t[0], st.t[-1]
  f = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
  return matplotlib.colors.to_hex(matplotlib.colormaps['viridis'](TIME_CUT * f))


def time_cmap():
  """The time colours as a matplotlib colour map (a colour bar's)."""
  return LinearSegmentedColormap.from_list(
      'time', matplotlib.colormaps['viridis'](np.linspace(0.0, TIME_CUT, 64)))


def time_colourbar(fig, st, under=None):
  """A plotly colour bar of st's times (no data drawn), a legend key of the curves' colours: at the figure's right, or
    across under the first panel, whose x domain (paper fraction) is `under`, below its axis title: that panel's
    alone, then."""
  ts, tu = time_unit(np.array(st.t))
  fig.add_trace(
      go.Scatter(
          x=[None],
          y=[None],
          mode='markers',
          legendgroup='key',
          showlegend=False,
          hoverinfo='skip',
          marker=dict(
              colorscale=_scale([
                  matplotlib.colors.to_hex(c)
                  for c in time_cmap()(np.linspace(0, 1, 9))
              ]),
              cmin=st.t[0] * ts,
              cmax=st.t[-1] * ts,
              color=[st.t[0] * ts],
              showscale=True,
              colorbar=dict(
                  bar_beside() if under is None else bar_under(under, -0.3),
                  title_text=f'time ({tu})'))))


def bar_beside():
  """A colour bar's place at the figure's right, as tall as the plots."""
  return dict(orientation='v',
              x=1.01,
              xanchor='left',
              y=0.5,
              yanchor='middle',
              len=1.0,
              lenmode='fraction',
              thickness=12,
              title_side='right')


def bar_under(cols, y):
  """A colour bar's place across the paper widths `cols`, its top at the paper height y."""
  return dict(orientation='h',
              x=0.5 * sum(cols),
              xanchor='center',
              y=y,
              yanchor='top',
              len=cols[1] - cols[0],
              lenmode='fraction',
              thickness=10,
              title_side='bottom')


def time_bar(fig):
  """The trace of a chart that holds its colour bar of times (time_colourbar), None: it has none."""
  return next(
      (tr for tr in fig.data if tr.type == 'scatter' and tr.marker.showscale),
      None)


def panel_bar(tr):
  """Whether a trace holds one panel's colour bar of times: the one under it."""
  return bool(tr.type == 'scatter' and tr.marker.showscale
              and tr.marker.colorbar.orientation == 'h')


def species_dash(run, s, ions_solid=False):
  """The dash of a species' curves on a static chart: the electrons solid and the ions dashed, or the other way round
    (ions_solid); the run's only species, or no species (None): solid."""
  if len(run.species) < 2 or s not in SPECIES_DASH:
    return 'solid'
  return SPECIES_DASH[{'elc': 'ion', 'ion': 'elc'}[s] if ions_solid else s]


def _species(tag):
  """The species switch a curve's tag (curve_tag) names, None: none."""
  return next((k for k in tag or () if k in ('electrons', 'ions')), None)


def drawn_species(traces):
  """The species (their switches' names) whose curves are among the traces, their legend keys aside."""
  return {_species(_tag(tr))
          for tr in traces if tr.legendgroup != 'key'} - {None}


def static_profile_figure(run,
                          st,
                          qty,
                          x_mode='distance',
                          pal=LOOKS['dark'],
                          slide=None,
                          title=''):
  """The quantity at the outboard midplane (the inboard one where the run has no outboard stack) at each of st's
    frames, coloured by time, a colour bar of the times: the static switch's export. slide: laid out for a slide
    (SLIDE_SIZES: 'full' or 'half'; text at SLIDE_PT and up, lines SLIDE_LW pt), None: the page's."""
  side = 'outboard' if 'outboard' in run.layout.stacks else next(
      iter(run.layout.stacks))
  label, sym, unit, scale, kind = gv.quantities(run)[qty]
  R, rsep = gv.midplane_radii(run, side)
  x, xsep, xlab = side_coordinate(R, rsep, side, x_mode)
  ts, tu = time_unit(np.array(st.t))
  width, height = (7.5,
                   4.6) if slide is None else (SLIDE_SIZES[slide][0],
                                               5.6 if slide == 'full' else 5.0)
  title_font = mpl_fonts(pal)[1]
  with plt.rc_context(mpl_style(pal, slide)):
    fig, ax = plt.subplots(figsize=(width, height),
                           dpi=110,
                           layout='constrained')
    fig.gkv_slide = slide
    fig.gkv_fonts = {
        render_font(f): f
        for f in theme_fonts(pal.theme) if render_font(f) != f
    }  # save_figure
    cmap, norm = time_cmap(), Normalize(st.t[0] * ts, st.t[-1] * ts)
    for row, t in zip(st.rows, st.t):
      ax.plot(x,
              st.summ[f'mid|{side}|{qty}'][row] * scale,
              color=cmap(norm(t * ts)),
              lw=SLIDE_LW if slide else 1.3)
    if np.isfinite(xsep):
      ax.axvline(xsep,
                 color=pal.muted,
                 lw=SLIDE_LW if slide else 1.0,
                 ls=(0, (5, 3)))
    bar = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, pad=0.02)
    bar.set_label(f'time ({tu})')
    bar.outline.set_visible(False)
    ax.set_xlabel(tl.mpl(xlab))
    ax.set_ylabel(tl.unit(label, unit))
    size = SLIDE_PT if slide else 11
    ax.set_title('\n'.join(
        wrap_text(part, size,
                  theme_fonts(pal.theme)[1], (width - 0.6) * 72)
        for part in (title, f'{side} midplane, {static_note(st, brief=True)}')
        if part),
                 loc='left',
                 fontsize=size,
                 fontfamily=title_font)
    for name in ('top', 'right'):
      ax.spines[name].set_visible(False)
  return fig


def nice_limit(x):
  """Smallest 1, 2, 2.5 or 5 x 10^n >= x (a colour limit; for a relative change 1 = 100 %)."""
  if not np.isfinite(x) or x <= 0:
    return 1.0
  e = 10.0**np.floor(np.log10(x))
  return float(
      next(m * e for m in (1, 2, 2.5, 5, 10) if x <= m * e * (1 + 1e-12)))


SINCE = {
    'change': 'the first frame',
    'step': 'the previous frame'
}  # modes other than 'value'


def values(run, fr, fr0, qty, mode, fr_prev=None):
  """block -> values to colour: the quantity in its unit, or its change since the first frame ('change') or the
    previous frame ('step'): relative for positive quantities, a difference in the unit for signed ones."""
  _, _, unit, scale, kind = gv.quantities(run)[qty]
  ref = fr_prev if mode == 'step' and fr_prev is not None else fr0
  out = {}
  for b in range(run.nb):
    v, v0 = fr[b][qty], ref[b][qty]
    with np.errstate(divide='ignore', invalid='ignore'):
      if mode == 'value':
        out[b] = v * scale
      elif kind == 'pos':
        out[b] = v / v0 - 1.0
      else:
        out[b] = (v - v0) * scale
  return out


def mode_values(F, rows, mode, kind, scale):
  """The shown values of cached frames F (frames x cells) at rows: the quantity in its unit, or its change since
    the run's first frame ('change') or the previous written frame ('step'), relative for positive quantities."""
  rows = np.asarray(rows)
  with np.errstate(divide='ignore', invalid='ignore'):
    if mode == 'value':
      return F[rows] * scale
    ref = F[np.maximum(rows - 1, 0)] if mode == 'step' else F[:1]
    return F[rows] / ref - 1.0 if kind == 'pos' else (F[rows] - ref) * scale


def fixed_scale(run, V, qty, mode, log, step_first=False):
  """One colour scale over a set of frames' values V (a per-frame scale makes colours jump between frames):
    dict(cmap 'seq' | 'div', norm, ticks, fmt, label, extend). 99.5th percentile; step_first = the first row is a
    'step' change against itself (zero), left out."""
  label, sym, unit, scale, kind = gv.quantities(run)[qty]
  rel = mode != 'value' and kind == 'pos'
  u = f' (${unit}$)' if unit else ''
  fin = V[1:] if step_first and len(V) > 1 else V
  fin = fin[np.isfinite(fin)]
  if mode == 'value' and kind == 'pos':
    hi = float(np.percentile(fin, 99.5)) if len(fin) else 1.0
    if log:
      pos = fin[fin > 0]
      lo = max(
          float(np.percentile(pos, 0.5)) if len(pos) else hi * 1e-4, hi * 1e-4)
      norm, ticks = LogNorm(
          lo, hi), matplotlib.ticker.LogLocator(subs=(1.0, 2.0,
                                                      5.0)).tick_values(lo, hi)
    else:
      norm, ticks = Normalize(0.0,
                              hi), matplotlib.ticker.MaxNLocator(5).tick_values(
                                  0.0, hi)
    cmap, cblabel = 'seq', f'{label}{u}'
  else:
    lim = float(np.percentile(np.abs(fin), 99.5)) if len(fin) else 1.0
    lim = nice_limit(lim) if mode != 'value' else (lim or 1.0)
    norm = Normalize(-lim, lim)
    ticks = matplotlib.ticker.MaxNLocator(5, symmetric=True).tick_values(
        -lim, lim)
    cmap = 'div'
    cblabel = f'{label}{u}' if mode == 'value' else f'${sym}$ change since {SINCE[mode]}' + (
        '' if rel else u)
  lo_, hi_ = norm.vmin, norm.vmax
  ticks = [
      t for t in ticks
      if lo_ - 1e-12 * abs(hi_) <= t <= hi_ * (1 + 1e-12) + 1e-300
  ]
  fmt = (lambda t: f'{t * 100:+.3g} %'.replace('-', '−')
         if t else '0') if rel else (lambda t: f'{t:.4g}'.replace('-', '−'))
  return dict(cmap=cmap,
              norm=norm,
              ticks=ticks,
              fmt=fmt,
              label=cblabel,
              rel=rel,
              extend=[bool((fin < lo_).any()),
                      bool((fin > hi_).any())])


def colour_norm(run, vals, qty, mode, whole_run, log, summ, pal, cells=None):
  """(cmap, norm, colour-bar label, tick formatter, extend) for the map. cells: the shown cells (cell_offsets
    order), for the whole-run scale of a block selection (None: the run's percentiles, every cell)."""
  label, sym, unit, scale, kind = gv.quantities(run)[qty]
  u = f' (${unit}$)' if unit else ''
  div = LinearSegmentedColormap.from_list(f'div_{pal.name}', pal.div)
  allv = np.concatenate([np.zeros(0)] + [v.ravel() for v in vals.values()])
  allv = allv[np.isfinite(allv)]
  whole = whole_run and summ is not None and f'pct|{qty}' in summ
  pct = None
  if whole:
    if cells is None:
      pct = summ[f'pct|{qty}']
    else:
      import warnings
      with warnings.catch_warnings():
        warnings.simplefilter(
            'ignore',
            RuntimeWarning)  # a frame with no finite value in the selection
        pct = np.nanpercentile(summ[f'fld|{qty}'][:, cells].astype(float),
                               [0, 1, 50, 99, 100],
                               axis=1).T
  if mode == 'value' and kind == 'pos':
    if whole:
      p = pct * scale
      lo, hi = np.nanmin(p[:, 1]), np.nanmax(p[:, 3])
    else:
      lo, hi = np.percentile(allv, [1, 99]) if len(allv) else (0.0, 1.0)
    if log:
      lo = max(lo, hi * 1e-4,
               np.min(allv[allv > 0]) if (allv > 0).any() else hi * 1e-4)
      return SEQ, LogNorm(lo, hi), f'{label}{u}', None, 'both'
    return SEQ, Normalize(0.0, hi), f'{label}{u}', None, 'max'
  if mode == 'value' or kind != 'pos':
    if whole:
      p = pct * scale
      lim = max(abs(np.nanmin(p[:, 1])), abs(np.nanmax(p[:, 3])))
    else:
      lim = np.percentile(np.abs(allv), 99) if len(allv) else 1.0
    lab = f'{label}{u}' if mode == 'value' else f'${sym}$ change since {SINCE[mode]}{u}'
    return div, Normalize(-lim, lim), lab, None, 'both'
  lim = 1.0 if whole_run and mode == 'change' else nice_limit(
      np.percentile(np.abs(allv), 99) if len(allv) else 1.0)
  fmt = lambda x, _: f'{x * 100:+.3g} %'.replace('-', '−'
                                                 ) if x else '0'  # noqa: E731
  return div, Normalize(-lim,
                        lim), f'${sym}$ change since {SINCE[mode]}', fmt, 'both'


def shown_blocks(run, blocks=None):
  """The blocks to draw: the chosen ones (None or none chosen: every block), in block order."""
  out = [b for b in range(run.nb) if blocks is None or b in blocks]
  return out or list(range(run.nb))


def wall_within(w, z0, z1):
  """The points of the wall polyline w [n, (R, Z)] between heights z0 and z1, with the points where it crosses them."""
  pts = [p for p in w if z0 <= p[1] <= z1]
  for p, q in zip(w[:-1], w[1:]):
    for z in (z0, z1):
      if (p[1] - z) * (q[1] - z) < 0:
        pts.append(p + (q - p) * (z - p[1]) / (q[1] - p[1]))
  return np.array(pts).reshape(-1, 2)


# the device picture behind the poloidal plane (gkview.device_image) is drawn at most this many pixels on its longest
# side: sharp on a slide (12 in at 300 dpi = 3600 px wide for the whole figure, the poloidal plane under half of it)
BACKGROUND_PX = 2000


@functools.lru_cache(maxsize=2)
def _picture(path, stamp, max_px):
  """RGBA pixels of the picture at path, at most max_px on its longest side (stamp: its mtime, so a new file
  is read again)."""
  from PIL import Image
  with Image.open(path) as im:
    im = im.convert('RGBA')
    im.thumbnail((max_px, max_px), Image.LANCZOS)
    return np.asarray(im)


def device_background(device):
  """(RGBA pixels, extent [R_left, R_right, Z_bottom, Z_top], opacity) of a device's picture in viewer.json
  (gkview.device_image; a run's: Run.device), for map_figure's background; None when there is none. Raises
  ValueError (gkview) or OSError (an unreadable picture)."""
  d = gv.device_image(device)
  if d is None:
    return None
  path, extent, opacity = d
  return _picture(path,
                  os.stat(path).st_mtime_ns, BACKGROUND_PX), extent, opacity


def z_signs(run, mirror=False):
  """The signs of Z the poloidal plane draws a run's cells with: (1, -1) for a half domain shown whole (mirror: its
  mirror image across the reflecting midplane Z = 0 too, the data being up-down symmetric), else (1,)."""
  return (1, -1) if mirror and run.layout.half else (1, )


@dataclass(frozen=True)
class Layers:
  """What the poloidal plane draws, each on a switch of its own (the sidebar's; view keys of the same names): the
  quantity's cells (and its colour bar where only they use it), the grid (every cell edge), the outline of every
  block (the block boundaries and interfaces), the separatrix (dashed), the wall (the geqdsk's limiter). Cell edges
  are curves (gkview.cell_edges). The unrolled strips keep their cells and lines: there the lines mark the bands and
  segments they label."""
  quantity: bool = True
  grid: bool = False
  outlines: bool = True
  separatrix: bool = True
  wall: bool = True


# the drift arrows (DriftLayer), in px of the page (the matplotlib figures': at 110 dpi): about DRIFT_COUNT arrows in
# a view, DRIFT_MIN to DRIFT_BIN apart (arrow_spacing); the key arrow DRIFT_PX long at DRIFT_BIN apart, shorter in
# proportion when closer; the shaft DRIFT_SHAFT wide; an arrow longer than DRIFT_CAP key arrows is drawn at that length
DRIFT_PX, DRIFT_BIN, DRIFT_MIN, DRIFT_COUNT, DRIFT_SHAFT, DRIFT_CAP = 14, 22, 12, 120, 1.6, 2.5


def arrow_spacing(area_px):
  """(spacing, key length) of the drift arrows in px, for drawn cells covering area_px px^2 of a view: about
    DRIFT_COUNT arrows, DRIFT_MIN to DRIFT_BIN apart (a thin domain, the whole device's edge, gets them closer), the
    key DRIFT_PX / DRIFT_BIN of the spacing (as the movie's arrowAnchors)."""
  step = float(
      np.clip(np.sqrt(max(area_px, 0.0) / DRIFT_COUNT), DRIFT_MIN, DRIFT_BIN))
  return step, DRIFT_PX * step / DRIFT_BIN


@dataclass(frozen=True)
class DriftSpeeds:
  """What a drift's key is chosen from: the drawn cells' speeds sp (frames, cells) in m/s over a movie's frames, and
    each cell's bounding box lo, hi (cells, 2) and area (cells,) in the plane, metres."""
  sp: np.ndarray
  lo: np.ndarray
  hi: np.ndarray
  area: np.ndarray


@dataclass(frozen=True)
class DriftLayer:
  """The arrows the poloidal plane draws of a sum of drifts: postgkyl's cell averages (gkview.DriftCells), an arrow
    per cell (thinned to one per DRIFT_BIN square), its length proportional to the speed; speeds: each view's (a key
    of zoom_boxes) key arrow in m/s, one for a movie's frames; label: what they are; shown: the speeds the keys come
    from (a box zoomed into on the page takes its key from them too: key_speed)."""
  cells: object
  speeds: dict
  label: str
  shown: DriftSpeeds

  def speed(self, zoom):
    """The key arrow's speed (m/s) in the view zoom (the whole domain's for a view it has none of)."""
    return self.speeds.get(zoom, self.speeds.get('whole domain', 1.0))


def speed_text(v):
  """'500 m/s', '2 km/s', '2.5 Mm/s'."""
  for f, u in ((1e6, 'Mm/s'), (1e3, 'km/s'), (1.0, 'm/s')):
    if abs(v) >= f or f == 1.0:
      return f'{v / f:g} {u}'


def _cell_shapes(run, shown):
  """The drawn blocks' cells: (their indices in cell_offsets order (n,), their outlines (gkview.cell_polygons, as the
    plane draws them), one [cells, points, (R, Z)] array per block, their bounding boxes' corners lo, hi (n, 2), and
    their areas in the plane (n,), m^2)."""
  off = gv.cell_offsets(run)
  polys = [gv.cell_polygons(run, b) for b in shown]
  polys = [p.reshape(-1, *p.shape[2:]) for p in polys]
  cells = np.concatenate(
      [off[b] + np.arange(len(p)) for b, p in zip(shown, polys)])
  lo = np.concatenate([p.min(axis=1) for p in polys])
  hi = np.concatenate([p.max(axis=1) for p in polys])
  area = np.concatenate([
      0.5 * np.abs(
          np.sum(p[..., 0] * np.roll(p[..., 1], -1, axis=1) -
                 np.roll(p[..., 0], -1, axis=1) * p[..., 1],
                 axis=1)) for p in polys
  ])
  return cells, polys, lo, hi, area


def _box_share(lo, hi, box):
  """Each cell's share in box (R0, R1, Z0, Z1): the part of its bounding box (corners lo, hi: (cells, 2)) inside."""
  return np.prod(np.clip(
      np.minimum(hi, [box[1], box[3]]) - np.maximum(lo, [box[0], box[2]]), 0,
      None),
                 axis=1) / np.maximum(np.prod(hi - lo, axis=1), 1e-300)


def key_speed(ds, box):
  """The key arrow's speed (m/s) in box (R0, R1, Z0, Z1) for the DriftSpeeds ds: the round number (nice_limit) at or
    above the median speed there, each cell weighted by its area in the box (its bounding box's share in it): the
    arrows sit on a grid (arrow_anchors), so a cell has arrows in proportion to its area, and a typical arrow is about
    the key's length. None where no cell reaches into the box (no arrow)."""
  w = np.broadcast_to(ds.area * _box_share(ds.lo, ds.hi, box),
                      ds.sp.shape).ravel()
  v = ds.sp.ravel()
  ok = np.isfinite(v) & (w > 0)
  if not ok.any():
    return None
  v, w = v[ok], w[ok]
  order = np.argsort(v)
  cum = np.cumsum(w[order])
  return nice_limit(v[order][np.searchsorted(cum, cum[-1] / 2)])


def drift_layer(run, dc, frames, blocks=None, mirror=False):
  """The DriftLayer of gkview.DriftCells dc over the frames shown (a movie's: one scale for them all) in the drawn
    blocks, with each view's key (key_speed; a view no cell reaches into takes the whole domain's: DriftLayer.speed).
    mirror: a half domain shown whole (the arrows stay on its simulated half; said in the label)."""
  want = {int(k) for k in frames}
  rows = [i for i, k in enumerate(dc.frames) if int(k) in want]
  shown = shown_blocks(run, blocks)
  cells, _, lo, hi, area = _cell_shapes(run, shown)
  sp = np.hypot(dc.v[rows][:, cells, 0], dc.v[rows][:, cells,
                                                    1]) if rows else np.zeros(
                                                        (0, len(cells)))
  ds = DriftSpeeds(sp, lo, hi, area)
  speeds = {}
  for zoom, box in zoom_boxes(run, None if len(shown) == run.nb else set(shown),
                              mirror).items():
    v = None if box is None else key_speed(ds, box)
    if v is not None:
      speeds[zoom] = v
  what = ' + '.join(gv.DRIFTS[t][1] for t in dc.terms)
  who = f' ({gv.species_tag(dc.species)[0]})' if dc.species else ''
  notes = [
      'not in this run\'s equations' if dc.in_equations is False else '',
      'on the simulated half' if mirror and run.layout.half else ''
  ]
  return DriftLayer(
      dc, speeds,
      f'drifts{who}: {what}' + ''.join(f'; {n}' for n in notes if n), ds)


def arrow_anchors(run, shown, box, step):
  """The drift arrows' anchors in the view box (R0, R1, Z0, Z1): a grid of points step apart, centred in it, each with
    the drawn cell it falls in, whose average its arrow shows (a large cell has several, a cell smaller than the
    spacing maybe none; a point in no drawn cell none): the same spread in every view, as the movie's (its
    arrowAnchors). Returns (points (m, 2), their cells (m,), cell_offsets order)."""
  from matplotlib.path import Path
  x0, x1, y0, y1 = box
  ni, nj = int((x1 - x0) // step), int((y1 - y0) // step)
  xs = x0 + (x1 - x0 - ni * step + step) / 2 + step * np.arange(ni)
  ys = y0 + (y1 - y0 - nj * step + step) / 2 + step * np.arange(nj)
  pts = np.stack(np.meshgrid(xs, ys, indexing='ij'), axis=-1).reshape(-1, 2)
  owner = np.full(len(pts), -1)
  cells, polys, lo, hi, _ = _cell_shapes(run, shown)
  outline = [q for p in polys for q in p]
  for n in np.flatnonzero((hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0)
                          & (lo[:, 1] <= y1)):
    sel = np.flatnonzero((owner < 0) & (pts[:, 0] >= lo[n, 0])
                         & (pts[:, 0] <= hi[n, 0]) & (pts[:, 1] >= lo[n, 1])
                         & (pts[:, 1] <= hi[n, 1]))
    if len(sel):
      owner[sel[Path(outline[n]).contains_points(pts[sel])]] = cells[n]
  keep = owner >= 0
  return pts[keep], owner[keep]


def hatch_note(qty):
  """What the hatched cells of a quantity's map are (gkview.unusable, and the cells with n <= 0 of any species)."""
  base = qty.partition('_')[0]
  return 'hatched: ' + ('n or T ≤ 0' if base in ('T', 'Tpar', 'Tperp',
                                                 'mach') else 'n ≤ 0')


def _hatch(ax, polys, pal, lw):
  """Hatches the cells polys (n x points x 2, in ax's data): dark lines on wider light ones, so that they show on
    every colour."""
  for color, width in ((pal.surf, 2.0), (pal.ink, 0.7)):
    c = PolyCollection(polys, facecolors='none', linewidths=0, hatch='/////')
    c.set_hatchcolor(color)
    c.set_hatch_linewidth(lw(width))
    ax.add_collection(c, autolim=False)


def spread_out(pts, gap):
  """The indices of points (n x 2) kept so that no two are within gap of each other: the first of each crowd."""
  keep = []
  for i, p in enumerate(pts):
    if all(np.hypot(*(p - pts[k])) >= gap for k in keep):
      keep.append(i)
  return keep


def _halo(pal, lw):
  """A stroke of the surface colour round a mark or a text (lw: the line widths' scale), so it reads on light and dark
    cells and over the wall."""
  return [patheffects.withStroke(linewidth=lw(2.4), foreground=pal.surf)]


def _draw_drifts(ax, fig, run, layer, k, shown, zoom, zbox, pal, lw, fs, y_note,
                 room):
  """The drift arrows on the poloidal plane ax (its limits and aspect set) in the view zoom, at frame k: from
    arrow_anchors arrow_spacing apart (by the drawn cells' area in the view), its key length per the view's key speed
    (zbox: a box zoomed into on the page, its own key, key_speed, as the page's), capped at DRIFT_CAP key arrows; the
    key in the upper right, its label inside the plane's top edge; the label in the lower left at y_note (axes
    fraction), room pt wide at most (as the movie fits it: the label without the cap's note, else wrapped), both
    haloed (on cells and the wall). None where the layer has no frame k."""
  v = layer.cells.at(k)
  if v is None:
    return
  (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
  box = ax.get_position()
  W, H = fig.get_size_inches() * fig.dpi * [box.width, box.height]
  px = min(W / (x1 - x0), H /
           (y1 - y0)) * 110 / fig.dpi  # page px per metre (equal aspect)
  cells, _, lo, hi, area = _cell_shapes(run, shown)
  share = _box_share(lo, hi, (x0, x1, y0, y1))
  step, key_px = arrow_spacing(float(np.sum(area * share)) * px**2)
  pts, cell = arrow_anchors(run, shown, (x0, x1, y0, y1), step / px)
  vec = v[cell].astype(float)
  ok = np.isfinite(vec).all(axis=1)
  pts, vec = pts[ok], vec[ok]
  speed = (None if zbox is None else key_speed(layer.shown,
                                               zbox)) or layer.speed(zoom)
  unit = key_px / px / speed  # metres of arrow per m/s
  sp = np.hypot(*vec.T)
  vec = vec * (np.minimum(sp, DRIFT_CAP * speed) /
               np.where(sp > 0, sp, 1))[:, None]
  arrows = dict(angles='xy',
                scale_units='xy',
                scale=1 / unit,
                color=pal.ink,
                edgecolor=pal.surf,
                linewidth=lw(0.4),
                units='inches',
                width=lw(DRIFT_SHAFT) / 110,
                headwidth=3.5,
                headlength=4,
                headaxislength=3.5,
                zorder=4)
  q = ax.quiver(pts[:, 0], pts[:, 1], vec[:, 0], vec[:, 1], **arrows)
  # the key's label, centred on its arrow, half a line below the plane's top edge (at 0.97 a short plane's ran past it)
  key = ax.quiverkey(q,
                     0.97,
                     1 - max(0.03, (0.6 * fs(8) + 2) / (H * 72 / fig.dpi)),
                     speed,
                     speed_text(speed),
                     labelpos='W',
                     coordinates='axes',
                     color=pal.ink,
                     labelcolor=pal.ink2,
                     fontproperties=dict(size=fs(8)))
  key.text.set_path_effects(_halo(pal, lw))
  # the label as it fits: with the cap's note, without it, else wrapped
  says = [layer.label]
  if (sp > DRIFT_CAP * speed).any():
    says.insert(0, layer.label + f' (capped at {DRIFT_CAP:g} keys)')
  label = fit_text(says, room, fs(7.5))
  ax.text(0.01,
          y_note,
          label,
          transform=ax.transAxes,
          fontsize=fs(7.5),
          color=pal.ink2,
          va='bottom',
          path_effects=_halo(pal, lw))


def separatrix_rows(run, blocks=None):
  """(block, node row) of the separatrix in the drawn blocks: the inner edge (row 0) of each SOL block with an
  aligned block under it, and the LCFS row of a block holding closed and open field lines (Layout.lcfs)."""
  lay = run.layout
  return [(b, lay.lcfs.get(b, 0)) for b in shown_blocks(run, blocks) if (
      lay.region[b] == 'sol' and lay.under.get(b) is not None) or b in lay.lcfs]


def machine_points(run, wall=None):
  """The machine's poloidal cross-section as R-Z points: the whole wall (wall, gkview.wall(run): not cut to the
  grid's height) and the corners of the device picture (gkview.device_image: where its edges lie). None when the run
  has neither. A picture viewer.json names but cannot use frames nothing here: map_figure reports it."""
  pts = [] if wall is None else [np.asarray(wall, float).reshape(-1, 2)]
  try:
    pic = gv.device_image(run.device)
  except ValueError:
    pic = None
  if pic is not None:
    r0, r1, z0, z1 = pic[1]
    pts.append(np.array([[r0, z0], [r1, z1]], float))
  return np.concatenate(pts) if pts else None


def zoom_boxes(run, blocks=None, mirror=False):
  """name -> (R0, R1, Z0, Z1) views of the poloidal plane, from the layout ('whole domain': the chosen blocks;
  mirror: a half domain shown whole, z_signs, with its other divertor's view too; 'whole machine': the whole domain
  with all of the machine around it, machine_points, when that frames more than the domain). A run with no block
  (the empty run): {'whole domain': None}, nothing to frame."""
  nd = run.nodes
  if not run.nb:
    return {'whole domain': None}
  allp = np.concatenate([
      nd[b].reshape(-1, 2) * [1, sz] for b in shown_blocks(run, blocks)
      for sz in z_signs(run, mirror)
  ])

  def box(pts, pad=0.08, square=False):
    r0, z0 = pts.min(0)
    r1, z1 = pts.max(0)
    dr, dz = r1 - r0, z1 - z0
    if square:  # midplane views: a narrow radial slab, widened to a readable aspect
      dz = dr = max(dr, dz)
      zc = 0.5 * (z0 + z1)
      z0, z1 = zc - dz / 2, zc + dz / 2
    return (r0 - pad * dr, r1 + pad * dr, z0 - pad * dz, z1 + pad * dz)

  whole = allp
  wall = gv.wall(run)
  w = wall if len(shown_blocks(run, blocks)) == run.nb else None
  if w is not None:  # the vessel too, as far as it runs within the grid's height (a half domain's other half not)
    whole = np.concatenate(
        [allp, wall_within(w, allp[:, 1].min(), allp[:, 1].max())])
  out = {'whole domain': box(whole, 0.03)}
  machine = machine_points(run, wall)
  if machine is not None:
    m = box(np.concatenate([whole, machine]), 0.03)
    m = (
        max(m[0], 0.0), *m[1:]
    )  # a picture's edge on the axis (NSTX-U's at R = 0): no margin at R < 0
    if not np.allclose(m, out['whole domain']):
      out['whole machine'] = m
  for ud in ('lower', 'upper'):
    div = [
        b for t in run.layout.targets if t.updown == ud for b in (t.leg, t.pf)
        if b is not None
    ]
    if div:
      out[f'{ud} divertor'] = box(
          np.concatenate([nd[b].reshape(-1, 2) for b in div]))
  if len(z_signs(run, mirror)
         ) == 2:  # the mirror image's divertor: the drawn one's, upside down
    for ud, other in (('lower', 'upper'), ('upper', 'lower')):
      if f'{ud} divertor' in out and f'{other} divertor' not in out:
        r0, r1, z0, z1 = out[f'{ud} divertor']
        out[f'{other} divertor'] = (r0, r1, -z1, -z0)
  for side, st in run.layout.stacks.items():
    R = np.concatenate([gv.mid_edges(nd[b], st.j) for b in gv.stack_blocks(st)])
    h = 0.6 * np.ptp(R)
    out[f'{side} midplane'] = box(np.array([[R.min(), -h], [R.max(), h]]),
                                  0.1,
                                  square=True)
  return out


def zoom_note(box):
  """What a figure drawn in a box the page's poloidal plane is zoomed into says of it (box: R0, R1, Z0, Z1)."""
  r0, r1, z0, z1 = (f'{v:.4g}'.replace('-', '−') for v in box)
  return (
      f'Zoomed as the movie\'s poloidal plane: R {r0} to {r1} m, Z {z0} to {z1} m (a double-click on the plane, '
      'or its reset zoom button: the view chosen in the toolbar).')


def map_figure(run,
               fr,
               fr0,
               qty,
               mode='value',
               whole_run=False,
               log=False,
               summ=None,
               zoom='whole domain',
               title='',
               pal=LOOKS['dark'],
               fr_prev=None,
               scale=None,
               blocks=None,
               vals=None,
               slide=None,
               background=None,
               mirror=False,
               layers=Layers(),
               drifts=None,
               box=None):
  """Poloidal plane (true R-Z, wall, separatrix) + every cell unrolled; hatched = cells with n <= 0 (any species), or
    where the quantity has no usable value (gkview.unusable); on the plane an x marks each crowd of them.
    scale: a fixed_scale() dict (one colour scale over a movie's frames), else colour_norm's. blocks: draw only these
    (None: all; the colour scale and the 'whole domain' view are theirs). vals: block -> values to draw instead of the
    quantity (with scale; nothing hatched), e.g. the diffusivity. slide: laid out for a slide (SLIDE_SIZES): 'full',
    the whole figure; 'half', the poloidal plane alone (the strips need the width); None: the page's.
    background: device_background(), drawn behind the cells on the poloidal plane (None: none). mirror: a half
    domain drawn whole on the poloidal plane, its mirror image across Z = 0 too (z_signs; the strips stay one half).
    layers: what the poloidal plane draws (Layers; mirrored with its cells). drifts: (DriftLayer, frame k), drift
    arrows on the poloidal plane at frame k (on the simulated half alone), or None. box: (R0, R1, Z0, Z1), a box the
    page's poloidal plane is zoomed into, shown in place of the view zoom's box (None: the view's)."""
  shown = shown_blocks(run, blocks)
  sel = None if len(shown) == run.nb else set(shown)
  if vals is None:
    vals = values(run, fr, fr0, qty, mode, fr_prev)
  vals = {b: vals[b] for b in shown}
  if scale is None:
    cells = None if sel is None else gv.region_cells(run, sel)
    cmap, norm, cblabel, fmt, extend = colour_norm(run, vals, qty, mode,
                                                   whole_run, log, summ, pal,
                                                   cells)
  else:
    cmap = SEQ if scale['cmap'] == 'seq' else LinearSegmentedColormap.from_list(
        f'div_{pal.name}', pal.div)
    norm, cblabel, extend = scale['norm'], scale['label'], {
        (0, 0): 'neither',
        (1, 0): 'min',
        (0, 1): 'max',
        (1, 1): 'both'
    }[tuple(map(int, scale['extend']))]
    fmt = (lambda x, _: scale['fmt'](x)) if scale['rel'] else None
  # on a slide: text at SLIDE_PT and up, lines 2.5 x (the wall 2.5 pt, the separatrix 2 pt)
  fs = (lambda pt: pt) if slide is None else (
      lambda pt: max(SLIDE_PT, pt * SLIDE_PT / 10.5))  # noqa: E731
  lw = (lambda w: w) if slide is None else (lambda w: 2.5 * w)  # noqa: E731
  title_font = mpl_fonts(pal)[1]
  halo = _halo(pal, lw)  # x marks readable on light and dark cells
  lay = run.layout
  strips = gv.select_strips(lay, sel)
  nstrip = max(len(strips), 1)
  bad = {b: np.zeros(vals[b].shape, bool) for b in shown}
  if fr is not None and qty is not None:
    cmap = (matplotlib.colormaps[cmap]
            if isinstance(cmap, str) else cmap).copy()
    cmap.set_bad(pal.grid)
    for b in shown:
      none = gv.unusable(qty, fr[b][qty])
      vals[b] = np.where(none, np.nan, vals[b])
      bad[b] = none | np.any([fr[b][f'n_{s}'] <= 0 for s in run.species], 0)
  if slide is None:
    width, height = 15.5, {1: 5.2, 2: 6.4}.get(nstrip, 6.4 + 1.7 * (nstrip - 2))
  elif slide == 'full':
    width, height = SLIDE_SIZES['full'][0], min(SLIDE_SIZES['full'][1], {
        1: 5.2,
        2: 6.4
    }.get(nstrip, 6.8))
  else:
    width, height = SLIDE_SIZES['half'][0], 6.0
  # a title (the movie's frames) takes a band of its own above the strips' titles, 6 pt from the top edge, in as many
  # lines as the figure's width needs
  text_font = theme_fonts(pal.theme)[0]
  if title:
    title = wrap_text(title, fs(13),
                      theme_fonts(pal.theme)[1], (width - 0.4) * 72)
  title_band = (6 + fs(13) * 1.25 *
                (title.count('\n') + 1) + 6) / 72 / height if title else 0.0
  boxes = zoom_boxes(run, sel, mirror)
  shown_box = boxes.get(zoom, boxes['whole domain'])
  zoomed = box is not None and shown_box is not None
  if zoomed:
    shown_box = tuple(box)
  # the poloidal plane's title, then without 'poloidal plane: ' (as the movie's canvas shortens it)
  view = '' if zoom == 'whole domain' else zoom
  tail = (', zoomed' if zoomed else '') + ('' if sel is None else
                                           f' (blocks {block_list(shown)})')
  plane_titles = [
      f'poloidal plane: {view}{tail}' if view else f'poloidal plane{tail}',
      f'{view or "poloidal plane"}{tail}'
  ]
  with plt.rc_context(mpl_style(pal, slide)):
    fig = plt.figure(figsize=(width, height), dpi=110)
    fig.gkv_slide = slide
    fig.gkv_fonts = {
        render_font(f): f
        for f in theme_fonts(pal.theme) if render_font(f) != f
    }  # save_figure
    if slide == 'half':
      gs = fig.add_gridspec(1,
                            2,
                            width_ratios=[1.0, 0.05],
                            wspace=0.06,
                            left=0.17,
                            right=0.80,
                            top=0.9 - title_band,
                            bottom=0.11)
    elif slide == 'full':
      gs = fig.add_gridspec(nstrip + 1,
                            2,
                            width_ratios=[1.0, 2.6],
                            height_ratios=[1] * nstrip + [0.1],
                            wspace=0.22,
                            hspace=1.35 if nstrip >= 2 else 0.7,
                            left=0.095,
                            right=0.985,
                            top=(0.88 if nstrip >= 2 else 0.82) - title_band,
                            bottom=0.11 if nstrip >= 2 else 0.15)
    else:
      gs = fig.add_gridspec(nstrip + 1,
                            2,
                            width_ratios=[1.0, 3.3],
                            height_ratios=[1] * nstrip + [0.09],
                            wspace=0.14,
                            hspace=0.62 if nstrip >= 2 else 0.45,
                            left=0.05,
                            right=0.985,
                            top=(0.92 if nstrip >= 2 else 0.86) - title_band,
                            bottom=0.08 if nstrip >= 2 else 0.12)
    # the poloidal plane, the figure's first axes
    ax = fig.add_subplot(gs[:, 0])
    # the colour bar: the strips' and the plane's; none where neither shows the quantity (the plane alone, without it).
    # Made before the plane is laid out, its texts kept inside the figure (12-09): a half slide's upright bar moves in
    # with the plane's column by what its labels run past the right edge, a flat bar's right end by what its last tick
    # label does
    if layers.quantity or slide != 'half':
      cax = fig.add_subplot(gs[0, 1] if slide == 'half' else gs[nstrip, 1])
      cb = fig.colorbar(
          ScalarMappable(norm=norm, cmap=cmap),
          cax=cax,
          orientation='vertical' if slide == 'half' else 'horizontal',
          extend=extend)
      cb.outline.set_visible(False)
      if fmt:
        cb.formatter = matplotlib.ticker.FuncFormatter(fmt)
        cb.update_ticks()
      marked = any(bad[b].any()
                   for b in shown)  # hatched on the plane or the strips
      # no longer than the bar (along a half slide's upright bar a long label ran off the figure)
      bar = cax.get_position()
      cb.set_label(fit_text(
          [cblabel + (f'   ({hatch_note(qty)})' if marked else '')],
          (bar.height * height if slide == 'half' else bar.width * width) * 72,
          plt.rcParams['font.size']),
                   color=pal.ink2)
      # how far past the right edge, 4 pt to spare (text widths vary with the dpi)
      over = (cax.get_tightbbox(fig.canvas.get_renderer()).x1 -
              fig.bbox.width) / fig.bbox.width + 4 / 72 / width
      if over > 0 and slide == 'half':
        gs.update(right=gs.right - over)
      elif over > 0:
        cax.set_position([bar.x0, bar.y0, bar.width - over, bar.height])
    if shown_box is not None:  # None: nothing drawn (the empty run), the axes left as they are
      ax.set_xlim(shown_box[0], shown_box[1])
      ax.set_ylim(shown_box[2], shown_box[3])
    ax.set_aspect('equal')
    # the plane's title fitted to its column, from its left edge to 6 pt short of its right (a long view, zoomed, with
    # blocks ran over the strips' titles, the colour bar and the figure's edge, 12-09); each line past the first
    # lowers the plane's top. A plane narrower than its column (R and Z on one scale) is centred in it: the title,
    # starting left of the plane, then clears the top Z tick label, and the plane's top comes down by that too
    col = gs[:, 0].get_position(fig)
    title_pt, pad = plt.rcParams['axes.titlesize'], plt.rcParams[
        'axes.titlepad']
    plane_title = fit_text(plane_titles, col.width * width * 72 - 6, title_pt,
                           title_font)
    drop = plane_title.count('\n') * 1.2 * title_pt  # pt off the plane's top
    ax.set_position(
        [col.x0, col.y0, col.width, col.height - drop / 72 / height])
    if ax.get_position().x0 > col.x0 + 1e-6:  # narrower, with the aspect
      # half a tick label's height, the title's descent and 2 pt
      clear = 0.6 * plt.rcParams['font.size'] + 0.25 * title_pt + 2
      ax.set_position([
          col.x0, col.y0, col.width,
          col.height - (drop + clear - pad) / 72 / height
      ])
      pad = clear
    pos = ax.get_position()  # where the plane is drawn in its column
    if background is not None:  # under everything (pcolormesh 1, lines 2); the limits are set above
      img, (b_r0, b_r1, b_z0, b_z1), opacity = background
      ax.imshow(img,
                extent=(b_r0, b_r1, b_z0, b_z1),
                origin='upper',
                alpha=opacity,
                zorder=0,
                interpolation='antialiased')
    kw = dict(cmap=cmap, norm=norm, shading='flat')
    edges = gv.cell_edges(run)  # every line along cell edges: curves
    sep = dict(separatrix_rows(run, blocks)) if layers.separatrix else {}
    for b, sz in [(b, sz) for sz in z_signs(run, mirror) for b in shown]:
      rows, cols = edges['rows'][b] * [1, sz], edges['cols'][b] * [1, sz]
      if layers.quantity:  # each cell the region its edges bound (curves where the run gives them)
        poly = gv.cell_polygons(run, b) * [1, sz]
        ax.add_collection(
            PolyCollection(poly.reshape(-1, *poly.shape[2:]),
                           array=np.ma.masked_invalid(vals[b]).ravel(),
                           cmap=cmap,
                           norm=norm,
                           edgecolors='none',
                           antialiaseds=False))
        if bad[b].any():
          _hatch(ax, poly[bad[b]], pal, lw)
      if layers.grid:  # every cell edge, under the outlines
        ax.add_collection(
            LineCollection([*rows, *cols],
                           colors=pal.ink2,
                           linewidths=lw(0.25),
                           alpha=0.45))
      if layers.outlines:
        outline = np.concatenate(
            [rows[0], cols[-1], rows[-1][::-1], cols[0][::-1]])
        ax.plot(outline[:, 0],
                outline[:, 1],
                color=pal.muted,
                lw=lw(0.35),
                alpha=0.7)
      if b in sep:  # the separatrix: its inner edge, or its LCFS row
        ax.plot(rows[sep[b], :, 0],
                rows[sep[b], :, 1],
                color=pal.ink,
                lw=lw(0.8),
                ls=(0, (4, 2)))
    w = gv.wall(run) if layers.wall else None
    if w is not None:
      ax.plot(w[:, 0], w[:, 1], color=pal.ink2, lw=lw(1.0))
    pts = np.array([
        gv.cell_centres(run.nodes[b])[i, j] * [1, sz] for b in shown
        for i, j in np.argwhere(bad[b]) for sz in z_signs(run, mirror)
    ]) if layers.quantity else np.zeros((0, 2))
    if len(
        pts
    ):  # an x marks each crowd of hatched cells (they can be too small to see)
      px = ax.transData.transform(pts) * 72 / fig.dpi  # points
      pts = pts[spread_out(px, lw(9))]
      ax.scatter(pts[:, 0],
                 pts[:, 1],
                 marker='x',
                 s=lw(1)**2 * 16,
                 lw=lw(0.9),
                 color=pal.ink,
                 zorder=5,
                 path_effects=halo)
    # the notes in the lower left, up from the plane's bottom edge, fitted from there to 6 pt short of its column's
    # right edge (as its title: clear of the strips' row labels)
    room = (col.x1 - pos.x0 - 0.01 * pos.width) * width * 72 - 6
    y_note = 0.01
    if layers.grid and not edges['curved']:  # say so where the grid shows chords
      note = fit_text([edges['note'], edges['note'].split(':')[0]], room,
                      fs(7.5))
      ax.text(0.01,
              y_note,
              note,
              transform=ax.transAxes,
              fontsize=fs(7.5),
              color=pal.ink2,
              va='bottom')
      y_note += ((note.count('\n') + 1) * 1.2 * fs(7.5) + 2) / (pos.height *
                                                                height * 72)
    if drifts is not None:  # after the limits: the arrows are thinned and sized in the view's pixels
      _draw_drifts(ax, fig, run, *drifts, shown, zoom,
                   shown_box if zoomed else None, pal, lw, fs, y_note, room)
    # few, short tick labels: a zoomed view's 0.0025 m steps ('−0.0075') ran into each other and pushed the Z
    # label off the figure
    for axis, n in ((ax.xaxis, 4), (ax.yaxis, 5)):
      axis.set_major_locator(
          matplotlib.ticker.MaxNLocator(n, steps=[1, 2, 2.5, 5, 10]))
      axis.set_major_formatter(
          matplotlib.ticker.FuncFormatter(
              lambda v, _: f'{v:.6g}'.replace('-', '−')))
    ax.set_xlabel('R (m)')
    ax.set_ylabel('Z (m)', labelpad=1)
    ax.set_title(plane_title,
                 loc='left',
                 x=(col.x0 - pos.x0) / pos.width,
                 pad=pad,
                 fontfamily=title_font)
    for s in ax.spines.values():
      s.set_visible(False)

    axs = [] if slide == 'half' else [
        fig.add_subplot(gs[i, 1]) for i in range(nstrip)
    ]
    # a strip's place with no strip in it (the empty run): empty
    for axk in axs[len(strips):]:
      axk.set_axis_off()
    for axk, st in zip(axs, strips):
      for b, x0, band in st.items:
        nr, nt = vals[b].shape
        y0, h = gv.BANDS[band]
        X, Y = np.meshgrid(x0 + np.arange(nt + 1),
                           y0 + h * np.arange(nr + 1) / nr)
        axk.pcolormesh(X,
                       Y,
                       np.ma.masked_invalid(vals[b]),
                       edgecolors=pal.surf,
                       linewidth=lw(0.3) if nr <= 8 else 0.0,
                       **kw)
        if bad[b].any():
          i, j = np.nonzero(bad[b])
          x, y = x0 + j, y0 + h * i / nr
          corners = [[x, y], [x + 1, y], [x + 1, y + h / nr], [x, y + h / nr]]
          _hatch(axk, np.moveaxis(np.array(corners), 2, 0), pal, lw)
      if st.sep is not None:
        axk.axhline(st.sep, color=pal.ink, lw=lw(0.9), ls=(0, (4, 2)))
      per_pt = st.width / (axk.get_position().width * width * 72
                           )  # cells per point across the strip
      places = segment_labels(
          [(0.5 * (xa + xb), 0.5 * text_px(lab, fs(9.5), text_font) * per_pt)
           for xa, xb, lab in st.segments], st.width, 6 * per_pt)
      for (xa, xb, lab), x in zip(st.segments, places):
        axk.text(x,
                 8.25,
                 lab,
                 ha='center',
                 va='bottom',
                 fontsize=fs(9.5),
                 color=pal.ink2)
        if xa > 0:
          axk.axvline(xa, color=pal.muted, lw=lw(0.6))
      if st.mirror_x is not None:
        axk.axvline(st.mirror_x, color=pal.ink, lw=lw(1.4))
      # under the strip, in one row clear of each other: its lower band's regions, and a half domain's midplane
      row = [(0.5 * (xa + xb), lab, fs(9.5), pal.ink2)
             for xa, xb, lab in st.under]
      if st.mirror_x is not None:
        row.append((st.mirror_x, 'midplane', fs(9), pal.ink))
      places = segment_labels([(c, 0.5 * text_px(lab, size, text_font) * per_pt)
                               for c, lab, size, _ in row], st.width,
                              6 * per_pt)
      for (_, lab, size, color), x in zip(row, places):
        axk.text(x,
                 -0.35,
                 lab,
                 ha='center',
                 va='top',
                 fontsize=size,
                 color=color)
      # reflected left-right: turned a quarter turn (outboard strip clockwise, inboard anticlockwise) a strip
      # lies as its cells do in the poloidal plane (upper leg up, core inside, SOL outside)
      axk.set_xlim(st.width, 0)
      axk.set_ylim(0, 8)
      axk.set_yticks([y for _, y in st.ylabels])
      axk.set_yticklabels([lab for lab, _ in st.ylabels])
      axk.tick_params(axis='y', length=0)
      axk.set_xticks([])
      axk.set_title(st.title,
                    loc='left',
                    pad=fs(9.5) * 1.25 + 12,
                    fontfamily=title_font)
      for s in axk.spines.values():
        s.set_visible(False)
    if title:
      fig.text(0.05 if slide is None else 0.02,
               1 - 6 / 72 / height,
               title,
               fontsize=fs(13),
               color=pal.ink,
               va='top',
               fontfamily=title_font,
               linespacing=1.25)
  return fig


def block_list(blocks):
  """'0-3, 7, 9-10' for a list of block numbers."""
  b = sorted(set(int(x) for x in blocks))
  out, i = [], 0
  while i < len(b):
    j = i
    while j + 1 < len(b) and b[j + 1] == b[j] + 1:
      j += 1
    out.append(f'{b[i]}' if i == j else f'{b[i]}–{b[j]}')
    i = j + 1
  return ', '.join(out)


def frame_list(frames):
  """Frame numbers in words for the sidebar's movie-frames note: '0–40' (consecutive), '0, 5, … 55 (every 5th)'
  (evenly stepped, more than four), else as block_list writes them."""
  f = sorted(set(int(x) for x in frames))
  steps = {b - a for a, b in zip(f, f[1:])}
  if len(f) > 4 and len(steps) == 1 and min(steps) > 1:
    s = min(steps)
    nth = f'{s}{"nd" if s % 10 == 2 and s % 100 != 12 else "rd" if s % 10 == 3 and s % 100 != 13 else "th"}'
    return f'{f[0]}, {f[1]}, … {f[-1]} (every {nth})'
  return block_list(f)


def value_scale(V, label, log=False):
  """A fixed_scale()-like dict for a field of positive values that is not a run quantity (the diffusivity): 0 to the
    largest value (log: over its span when that is wide)."""
  fin = np.asarray(V, float)
  fin = fin[np.isfinite(fin)]
  hi = float(fin.max()) if len(fin) and fin.max() > 0 else 1.0
  lo = float(fin[fin > 0].min()) if (fin > 0).any() else hi
  if log and lo < hi:
    norm, ticks = LogNorm(
        lo, hi), matplotlib.ticker.LogLocator(subs=(1.0, 2.0,
                                                    5.0)).tick_values(lo, hi)
  else:
    norm, ticks = Normalize(0.0, hi * 1.0000001 if hi == lo else
                            hi), matplotlib.ticker.MaxNLocator(5).tick_values(
                                0, hi)
  return dict(cmap='seq',
              norm=norm,
              ticks=[t for t in ticks if norm.vmin <= t <= norm.vmax],
              fmt=lambda t: f'{t:.4g}',
              label=label,
              rel=False,
              extend=[False, False])


# ------------------------------------------------------------------------------------------------------------ plotly
# The band above a chart holds the legend and the subplot titles only. Plotly widens the top margin to hold its
# legend (its rows wrap at the plot width) but never for a free annotation, which is clipped at the figure's edge or
# drawn over the legend: so what a line style means is a legend entry of its own (legend_key()), and a longer note
# goes on the page next to the chart.
SUBTITLE = 13  # subplot titles (make_subplots' 16 overran narrow columns)
COLUMN_TITLE = 'column title'  # the name of a title that heads a column (the profiles' sides), not its top panel
LEGEND_GAP = 28  # px from the legend's lowest row to the plots' top: clear of the subplot titles (13 px, 1.3 lines)
END_LABEL_COLUMN = 240  # px of plot per column of the time traces on a ~650 px wide chart (sizes the end labels' room)
END_LABEL_STEP = 0.13  # of the curves' span: the least between two end labels (14 px of a row drawn ~110 px tall)
_FT = {}
# each open page runs the notebook in a thread of its own, and a font is not safe to use in two at once (2026-12-10:
# a page loaded while another still drew crashed the server)
_FT_LOCK = threading.Lock()


def _face(family):
  """(FT2Font, its character map) of the font matplotlib finds for `family`, opened once."""
  from matplotlib.ft2font import FT2Font
  path = font_manager.findfont(font_manager.FontProperties(family=family))
  if path not in _FT:
    f = FT2Font(path)
    _FT[path] = (f, f.get_charmap())
  return _FT[path]


def text_px(s, size=12, font='Arial'):
  """Width (px) of s as the page draws it (css_font): in the font (render_font: its stand-in where it is not
    installed), each run of characters it lacks in SYMBOLS; HTML tags dropped."""
  from matplotlib.ft2font import LoadFlags
  width = 0.0
  with _FT_LOCK:
    main, chars = _face(render_font(font))
    for lacks, run in itertools.groupby(re.sub(r'<[^>]+>', '', s),
                                        key=lambda c: ord(c) not in chars):
      f = _face(SYMBOLS)[0] if lacks else main
      f.set_size(size, 72)
      f.set_text(''.join(run), 0.0, flags=LoadFlags.NO_HINTING)
      width += f.get_width_height()[0] / 64.0
  return width


def segment_labels(labels, width, gap):
  """Centres for labels [(centre, half width)] along [0, width]: each where asked, unless that would run past an end
    or into its neighbour (gap apart), then moved as little as that takes."""
  order = sorted(range(len(labels)), key=lambda i: labels[i][0])
  x = [
      min(max(labels[i][0], labels[i][1]), width - labels[i][1]) for i in order
  ]
  h = [labels[i][1] for i in order]
  for k in range(1, len(x)):  # pushed up, past the one below
    x[k] = max(x[k], x[k - 1] + h[k - 1] + h[k] + gap)
  if x:
    x[-1] = min(x[-1], width - h[-1])
  for k in range(len(x) - 2, -1,
                 -1):  # then down, below the one above (the upper end holds)
    x[k] = min(x[k], x[k + 1] - h[k + 1] - h[k] - gap)
  out = [0.0] * len(x)
  for k, i in enumerate(order):
    out[i] = x[k]
  return out


def wrap_words(words, room, width):
  """words joined by spaces into lines no wider than room by width (a line -> its width); a word wider than room
    alone on its line."""
  lines = []
  for word in words:
    if lines and width(lines[-1] + ' ' + word) <= room:
      lines[-1] += ' ' + word
    else:
      lines.append(word)
  return '\n'.join(lines)


def wrap_text(s, size, font, width_pt):
  """s broken into lines (at spaces) no wider than width_pt points at size pt in font (text_px's measure)."""
  return wrap_words(s.split(' '), width_pt, lambda t: text_px(t, size, font))


# a space outside $...$ math
MATH_SPACE = re.compile(r' (?=(?:[^$]*\$[^$]*\$)*[^$]*$)')


def fit_text(forms, room, size, family=None):
  """The first of forms no wider than room (pt) at size pt in family (None: rc's font.family) as matplotlib lays it
    out (mathtext too; unhinted, with 2 % to spare for the hinting at a figure's dpi), else the last broken at its
    spaces outside math into lines that wide (as the movie's canvas fits its texts, fitText, but wrapped where the
    canvas cuts: a figure keeps all it says)."""
  prop = font_manager.FontProperties(size=size, family=family)

  def width(s):
    return 1.02 * text_to_path.get_text_width_height_descent(
        s, prop, ismath=cbook.is_math_text(s))[0]

  for s in forms:
    if width(s) <= room:
      return s
  return wrap_words(MATH_SPACE.split(forms[-1]), room, width)


def subplots(**kw):
  """make_subplots, its subplot titles at SUBTITLE px."""
  fig = make_subplots(**kw)
  for a in fig.layout.annotations:
    a.font.size = SUBTITLE
  return fig


def legend_key(fig, name, line=None, marker=None, row=1, col=1, curve=None):
  """A legend entry that only says what a line or marker style means (no data). curve: the tag (curve_tag) of the
  curves drawn in that style, whose switches it follows (None: a reference line's, always there)."""
  fig.add_trace(go.Scatter(x=[None],
                           y=[None],
                           mode='lines' if marker is None else 'markers',
                           line=line,
                           marker=marker,
                           name=name,
                           legendgroup='key',
                           showlegend=True,
                           hoverinfo='skip',
                           meta=dict(curve=curve) if curve else None),
                row=row,
                col=col)


def _layout(fig, height, pal, t=60, b=50, l=60, r=20, gap=LEGEND_GAP, **kw):
  """The look, and the legend in rows above the plots, gap px above them (8 where there are no subplot titles)."""
  text, head = (css_font(f) for f in theme_fonts(pal.theme))
  fig.update_layout(template=pal.plotly_template,
                    paper_bgcolor=pal.surf,
                    plot_bgcolor=pal.surf,
                    height=height,
                    font=dict(family=text, size=12, color=pal.ink2),
                    margin=dict(l=l, r=r, t=t, b=b),
                    hoverlabel=dict(bgcolor=pal.grid,
                                    font_color=pal.ink,
                                    font_family=text),
                    legend=dict(orientation='h',
                                traceorder='normal',
                                yanchor='bottom',
                                y=1 + gap / (height - t - b),
                                xanchor='left',
                                x=0,
                                font=dict(size=11, color=pal.ink2)),
                    **kw)
  # no x zero line: at distance 0 it would hide the dashed separatrix
  fig.update_xaxes(gridcolor=pal.grid,
                   zeroline=False,
                   linecolor=pal.axis,
                   showspikes=True,
                   spikecolor=pal.muted,
                   spikethickness=1,
                   spikedash='solid',
                   spikemode='across')
  fig.update_yaxes(gridcolor=pal.grid,
                   zerolinecolor=pal.axis,
                   linecolor=pal.axis)
  for a in fig.layout.annotations:
    if a.font.color is None:
      a.font.color = pal.ink
    if a.xref == 'paper' and a.yref == 'paper':  # subplot and column titles (no other text sits on the paper)
      a.font.family = head
  # a curve with no point at all (the empty run's) keeps its legend entry: plotly lists only curves with a point
  for tr in fig.data:
    if tr.type == 'scatter' and tr.x is not None and not len(
        tr.x) and tr.showlegend is not False:
      tr.update(x=[None], y=[None])
  return fig


# ------------------------------------------------------------------------------------- the curves shown (11-17)
@dataclass(frozen=True)
class Curves:
  """Which curves the line charts draw, each a choice of the sidebar's curves dropdown (view keys of the same names): the
  electrons' and the ions' (a species by the sign of its charge, curve_tag), the simulated ones (the run's and the
  overlay's) and the experiment's (the measured and analysis profiles: Thomson, CHERS, TRANSP). The maps (the
  poloidal plane, the midplane over time, the diffusivity's) show one quantity each and keep it."""
  electrons: bool = True
  ions: bool = True
  simulation: bool = True
  experiment: bool = True


CURVE_SWITCHES = tuple(Curves.__dataclass_fields__)
CURVE_LABEL = 'curve|'  # the name of an annotation that labels curves: this, then their tag joined by '|'


def curve_tag(run, s=None, measured=False):
  """The switches (Curves' fields) a curve answers to, every one of which must be on for it to be drawn: experiment
  for a measured or analysis profile, else simulation; and its species' switch when it is one species' (s): electrons
  for a negative charge in the run's files, ions for a positive one. No species switch for a neutral species (charge
  0), a field (phi), a sum over the species (q_par, the energy) or a species whose charge is unknown (the empty
  run's): only the first switch hides those."""
  q = run.charge.get(s, np.nan) if s is not None else np.nan
  return ('experiment' if measured else 'simulation', ) + (
      ('electrons', ) if q < 0 else ('ions', ) if q > 0 else ())


def curve_label(tag):
  """The name of an annotation that labels curves of this tag: it goes with them (shown_curves)."""
  return CURVE_LABEL + '|'.join(tag)


def _tag(item):
  """A trace's tag (meta['curve']: curve_tag) or a label's (its name: curve_label); None: drawn whatever the
  switches (a legend key of a reference line, a chart of the shot such as its timeline)."""
  if isinstance(item, go.layout.Annotation):
    name = item.name or ''
    return tuple(name[len(CURVE_LABEL):].split('|')) if name.startswith(
        CURVE_LABEL) else None
  m = item.meta if isinstance(item.meta, dict) else {}
  return tuple(m['curve']) if m.get('curve') else None


def _drawn(tag, curves):
  return tag is None or all(getattr(curves, k) for k in tag)


def _off(tags, curves):
  """'<choice> and <choice> not chosen': the curves choices the tags name that are off ('' when none is)."""
  named = {k for t in tags if t for k in t}
  off = [k for k in CURVE_SWITCHES if k in named and not getattr(curves, k)]
  return ' and '.join(off) + ' not chosen' if off else ''


def hidden_note(fig, curves):
  """What hides a chart's curves: its choices that are off ('electrons and ions not chosen'; '' when none)."""
  return _off([_tag(tr) for tr in fig.data], curves)


def shown_curves(fig, curves):
  """The chart with the curves the switches show (a Curves): a trace tagged meta['curve'] (curve_tag) is drawn when
  every switch its tag names is on, as is a label named curve_label(tag); the rest always. A copy, fig itself when
  every curve is shown. A legend group whose entry goes has it on its first trace left (named as it was); a panel
  whose every curve goes says which switches emptied it, in its middle. A static chart left with one species draws it
  solid. None: no curve is left (only legend keys),
  the chart has nothing to draw (hidden_note says why)."""
  tags = [_tag(tr) for tr in fig.data]
  keep = [_drawn(t, curves) for t in tags]
  if all(keep):
    return fig
  curve = [tr.legendgroup != 'key'
           for tr in fig.data]  # a curve, not a legend key
  if not any(k and c for k, c in zip(keep, curve)):
    return None
  out = go.Figure(fig)
  data = list(out.data)
  for g in {tr.legendgroup for tr in data} - {None, '', 'key'}:
    group = [(tr, k) for tr, k in zip(data, keep) if tr.legendgroup == g]
    gone = next((tr for tr, k in group if not k and tr.showlegend is not False),
                None)
    left = [tr for tr, k in group if k]
    if gone is not None and left and all(tr.showlegend is False for tr in left):
      left[0].update(showlegend=True, name=gone.name)
  panels = {}  # (x, y) -> the tags of its curves kept, of those gone
  for tr, t, k, c in zip(data, tags, keep, curve):
    if c:
      panels.setdefault((tr.xaxis or 'x', tr.yaxis or 'y'),
                        ([], []))[0 if k else 1].append(t)
  out.data = [tr for tr, k in zip(data, keep) if k]
  if time_bar(out) is not None and len(drawn_species(out.data)) == 1:
    for tr in out.data:
      if _species(_tag(tr)):
        tr.line.dash = 'solid'
  out.layout.annotations = [
      a for a in out.layout.annotations if _drawn(_tag(a), curves)
  ]
  for (x, y), (kept, gone) in panels.items():
    if gone and not kept:
      out.add_annotation(text=_off(gone, curves),
                         x=0.5,
                         y=0.5,
                         xref=f'{x} domain',
                         yref=f'{y} domain',
                         showarrow=False)
  return out


SCREEN_WIDTH = 1000  # px: the width of a chart on the page its layout was made for (a laptop's, the sidebar open)
SLIDE_KEYS = ('line', 'marker', 'error_x', 'error_y', 'colorbar', 'textfont',
              'legendwidth')  # what a slide changes in a trace
LEGEND_SPACE = 1.0  # the gap after a slide legend's entry, in lines of text (plotly's own: 5 px)


def slide_lw(w):
  """A line's width on a slide (px at 96 per inch) from its width on the page: SLIDE_LW pt or more, keeping the
    wider ones wider."""
  least = SLIDE_LW * 96 / 72
  return max(least, least * ((2.0 if w is None else w) + 1) / 2)


def slide_figure(fig, size, pal):
  """A plotly chart laid out for a slide (SLIDE_SIZES[size], px at 96 per inch): as tall as its page height would be
    at SCREEN_WIDTH, within 3.2 in and the slide; every text at SLIDE_PT or more (titles a step up), every line at
    SLIDE_LW pt or more (slide_lw), markers scaled alike; the subplot grid laid out again around its text
    (_slide_grid); a label at a curve's end still ends inside its plot."""
  f = go.Figure(fig)
  lay = f.layout
  W = SLIDE_SIZES[size][0] * 96
  H = min(SLIDE_SIZES[size][1] * 96,
          max(3.2 * 96,
              W * (lay.height or 450) / SCREEN_WIDTH))
  F = SLIDE_PT * 96 / 72
  T = F * 1.07  # titles
  font = theme_fonts(pal.theme)[0]
  f.update_layout(width=W,
                  height=H,
                  autosize=False,
                  font_size=F,
                  legend_font_size=F)
  if lay.title.text:
    lay.title.font.size = T
  for tr in f.data:
    if listed(
        tr
    ):  # its text, 12 % to spare (_lines), then a gap of LEGEND_SPACE lines
      tr.legendwidth = round(1.12 *
                             text_px(re.sub(r'<[^>]+>', '', tr.name), F, font) +
                             LEGEND_SPACE * F)
    if 'line' in tr and tr.type in ('scatter', 'scattergl'):
      tr.line.width = slide_lw(tr.line.width)
    if 'marker' in tr and tr.type in ('scatter', 'scattergl'):
      if isinstance(tr.marker.size, (int, float)):
        tr.marker.size = tr.marker.size * 1.6
      if tr.marker.line.width:
        tr.marker.line.width = slide_lw(tr.marker.line.width)
      if tr.marker.showscale:
        tr.marker.colorbar.thickness *= F / 12
    for e in ('error_x', 'error_y'):
      if e in tr and tr[e].array is not None:
        tr[e].thickness, tr[e].width = slide_lw(
            tr[e].thickness), (tr[e].width or 3) * 1.6
    if 'colorbar' in tr:
      tr.colorbar.thickness = (tr.colorbar.thickness or 30) * F / 12
      tr.colorbar.title.font.size = F
  for sh in lay.shapes:
    if sh.line.width is not None or sh.type == 'line':
      sh.line.width = slide_lw(sh.line.width)
  for a in lay.annotations:
    a.font.size = T if a.xref == 'paper' and a.yref == 'paper' else F
    a.xshift, a.yshift = (a.xshift or 0) * F / 12, (a.yshift or 0) * F / 12
  _slide_grid(f, W, H, F, T, font)
  return f


def _axis_data(f, ax, name):
  """(lo, hi) an axis shows (log axes: in decades): its range, else what plotly ranges it on: its traces' points
    (error bars' ends too; a map's cells to their edges), the shapes and annotations placed in its coordinates (the
    sheath's Bohm line), zero where its rangemode holds it, padded 5 % as plotly pads lines (a map not)."""
  if ax.range is not None:
    return tuple(ax.range)
  key = 'y' if name.startswith('y') else 'x'
  ref = key + name[5:]
  vals, maps_only = [], True
  for tr in f.data:
    if (getattr(tr, f'{key}axis', None) or key) != ref or getattr(
        tr, key, None) is None:
      continue
    v = np.asarray(tr[key], dtype=float).ravel()
    if tr.type == 'heatmap' and len(
        v) > 1:  # (cell centres: plotly draws each cell half a step past)
      v = np.concatenate(
          [v, [v[0] - (v[1] - v[0]) / 2, v[-1] + (v[-1] - v[-2]) / 2]])
    else:
      maps_only = False
    err = tr[f'error_{key}'] if f'error_{key}' in tr else None
    if err is not None and err.visible is not False and err.array is not None:
      up = np.asarray(err.array, dtype=float).ravel()
      down = np.asarray(
          err.arrayminus,
          dtype=float).ravel() if err.arrayminus is not None else up
      vals += [v[:len(up)] + up, v[:len(down)] - down]
    vals.append(v)
  for sh in f.layout.shapes:
    if (sh[f'{key}ref'] or key) == ref:
      vals.append(np.array([sh[f'{key}0'], sh[f'{key}1']], dtype=float))
  for a in f.layout.annotations:
    if (a[f'{key}ref'] or key) == ref and a[key] is not None:
      vals.append(np.array([a[key]], dtype=float))
  v = np.concatenate(vals) if vals else np.array([0.0, 1.0])
  v = v[np.isfinite(v) & ((v > 0) if ax.type == 'log' else True)]
  if not len(v):
    v = np.array([1.0, 10.0]) if ax.type == 'log' else np.array([0.0, 1.0])
  zero = ax.rangemode == 'tozero' and ax.type != 'log'
  lo, hi = float(min(v.min(), 0.0) if zero else v.min()), float(
      max(v.max(), 0.0) if zero else v.max())
  if ax.type == 'log':
    lo, hi = np.log10(lo), np.log10(hi)
  pad = 0.0 if maps_only and vals else 0.05 * ((hi - lo) or 1.0)
  return (lo if zero and lo == 0 else lo -
          pad), (hi if zero and hi == 0 else hi + pad)


TICK_STEPS = (
    1, 2, 5
)  # the round steps of tick labels (times a power of ten), as plotly's own


def tick_sets(lo, hi, log=False):
  """The ticks an axis over [lo, hi] can label with two labels or more, sparsest first: (the nearest two's distance
    and the number of labels, in the axis's units: decades on a log axis; the plotly settings that draw them). Linear:
    every step of TICK_STEPS times a power of ten from the span down to a thousandth of it. Log: every d decades (d on
    the same ladder), then TICK_STEPS within each decade."""
  out = []
  if not hi > lo:
    return out
  e = int(np.floor(np.log10(hi - lo)))
  steps = sorted({m * 10.0**k
                  for k in range(e - 3, e + 1)
                  for m in TICK_STEPS},
                 reverse=True)
  if log:
    for d in (s for s in steps if s >= 1 and s == int(s)):
      ks = [
          k for k in range(int(np.ceil(lo)),
                           int(np.floor(hi)) + 1) if k % int(d) == 0
      ]
      if len(
          ks
      ) >= 2:  # (dtick in decades: plotly writes them as powers of ten, as the page does)
        out.append((d, len(ks), dict(dtick=int(d), tick0=0)))
    vs = sorted(k + np.log10(m) for k in range(int(np.floor(lo)),
                                               int(np.ceil(hi)) + 1)
                for m in TICK_STEPS if lo <= k + np.log10(m) <= hi)
    if len(vs) >= 2:
      out.append((float(np.min(np.diff(vs))), len(vs),
                  dict(tickvals=[10.0**v for v in vs])))
  else:
    for st in steps:
      # (a hair of tolerance: a tick at an end of the range, as plotly draws it)
      n = int(np.floor(hi / st + 1e-9) - np.ceil(lo / st - 1e-9)) + 1
      if n >= 2:
        out.append((st, n, dict(dtick=st, tick0=0)))
  return sorted(out, key=lambda t: (-t[0], t[1]))


def _tick_width(f, ax, name, F, font):
  """Roughly the widest tick label (px) an axis draws: its ends and middle on a nice step, as plotly writes them."""
  if ax.showticklabels is False:
    return 0.0
  lo, hi = _axis_data(f, ax, name)
  if ax.type == 'log':
    return text_px('10', F, font) + text_px(
        '−' + str(int(max(abs(lo), abs(hi)))), 0.7 * F, font) + 4
  vals = matplotlib.ticker.MaxNLocator(5).tick_values(min(lo, hi), max(lo, hi))
  w = 0.0
  for v in vals:
    if ax.exponentformat == 'power' and v and not 1e-3 <= abs(v) < 1e5:
      e = int(np.floor(np.log10(abs(v))))
      w = max(
          w,
          text_px(f'{v / 10 ** e:.2g}×10', F, font) +
          text_px(f'−{abs(e)}', 0.7 * F, font))
    else:
      w = max(w, text_px(f'{v:.4g}'.replace('-', '−'), F, font))
  return w + 4


def _lines(s, font, size, width):
  """s in lines of at most width px (plotly's <br>), a word too long for one kept whole. 12 % to spare: the
    browser draws TeX Gyre Adventor up to 10 % wider than its metrics here say."""
  width *= 0.88
  return wrap_text(re.sub(r'<br>', ' ', s), size * 72 / 96, font, width * 72 / 96).replace('\n', '<br>') \
      if s and text_px(s, size, font) > width else s


BAR_PAD = 10  # px: plotly's own pad on either side of a colour bar
STANDOFF = 0.3  # tick labels from their axis on a slide, in lines of text


def listed(tr):
  """Whether plotly lists a trace in the legend: a name, and showlegend (unset: lines and markers yes, maps no)."""
  shown = tr.showlegend if tr.showlegend is not None else tr.type not in (
      'heatmap', 'contour', 'surface')
  return bool(tr.name) and shown and tr.visible is not False


def _legend_height(f, F, font, width):
  """How tall (px) plotly draws a chart's horizontal legend across width px, as it packs the entries (each 1.3 lines
    of text + 3 px tall; 40 px of line sample and gaps, its text, 5 px wide). Grouped (its default once a trace has a
    legend group; a trace of none is a group of its own): each group a column of its entries, as wide as its widest,
    the groups side by side, a row ending where the next does not fit, rows tracegroupgap apart. Ungrouped: one row
    if all fit, else columns as wide as the widest entry. Text is counted 12 % wider (the browser draws wider: _lines).
    """
  lay = f.layout
  if lay.showlegend is False:
    return 0.0
  groups = {}  # legend group -> its entries' widths (px)
  for i, tr in enumerate(f.data):
    if listed(tr):
      w = (lay.legend.itemwidth or 30) + 15 + (tr.legendwidth or 1.12 * text_px(
          re.sub(r'<[^>]+>', '', tr.name), F, font))
      groups.setdefault(tr.legendgroup or i, []).append(w)
  if not groups:
    return 0.0
  # each group: its entries, as wide as its widest
  ws = [[max(g)] * len(g) for g in groups.values()]
  order = lay.legend.traceorder or ('grouped' if any(
      tr.legendgroup for tr in f.data) else 'normal')
  if 'grouped' not in order:
    flat = [w for g in groups.values() for w in g]
    ws = [[w]
          for w in (flat if sum(flat) <= width else [max(flat)] * len(flat))]
  rows, used = [0], 0.0
  for g in ws:
    if used and used + g[0] > width:
      rows.append(0)
      used = 0.0
    used += g[0]
    rows[-1] = max(rows[-1], len(g))
  gap = 10 if lay.legend.tracegroupgap is None else lay.legend.tracegroupgap
  return sum(rows) * (1.3 * F + 3) + (len(rows) - 1) * gap + 10


def _nl(s):
  return (s or '').count('<br>') + 1


SUP_RISE = 1.603 - 1.125  # how much taller than a number plotly draws a power of ten (Chrome's boxes of its tick
# labels at a slide's 21.3 px, Liberation Sans: '10⁻¹¹' 1.603, '5×10²⁷' 1.31, a number 1.125 of the font;
# research/tokamak/viewer_export_audit_20261208/scripts/measure_tick_labels.py)


def _tall(s):
  """A text's height in sizes of its font: 1.3 a line (a number's box and its leading), a superscript reaching
    SUP_RISE past it, a subscript 0.25."""
  return 1.3 * _nl(s) + SUP_RISE * ('<sup>' in (s or '')) + 0.25 * ('<sub>' in
                                                                    (s or ''))


def _label_height(ax, lo, hi, F):
  """The height (px) of an axis's tick labels at F px: a line, a superscript's more where plotly writes powers (a log
    axis's, or a value outside the range _tick_width writes plainly)."""
  sup = ax.exponentformat == 'power' and (
      ax.type == 'log' or not 1e-3 <= max(abs(lo), abs(hi)) < 1e5)
  return F * _tall('10<sup>1</sup>' if sup else '0')


def _slide_grid(f, W, H, F, T, font):
  """The subplot grid laid out again for slide-sized text. Every gap is sized from what sits in it: above a row, its
    subplot titles and the labels of y axes whose titles are longer than the row is tall (moved there, horizontal);
    below it, its x tick labels and title; left of a column, its y tick labels and title; and between neighbours, the
    half of a tick label that overhangs a plot's edge. The plots share what is left in their page proportions. An x
    title repeated down a column is kept on the bottom row, titles longer than their column wrap, tick counts follow
    the axis length (log axes: decades, or 1-2-5 over less than 1.5), the legend sits just above the plots, and labels
    at curves' ends are spaced by their height inside their plot. The plots are as tall as 0.6 of their width as far as
    the slide allows; a row is at least as tall as its y axes' two labels need (tick_sets' sparsest round ticks a
    label's height apart, and two labels' height) and as its end labels stacked: the figure grows past the slide's
    height rather than squeeze a row. Each y axis takes, over its whole range (_axis_data; set as its range), the
    densest round ticks a label's height apart, else the densest that do not overlap: two labels or more."""
  lay = f.layout
  xs = sorted(k for k in lay.to_plotly_json()
              if re.fullmatch(r'xaxis\d*', k)) or ['xaxis']
  pairs = [(x, 'yaxis' + (lay[x].anchor or 'y')[1:]) for x in xs]
  for x, y in pairs:  # a single plot's axes may carry no domain: the whole paper
    for n in (x, y):
      if lay[n].domain is None:
        lay[n].domain = [0, 1]
  rnd = lambda d: (round(d[0], 4), round(d[1], 4))  # noqa: E731
  rows = sorted({rnd(lay[y].domain) for _, y in pairs}, key=lambda d: -d[1])
  cols = sorted({rnd(lay[x].domain) for x, _ in pairs})
  rc = {
      x: (rows.index(rnd(lay[y].domain)), cols.index(rnd(lay[x].domain)))
      for x, y in pairs
  }
  titles = {
  }  # subplot and column titles: the paper annotations at a subplot's top centre
  for a in lay.annotations:
    if a.xref == 'paper' and a.yref == 'paper':
      r = min(range(len(rows)), key=lambda i: abs(rows[i][1] - a.y))
      c = min(range(len(cols)), key=lambda i: abs(0.5 * sum(cols[i]) - a.x))
      titles.setdefault((r, c), []).append(a)
  for c in range(
      len(cols)):  # an x title repeated down a column: the bottom row's only
    xa = sorted((rc[x][0], x) for x, _ in pairs if rc[x][1] == c)
    texts = {lay[x].title.text for _, x in xa}
    if len(xa) > 1 and len(texts) == 1 and None not in texts:
      for _, x in xa[:-1]:
        lay[x].title.text = None
  nl, tall = _nl, _tall
  xtick = {x: _tick_width(f, lay[x], x, F, font) for x, _ in pairs}
  # each y axis's whole range, its round ticks of two labels or more and its labels' height (px)
  yr = {y: tuple(sorted(_axis_data(f, lay[y], y))) for _, y in pairs}
  ticks = {y: tick_sets(*yr[y], lay[y].type == 'log') for _, y in pairs}
  lab_h = {y: _label_height(lay[y], *yr[y], F) for _, y in pairs}
  ylab = {}  # y titles moved above their plot: (row, col) -> annotation

  def bands():
    top, bottom, left, gapx = [], [], [], []
    for r in range(len(rows)):
      tls = [
          tall(a.text) for c in range(len(cols)) for a in titles.get((r, c), [])
      ]
      yl = [tall(a['text']) for (rr, c), a in ylab.items() if rr == r]
      top.append((T * max(tls) if tls else 0) + (F * max(yl) if yl else 0) +
                 0.7 * F)
      # x tick labels (set off their axis by STANDOFF) and title; at least the halves of two rows' end
      # tick labels that overhang the plots' edges
      bottom.append(
          max([(F * 1.5 + STANDOFF *
                F if lay[x].showticklabels is not False else 0.25 * F) +
               (F * tall(lay[x].title.text) if lay[x].title.text else 0)
               for x, _ in pairs if rc[x][0] == r] + [0]) + 0.3 * F)
    for c in range(len(cols)):
      left.append(
          max([
              _tick_width(f, lay[y], y, F, font) + STANDOFF * F +
              (F * tall(lay[y].title.text) if lay[y].title.text else 0)
              for x, y in pairs if rc[x][1] == c
          ] + [0]) + 0.6 * F)
      half = max([0.5 * xtick[x] for x, _ in pairs if rc[x][1] == c] + [0])
      gapx.append(half)
    gaps = [
        max(left[c + 1] + 0.6 * F, gapx[c] + gapx[c + 1] + 0.6 * F)
        for c in range(len(cols) - 1)
    ]
    return top, bottom, left, gaps

  def ends(
  ):  # labels at curves' ends (data x, left-anchored) in each plot (read again where used: adding an
    # annotation to the layout makes new objects of the others)
    out = {}
    for a in lay.annotations:
      if re.fullmatch(r'x\d*', a.xref or '') and a.xanchor == 'left':
        out.setdefault((a.xref, a.yref), []).append(a)
    return out

  # each row's least height: its y axes' two labels (two labels' height, and the sparsest round ticks a label's
  # height apart) and its end labels stacked
  need = [0.0] * len(rows)
  for x, y in pairs:
    lo, hi = yr[y]
    sparse = ticks[y][0][0] if ticks[y] else hi - lo
    need[rc[x][0]] = max(need[rc[x][0]], 2 * lab_h[y],
                         lab_h[y] * (hi - lo) / (sparse or 1.0))
  for (xr, _), ann in ends().items():
    i = rc['xaxis' + xr[1:]][0]
    need[i] = max(need[i], F * sum(tall(a.text) for a in ann))

  def place():
    nonlocal H, legend_h
    top, bottom, left, gaps = bands()
    r = max(0.6 * F, gapx_last(), bar_w)
    b, l = bottom[-1] + over() + bar_h, max(left[0], 0.5 * xtick_first())
    Wp = W - l - r
    legend_h = _legend_height(
        f, F, font, Wp)  # (a legend within x 0-1 wraps at the plots' width)
    t = head()
    # every plot as tall as 0.6 of its width, as far as the slide allows, and at least its least height (need: a
    # chart whose rows need more than the slide holds grows taller)
    fixed = t + b + sum(top) + sum(bottom[:-1])
    ws = [d[1] - d[0] for d in cols]
    tall = 0.6 * (Wp - sum(gaps)) * max(ws) / sum(ws)
    H = max(H, min(SLIDE_SIZES['full'][1] * 96, fixed + tall * len(rows)),
            fixed + sum(need))
    Hp = H - t - b
    hs = [d[1] - d[0] for d in rows]
    avail = Hp - sum(top) - sum(bottom[:-1])
    # the rows' page proportions; a row its share would leave short of its least height gets that, the others share
    # what is left, until none is short (avail holds every least height: H above)
    got = [None] * len(rows)
    while True:
      free = [i for i, g in enumerate(got) if g is None]
      left_h = avail - sum(g for g in got if g is not None)
      share = sum(hs[i] for i in free) or 1.0
      short = [i for i in free if left_h * hs[i] / share < need[i]]
      if not short:
        break
      for i in short:
        got[i] = need[i]
    for i in free:
      got[i] = left_h * hs[i] / share
    ydom, y = [], 1 - top[0] / Hp
    for i in range(len(hs)):
      h = got[i] / Hp
      ydom.append((max(y - h, 0.0), y))
      y = y - h - (bottom[i] + (top[i + 1] if i + 1 < len(rows) else 0)) / Hp
    availw = Wp - sum(gaps)
    xdom, x = [], 0.0
    for i, ww in enumerate(ws):
      w = max(availw * ww / sum(ws), F) / Wp
      xdom.append((x, min(x + w, 1.0)))
      x = x + w + (gaps[i] if i < len(gaps) else 0) / Wp
    return t, r, b, l, Hp, Wp, ydom, xdom

  # the colour bar of times: beside the plots (bar_w px on their right), or under its panel (bar_h px below the row's
  # tick labels and titles, which plotly draws at 1.2 times the text's size, with their standoff: over())
  bar, bar_w, bar_h = time_bar(f), 0.0, 0.0
  if bar is not None:
    cb, title = bar.marker.colorbar, 1.2 * F * 1.3
    if panel_bar(bar):
      bar_h = 2 * BAR_PAD + cb.thickness + 1.5 * F + title
    else:
      bar_w = 0.01 * W + 2 * BAR_PAD + cb.thickness + 0.5 * F + title + max(
          text_px(f'{v:.4g}', F, font)
          for v in matplotlib.ticker.MaxNLocator(5).tick_values(
              bar.marker.cmin, bar.marker.cmax))

  def over():
    return F * (0.3 + 0.2 * max(tall(lay[x].title.text)
                                for x, _ in pairs)) if bar_h else 0.0

  def gapx_last():
    return max([0.5 * xtick[x]
                for x, _ in pairs if rc[x][1] == len(cols) - 1] + [0])

  def xtick_first():
    return max([xtick[x] for x, _ in pairs if rc[x][1] == 0] + [0])

  # the top margin: the chart's own title (wrapped to the figure), then the legend's rows under it
  if lay.title.text:
    lay.title.text = _lines(lay.title.text, font, T, W - 0.8 * F)
  title_h = (T * tall(lay.title.text) + 0.45 * F) if lay.title.text else 0.0
  legend_h = 0.0  # (place: its rows across the plots' width)

  def head():
    return 0.3 * F + title_h + legend_h + (0.3 * F if legend_h else 0)

  t, r, b, l, Hp, Wp, ydom, xdom = place()
  # y titles longer than their row is tall go above their plots, horizontal, and then every y title does (one style
  # across the panels)
  above = any(lay[y].title.text and text_px(lay[y].title.text, F, font) > 0.95 *
              (ydom[rc[x][0]][1] - ydom[rc[x][0]][0]) * Hp for x, y in pairs)
  for x, y in pairs:  # titles and labels wrapped to their column
    ri, ci = rc[x]
    hpx, wpx = (ydom[ri][1] - ydom[ri][0]) * Hp, (xdom[ci][1] -
                                                  xdom[ci][0]) * Wp
    if lay[x].title.text:
      lay[x].title.text = _lines(lay[x].title.text, font, F, wpx)
    s = lay[y].title.text
    if s and above:
      lay[y].title.text = None
      ylab[(ri, ci)] = dict(text=_lines(s, font, F, wpx),
                            xref='paper',
                            yref='paper',
                            xanchor='left',
                            yanchor='bottom',
                            showarrow=False,
                            font=dict(size=F))
  for key, ann in titles.items():
    for a in ann:
      a.text = _lines(a.text, font, T, (xdom[key[1]][1] - xdom[key[1]][0]) * Wp)
  for a in lay.annotations:  # a note placed in a plot's own frame (the dt limits' 'not reproduced'): wrapped to it
    m = re.fullmatch(r'x(\d*) domain', a.xref or '')
    if m and a.text:
      a.text = _lines(a.text, font, F,
                      (xdom[rc['xaxis' + m.group(1)][1]][1] -
                       xdom[rc['xaxis' + m.group(1)][1]][0]) * Wp)
  t, r, b, l, Hp, Wp, ydom, xdom = place()
  f.update_layout(margin=dict(t=t, r=r, b=b, l=l), height=H)
  if bar_h:
    ci = rc['xaxis' + (bar.xaxis or 'x')[1:]][1]
    cb.update(bar_under(xdom[ci], -(b - bar_h) / Hp), thickness=cb.thickness)
  for x, y in pairs:
    ri, ci = rc[x]
    lay[x].domain, lay[y].domain = list(xdom[ci]), list(ydom[ri])
    lay[x].automargin = lay[y].automargin = True
    hpx, wpx = (ydom[ri][1] - ydom[ri][0]) * Hp, (xdom[ci][1] -
                                                  xdom[ci][0]) * Wp
    ya, (lo, hi) = lay[y], yr[y]
    if ticks[
        y]:  # the densest round ticks a label's height apart, else the densest that do not overlap
      px = hpx / (hi - lo)
      clear = [t for t in ticks[y] if t[0] * px >= lab_h[y]]
      roomy = [t for t in clear if t[0] * px >= 2 * lab_h[y]]
      _, count, how = (roomy or clear or ticks[y][:1])[-1]
      ya.update(
          how, nticks=count
      )  # (nticks: plotly's own choice where the page's zoom sets another range)
      if ya.range is None and ya.matches is None:
        ya.range = [
            lo, hi
        ]  # (plotly's autorange might differ a little from the range the ticks were chosen for)
    else:  # (no span: plotly's own, as many as fit a label's height apart)
      ya.nticks = max(2, int(hpx / (2 * lab_h[y])))
    for ax, n, room in ((lay[x], x, wpx / (xtick[x] + 1.5 * F)), ):
      if ax.type == 'log':  # every decade, or every few, as many as the length holds; over a short span 1-2-5
        lo, hi = sorted(_axis_data(f, ax, n))
        span = hi - lo
        vals = [
            m * 10.0**e for e in range(int(np.floor(lo)),
                                       int(np.ceil(hi)) + 1) for m in (1, 2, 5)
            if lo <= np.log10(m * 10.0**e) <= hi
        ]
        if span < 1.5 and 2 <= len(vals) <= max(room, 2):
          ax.tickvals = vals  # full-size labels (plotly's 'D2' draws the 2 and 5 small)
        else:
          ax.dtick = int(np.ceil(span / max(room - 1, 1)))
      else:
        ax.nticks = max(2, int(room))
    lay[x].title.standoff = lay[y].title.standoff = 0.3 * F
    # tick labels set off their axes: the lowest y label and the first x label clear each other at the corner
    lay[x].ticklabelstandoff = lay[y].ticklabelstandoff = round(STANDOFF * F)
  for (ri, ci), ann in titles.items(
  ):  # centred above the plot (and above a moved y label)
    lift = F * max([tall(ylab[k]['text']) for k in ylab if k[0] == ri] or [0])
    for a in ann:
      a.update(x=0.5 * sum(xdom[ci]), y=ydom[ri][1], yshift=lift + 0.3 * F)
  for (ri, ci), a in ylab.items():
    f.add_annotation(**a, x=xdom[ci][0], y=ydom[ri][1], yshift=0.3 * F)
  if lay.title.text:
    # (plotly sets a title of several lines half a line higher for each line past the first)
    lay.title.update(yref='container',
                     y=1 - (0.45 * F + 0.65 * T * 1.3 *
                            (nl(lay.title.text) - 1)) / H,
                     yanchor='top',
                     x=0.4 * F / W,
                     xref='container')
  if legend_h:
    lay.legend.update(orientation='h',
                      yref='container',
                      y=1 - (0.3 * F + title_h) / H,
                      yanchor='top',
                      xref='container',
                      x=0.4 * F / W,
                      xanchor='left')
  # labels at curves' ends (data x, left-anchored): spaced by their height, inside the plot's span; the x axis runs
  # on until the longest ends inside the plot
  for (xr, yref), ann in ends().items():
    xn, yn = 'xaxis' + xr[1:], 'yaxis' + yref[1:]
    ri, ci = rc[xn]
    lo, hi = _axis_data(f, lay[yn], yn)
    if lay[yn].range is None and lay[yn].type != 'log':
      lay[yn].range = [
          lo, hi
      ]  # plotly's autorange counts annotations: moving them would move the axis
    per = (hi - lo) / ((ydom[ri][1] - ydom[ri][0]) * Hp)  # axis units per px
    # (each inside the axis: plotly hides an annotation whose point is off it; the row is tall enough: need)
    for a, yy in zip(
        ann,
        segment_labels([(a.y - lo, 0.5 * F * tall(a.text) * per) for a in ann],
                       hi - lo, 0.0)):
      a.y = lo + yy
    ax = lay[xn]
    if ax.range is not None:
      x0, x1 = ax.range
      plot = 0.95 * (xdom[ci][1] - xdom[ci][0]) * Wp
      wide = max(text_px(str(a.text), F, font) + (a.xshift or 0)
                 for a in ann) + 6
      xa = max(a.x for a in ann)
      if wide < plot and (xa - x0) / (x1 - x0) * plot + wide > plot:
        ax.range = [x0, x0 + (xa - x0) * plot / (plot - wide)]


def subplot_refs(fig):
  """The x axis refs ('x', 'x2', ...) of a chart's subplots, row by row from the top, left to right."""
  lay = fig.layout
  xs = [k for k in lay.to_plotly_json() if re.fullmatch(r'xaxis\d*', k)
        ] or ['xaxis']

  def place(k):
    ydom = lay['yaxis' + (lay[k].anchor or 'y')[1:]].domain or (0, 1)
    return -ydom[1], (lay[k].domain or (0, 1))[0]

  return ['x' + k[5:] for k in sorted(xs, key=place)]


_TEMPLATES = {
}  # a chart's template (its JSON) -> the default template with it merged in


def _merged_template(t):
  """The default template with template t merged into it, as update_layout(template=t) on a new figure merges it:
    once per template (the merge takes ~0.2 s)."""
  key = json.dumps(t, sort_keys=True, default=str)
  if key not in _TEMPLATES:
    _TEMPLATES[key] = go.Figure().update_layout(
        template=t).layout.template.to_plotly_json()
  return _TEMPLATES[key]


def axis_titles(fig):
  """Each axis's title as the chart shows it (layout key -> its text, '' for none): its own; an x axis without one,
    that of the axis it matches (a column of shared x axes is titled at its foot); a y axis without one, that of the
    leftmost titled y axis of its row (a row of one quantity, as a profile's two midplanes, is titled at its left)."""
  lay = fig.layout.to_plotly_json()
  keys = [k for k in lay if re.fullmatch(r'[xy]axis\d*', k)]
  own = {k: (lay[k].get('title') or {}).get('text') or '' for k in keys}
  dom = lambda k: tuple(
      round(v, 4)
      for v in (lay.get(k) or {}).get('domain') or (0, 1))  # noqa: E731
  left = lambda y: dom('xaxis' +
                       ((lay[y].get('anchor') or 'x')[1:]))  # noqa: E731
  out = dict(own)
  for k in keys:
    if own[k]:
      continue
    if k[0] == 'x':
      out[k] = own.get('xaxis' + (lay[k].get('matches') or 'x')[1:],
                       '') if lay[k].get('matches') else ''
    else:
      row = sorted((left(y), own[y]) for y in keys
                   if y[0] == 'y' and own[y] and dom(y) == dom(k))
      out[k] = row[0][1] if row else ''
  return out


def panels_figure(fig, refs, ncols=None):
  """Some subplots of a chart (refs: their x axis refs, in subplot_refs order) as a chart of their own: their traces,
    the legend keys, their lines, end labels, axes and titles. A chart whose columns are titled (COLUMN_TITLE: the
    profiles' sides) keeps each panel in its column, under its title, the column's ticked panels packed from its top in
    its order, each with its own y title (ncols=1: one column, a column's panels together under its title; a column
    none is ticked in is left out); any other chart fills
    in refs' order a grid of its column count (fewer panels than columns: one row; ncols: that many columns). The
    columns are the chart's where all are filled, else even, with its gaps; the rows are as tall as the chart's, with
    its gaps, and the height follows them (the legend keeping its gap above). One panel keeps its title (its
    column's title, in a chart of titled columns), above it as on the page. A legend group's entry sits on a trace drawn as the page's entry is
    (the shown frame's line, not the first frame's), named as the page names it. Each axis is titled as the chart
    shows it (axis_titles), once where the chart titles it once: a column of the figure whose x axes the chart shares
    is titled, and has tick labels, at its lowest panel (the others share its range); a row's y title the chart gives
    its first panel stays there. Returns
    (figure, the traces' indices in the chart, its shapes' indices, its axes' layout keys -> the chart's). Built from
    the layout's JSON, taken once, and the panels' traces' (the figure's own JSON would hold the arrays as base64),
    with the chart's template merged into the default once per template (_merged_template: it was ~0.2 of the ~0.25 s
    a panel took)."""
  lay, data = fig.layout.to_plotly_json(), fig.data
  ys = {
      x: (lay.get('xaxis' + x[1:]) or {}).get('anchor') or 'y'
      for x in subplot_refs(fig)
  }  # each subplot's y axis
  name = lambda a, k: a + (str(k + 1) if k else '')  # noqa: E731
  new = {x: (name('x', k), name('y', k)) for k, x in enumerate(refs)}
  axis = {
      **{
          x: n[0]
          for x, n in new.items()
      },
      **{
          ys[x]: n[1]
          for x, n in new.items()
      }
  }  # an axis ref of the chart -> of the figure
  # the grid: the chart's columns and rows (paper fractions), its plot area's height (px)
  dom = lambda n: tuple(
      (lay.get(n) or {}).get('domain') or (0, 1))  # noqa: E731
  rnd = lambda d: (round(d[0], 4), round(d[1], 4))  # noqa: E731
  mean = lambda v: sum(v) / len(v) if v else 0.0  # noqa: E731
  cols = sorted({rnd(dom('xaxis' + x[1:])) for x in ys})
  rows = sorted({rnd(dom('yaxis' + y[1:]))
                 for y in ys.values()},
                key=lambda d: -d[1])
  at = {
      x: (rows.index(rnd(dom('yaxis' + ys[x][1:]))),
          cols.index(rnd(dom('xaxis' + x[1:]))))
      for x in refs
  }  # each panel's row and column in the chart
  heads = [
      a for a in lay.get('annotations', ()) if a.get('name') == COLUMN_TITLE
  ]
  packed = bool(heads) and ncols != 1
  if packed:  # titled columns: each column's ticked panels from its top, in its order (a row may mix quantities)
    used_c = sorted({at[x][1] for x in refs})
    cell = {
        x: (sorted(at[z][0] for z in refs
                   if at[z][1] == at[x][1]).index(at[x][0]),
            used_c.index(at[x][1]))
        for x in refs
    }
  elif heads:  # one column: each column's panels together, in its order
    order = sorted(refs, key=lambda x: (at[x][1], at[x][0]))
    cell = {x: (order.index(x), 0) for x in refs}
  else:  # in refs' order, row by row
    k = min(len(refs), ncols or len(cols))
    cell = {x: (n // k, n % k) for n, x in enumerate(refs)}
  c = 1 + max(j for _, j in cell.values())
  r = 1 + max(i for i, _ in cell.values())
  gap = mean([b[0] - a[1] for a, b in zip(cols, cols[1:])])
  w = (1 - (c - 1) * gap) / c
  xdom = cols if 1 < c == len(cols) else [(j * (w + gap), j * (w + gap) + w)
                                          for j in range(c)]
  margin, height = lay.get('margin') or {}, lay.get('height') or 450
  top, bottom = margin.get('t', 100), margin.get('b', 80)
  P = height - top - bottom
  rh = mean([d[1] - d[0] for d in rows]) * P
  vgap = mean([a[0] - b[1] for a, b in zip(rows, rows[1:])]) * P
  P2 = r * rh + (r - 1) * vgap
  ydom = [(max(0.0, 1 - (i * (rh + vgap) + rh) / P2), 1 - i * (rh + vgap) / P2)
          for i in range(r)]
  place = {x: (xdom[cell[x][1]], ydom[cell[x][0]]) for x in refs}
  idx = [
      i for i, tr in enumerate(data) if (tr.xaxis or 'x') in new or (
          tr.legendgroup == 'key' and not panel_bar(tr))
  ]
  alone = False  # a static chart's panels: the keys of the species they draw, one species alone solid
  if time_bar(fig) is not None:
    here = drawn_species(data[i] for i in idx)
    alone = len(here) == 1
    idx = [
        i for i in idx
        if data[i].legendgroup != 'key' or _species(_tag(data[i])) in {None}
        | here
    ]
  group = lambda t: t.legendgroup or t.name  # noqa: E731
  entry = {
  }  # the groups the page's legend names: the trace it shows each one's entry on
  for t in data:
    if listed(t):
      entry.setdefault(group(t), t)
  look = lambda t: tuple(t[k] if k in t else None
                         for k in ('type', 'mode', 'opacity')) + (  # noqa: E731
                             t.line.dash
                             if 'line' in t else None, t.marker.symbol
                             if 'marker' in t else None)
  traces = []
  for i in idx:
    x = data[i].xaxis or 'x'
    nx, ny = new.get(x, new[refs[0]])
    traces.append(dict(data[i].to_plotly_json(), xaxis=nx, yaxis=ny))
    if alone and _species(_tag(data[i])):
      traces[-1]['line'] = dict(traces[-1]['line'], dash='solid')
    if panel_bar(
        data[i]
    ):  # under its panel in a row of several, beside it in a column (nothing is on its right)
      mk = traces[-1]['marker']
      where = bar_under(place[x][0], -0.3) if c > 1 else bar_beside()
      traces[-1]['marker'] = dict(mk, colorbar=dict(mk['colorbar'], **where))
  for g, e in entry.items(
  ):  # each listed group once: on its first trace drawn as the page's entry, else its first
    if g == 'key':
      continue
    mine = [k for k, i in enumerate(idx) if group(data[i]) == g]
    if not mine:
      continue
    pick = next((k for k in mine if look(data[idx[k]]) == look(e)), mine[0])
    for k in mine:
      traces[k]['showlegend'] = k == pick
    traces[pick]['name'] = e.name
  for k, i in enumerate(
      idx):  # (a trace of no listed group: none on the page either)
    if data[i].legendgroup != 'key' and group(data[i]) not in entry:
      traces[k]['showlegend'] = False
  out = {
      k: v
      for k, v in lay.items()
      if not re.fullmatch(r'[xy]axis\d*|annotations|shapes|template', k)
  }
  strip = lambda d: {
      k: v
      for k, v in (d or {}).items()
      if k not in ('domain', 'anchor', 'matches', 'overlaying')
  }  # noqa
  for x, (nx, ny) in new.items():
    dx, dy = place[x]
    out['xaxis' + nx[1:]] = dict(strip(lay.get('xaxis' + x[1:])),
                                 domain=list(dx),
                                 anchor=ny)
    out['yaxis' + ny[1:]] = dict(strip(lay.get('yaxis' + ys[x][1:])),
                                 domain=list(dy),
                                 anchor=nx)
  shown = axis_titles(fig)
  titled = lambda a, t: dict(a, title=dict(a.get('title') or {}, text=t)
                             )  # noqa: E731
  share = lambda x: (lay.get('xaxis' + x[1:]) or {}).get('matches'
                                                         ) or x  # noqa: E731
  for x in refs:  # x: shared down a column of the figure, titled at its foot
    xk = 'xaxis' + new[x][0][1:]
    low = max(
        (z for z in refs if cell[z][1] == cell[x][1] and share(z) == share(x)),
        key=lambda z: cell[z][0])
    if x == low:
      out[xk] = titled(out[xk], shown['xaxis' + x[1:]])
      if out[xk].get('showticklabels') is False and x != share(
          x):  # hidden on the chart: shown at another's foot
        del out[xk]['showticklabels']
    else:
      out[xk] = dict(titled(out[xk], None),
                     matches=new[low][0],
                     showticklabels=False)
  for i in range(
      r
  ):  # y: a row's title where the chart gives one, else once, at the first panel; packed: every panel its own
    seen = set()
    for x in sorted((z for z in refs if cell[z][0] == i),
                    key=lambda z: cell[z][1]):
      yk, t = 'yaxis' + new[x][1][1:], shown['yaxis' + ys[x][1:]]
      own = ((lay.get('yaxis' + ys[x][1:]) or {}).get('title')
             or {}).get('text')
      if not own and t and (packed or t not in seen):
        out[yk] = titled(out[yk], t)
      seen.add(t)
  first = lambda r: r.split(' ')[0] if r else None  # noqa: E731
  ref = lambda r: axis[first(r)] + r[len(first(r)):] if first(
      r) in axis else None  # noqa: E731
  sidx, shapes = [], []
  for i, sh in enumerate(lay.get('shapes', ())):
    xr, yr = ref(sh.get('xref') or 'x'), ref(sh.get('yref') or 'y')
    if xr and yr:
      shapes.append(dict(sh, xref=xr, yref=yr))
      sidx.append(i)
  anns = []
  for a in lay.get('annotations', ()):
    xr, yr = ref(a.get('xref')), ref(a.get('yref'))
    if xr and yr:  # in a panel's coordinates (its data, or its domain: the note of a panel left with no curve)
      anns.append(dict(a, xref=xr, yref=yr))
      continue
    if a.get('xref') != 'paper' or a.get('yref') != 'paper':
      continue
    if a.get(
        'name'
    ) == COLUMN_TITLE:  # over its column's panels: at the top, or over the first of them in one column
      j = min(range(len(cols)),
              key=lambda j: abs(0.5 * sum(cols[j]) - a.get('x', 0)))
      mine = sorted((cell[x][0], x) for x in refs if at[x][1] == j)
      if not mine:
        continue
      (n0, n1), (_, m1) = place[mine[0][1]]
      anns.append(dict(a, x=0.5 * (n0 + n1), y=1.0 if c > 1 else m1))
      continue
    for x in refs:  # a panel's subplot title: at the top of its new place (one panel: the chart's title)
      (x0, x1), y1 = dom('xaxis' + x[1:]), dom('yaxis' + ys[x][1:])[1]
      if x0 - 1e-6 <= a.get('x', 0) <= x1 + 1e-6 and abs(a.get('y', 0) -
                                                         y1) < 0.02:
        (n0, n1), (_, m1) = place[x]
        anns.append(
            dict(a,
                 x=n0 + (a.get('x', 0) - x0) / ((x1 - x0) or 1) * (n1 - n0),
                 y=m1 + (a.get('y', 0) - y1) * P / P2))
        break
  out.update(shapes=shapes, annotations=anns, height=P2 + top + bottom)
  legend = out.get('legend') or {}
  if (legend.get('y') or 0) > 1:  # its gap above the plots kept in px
    out['legend'] = dict(legend, y=1 + (legend['y'] - 1) * P / P2)
  if 'template' in lay:
    out['template'] = _merged_template(lay['template'])
  axes = {
      **{
          'xaxis' + n[0][1:]: 'xaxis' + x[1:]
          for x, n in new.items()
      },
      **{
          'yaxis' + n[1][1:]: 'yaxis' + ys[x][1:]
          for x, n in new.items()
      }
  }
  return go.Figure(dict(data=traces, layout=out)), idx, sidx, axes


def panel_figure(fig, x):
  """One subplot of a chart (x: its x axis ref) as a chart of its own (panels_figure), as tall as the chart: the panel
    pointed at, downloaded for a half-width slide. Returns panels_figure's (figure, trace indices, shape indices,
    axes)."""
  pf, idx, sidx, axes = panels_figure(fig, [x])
  pf.update_layout(height=fig.layout.height, legend_y=fig.layout.legend.y)
  return pf, idx, sidx, axes


def _no_arrays(d):
  """A trace part's style: its scalars and nested styles, without the data arrays (they come from the page)."""
  if isinstance(d, dict):
    return {
        k: _no_arrays(v)
        for k, v in d.items() if not isinstance(v, (list, tuple))
    }
  return d


def slide_spec(fig, size, pal, name):
  """What the page needs to download a chart (size: one of EXPORT_NAMES). As shown ('page'): the PNG's dpi and file
    name; the page draws its own layout, at its width and zoom. For a slide: the slide layout (slide_figure), each
    trace's slide style (SLIDE_KEYS and its axes; no data: the page's current data is drawn), the traces and shapes it
    takes from the page (indices), the size in px at 96 per inch, the PNG's dpi, a file name. At half width a chart of
    several subplots gives one spec per subplot ('panels', keyed by x axis ref: the page downloads the one last
    pointed at); a whole chart of them goes full width."""
  if size == 'page':
    return dict(dpi=PAGE_DPI, file=f'{name}.png', label=EXPORT_NAMES[size])
  refs = subplot_refs(fig)
  if size == 'half' and len(refs) > 1:
    panels = {
        x:
        _size_spec(*panel_figure(fig, x), size, pal,
                   f'{name}_panel{k + 1}_slide_{size}.png')
        for k, x in enumerate(refs)
    }
    return dict(panels=panels,
                first=refs[0],
                dpi=SLIDE_DPI,
                label=EXPORT_NAMES[size] + ' (the panel pointed at)')
  return _size_spec(fig, list(range(len(fig.data))),
                    list(range(len(fig.layout.shapes))), _same_axes(fig), size,
                    pal, f'{name}_slide_{size}.png')


def _same_axes(fig):
  """A chart's axes' layout keys, each to itself (the axes of a download of the whole chart)."""
  return {
      k: k
      for k in fig.layout.to_plotly_json() if re.fullmatch(r'[xy]axis\d*', k)
  } or {
      'xaxis': 'xaxis',
      'yaxis': 'yaxis'
  }


def selection_spec(fig, refs, pal, name):
  """What the page needs to download some subplots of a chart (refs: their x axis refs, in subplot_refs order) as a
    chart of their own (panels_figure), for each of EXPORT_NAMES: as shown (the page's look; the page sets the width)
    and laid out for a slide, on the chart's columns; for a half-width slide in one column (two side by side there
    left each a sliver of the slide). The files are named for the panels' numbers (subplot_refs order, from 1)."""
  every = subplot_refs(fig)
  tag = '-'.join(str(every.index(x) + 1) for x in refs)
  return {
      size:
      _size_spec(
          *panels_figure(fig, refs, 1 if size == 'half' else None), size, pal,
          f'{name}_panels{tag}' + ('' if size == 'page' else f'_slide_{size}') +
          '.png')
      for size in EXPORT_NAMES
  }


def _size_spec(f, idx, sidx, axes, size, pal, file):
  """The download of a chart f (on the page: its traces idx, shapes sidx and axes, its axes' layout keys -> the
    page's, whose zoom it takes) for a size of EXPORT_NAMES: f as it is ('page') or laid out for a slide
    (slide_figure)."""
  if size == 'page':
    return dict(_spec(f, idx, sidx, axes, file, PAGE_DPI),
                label=EXPORT_NAMES[size])
  return dict(_spec(slide_figure(f, size, pal), idx, sidx, axes, file,
                    SLIDE_DPI),
              label=EXPORT_NAMES[size])


def _spec(sf, idx, sidx, axes, file, dpi):
  import json
  j = json.loads(sf.to_json())
  lay = j['layout']
  traces = [
      dict(
          {
              k: _no_arrays(t[k])
              for k in SLIDE_KEYS + ('showlegend', 'name') if k in t
          },
          xaxis=t.get('xaxis', 'x'),
          yaxis=t.get('yaxis', 'y')) for t in j['data']
  ]
  return dict(layout=lay,
              traces=traces,
              indices=idx,
              shapes=sidx,
              axes=axes,
              width=lay.get('width'),
              height=lay['height'],
              dpi=dpi,
              file=file)


def envelope(t, v, nmax=8000):
  """At most ~nmax points: the min and max of each bin, so dips and spikes survive."""
  if len(t) <= nmax:
    return t, v
  w = int(np.ceil(len(t) / (nmax // 2)))
  n = len(t) // w * w
  T, V = t[:n].reshape(-1, w), v[:n].reshape(-1, w)
  i0, i1 = V.argmin(1), V.argmax(1)
  r = np.arange(len(V))
  first, last = np.minimum(i0, i1), np.maximum(i0, i1)
  tt = np.column_stack([T[r, first], T[r, last]]).ravel()
  vv = np.column_stack([V[r, first], V[r, last]]).ravel()
  return np.append(tt, t[n:]), np.append(vv, v[n:])


def midplane_sides(run, blocks=None):
  """The midplanes a chart draws, outboard then inboard: those of the run's midplane stacks that hold a row of the
  chosen blocks (None: every stack; the empty run's hold no block and are drawn empty)."""
  return [
      s for s in ('outboard', 'inboard') if s in run.layout.stacks and (
          blocks is None or gv.stack_rows(run, s, blocks).any())
  ]


def side_coordinate(R, rsep, side, x_mode):
  """Distance from the separatrix (mm, positive into the SOL on either side) or R (m)."""
  if x_mode == 'R':
    return R, rsep, '$R$ at the midplane (m)'
  sign = 1.0 if side == 'outboard' else -1.0
  return sign * (R - rsep) * 1e3, 0.0, 'distance from the separatrix (mm)'


# plotly labels: HTML sub/superscripts and ASCII bars (the theme font, Arial, has no parallel sign U+2225)
PROFILE_ROWS = [('density', 'n', r'$n$ ($10^{19}\,\mathrm{m^{-3}}$)'),
                ('temperature', 'T', '$T$ (eV)'),
                ('parallel flow', 'upar', r'$u_\parallel$ (km/s)'),
                ('ion Mach number', 'mach',
                 r'$u_{\parallel,\mathrm{i}}/c_\mathrm{s}$'),
                ('potential', 'phi', r'$\phi$ (V)')]

# how each measured source is drawn (thomson.profiles): a diagnostic's channels as open markers with bars, this
# symbol; TRANSP's modelled zones as a wide pale line (None), dotted where TRANSP predicts the profile
MEASURED_MARKER = {
    'Thomson': 'circle-open',
    'CHERS': 'diamond-open',
    'TRANSP': None
}
MODEL_LINE = dict(width=5)
MODEL_OPACITY = 0.45


def measured_trace(p,
                   side,
                   rsep,
                   x_mode,
                   span,
                   scale,
                   pal,
                   legend=None,
                   curve=None):
  """A thomson.Profile in the profile figure's x coordinate (its distance from the separatrix put on the run's
    separatrix rsep, m) in its species' colour, its values times scale; None when none of it lies in the run's span
    (the run's x values: Thomson does not reach the inboard SOL, TRANSP stops at its boundary). Bars: the spread over
    the window's samples, or the error where a channel has one sample (none for TRANSP). legend: its legend entry's
    name (None: no entry). curve: its tag (curve_tag, measured)."""
  sign = 1.0 if side == 'outboard' else -1.0
  x, _, _ = side_coordinate(rsep + sign * p.d, rsep, side, x_mode)
  inside = (x >= np.min(span)) & (x <= np.max(span))
  if not inside.any():
    return None
  col = species_colour(pal, p.key.split('_', 1)[1])
  one = p.n == 1
  bar = np.where(one, p.err, p.v_sd) * scale
  xbar = np.where(one, 0.0, p.d_sd) * (1.0 if x_mode == 'R' else 1e3)
  spread = [
      f'± {b:.2g} ({"error, 1 sample" if n == 1 else f"spread over {n} samples"})'
      if np.isfinite(b) else '' for b, n in zip(bar, p.n)
  ]
  what = f'{p.label} {p.quantity}' + (', predicted by TRANSP\'s model'
                                      if p.predicted else '')
  common = dict(x=x[inside],
                y=p.v[inside] * scale,
                customdata=[[float(a), s]
                            for a, s, k in zip(p.R, spread, inside) if k],
                name=legend or tl.html(p.label),
                legendgroup=p.source.lower(),
                showlegend=legend is not None,
                meta=dict(pgkyl=pc.NONE[p.source.lower()], curve=curve),
                hovertemplate=f'{what}: %{{y:.4g}} %{{customdata[1]}}, at R '
                '%{customdata[0]:.3f} m<extra></extra>')
  symbol = MEASURED_MARKER[p.source]
  if symbol is None:
    return go.Scatter(mode='lines',
                      line=dict(MODEL_LINE,
                                color=col,
                                dash='dot' if p.predicted else 'solid'),
                      opacity=MODEL_OPACITY,
                      **common)
  return go.Scatter(mode='markers',
                    marker=dict(symbol=symbol,
                                size=7,
                                color=col,
                                line=dict(width=1.5)),
                    error_y=dict(type='data',
                                 array=bar[inside],
                                 color=col,
                                 thickness=1,
                                 width=3),
                    error_x=dict(type='data',
                                 array=xbar[inside],
                                 color=col,
                                 thickness=1,
                                 width=0),
                    **common)


def measured_note(run, fr, th, t0, t1):
  """The lines under the measured profiles: per source what is averaged and how it is placed (Thomson; CHERS, or why
    none; TRANSP: its run, why, what it predicts, that it stops at its boundary, or why none); how far EFIT01's
    separatrix moves over the window and where it sits against the run's own; the beam flattop and the scan's
    equilibrium time against the run's."""
  k = thomson.samples(th.t, t0, t1)
  lo, hi = thomson.band(th, t0, t1)
  span = f'{lo * 1e3:.1f} to {hi * 1e3:.1f} ms (the Thomson frames\' span)'
  out = [
      f'Thomson n_e and T_e (MPTS {th.branch}, per-channel fits where VALID): the mean of {len(k)} frame(s), '
      f'{t0 * 1e3:.1f} to {t1 * 1e3:.1f} ms. Each frame\'s channels are placed from the run\'s separatrix, moved by '
      f'how far EFIT01\'s separatrix moves between {run.eq_ms} ms and that frame.'
  ]
  key = f'n_{run.species[0]}'
  for side in [s for s in ('outboard', 'inboard') if s in run.layout.stacks]:
    shift = (th.separatrix(side, th.t[k]) -
             th.separatrix(side, run.eq_ms / 1e3)) * 1e3
    off = (th.separatrix(side, run.eq_ms / 1e3) -
           gv.midplane_profile(run, fr, side, key)[2]) * 1e3
    out.append(
        f'{side.capitalize()}: EFIT01\'s separatrix moves {shift.min():+.1f} to {shift.max():+.1f} mm (in R) '
        f'from {run.eq_ms} ms over the window; its own position there, {off:+.1f} mm from the run\'s, is not '
        'used.')
  ch = thomson.chers_in(th, lo, hi)
  n = 0 if ch is None else len(thomson.samples(ch.t, lo, hi))
  if ch is None:
    out.append(f'CHERS T_i: {th.chers_why}.')
  elif n == 0:
    out.append(
        f'CHERS T_i: no sample from {span} (its {len(ch.t)} samples run from {ch.t.min() * 1e3:.0f} to '
        f'{ch.t.max() * 1e3:.0f} ms).')
  else:
    out.append(
        f'CHERS T_i ({ch.name}, of the two analyses CT1 and CT2 the one with more valid points in the window, '
        f'{thomson.CHERS_TIE} on a tie; points where VALID and T_i > 0): the mean of {n} sample(s) from {span}, '
        'placed as Thomson\'s channels (each view\'s radius taken at the midplane). An impurity temperature, '
        'taken as the deuterium one.')
  tr = th.transp
  if th.transp_why is None:
    out.append(
        'TRANSP: this file has none (fetched before TRANSP was added, or the sim-init workflow\'s copy); '
        'Fetch from Flux adds it.')
  elif tr is None:
    out.append(f'TRANSP: none for this shot ({th.transp_why}).')
  else:
    n = len(thomson.samples(tr.t, lo, hi))
    pred = [
        f'{thomson.PREDICTS[f]} '
        f'{"throughout" if not np.isfinite(t) else f"from {t * 1e3:.0f} ms"}'
        for f, t in tr.predicts.items()
    ]
    out.append(
        f'TRANSP run {tr.run} ({th.transp_why}): T_i and the thermal deuterium density n_D, '
        + (f'the mean of {n} of its times from {span}'
           if n else f'none of its times from {span}') +
        ', each zone placed by its midplane distance from TRANSP\'s boundary (RMAJM), that boundary put on the '
        'run\'s separatrix. TRANSP models the plasma inside its boundary only: its profiles stop there, nothing in '
        'the SOL.' +
        (f' It predicts {", ".join(pred)} with a transport model (lpredict in its namelist; dotted where the '
         'window holds such times): there they are the model\'s, not fitted to measurements.'
         if pred else ''))
  if th.pnb is None:
    out.append(
        'This file has no beam power (the sim-init workflow\'s copy), so no flattop: the window offers every '
        'Thomson frame. Fetching the shot (fetch_flux.sh) adds it.')
  elif th.flat is None:
    out.append(
        'No beam flattop by the scan\'s rule: the window offers every Thomson frame.'
    )
  else:
    same = th.t_eq is not None and round(th.t_eq * 1e3) == run.eq_ms
    found = f'{th.t_eq * 1e3:.1f} ms' if th.t_eq is not None else 'none'
    out.append(
        f'Beam flattop (the elongation/triangularity scan\'s rule): {th.flat[0] * 1e3:.0f} to '
        f'{th.flat[1] * 1e3:.0f} ms; its smallest-|DRSEP| EFIT01 time, {found}, '
        + ('is the run\'s equilibrium time.'
           if same else f'is NOT the run\'s {run.eq_ms} ms.'))
  return ' '.join(out)


def thomson_timeline(th, t0, t1, eq_s, pal=LOOKS['dark']):
  """The shot around the averaging window: beam power with its flattop (when the file has it) and the Thomson line
    density per frame; the window shaded, the run's equilibrium time dashed."""
  rows = 2 if th.pnb is not None else 1
  fig = make_subplots(rows=rows,
                      cols=1,
                      shared_xaxes=True,
                      vertical_spacing=0.1)
  if th.pnb is not None:
    fig.add_trace(go.Scatter(x=th.pnb_t * 1e3,
                             y=th.pnb,
                             mode='lines',
                             line=dict(color=pal.ink2, width=1.2),
                             name='beam power',
                             showlegend=False,
                             hovertemplate='%{y:.3g} MW<extra></extra>',
                             meta=dict(pgkyl=pc.NONE['thomson'])),
                  row=1,
                  col=1)
    if th.flat is not None:
      fig.add_vrect(x0=th.flat[0] * 1e3,
                    x1=th.flat[1] * 1e3,
                    fillcolor=pal.grid,
                    opacity=0.6,
                    line_width=0,
                    row=1,
                    col=1)
      legend_key(fig,
                 'beam flattop',
                 marker=dict(symbol='square',
                             size=12,
                             color=pal.grid,
                             opacity=0.6))
    fig.update_yaxes(title_text=tl.html(r'$P_\mathrm{NBI}$ (MW)'), row=1, col=1)
  fig.add_trace(go.Scatter(
      x=th.t * 1e3,
      y=th.ld * 1e-19,
      mode='lines+markers',
      line=dict(color=pal.elc, width=1),
      marker=dict(color=pal.elc, size=5),
      name='Thomson line density',
      showlegend=False,
      meta=dict(pgkyl=pc.NONE['thomson']),
      hovertemplate='%{x:.1f} ms: %{y:.3g} × 10^19 m^-2<extra></extra>'),
                row=rows,
                col=1)
  fig.update_yaxes(title_text=tl.html(
      r'$\int n_\mathrm{e}\,\mathrm{d}l$ ($10^{19}\,\mathrm{m^{-2}}$)'),
                   row=rows,
                   col=1)
  lo, hi = thomson.band(th, t0, t1)  # half a frame past the window's end frames
  for r in range(1, rows + 1):
    fig.add_vrect(x0=lo * 1e3,
                  x1=hi * 1e3,
                  fillcolor=pal.elc,
                  opacity=0.18,
                  line_width=0,
                  row=r,
                  col=1)
    fig.add_vline(x=eq_s * 1e3,
                  line=dict(color=pal.muted, width=1, dash='dash'),
                  row=r,
                  col=1)
  fig.update_xaxes(title_text='time in the shot (ms)', row=rows, col=1)
  legend_key(fig,
             'averaging window',
             marker=dict(symbol='square', size=12, color=pal.elc, opacity=0.35))
  legend_key(fig,
             'the run\'s equilibrium time',
             line=dict(color=pal.muted, width=1, dash='dash'))
  return _layout(fig,
                 150 * rows + 110,
                 pal,
                 gap=8,
                 showlegend=True,
                 hovermode='x unified')


@dataclass
class Cmp:
  """A second run drawn over the first (the overlay): run, its summary, its label on the page; fr: its frame matched
    in time to the shown one (gkview.match_frames), None where it has none; fr0: its first frame; k: that frame's
    number (-1: none); dt: its time minus the shown time (s); hist: (dt history, integrated moments, field energy);
    idx: its matched frame (row) for each of the first run's frames, -1 where none."""
  run: object
  summ: object
  label: str
  fr: object = None
  fr0: object = None
  k: int = -1
  dt: float = float('nan')
  hist: tuple = None
  idx: object = None


CMP_LEGEND = 'long dashes'


def cmp_line(line):
  """The overlay's line: the first run's colour, long dashes (dash-dot where the first run's is dashed), thinner."""
  out = dict(line)
  dash = out.get('dash') or 'solid'
  out['dash'] = {
      'dash': 'longdashdot',
      'dashdot': 'longdashdot',
      'dot': 'dot'
  }.get(dash, 'longdash')
  out['width'] = max(1.1, float(out.get('width', 2)) - 0.5)
  return out


def in_span(t, t_ref, *ys):
  """(t, ys...) of an overlay time series cut to the first run's time span t_ref (2 % margin): the time axes stay
    the shown run's, and an overlay running on far past it widens no y axis."""
  t = np.asarray(t, float)
  lo, hi = float(np.min(t_ref)), float(np.max(t_ref))
  pad = 0.02 * (hi - lo)
  k = (t >= lo - pad) & (t <= hi + pad)
  return (t[k], ) + tuple(np.asarray(y)[k] for y in ys)


def cmp_note(cmp, tu_scale=None):
  """One line saying what the overlay is and which of its frames is shown."""
  if cmp is None:
    return ''
  if cmp.k < 0:
    return f'{CMP_LEGEND}: {cmp.label} (no frame of it near the shown time)'
  ts, tu = tu_scale or time_unit(cmp.summ['t'])
  return f'{CMP_LEGEND}: {cmp.label}, its frame {cmp.k} ({cmp.dt * ts:+.3g} {tu} from the shown time)'


def profiles_figure(run,
                    fr,
                    fr0,
                    frame_label,
                    x_mode='distance',
                    pal=LOOKS['dark'],
                    measured=None,
                    cmp=None,
                    blocks=None,
                    static=None,
                    ions_solid=False):
  """Outboard and inboard midplane profiles: rows = quantity, both species; solid = shown frame, dotted = first.
    measured = (thomson.Shot, t0, t1 in s): every measured profile over that window (thomson.profiles: Thomson n_e and
    T_e, CHERS T_i, TRANSP T_i and n_D) on its row and species, placed from the run's separatrix at its time.
    cmp: a Cmp, its profiles at its matched frame (long dashes, following the movie). blocks: only the rows of these
    blocks (None: all). static: a StaticFrames: its frames' profiles instead (the summary's), each coloured by its
    time, the species by dash (species_dash: ions_solid swaps them), a colour bar of the times; no first frame, no
    cmp."""
  qs = gv.quantities(run)
  rows = [
      r for r in PROFILE_ROWS
      if (r[1] in ('mach', 'phi') and r[1] in qs) or any(f'{r[1]}_{s}' in qs
                                                         for s in run.species)
  ]
  sides = midplane_sides(run, blocks)
  if not sides:
    raise ValueError(
        'none of the chosen blocks is on a midplane stack (the core and SOL blocks at Z = 0)'
    )
  seen = set()
  predicted = None  # the tag of a profile TRANSP predicts (dotted), when one is drawn
  fig = subplots(rows=len(rows),
                 cols=len(sides),
                 shared_xaxes='columns',
                 vertical_spacing=0.045,
                 horizontal_spacing=0.07,
                 column_titles=[f'{s} midplane' for s in sides])
  for a in fig.layout.annotations:  # each side's title heads its column (panels_figure keeps it over the column)
    a.name = COLUMN_TITLE
  qb = gv.quantities(cmp.run) if cmp is not None else {}
  k0 = next(iter(run.frames()), None)
  for c, side in enumerate(sides, 1):
    keep = np.nonzero(gv.stack_rows(run, side, blocks))[0]
    meas = None  # this side's measured profiles: placed from the run's separatrix, known once a row is drawn
    for r, (title, base, ylab) in enumerate(rows, 1):
      keys = [(base, None)] if base in ('mach',
                                        'phi') else [(f'{base}_{s}', s)
                                                     for s in run.species]
      for key, s in keys:
        _, _, unit, scale, _ = qs[key]
        R, v, rsep = gv.midplane_profile(run, fr, side, key)
        _, v0, _ = gv.midplane_profile(run, fr0, side, key)
        x, xsep, xlab = side_coordinate(R, rsep, side, x_mode)
        if base == 'mach':
          s = 'ion'  # an ion quantity: the ion colour, no legend entry of its own
        col = species_colour(pal, s) if s else pal.ink2
        name = gv.species_tag(s)[0] + 's' if s else 'potential'
        first = c == 1 and name not in seen
        seen.add(name)
        if static is not None:
          ts, tu = time_unit(np.array(static.t))
          for row, k_, t in zip(static.rows, static.frames, static.t):
            fig.add_trace(go.Scatter(
                x=x[keep],
                y=static.summ[f'mid|{side}|{key}'][row][keep] * scale,
                mode='lines',
                line=dict(color=time_colour(static, t),
                          width=1.5,
                          dash=species_dash(run, s, ions_solid)),
                name=name,
                legendgroup=name,
                showlegend=False,
                meta=dict(pgkyl=pc.midplane(run, side, key, k_, blocks),
                          curve=curve_tag(run, s)),
                hovertemplate=f'{name}, frame {k_} ({t * ts:.4g} {tu}): '
                f'%{{y:.4g}} {unit}<extra></extra>'),
                          row=r,
                          col=c)
          continue
        fig.add_trace(go.Scatter(
            x=x[keep],
            y=v0[keep] * scale,
            mode='lines',
            line=dict(color=col, width=1.5, dash='dot'),
            opacity=0.6,
            name=name,
            legendgroup=name,
            showlegend=False,
            meta=dict(pgkyl=pc.midplane(run, side, key, k0, blocks),
                      curve=curve_tag(run, s)),
            hovertemplate=
            f'{name}, first frame: %{{y:.4g}} {unit}<extra></extra>'),
                      row=r,
                      col=c)
        fig.add_trace(go.Scatter(
            x=x[keep],
            y=v[keep] * scale,
            mode='lines',
            line=dict(color=col, width=2),
            name=name,
            legendgroup=name,
            showlegend=first,
            meta=dict(live=f'mid|{side}|{key}',
                      scale=scale,
                      keep=None if len(keep) == len(x) else keep.tolist(),
                      pgkyl=pc.midplane(run, side, key, '{frame}', blocks),
                      curve=curve_tag(run, s)),
            hovertemplate=f'{name}: %{{y:.4g}} {unit}<extra></extra>'),
                      row=r,
                      col=c)
        if cmp is not None and side in cmp.run.layout.stacks and key in qb:
          Rb, vb, rsb = gv.midplane_profile(
              cmp.run, cmp.fr if cmp.fr is not None else cmp.fr0, side, key)
          xb, _, _ = side_coordinate(Rb, rsb, side, x_mode)
          yb = vb * qb[key][3] if cmp.fr is not None else np.full(
              len(vb), np.nan)
          fig.add_trace(go.Scatter(
              x=xb,
              y=yb,
              mode='lines',
              line=cmp_line(dict(color=col, width=2)),
              name=cmp.label,
              legendgroup='cmp',
              showlegend='cmp' not in seen,
              meta=dict(live=f'cmp|mid|{side}|{key}',
                        scale=qb[key][3],
                        pgkyl=pc.midplane(cmp.run, side, key, '{cmp_frame}'),
                        curve=curve_tag(cmp.run, s)),
              hovertemplate=
              f'{cmp.label}, {name}: %{{y:.4g}} {unit}<extra></extra>'),
                        row=r,
                        col=c)
          seen.add('cmp')
      if measured is not None:
        th, t0, t1 = measured
        if meas is None:
          meas = thomson.profiles(th, side, t0, t1, run.eq_ms / 1e3, rsep)
        for p in [p for p in meas if p.key in dict(keys)]:
          tag = curve_tag(run, dict(keys)[p.key], measured=True)
          tr = measured_trace(
              p,
              side,
              rsep,
              x_mode,
              x,
              scale,
              pal,
              None if p.source in seen else
              tl.html(f'{p.label}, {t0 * 1e3:.0f}–{t1 * 1e3:.0f} ms'),
              curve=tag)
          if tr is not None:
            seen.add(p.source)
            if p.predicted:
              predicted = tag
            fig.add_trace(tr, row=r, col=c)
      if np.isfinite(xsep):  # R of the empty run's separatrix: none
        fig.add_vline(x=xsep,
                      line=dict(color=pal.muted, width=1, dash='dash'),
                      row=r,
                      col=c)
      fig.update_yaxes(title_text=tl.html(ylab) if c == 1 else None,
                       row=r,
                       col=c)
    fig.update_xaxes(title_text=tl.html(xlab), row=len(rows), col=c)
  if static is None:
    # solid: the shown frame (the species' own entries); the overlay has its entry (long dashes)
    legend_key(fig,
               'first frame',
               line=dict(color=pal.ink2, width=1.5, dash='dot'),
               curve=curve_tag(run))
  else:  # the species by dash, the time by colour (its bar)
    for s in run.species:
      legend_key(fig,
                 gv.species_tag(s)[0] + 's',
                 line=dict(color=pal.ink2,
                           width=2,
                           dash=species_dash(run, s, ions_solid)),
                 curve=curve_tag(run, s))
    if static.rows:
      time_colourbar(fig, static)
  legend_key(fig,
             'separatrix',
             line=dict(color=pal.muted, width=1, dash='dash'))
  if predicted is not None:
    legend_key(fig,
               'TRANSP, predicted by its model',
               line=dict(MODEL_LINE, color=pal.ink2, dash='dot'),
               curve=predicted)
  if static is not None:  # one curve a frame: the hover names the one under the pointer
    return _layout(fig, 190 * len(rows) + 120, pal, r=90, hovermode='closest')
  return _layout(fig, 190 * len(rows) + 120, pal, hovermode='x unified')


def history_figure(run,
                   summ,
                   qty,
                   mode,
                   t_now,
                   x_mode='distance',
                   pal=LOOKS['dark']):
  """The quantity at the outboard and inboard midplane over (radius, time); the shown frame's time marked."""
  label, sym, unit, scale, kind = gv.quantities(run)[qty]
  ts, tu = time_unit(summ['t'])
  sides = [
      s for s in ('outboard', 'inboard')
      if s in run.layout.stacks and f'mid|{s}|{qty}' in summ
  ]
  fig = subplots(rows=1,
                 cols=len(sides),
                 horizontal_spacing=0.08,
                 subplot_titles=[f'{s} midplane' for s in sides])
  for c, side in enumerate(sides, 1):
    Z = summ[f'mid|{side}|{qty}']
    R, rsep = gv.midplane_radii(run, side)
    x, xsep, xlab = side_coordinate(R, rsep, side, x_mode)
    with np.errstate(divide='ignore', invalid='ignore'):
      if mode == 'value':
        z, zl = Z * scale, tl.html(tl.unit(f'${sym}$', unit))
        cs = 'Inferno' if kind == 'pos' else _scale(pal.div)
      else:
        ref = np.vstack([
            Z[:1], Z[:-1]
        ]) if mode == 'step' else Z[:1]  # the previous frame, or the first
        lab = 'change since the previous frame' if mode == 'step' else 'change'
        if kind == 'pos':
          z, cs, zl = (Z / ref - 1) * 100, _scale(
              pal.div), tl.html(f'${sym}$ {lab} (%)')
        else:
          z, cs, zl = (Z - ref) * scale, _scale(pal.div), tl.html(
              tl.unit(f'${sym}$ {lab}', unit))
    o = np.argsort(x)
    fin = z[np.isfinite(z)]
    lim = np.percentile(np.abs(fin), 99) if len(fin) else 1.0
    rng = dict(zmin=0, zmax=np.percentile(fin, 99) if len(fin) else 1.0) if (
        mode == 'value' and kind == 'pos') else dict(zmin=-lim, zmax=lim)
    cmd = pc.midplane(run, side, qty, history=True)
    if mode != 'value':
      cmd = '# the chart shows the change; this, the values\n' + cmd
    fig.add_trace(go.Heatmap(
        x=x[o],
        y=summ['t'] * ts,
        z=z[:, o],
        colorscale=cs,
        **rng,
        meta=dict(pgkyl=cmd),
        colorbar=dict(title=dict(text=zl, side='right'), len=0.9),
        showscale=(c == len(sides)),
        hovertemplate=
        f'%{{x:.4g}}, t = %{{y:.4g}} {tu}: %{{z:.4g}}<extra></extra>'),
                  row=1,
                  col=c)
    # no time cursor without a frame shown (the empty run)
    if np.isfinite(t_now):
      fig.add_hline(y=t_now * ts,
                    line=dict(color=pal.ink, width=1),
                    row=1,
                    col=c,
                    name='cursor-y')
    if np.isfinite(xsep):
      fig.add_vline(x=xsep,
                    line=dict(color=pal.ink2, width=1, dash='dash'),
                    row=1,
                    col=c)
    fig.update_xaxes(title_text=tl.html(xlab), row=1, col=c)
  fig.update_yaxes(title_text=tl.html(f'$t$ ({tu})'), row=1, col=1)
  fig = _layout(fig, 380, pal, t=80)
  fig.update_layout(meta=dict(tscale=ts))
  fig.update_layout(title=dict(
      text=f'{label} at the midplane over time (line: shown frame)',
      font=dict(
          color=pal.ink, size=14, family=css_font(theme_fonts(pal.theme)[1])),
      x=0,
      xref='paper',
      xanchor='left'))
  return fig


def _cursor(fig, t_now, ts, rows_cols, pal):
  """The shown frame's time on these subplots: shapes named 'cursor-x', moved by a LivePlot as the movie plays
    (layout.meta.tscale: the figure's time unit)."""
  fig.update_layout(meta=dict(fig.layout.meta or {}, tscale=ts))
  if not np.isfinite(t_now):  # no frame shown (the empty run)
    return
  for r, c in rows_cols:
    fig.add_vline(x=t_now * ts,
                  line=dict(color=pal.ink, width=1),
                  row=r,
                  col=c,
                  name='cursor-x')


def shown_targets(run, blocks=None):
  """The targets whose leg (the SOL block holding the plate) is among the chosen blocks (None: all)."""
  return [tg for tg in run.layout.targets if blocks is None or tg.leg in blocks]


def targets_figure(run,
                   fr,
                   summ,
                   t_now,
                   pal=LOOKS['dark'],
                   cmp=None,
                   blocks=None,
                   static=None):
  """q_par at each target against the midplane distance of its flux surface (shown frame, lambda_q as vertical
    lines); lambda_q and the peak q_par over time. cmp: a Cmp, its targets of the same name in long dashes. blocks:
    the targets whose leg is chosen. static: a StaticFrames: the first panel draws its frames' q_par instead (the
    summary's), each coloured by its time, a target by its dash in every panel (TARGET_DASH), a colour bar of the
    times; no lambda_q lines, no cmp."""
  ts, tu = time_unit(summ['t'])
  tgs = shown_targets(run, blocks)
  if not tgs and run.nb:  # the empty run: the panels, empty
    raise ValueError(
        'no target among the chosen blocks (a target belongs to the SOL block holding its plate)'
        if run.layout.targets else
        'this run has no target plate (no physical theta face off Z = 0)')
  fig = subplots(
      rows=1,
      cols=3,
      horizontal_spacing=0.07,
      column_widths=[0.38, 0.31, 0.31],
      subplot_titles=[
          'heat flux at the targets (' +
          ('every movie frame' if static is not None else 'shown frame') + ')',
          tl.html(r'heat-flux width $\lambda_\mathrm{q}$'), 'peak heat flux'
      ])
  flow = summ[
      't'] > 0  # t = 0 has no flow yet (q_par = 0): left out of the time traces, as on the posters
  t = summ['t'][flow] * ts
  fl_frames = [int(f) for f in np.asarray(summ['frames'])[flow]
               ]  # a click on a time trace: that frame's plate
  cmp_tg = {
      tg.name: tg
      for tg in cmp.run.layout.targets
  } if cmp is not None else {}
  shown_cmp = False
  for tg in tgs:
    st = target_style(pal, tg)
    if static is not None:
      st['dash'] = TARGET_DASH.get((tg.updown, tg.side), st['dash'])
    line = dict(color=st['color'], width=2, dash=st['dash'])
    q, x, lam = gv.target_heat_flux(run, fr, tg)
    mk = dict(size=8,
              symbol=st['symbol'],
              line=dict(color=pal.surf, width=1.5),
              maxdisplayed=12)
    if static is not None:
      ts_, tu_ = time_unit(np.array(static.t))
      for row, k_, t_ in zip(static.rows, static.frames, static.t):
        fig.add_trace(go.Scatter(
            x=x,
            y=static.summ[f'q|{tg.name}'][row] / 1e6,
            mode='lines',
            line=dict(color=time_colour(static, t_), width=1.5,
                      dash=st['dash']),
            name=tg.name,
            legendgroup=tg.name,
            showlegend=False,
            meta=dict(pgkyl=pc.plate(run, tg, k_), curve=curve_tag(run)),
            hovertemplate=f'{tg.name}, frame {k_} ({t_ * ts_:.4g} {tu_}): '
            f'%{{y:.4g}} MW/m² at %{{x:.3g}} mm<extra></extra>'),
                      row=1,
                      col=1)
      legend_key(fig, tg.name, line=line, marker=mk, curve=curve_tag(run))
    else:
      fig.add_trace(go.Scatter(
          x=x,
          y=q / 1e6,
          mode='lines+markers',
          marker=mk,
          line=line,
          name=tg.name,
          legendgroup=tg.name,
          meta=dict(live=f'q|{tg.name}',
                    scale=1e-6,
                    pgkyl=pc.plate(run, tg, '{frame}'),
                    curve=curve_tag(run)),
          hovertemplate=
          f'{tg.name}: %{{y:.4g}} MW/m² at %{{x:.3g}} mm<extra></extra>'),
                    row=1,
                    col=1)
    # always drawn, transparent where lambda_q is undefined (a LivePlot moves it and shows it per frame); parked
    # on the curve's middle then, so it widens no axis. Not on a static chart: one frame's
    if static is None:
      fig.add_vline(x=lam if np.isfinite(lam) else float(x[len(x) // 2]),
                    row=1,
                    col=1,
                    name=f'lam|{tg.name}',
                    line=dict(color=st['color'], width=1.4,
                              dash=st['lam_dash']),
                    opacity=1.0 if np.isfinite(lam) else 0.0)
    for c, y, fmt in ((2, summ[f'lam|{tg.name}'][flow], '%{y:.3f} mm'),
                      (3, np.nanmax(summ[f'q|{tg.name}'][flow], axis=1) / 1e6,
                       '%{y:.4g} MW/m²')):
      why = pc.NONE[
          'lambda'] if c == 2 else 'the largest |q_par| of this, at the clicked frame'
      fig.add_trace(go.Scatter(
          x=t,
          y=y,
          mode='lines+markers',
          marker=mk,
          line=line,
          name=tg.name,
          legendgroup=tg.name,
          showlegend=False,
          meta=dict(pgkyl=f'# {why}\n' + pc.plate(run, tg, '{point_frame}'),
                    pgkyl_frames=fl_frames,
                    curve=curve_tag(run)),
          hovertemplate=f'{tg.name}: {fmt}<extra></extra>'),
                    row=1,
                    col=c)
    tb = cmp_tg.get(tg.name)
    if tb is None or static is not None:
      continue
    lb = cmp_line(line)
    qb, xb, lamb = gv.target_heat_flux(
        cmp.run, cmp.fr if cmp.fr is not None else cmp.fr0, tb)
    yb = qb / 1e6 if cmp.fr is not None else np.full(len(qb), np.nan)
    fig.add_trace(go.Scatter(
        x=xb,
        y=yb,
        mode='lines',
        line=lb,
        name=cmp.label,
        legendgroup='cmp',
        showlegend=not shown_cmp,
        meta=dict(live=f'cmp|q|{tg.name}',
                  scale=1e-6,
                  pgkyl=pc.plate(cmp.run, tb, '{cmp_frame}'),
                  curve=curve_tag(cmp.run)),
        hovertemplate=
        f'{cmp.label}, {tg.name}: %{{y:.4g}} MW/m² at %{{x:.3g}} mm<extra></extra>'
    ),
                  row=1,
                  col=1)
    shown_cmp = True
    ok = cmp.fr is not None and np.isfinite(lamb)
    fig.add_vline(x=lamb if ok else float(xb[len(xb) // 2]),
                  row=1,
                  col=1,
                  name=f'cmp|lam|{tg.name}',
                  line=dict(color=st['color'], width=1.0, dash='longdashdot'),
                  opacity=0.8 if ok else 0.0)
    fb = cmp.summ['t'] > 0
    for c, y, fmt in ((2, cmp.summ[f'lam|{tg.name}'][fb], '%{y:.3f} mm'),
                      (3, np.nanmax(cmp.summ[f'q|{tg.name}'][fb], axis=1) / 1e6,
                       '%{y:.4g} MW/m²')):
      tt, y, kf = in_span(cmp.summ['t'][fb], summ['t'], y,
                          np.asarray(cmp.summ['frames'])[fb])
      fig.add_trace(go.Scatter(
          x=tt * ts,
          y=y,
          mode='lines',
          line=lb,
          name=cmp.label,
          legendgroup='cmp',
          showlegend=False,
          meta=dict(pgkyl=pc.plate(cmp.run, tb, '{point_frame}'),
                    pgkyl_frames=[int(f) for f in kf],
                    curve=curve_tag(cmp.run)),
          hovertemplate=f'{cmp.label}, {tg.name}: {fmt}<extra></extra>'),
                    row=1,
                    col=c)
  outb = run.layout.stacks.get('outboard')
  if outb is not None and outb.sol is not None:
    sol = gv.mid_edges(run.nodes[outb.sol], outb.j)[outb.sep_row:]
    cell = np.abs(np.diff(sol)).max() * 1e3
    if len(sol) - 1 <= 8:  # a coarse outboard SOL: is lambda_q resolved at all?
      fig.add_hline(y=cell,
                    line=dict(color=pal.muted, width=1, dash='dot'),
                    row=1,
                    col=2,
                    annotation_text='one outboard SOL cell',
                    annotation_font_color=pal.ink2,
                    annotation_position='bottom right')
  _cursor(fig, t_now, ts, [(1, 2), (1, 3)], pal)
  # where a leg's SOL never reaches Z = 0 its surfaces sit along the plate (targets_along: said under the chart)
  fig.update_xaxes(
      title_text='midplane distance from the separatrix (mm)' if
      not targets_along(run, blocks) else 'distance from the separatrix (mm)',
      row=1,
      col=1)
  fig.update_xaxes(title_text=tl.html(f'$t$ ({tu})'), row=1, col=2)
  fig.update_xaxes(title_text=tl.html(f'$t$ ({tu})'), row=1, col=3)
  fig.update_yaxes(title_text=tl.html(
      r'$|q_\parallel|$ at the plate ($\mathrm{MW\,m^{-2}}$)'),
                   rangemode='tozero',
                   row=1,
                   col=1)
  fig.update_yaxes(title_text=tl.html(r'$\lambda_\mathrm{q}$ (mm)'),
                   rangemode='tozero',
                   row=1,
                   col=2)
  fig.update_yaxes(
      title_text=tl.html(r'max $|q_\parallel|$ ($\mathrm{MW\,m^{-2}}$)'),
      type='log',
      exponentformat='power',
      dtick='D2',
      row=1,
      col=3)
  if static is not None:  # each target's entry: its hue (side) and dash; the first panel's colour: time
    if static.rows:
      time_colourbar(fig, static, under=fig.layout.xaxis.domain)
    return _layout(fig, 520, pal, b=150, hovermode='closest')
  # each target's entry shows its hue (side) and dash (upper / lower); the overlay has its own entry
  legend_key(fig,
             tl.html(r'$\lambda_\mathrm{q}$ (vertical lines)'),
             line=dict(color=pal.ink2, width=1.4, dash='dot'),
             curve=curve_tag(run))
  return _layout(fig, 450, pal, hovermode='x unified')


def targets_along(run, blocks=None):
  """Whether a shown target's leg never reaches Z = 0 (its surfaces then sit at their distance along the plate)."""
  return any(tg.mid is None for tg in shown_targets(run, blocks))


def timetraces_figure(run,
                      summ,
                      dt,
                      integ,
                      fenergy,
                      t_now,
                      pal=LOOKS['dark'],
                      cmp=None,
                      blocks=None):
  """Time step; cells with n <= 0; particle content; field energy; volume-mean change by region. cmp: a Cmp (with
    its hist), the same traces in long dashes. blocks: a choice of blocks, its volume mean added to the region rows."""
  ts, tu = time_unit(summ['t'])
  fig = subplots(rows=3,
                 cols=2,
                 vertical_spacing=0.11,
                 horizontal_spacing=0.11,
                 subplot_titles=[
                     'time step', 'cells with n ≤ 0',
                     'particles (relative to the first sample)',
                     'field energy (sum over blocks)',
                     'density change by region (volume mean)',
                     'temperature change by region (particle mean)'
                 ])
  td, vd = envelope(*dt)
  fig.add_trace(go.Scatter(x=td * ts,
                           y=vd,
                           mode='lines',
                           line=dict(color=pal.ink2, width=1.5),
                           name='time step',
                           showlegend=False,
                           hovertemplate='dt = %{y:.4g} s<extra></extra>',
                           meta=dict(pgkyl=pc.dt(run), curve=curve_tag(run))),
                row=1,
                col=1)
  fig.update_yaxes(type='log',
                   exponentformat='power',
                   title_text=tl.html(r'$\Delta t$ (s)'),
                   row=1,
                   col=1)
  t = summ['t'] * ts
  for s in run.species:
    name = gv.species_tag(s)[0] + 's'
    col = species_colour(pal, s)
    fig.add_trace(go.Scatter(
        x=t,
        y=summ[f'neg|{s}'],
        mode='lines',
        line=dict(color=col, width=2),
        name=name,
        legendgroup=s,
        hovertemplate=f'{name}: %{{y:.0f}} cells<extra></extra>',
        meta=dict(pgkyl=pc.NONE['neg'], curve=curve_tag(run, s))),
                  row=1,
                  col=2)
    if s in integ:
      ti, d = integ[s]
      x, y = envelope(ti, d[:, 0] / d[0, 0])
      fig.add_trace(go.Scatter(
          x=x * ts,
          y=y,
          mode='lines',
          line=dict(color=col, width=2),
          name=name,
          legendgroup=s,
          showlegend=False,
          meta=dict(pgkyl=pc.particles(run, s), curve=curve_tag(run, s)),
          hovertemplate=f'{name}: %{{y:.4f}}<extra></extra>'),
                    row=2,
                    col=1)
  if fenergy is not None:
    x, y = envelope(*fenergy)
    fig.add_trace(go.Scatter(x=x * ts,
                             y=y,
                             mode='lines',
                             line=dict(color=pal.ink2, width=1.5),
                             name='field energy',
                             showlegend=False,
                             hovertemplate='%{y:.4g}<extra></extra>',
                             meta=dict(pgkyl=pc.field_energy(run),
                                       curve=curve_tag(run))),
                  row=2,
                  col=2)
    top = np.nanmax(y)
    if top > 0:  # it grows from ~0: show eight decades below its largest value
      fig.update_yaxes(range=[np.log10(top) - 8,
                              np.log10(top) + 0.5],
                       row=2,
                       col=2)
  fig.update_yaxes(type='log',
                   exponentformat='power',
                   title_text='field energy',
                   row=2,
                   col=2)
  if cmp is not None and cmp.hist is not None:  # the comparison's traces, its own times
    dt_b, integ_b, fen_b = cmp.hist
    T = summ['t']
    kw = dict(name=cmp.label, legendgroup='cmp', showlegend=False)
    x, y = envelope(*in_span(dt_b[0], T, dt_b[1]))
    fig.add_trace(go.Scatter(
        x=x * ts,
        y=y,
        mode='lines',
        line=cmp_line(dict(color=pal.ink2, width=1.5)),
        hovertemplate=f'{cmp.label}: dt = %{{y:.4g}} s<extra></extra>',
        meta=dict(pgkyl=pc.dt(cmp.run), curve=curve_tag(cmp.run)),
        **kw),
                  row=1,
                  col=1)
    for s in cmp.run.species:
      col = species_colour(pal, s)
      tb, yb = in_span(cmp.summ['t'], T, cmp.summ[f'neg|{s}'])
      fig.add_trace(go.Scatter(
          x=tb * ts,
          y=yb,
          mode='lines',
          line=cmp_line(dict(color=col, width=2)),
          hovertemplate=f'{cmp.label}, {s}: %{{y:.0f}} cells<extra></extra>',
          meta=dict(pgkyl=pc.NONE['neg'], curve=curve_tag(cmp.run, s)),
          **kw),
                    row=1,
                    col=2)
      if s in integ_b:
        ti, d = integ_b[s]
        x, y = envelope(*in_span(ti, T, d[:, 0] / d[0, 0]))
        fig.add_trace(go.Scatter(
            x=x * ts,
            y=y,
            mode='lines',
            line=cmp_line(dict(color=col, width=2)),
            hovertemplate=f'{cmp.label}, {s}: %{{y:.4f}}<extra></extra>',
            meta=dict(pgkyl=pc.particles(cmp.run, s),
                      curve=curve_tag(cmp.run, s)),
            **kw),
                      row=2,
                      col=1)
    if fen_b is not None:
      x, y = envelope(*in_span(fen_b[0], T, fen_b[1]))
      fig.add_trace(go.Scatter(
          x=x * ts,
          y=y,
          mode='lines',
          line=cmp_line(dict(color=pal.ink2, width=1.5)),
          hovertemplate=f'{cmp.label}: %{{y:.4g}}<extra></extra>',
          meta=dict(pgkyl=pc.field_energy(cmp.run), curve=curve_tag(cmp.run)),
          **kw),
                    row=2,
                    col=2)
    fig.add_trace(go.Scatter(x=[None],
                             y=[None],
                             mode='lines',
                             line=cmp_line(dict(color=pal.ink2, width=2)),
                             name=cmp.label,
                             legendgroup='cmp',
                             showlegend=True,
                             hoverinfo='skip',
                             meta=dict(curve=curve_tag(cmp.run))),
                  row=1,
                  col=2)
  tag = gv.species_tag('elc')[1] if 'elc' in run.species else gv.species_tag(
      run.species[0])[1]
  s0 = 'elc' if 'elc' in run.species else run.species[0]
  chosen = None if blocks is None or set(blocks) >= set(range(
      run.nb)) else sorted(blocks)
  for c, base in ((1, 'n'), (2, 'T')):
    ends = []
    for reg in ('core', 'sol', 'pf') + (('chosen', ) if chosen else ()):
      sel = chosen if reg == 'chosen' else reg
      if not len(gv.region_cells(run, sel)):
        continue
      m = gv.region_mean(run, summ, f'{base}_{s0}',
                         sel)  # over the region's volume, or its particles
      if np.isfinite(m).any():
        y = (m / m[0] - 1) * 100
        name = f'blocks {block_list(chosen)}' if reg == 'chosen' else REGION_NAME[
            reg]
        colr = pal.ink if reg == 'chosen' else getattr(pal, reg)
        fig.add_trace(go.Scatter(
            x=t,
            y=y,
            mode='lines',
            line=dict(color=colr,
                      width=2,
                      dash='dashdot' if reg == 'chosen' else None),
            name=name,
            legendgroup='r' + reg,
            showlegend=(c == 1),
            meta=dict(pgkyl=pc.NONE['region'], curve=curve_tag(run, s0)),
            hovertemplate=f'{name}: %{{y:+.1f}} %<extra></extra>'),
                      row=3,
                      col=c)
        k = np.where(np.isfinite(y))[0][-1]
        ends.append([
            y[k], t[k], 'chosen blocks' if reg == 'chosen' else name,
            np.nanmin(y),
            np.nanmax(y)
        ])
      if cmp is not None and reg != 'chosen' and len(gv.region_cells(cmp.run, reg)) and \
              f'{base}_{s0}' in gv.quantities(cmp.run):
        mb = gv.region_mean(cmp.run, cmp.summ, f'{base}_{s0}', reg)
        if np.isfinite(mb).any():
          tb, yb = in_span(cmp.summ['t'], summ['t'], (mb / mb[0] - 1) * 100)
          fig.add_trace(go.Scatter(
              x=tb * ts,
              y=yb,
              mode='lines',
              line=cmp_line(dict(color=getattr(pal, reg), width=2)),
              name=cmp.label,
              legendgroup='cmp',
              showlegend=False,
              meta=dict(pgkyl=pc.NONE['region'], curve=curve_tag(cmp.run, s0)),
              hovertemplate=
              f'{cmp.label}, {REGION_NAME[reg]}: %{{y:+.1f}} %<extra></extra>'),
                        row=3,
                        col=c)
    # direct labels at the line ends (crimson/gold sit close in CVD), pushed apart to stay readable and kept
    # within the curves' span (above it they would reach the subplot title)
    room = 0.14
    if ends:
      lo_all, hi_all = min(e[3] for e in ends), max(e[4] for e in ends)
      span = hi_all - lo_all or 1.0
      ends.sort()
      for a, b in zip(ends, ends[1:]):
        b[0] = max(b[0], a[0] + END_LABEL_STEP * span)
      over = ends[-1][0] - hi_all
      if over > 0:  # the stack moves down as a whole, its spacing kept
        for e in ends:
          e[0] -= over
      for yl, te, name, _, _ in ends:
        fig.add_annotation(
            x=te,
            y=yl,
            text=f' {name}',
            name=curve_label(curve_tag(run, s0)),  # it goes with its curve
            showarrow=False,
            xanchor='left',
            bgcolor=pal.
            surf,  # a gridline behind it (the zero line) stops at its edge
            font=dict(color=pal.ink2, size=11),
            row=3,
            col=c)
      # the time axis runs on past the last frame far enough that the longest label ends inside its column,
      # at the narrowest page the viewer is laid out for (END_LABEL_COLUMN px of plot per column)
      w = max(text_px(f' {e[2]}', 11,
                      theme_fonts(pal.theme)[0]) for e in ends) + 6
      room = w / max(END_LABEL_COLUMN - w, 1.0)
    fig.update_yaxes(
        title_text=tl.html(f'${base}_\\mathrm{{{tag}}}$ change (%)'),
        row=3,
        col=c)
    if len(t):
      fig.update_xaxes(range=[t[0], t[-1] + room * (t[-1] - t[0])],
                       row=3,
                       col=c)
  fig.update_yaxes(title_text=tl.html('$N/N_0$'), row=2, col=1)
  fig.update_yaxes(title_text='cells', rangemode='tozero', row=1, col=2)
  for r in (1, 2, 3):
    for c in (1, 2):
      fig.update_xaxes(title_text=tl.html(f'$t$ ({tu})'), row=r, col=c)
  _cursor(fig, t_now, ts, [(r, c) for r in (1, 2, 3) for c in (1, 2)], pal)
  return _layout(fig, 900, pal, hovermode='x unified')


# ------------------------------------------------------------------------------------------------ time-step limits
DT_TERM_NAME = {
    'streaming': 'parallel streaming',
    'exb': 'E×B drift',
    'magnetic': 'magnetic drifts',
    'epar': 'E∥ acceleration',
    'mirror': 'mirror force',
    'collisions': 'collisions',
    'diffusion': 'diffusion'
}
# the dataviz reference categorical palette: slots 1-7, each its (light, dark) step (fixed order, validated for
# adjacent pairs)
CATEGORICAL = (('#2a78d6', '#3987e5'), ('#eb6834', '#d95926'),
               ('#1baf7a', '#199e70'), ('#eda100', '#c98500'),
               ('#e87ba4', '#d55181'), ('#008300', '#0ca30c'), ('#6250d6',
                                                                '#9085e9'))
# each term's colour, in postgkyl's DT_TERMS order: the palette's slots in order (the stacked shares sit in that order)
DT_TERM_COLOUR = dict(
    zip(('streaming', 'exb', 'magnetic', 'epar', 'mirror', 'collisions',
         'diffusion'), CATEGORICAL))
DT_SHARE_FLOOR = 0.005  # a term whose share of the CFL rate never reaches this is left out of the shares panel
# probe cells, or boxes of cells, compared at once: a colour each
MAX_PICKS = len(CATEGORICAL)


def pick_colour(pal, n):
  """The colour of the n-th of several picks compared (probe cells, boxes of cells), on the charts and the movie."""
  return CATEGORICAL[n % len(CATEGORICAL)][1 if pal.dark else 0]


def pick_letter(n):
  """The n-th pick's letter (A, B, ...)."""
  return chr(ord('A') + n)


def dt_term_colour(pal, n):
  return DT_TERM_COLOUR[n][1 if pal.dark else 0]


def dtlimits_figure(run, lim, dt, t_now, pal=LOOKS['dark']):
  """What sets the time step (gkview.dt_limits: postgkyl's gk_dt_limits): above, the step the run took (every step)
    with the two limits rebuilt at its frames, the CFL condition's and omega_H's (the step is the smaller), and each
    term of the CFL rate alone; below, each term's share of the CFL rate in the phase-space cell that sets it. A
    rebuild that does not reproduce the steps taken (postgkyl's reproduced) says so over the chart."""
  t = lim['time']
  ts, tu = time_unit(t)
  fig = subplots(rows=2,
                 cols=1,
                 shared_xaxes=True,
                 row_heights=[0.62, 0.38],
                 vertical_spacing=0.1,
                 subplot_titles=[
                     'time step: the step taken and its limits',
                     'the CFL rate where it sets its limit: each term\'s share'
                 ])
  tag = curve_tag(run)
  td, vd = envelope(*dt)
  fig.add_trace(go.Scatter(x=td * ts,
                           y=vd,
                           mode='lines',
                           line=dict(color=pal.muted, width=6),
                           opacity=0.6,
                           name='step taken',
                           hovertemplate='taken: %{y:.4g} s<extra></extra>',
                           meta=dict(pgkyl=pc.dt(run), curve=tag)),
                row=1,
                col=1)
  none = dict(pgkyl=pc.dt_limits(run, lim), curve=tag)
  fig.add_trace(go.Scatter(x=t * ts,
                           y=lim['dt_cfl'],
                           mode='lines',
                           line=dict(color=pal.ink, width=1.5),
                           name='CFL limit',
                           hovertemplate='CFL limit: %{y:.4g} s<extra></extra>',
                           meta=none),
                row=1,
                col=1)
  if np.isfinite(lim['dt_omegaH']).any():
    fig.add_trace(go.Scatter(
        x=t * ts,
        y=lim['dt_omegaH'],
        mode='lines',
        line=dict(color=pal.ink, width=1.5, dash='dash'),
        name='ω<sub>H</sub> limit',
        hovertemplate='ω<sub>H</sub> limit: %{y:.4g} s<extra></extra>',
        meta=none),
                  row=1,
                  col=1)
  top = [vd, lim['dt_cfl']]
  for n in lim['terms']:
    alone, share = lim[f'alone|{n}'], lim[f'share|{n}']
    if not np.isfinite(alone).any():
      continue  # not in this run
    col = dt_term_colour(pal, n)
    fig.add_trace(go.Scatter(
        x=t * ts,
        y=alone,
        mode='lines',
        line=dict(color=col, width=1.5),
        name=DT_TERM_NAME[n],
        legendgroup=n,
        hovertemplate=f'{DT_TERM_NAME[n]} alone: %{{y:.4g}} s<extra></extra>',
        meta=none),
                  row=1,
                  col=1)
    if np.nanmax(share) >= DT_SHARE_FLOOR:
      fig.add_trace(go.Scatter(
          x=t * ts,
          y=share * 100,
          mode='lines',
          stackgroup='share',
          line=dict(color=col, width=0.5),
          fillcolor=col,
          name=DT_TERM_NAME[n],
          legendgroup=n,
          showlegend=False,
          hovertemplate=f'{DT_TERM_NAME[n]}: %{{y:.1f}} %<extra></extra>',
          meta=none),
                    row=2,
                    col=1)
  lo = np.nanmin([np.nanmin(v) for v in top if np.isfinite(v).any()])
  hi = np.nanmax([np.nanmax(v) for v in top if np.isfinite(v).any()])
  fig.update_yaxes(type='log',
                   exponentformat='power',
                   range=[np.log10(lo) - 0.3,
                          np.log10(hi) + 2],
                   title_text=tl.html(r'$\Delta t$ (s)'),
                   row=1,
                   col=1)
  fig.update_yaxes(range=[0, 100], title_text='share (%)', row=2, col=1)
  fig.update_xaxes(title_text=tl.html(f'$t$ ({tu})'), row=2, col=1)
  med, a, b = lim['agreement']
  if not lim['reproduced'] and np.isfinite(
      med):  # (nan: not compared, which the note says)
    fig.add_annotation(
        text=
        f'not reproduced: the step taken is {med:.3g} of the rebuilt one ({a:.3g}–{b:.3g}); <br>the run has a '
        'term or setting the rebuild lacks',
        x=0.5,
        y=0.98,
        xref='x domain',
        yref='y domain',
        showarrow=False,
        bgcolor=pal.surf,
        font=dict(color=pal.ink, size=12))
  _cursor(fig, t_now, ts, [(1, 1), (2, 1)], pal)
  return _layout(fig, 620, pal, hovermode='x unified')


def dtlimits_note(run, lim, k):
  """What sets the step at frame k (its row of lim, gkview.dt_limits; the last frame before it where k has none):
    the limit that binds, the cell (block, region, R, Z, the velocity cell) and the terms' shares there; how well
    the rebuild reproduces the steps taken; the settings it read (markdown)."""
  i = max(int(np.searchsorted(lim['frames'], k, side='right')) - 1, 0)
  b, si, ix, iz, iv, im = (int(v) for v in lim['cfl_cell'][i])
  s = lim['species'][si]
  dc, dh, taken = lim['dt_cfl'][i], lim['dt_omegaH'][i], lim['taken'][i]
  nd = run.nodes[b]
  r = run.file_row(b, ix)
  R, Z = nd[r:r + 2, iz:iz + 2].reshape(-1, 2).mean(0)
  nv, nm = lim['vel_cells'][f'{b}|{s}']
  vpar, mu = lim['v_at'][i]
  shares = sorted(((lim[f'share|{n}'][i], n) for n in lim['terms']),
                  reverse=True)
  parts = ', '.join(f'{100 * v:.0f} % {DT_TERM_NAME[n]}' for v, n in shares
                    if v >= DT_SHARE_FLOOR)
  if np.isfinite(dh) and dh < dc:
    hb, hsi = (int(v) for v in lim['omegaH_at'][i])
    hs = gv.species_tag(lim['species'][hsi])[0]
    sets = (
        f'the **ω<sub>H</sub> limit** ({dh:.4g} s, the {hs}s in block {hb}; the CFL '
        f'limit is {dc / dh:.2g}× longer)')
  else:
    other = (f'the ω<sub>H</sub> limit is {dh / dc:.2g}× longer'
             if np.isfinite(dh) else 'no ω<sub>H</sub> limit'
             if np.isinf(dh) else 'ω<sub>H</sub> not rebuilt')
    sets = f'the **CFL limit** ({dc:.4g} s; {other})'
  where = (
      f'the {gv.species_tag(s)[0]}s\' cell in block {b} ({REGION_NAME[run.layout.region[b]]}, R = {R:.3f} m, Z = '
      f'{Z:.3f} m), v∥ cell {iv + 1} of {nv} (v∥ = {vpar:.3g} m/s at its centre), μ cell {im + 1} of {nm}'
  )
  med, a, c = lim['agreement']
  if not np.isfinite(med):
    compared = (
        'The rebuild is not compared with this run\'s steps: none of its frames but frame 0 has a step taken on '
        'record (its -dt file).')
  elif lim['reproduced']:
    compared = (
        f'The rebuild reproduces this run\'s steps: taken / rebuilt {med:.4f} (from {a:.4f} to {c:.4f}) '
        'over its frames but frame 0 (whose step starts from the initial condition).'
    )
  else:
    compared = (
        f'The rebuild **does not reproduce** this run\'s steps: taken / rebuilt {med:.4f} (from {a:.4f} to {c:.4f}) '
        'over its frames but frame 0 (whose step starts from the initial condition). A term the files do not '
        'record (an LBO collision operator, a diffusion with no D on record) or a CFL fraction set inside the input '
        'file would do this: read the limits as indicative.')
  return '\n\n'.join([
      f'**Frame {lim["frames"][i]}:** the step taken, {taken:.4g} s, is set by {sets}. The CFL rate peaks in {where}: '
      f'{parts}.', compared,
      '<small>Rebuilt from the frames as the library takes its step (postgkyl\'s gk_dt_limits: click a curve '
      'for its command): each term\'s rate from the potential, the densities, ν and D at that frame and the '
      'written geometry and velocity grid. '
      'Settings: ' + '; '.join(lim['notes']) + '.</small>'
  ])


def sheath_figure(run, sh, pal=LOOKS['dark'], blocks=None):
  """The sheath entrance at the plates (gkview.sheath_profiles), against psi_N (each open SOL row; the row's number
    where the run has no geqdsk): above, the electrons' sheath drop e dPhi / T_e that the boundary condition applied,
    with the textbook floating sheath's (dotted, Stangeby: -1/2 ln[2 pi (m_e / m_i) (1 + T_i / T_e)]); below, the ions'
    parallel Mach number toward the plate, with the Bohm criterion's 1. Each target in its style (target_style); the
    targets whose leg is among the chosen blocks (shown_targets)."""
  fig = subplots(
      rows=2,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.12,
      subplot_titles=[
          'electrons: sheath potential drop at the plates, eΔΦ/T<sub>e</sub>',
          'ions: parallel Mach number at the sheath entrance, toward the plate'
      ])
  e = next((s for s in run.species if run.charge[s] < 0), None)
  i = next((s for s in run.species if run.charge[s] > 0), None)
  none = pc.NONE['sheath']
  psi = any(np.isfinite(t['psin']).any() for t in sh['targets'].values())
  for tg in shown_targets(run, blocks):
    t = sh['targets'].get(tg.name)
    if t is None:
      continue
    st = target_style(pal, tg)
    x = t['psin'] if psi else np.arange(len(t['dphi_Te']))
    mk = dict(size=8,
              symbol=st['symbol'],
              line=dict(color=pal.surf, width=1.5),
              maxdisplayed=12)
    xs = 'ψ<sub>N</sub> = %{x:.4f}' if psi else 'row %{x}'
    fig.add_trace(go.Scatter(
        x=x,
        y=t['dphi_Te'],
        mode='lines+markers',
        marker=mk,
        line=dict(color=st['color'], width=2, dash=st['dash']),
        name=tg.name,
        legendgroup=tg.name,
        hovertemplate=f'{tg.name}: %{{y:.3g}} at {xs}<extra></extra>',
        meta=dict(pgkyl=none, curve=curve_tag(run, e))),
                  row=1,
                  col=1)
    fig.add_trace(go.Scatter(
        x=x,
        y=t['expected'],
        mode='lines',
        line=dict(color=st['color'], width=1.4, dash='dot'),
        name=tg.name,
        legendgroup=tg.name,
        showlegend=False,
        hovertemplate=f'{tg.name}, textbook: %{{y:.3g}} at {xs}<extra></extra>',
        meta=dict(pgkyl=none, curve=curve_tag(run, e))),
                  row=1,
                  col=1)
    fig.add_trace(go.Scatter(
        x=x,
        y=t['mach'],
        mode='lines+markers',
        marker=mk,
        line=dict(color=st['color'], width=2, dash=st['dash']),
        name=tg.name,
        legendgroup=tg.name,
        showlegend=False,
        hovertemplate=f'{tg.name}: M = %{{y:.3g}} at {xs}<extra></extra>',
        meta=dict(pgkyl=none, curve=curve_tag(run, i))),
                  row=2,
                  col=1)
  legend_key(fig,
             'Gkeyll',
             line=dict(color=pal.ink2, width=2),
             curve=curve_tag(run))
  legend_key(fig,
             'textbook floating sheath',
             line=dict(color=pal.ink2, width=1.4, dash='dot'),
             curve=curve_tag(run))
  legend_key(fig,
             'Bohm criterion (M = 1)',
             line=dict(color=pal.muted, width=1.2, dash='dash'))
  fig.add_hline(y=1,
                line=dict(color=pal.muted, width=1.2, dash='dash'),
                row=2,
                col=1)
  fig.update_yaxes(title_text='eΔΦ/T<sub>e</sub>',
                   rangemode='tozero',
                   row=1,
                   col=1)
  fig.update_yaxes(title_text='M<sub>∥</sub>', rangemode='tozero', row=2, col=1)
  fig.update_xaxes(title_text='ψ<sub>N</sub>'
                   if psi else 'open SOL row (from the separatrix)',
                   row=2,
                   col=1)
  return _layout(fig, 560, pal, hovermode='closest')


def sheath_note(run, sh):
  """Which frame the sheath chart shows and what it is (markdown)."""
  if sh['frame'] is None:
    return f'No sheath entrance to show: {sh["why"]}.'
  fc = gv.flux_coords(run)
  return (
      '<small>At frame ' +
      f'{sh["frame"]} (t = {run.time(sh["frame"]) * 1e6:.4g} µs), the latest at or before '
      'the one shown with the sheath boundary condition\'s own files (the run writes them with its phase-space '
      'output). The plate-face average of each moment (its p = 1 expansion at the face), T from those. '
      'eΔΦ: the potential drop by which the sheath reflects electrons, from the cutoff the boundary condition '
      'used (m<sub>e</sub>v<sub>cut</sub><sup>2</sup>/2: the files\' <species>_bc_z*_vcutsq). The dotted '
      'curves: the textbook floating sheath, −½ ln[2π (m<sub>e</sub>/m<sub>i</sub>)(1 + T<sub>i</sub>/'
      'T<sub>e</sub>)] (Stangeby), from the same T<sub>i</sub>/T<sub>e</sub>. M: the ions\' u<sub>∥</sub>/c<sub>s'
      '</sub> toward the plate, c<sub>s</sub> = √((T<sub>e</sub> + T<sub>i</sub>)/m<sub>i</sub>); the E×B term '
      'of the Bohm–Chodura criterion is not included.' +
      (f' No ψ<sub>N</sub>: {fc["why"]}.' if fc['why'] else '') + '</small>')


def cell_rows(run, fr, fr0, qty, blocks=None):
  """One row per cell for the table view: block, region, psi and theta index (the file's), R, Z, psi_N and L_theta
    (gkview.flux_coords; empty where there are none), value, first frame, change; the chosen blocks only (None:
    all)."""
  label, sym, unit, scale, kind = gv.quantities(run)[qty]
  sym, u = tl.plain(f'${sym}$'), tl.plain(
      f' (${unit}$)') if unit else ''  # a table's headers: plain text
  cols = {
      'block': [],
      'region': [],
      'i (psi)': [],
      'j (theta)': [],
      'R (m)': [],
      'Z (m)': [],
      'psi_N': [],
      'L_theta (m)': [],
      'L_theta from': [],
      f'{sym}{u}': [],
      f'{sym}, first frame{u}': [],
      'change': []
  }
  for b in shown_blocks(run, blocks):
    c = gv.cell_centres(run.nodes[b])
    v, v0 = fr[b][qty] * scale, fr0[b][qty] * scale
    for (i, j), x in np.ndenumerate(v):
      cols['block'].append(b)
      cols['region'].append(REGION_NAME[gv.cell_region(run, b, i)])
      cols['i (psi)'].append(run.file_row(b, i))
      cols['j (theta)'].append(j)
      cols['R (m)'].append(round(float(c[i, j, 0]), 5))
      cols['Z (m)'].append(round(float(c[i, j, 1]), 5))
      psin, lth, start = gv.cell_flux_coords(run, b, i, j)
      cols['psi_N'].append(round(psin, 6) if np.isfinite(psin) else None)
      cols['L_theta (m)'].append(round(lth, 5) if np.isfinite(lth) else None)
      cols['L_theta from'].append(start)
      cols[f'{sym}{u}'].append(float(f'{x:.5g}'))
      cols[f'{sym}, first frame{u}'].append(float(f'{v0[i, j]:.5g}'))
      if kind == 'pos':
        cols['change'].append(f'{(x / v0[i, j] - 1) * 100:+.2f} %' if v0[
            i, j] else '')
      else:
        cols['change'].append(f'{x - v0[i, j]:+.4g}')
  return cols


# ------------------------------------------------------------------------------- options, side by side
def _rgba(hexc, a):
  return 'rgba({}, {}, {}, {})'.format(
      *(int(hexc[i:i + 2], 16) for i in (1, 3, 5)), a)


def options_side_by_side(ro, va, vb):
  """Rows (compare, option, this run, overlay, set by) of every option either run used (run_options.effective: set
    at launch, else the driver source's default), those that differ first. A path is shown in full where its
    shortened forms would look the same."""
  ea, eb = ro.effective(va), ro.effective(vb)
  rows = []
  for k in dict.fromkeys(list(ea) + list(eb)):
    a, b = str(ea.get(k, '')), str(eb.get(k, ''))
    sa, sb = ro.shown_value(a) or '–', ro.shown_value(b) or '–'
    if a != b and sa == sb:
      sa, sb = a or '–', b or '–'
    rows.append(
        dict(compare='same' if a == b else 'differs',
             option=k,
             this_run=sa,
             overlay=sb,
             set_by=', '.join(n for n, vv in (('this run', va['launch']),
                                              ('overlay', vb['launch']))
                              if k in vv) or 'neither (defaults)'))
  return sorted(rows, key=lambda r: r['compare'] != 'differs'
                )  # stable: each group in the driver's order


def _compare_tints(pal):
  # the targets' two hues (validated apart under CVD in every look): what differs orange, what agrees teal
  return {'differs': _rgba(pal.outer, 0.30), 'same': _rgba(pal.inner, 0.13)}


def compare_style(pal):
  """marimo table style_cell for options_side_by_side rows: each row tinted by its first column ('differs' |
    'same'), that cell bold where they differ. marimo styles a row's cells in column order, so the first column's
    value names the row (rowId is the row's place in the shown order, which a sort changes)."""
  tint, state = _compare_tints(pal), {}

  def style(row, col, value):
    if col == 'compare':
      state[row] = value
    st = state.get(row)
    out = {'backgroundColor': tint[st]} if st in tint else {}
    if col == 'compare' and st == 'differs':
      out['fontWeight'] = 'bold'
    return out

  return style


def compare_legend(pal):
  """The side-by-side table's key (markdown): the two tints, named."""
  t = _compare_tints(pal)
  chip = lambda name, what: (
      f'<span style="background: {t[name]}; padding: 1px 8px; border-radius: 3px">{name}'  # noqa: E731
      f'</span> {what}')
  return '<small>' + chip('differs', 'the two runs used different values') + ' &nbsp; ' + \
      chip('same', 'the same value') + ' &nbsp; (set at launch, else the driver source\'s default)</small>'


# ------------------------------------------------------------------------------------------- balance and probe
def conservation_figure(run, B, t_now, pal=LOOKS['dark'], cmp=None, B_cmp=None):
  """Whether the run conserves particles and energy, over the whole run: each budget's imbalance over each interval
    between output frames (gkview.balance: what the sources put in, less what left the simulated region, less what
    the content gained, over the largest of the three), in % on a log axis, so a budget that closes (to rounding) and
    one that does not read apart at a glance. Each species' particles in its colour, the energy in ink; dashed, the
    part of it lost between the blocks, where rounding does not hide it; dotted, what rounding alone would leave (the
    first budget's that says). An overlay's imbalances thin and faint. Returns (figure, notes: per budget, the median
    and the largest imbalance over the run, when the largest was, and what was lost between the blocks)."""
  ts, tu = time_unit(B['t'])
  fig = go.Figure()
  notes = []

  def percent(r):
    # an exact 0 at the axis floor, not off it
    return np.maximum(np.abs(r) * 100, np.finfo(float).eps)

  def series(B_, run_):
    return ([(f'{gv.species_tag(s)[0]} particles', d['over'],
              species_colour(pal, s), pc.balance(run_), curve_tag(run_, s))
             for s, d in B_['species'].items()] +
            [('energy', B_['E']['over'], pal.ink, pc.balance(
                run_, True), curve_tag(run_))])

  def line(x, y, name, cmd, tag, says, **style):
    fig.add_trace(
        go.Scatter(x=x * ts,
                   y=y,
                   mode='lines',
                   name=name,
                   meta=dict(pgkyl=cmd, curve=tag),
                   hovertemplate=f'{name}: %{{y:.3g}} % {says}<extra></extra>',
                   **style))

  shown = series(B, run)
  for name, over, col, cmd, tag in shown:
    a, lost = percent(over['imbalance']), percent(over['between'])
    line(over['t'],
         a,
         name,
         cmd,
         tag,
         'of the largest term',
         line=dict(color=col, width=2.5 if name == 'energy' else 2))
    seen = lost > percent(np.nan_to_num(over['floor']))
    if seen.any():
      line(over['t'],
           np.where(seen, lost, np.nan),
           f'{name}, between blocks',
           cmd,
           tag,
           'of the largest term',
           line=dict(color=col, width=1.5, dash='dash'))
    if np.isfinite(a).any():
      i = int(np.nanargmax(a))
      notes.append(
          f'{name} {np.nanmedian(over["imbalance"]) * 100:+.2g} % (largest {a[i]:.2g} %, the interval around '
          f'{over["t"][i] * ts:.3g} {tu}' +
          (f'; {np.nanmedian(over["between"]) * 100:+.2g} % lost between blocks'
           if seen.any() else '') + ')')
  for name, over, _, cmd, tag in shown:
    if np.isfinite(over['floor']).any():
      floor = percent(over['floor'])
      line(over['t'],
           floor,
           'machine precision',
           cmd,
           tag,
           'is the most rounding alone can leave',
           line=dict(color=pal.muted, width=1.5, dash='dot'))
      notes.append(f'machine precision {np.nanmedian(floor):.2g} %')
      break
  if B_cmp is not None:
    for name, over, col, cmd, tag in series(B_cmp, cmp.run):
      if not len(over['t']):
        continue
      x, y = envelope(*in_span(over['t'], B['t'], percent(over['imbalance'])))
      line(x,
           y,
           f'{cmp.label}, {name}',
           cmd,
           tag,
           '',
           line=dict(color=col, width=1.2),
           opacity=0.5)
  fig.update_yaxes(type='log',
                   exponentformat='power',
                   title_text='imbalance (% of the largest term)')
  fig.update_xaxes(title_text=tl.html(f'$t$ ({tu})'))
  _cursor(fig, t_now, ts, [(None, None)], pal)
  return _layout(fig, 340, pal, gap=8, hovermode='x unified'), notes


def balance_figure(run, B, t_now, pal=LOOKS['dark'], cmp=None, B_cmp=None):
  """Particle balance (each species) and energy balance, whole device; the power through each target's plate.
    Terms: source (dashed gray), boundary losses (crimson), rate of change (gold, dash-dot), residual (ink, dotted)
    and, where rounding does not hide it, the part of the residual lost between blocks (long dashes): hues clear of
    the targets' orange and teal. The y ranges fit the second half of the run (the start-up transient
    is tens of times larger; double-click a panel to see it)."""
  ts, tu = time_unit(B['t'])
  fd = gv.full_device(run)
  sp = list(B['species'])
  fig = subplots(rows=2,
                 cols=2,
                 vertical_spacing=0.16,
                 horizontal_spacing=0.12,
                 subplot_titles=[
                     f'{gv.species_tag(s)[0]} particles (whole device)'
                     for s in sp[:2]
                 ] + [
                     'energy (whole device)',
                     'power to each target (its full toroidal ring)'
                 ])
  term = [('source', 'src', pal.muted, 'dash'),
          ('boundary losses', 'out', pal.core, 'solid'),
          ('rate of change', 'dot', pal.sol, 'dashdot'),
          ('residual', 'res', pal.ink, 'dot'),
          ('lost between blocks', 'between', pal.ink2, 'longdash')]

  def fit(r, c, ys):
    late = np.concatenate([np.zeros(0)] +
                          [np.abs(np.asarray(y)[len(y) // 2:]) for y in ys])
    if not late.size:  # no sample (the empty run), or no target
      return
    top = 1.25 * np.nanmax(late) if np.nanmax(late) > 0 else None
    lo = min(0.0, min(np.nanmin(np.asarray(y)[len(y) // 2:]) for y in ys))
    if top:
      fig.update_yaxes(range=[1.25 * lo if lo < 0 else -0.05 * top, top],
                       row=r,
                       col=c)

  notes = []

  cmp_seen = []
  named = set()  # the terms the legend has

  def budget(r, c, d, scale, unit, faint=None, cmd='', tag=None):
    t = d['t']
    lost = (np.abs(d['between']) > np.nan_to_num(d['floor'])).any()
    terms = [m for m in term if m[1] != 'between' or lost]
    if faint is None:
      fit(r, c, [d[key] * scale for _, key, _, _ in terms])
    for name, key, col, dash in terms:
      y = d[key]
      if faint is not None and not len(t):
        continue
      x, v = envelope(*(in_span(t, B['t'], y *
                                scale) if faint is not None else (t,
                                                                  y * scale)))
      x = x * ts
      if faint is None:
        fig.add_trace(go.Scatter(
            x=x,
            y=v,
            mode='lines',
            line=dict(color=col, width=2, dash=dash),
            name=name,
            legendgroup=name,
            showlegend=name not in named,
            meta=dict(pgkyl=cmd, curve=tag),
            hovertemplate=f'{name}: %{{y:.4g}} {unit}<extra></extra>'),
                      row=r,
                      col=c)
        named.add(name)
      else:  # the comparison: the same terms, thin and faint
        fig.add_trace(go.Scatter(
            x=x,
            y=v,
            mode='lines',
            line=dict(color=col, width=1.2, dash=dash),
            opacity=0.5,
            name=faint,
            legendgroup='cmp',
            showlegend=not cmp_seen,
            meta=dict(pgkyl=cmd, curve=tag),
            hovertemplate=f'{faint}, {name}: %{{y:.4g}} {unit}<extra></extra>'),
                      row=r,
                      col=c)
        cmp_seen.append(1)
    k = len(t) - 1
    return d['res'][k] / d['src'][k] * 100 if k >= 0 and d['src'][k] else np.nan

  for c, s in enumerate(sp[:2], 1):
    notes.append(
        f"{gv.species_tag(s)[0]}s {budget(1, c, B['species'][s], fd, '/s', cmd=pc.balance(run), tag=curve_tag(run, s)):+.2f} %"
    )
    fig.update_yaxes(title_text='particles / s',
                     exponentformat='power',
                     row=1,
                     col=c)
  notes.append(
      f"energy {budget(2, 1, B['E'], fd / 1e6, 'MW', cmd=pc.balance(run, True), tag=curve_tag(run)):+.1f} %"
  )
  if B_cmp is not None:
    fdb = gv.full_device(cmp.run)
    for c, s in enumerate(sp[:2], 1):
      d = B_cmp['species'].get(s)
      if d is not None:
        budget(1,
               c,
               d,
               fdb,
               '/s',
               faint=cmp.label,
               cmd=pc.balance(cmp.run),
               tag=curve_tag(cmp.run, s))
    budget(2,
           1,
           B_cmp['E'],
           fdb / 1e6,
           'MW',
           faint=cmp.label,
           cmd=pc.balance(cmp.run, True),
           tag=curve_tag(cmp.run))
    for name, v in B_cmp['targets'].items():
      tg = next((t for t in run.layout.targets if t.name == name), None)
      if tg is None:
        continue
      st = target_style(pal, tg)
      x, y = envelope(*in_span(v['t'], B['t'], v['power'] * 2 * np.pi / 1e6))
      x = x * ts
      tgb = next((t for t in cmp.run.layout.targets if t.name == name), None)
      fig.add_trace(go.Scatter(
          x=x,
          y=y,
          mode='lines',
          line=cmp_line(dict(color=st['color'], width=2, dash=st['dash'])),
          name=cmp.label,
          legendgroup='cmp',
          showlegend=False,
          meta=dict(pgkyl=(pc.target_power(cmp.run, tgb) if tgb else None)
                    or '',
                    curve=curve_tag(cmp.run)),
          hovertemplate=f'{cmp.label}, {name}: %{{y:.4g}} MW<extra></extra>'),
                    row=2,
                    col=2)
  fig.update_yaxes(title_text='MW', row=2, col=1)
  fit(2, 2, [v['power'] * 2 * np.pi / 1e6 for v in B['targets'].values()])
  for name, v in B['targets'].items():
    tg = next(t for t in run.layout.targets if t.name == name)
    st = target_style(pal, tg)
    x, y = envelope(v['t'] * ts, v['power'] * 2 * np.pi / 1e6)
    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode='lines',
        line=dict(color=st['color'], width=2, dash=st['dash']),
        name=name,
        hovertemplate=f'{name}: %{{y:.4g}} MW<extra></extra>',
        meta=dict(pgkyl=pc.target_power(run, tg) or '', curve=curve_tag(run))),
                  row=2,
                  col=2)
  fig.update_yaxes(title_text='MW', row=2, col=2)
  for r in (1, 2):
    for c in (1, 2):
      fig.update_xaxes(title_text=tl.html(f'$t$ ({tu})'), row=r, col=c)
  _cursor(fig, t_now, ts, [(r, c) for r in (1, 2) for c in (1, 2)], pal)
  return _layout(fig, 720, pal, hovermode='x unified'), notes


def diffusivity_figure(run,
                       Dinfo,
                       x_mode='distance',
                       pal=LOOKS['dark'],
                       cmp=None,
                       D_cmp=None,
                       blocks=None):
  """The anomalous diffusivity the run used (gkview.diffusivity) at the outboard and inboard midplane, node by node
    across the core and SOL blocks: the D the driver gave at each node row's psi. One curve when every species has the
    same D, one per species otherwise. cmp / D_cmp: a Cmp and its diffusivity, in long dashes. blocks: the rows of the
    chosen blocks. A log y axis when D spans more than a factor 20."""
  sides = midplane_sides(run, blocks)
  if not sides:
    raise ValueError(
        'no midplane stack among the chosen blocks: see the map below')
  fig = subplots(rows=1,
                 cols=len(sides),
                 horizontal_spacing=0.08,
                 subplot_titles=[f'{s} midplane' for s in sides])
  allD, seen = [], set()

  def curves(r, D, label, style, c, side, first_label):
    sp = list(D['species'])
    for s in (sp[:1] if D['same'] else sp):
      st = r.layout.stacks[side]
      Rn, Dm, Bn = gv.midplane_D(r, D['species'][s], side)
      if blocks is not None and r is run:  # node rows of the chosen blocks
        keep = np.isin(Bn, list(blocks))
        Rn, Dm = Rn[keep], Dm[keep]
      x, xsep, _ = side_coordinate(
          Rn,
          gv.mid_edges(r.nodes[st.sol], st.j)[st.sep_row], side, x_mode)
      col = pal.ink2 if D['same'] else species_colour(pal, s)
      name = label + ('' if D['same'] else f', {gv.species_tag(s)[0]}s')
      o = np.argsort(x)
      cmd = (
          pc.diffusivity(r, None, s, side) if D['kind'] == 'file' else
          f'no pgkyl equivalent: no anom_diff file, a uniform D ({D["source"]})'
      )
      fig.add_trace(go.Scatter(
          x=x[o],
          y=Dm[o],
          mode='lines+markers' if len(x) <= 40 else 'lines',
          line=style(dict(color=col, width=2)),
          marker=dict(size=6, color=col),
          name=name,
          legendgroup=name,
          showlegend=name not in seen,
          meta=dict(pgkyl=cmd, curve=curve_tag(r, None if D['same'] else s)),
          hovertemplate=
          f'{name}: D = %{{y:.4g}} m²/s at %{{x:.4g}}<extra></extra>'),
                    row=1,
                    col=c)
      seen.add(name)
      allD.append(Dm[np.isfinite(Dm)])
      if first_label:
        fig.add_vline(x=xsep,
                      line=dict(color=pal.muted, width=1, dash='dash'),
                      row=1,
                      col=c)

  for c, side in enumerate(sides, 1):
    fig.update_xaxes(title_text=tl.html(
        side_coordinate(np.zeros(0), np.nan, side, x_mode)[2]),
                     row=1,
                     col=c)
    if Dinfo['kind']:
      curves(run, Dinfo, run.name, lambda d: d, c, side, True)
    if cmp is not None and D_cmp is not None and D_cmp[
        'kind'] and side in cmp.run.layout.stacks:
      curves(cmp.run, D_cmp, cmp.label, cmp_line, c, side, not Dinfo['kind'])
  allD = np.concatenate(allD) if allD else np.zeros(0)
  pos = allD[allD > 0]
  log = len(pos) and pos.max() / pos.min() > 20
  fig.update_yaxes(title_text=tl.html(r'$D$ ($\mathrm{m^2/s}$)'), row=1, col=1)
  fig.update_yaxes(type='log' if log else 'linear',
                   rangemode=None if log else 'tozero',
                   exponentformat='power')
  # what the curves are (the D at each node row, core then SOL) is said under the chart; the overlay has its entry
  legend_key(fig,
             'separatrix',
             line=dict(color=pal.muted, width=1, dash='dash'))
  return _layout(fig, 400, pal, hovermode='x unified')


def diffusivity_map(run,
                    Dinfo,
                    zoom='whole domain',
                    pal=LOOKS['dark'],
                    blocks=None,
                    species=None,
                    background=None,
                    mirror=False,
                    layers=Layers(),
                    box=None):
  """The diffusivity of every cell (its cell average) on the poloidal plane and the unrolled strips (map_figure;
  background, mirror, layers, box: its)."""
  s = species or next(iter(Dinfo['species']))
  cells = Dinfo['species'][s]['cells']
  V = np.concatenate([cells[b].ravel() for b in shown_blocks(run, blocks)])
  pos = V[np.isfinite(V) & (V > 0)]
  log = len(pos) and pos.max() / pos.min() > 20
  who = '' if Dinfo['same'] else f', {gv.species_tag(s)[0]}s'
  sc = value_scale(
      V,
      f'anomalous diffusivity $D${who} ($\\mathrm{{m^2/s}}$), cell averages',
      log=bool(log))
  return map_figure(run,
                    None,
                    None,
                    None,
                    zoom=zoom,
                    pal=pal,
                    scale=sc,
                    blocks=blocks,
                    vals=cells,
                    background=background,
                    mirror=mirror,
                    layers=layers,
                    box=box)


PROBE_ROWS = [('n', r'$n$ ($10^{19}\,\mathrm{m^{-3}}$)'), ('T', '$T$ (eV)'),
              ('upar', r'$u_\parallel$ (km/s)'),
              ('mach', r'$u_{\parallel,\mathrm{i}}/c_\mathrm{s}$'),
              ('phi', r'$\phi$ (V)'),
              ('q_par', r'$q_\parallel$ ($\mathrm{MW\,m^{-2}}$)')]


def probe_cell(run, c):
  """(block, i, j, region, R, Z) of a cell index (cell_offsets order)."""
  off = gv.cell_offsets(run)
  b = max(bb for bb in range(run.nb) if off[bb] <= c)
  nt = run.nodes[b].shape[1] - 1
  i, j = divmod(c - off[b], nt)
  R, Z = gv.cell_centres(run.nodes[b])[i, j]
  return b, run.file_row(b, i), j, gv.cell_region(run, b, i), float(R), float(Z)


def probe_figure(run, summ, cs, t_now, pal=LOOKS['dark'], cmp=None):
  """Every quantity at the probed cells (cell_offsets order: one, or several compared) over time, both species where
    there are two, with the volume mean of a cell's region (dotted) for density and temperature. One cell: each
    species its colour. Several: each cell its colour (pick_colour, as the movie draws it), the ions dashed, each
    region's mean once. cmp: a Cmp, the same at its cell nearest each one (long dashes)."""
  qs = gv.quantities(run)
  cs = list(cs)
  several = len(cs) > 1
  cells = [probe_cell(run, c) for c in cs]
  near = [
      gv.nearest_cell(cmp.run, R, Z, reg)[0] if cmp is not None else -1
      for _, _, _, reg, R, Z in cells
  ]
  qb = gv.quantities(cmp.run) if cmp is not None else {}
  ts, tu = time_unit(summ['t'])
  t = summ['t'] * ts
  rows = [
      r for r in PROBE_ROWS
      if r[0] in qs or any(f'{r[0]}_{s}' in qs for s in run.species)
  ]
  nrow = (len(rows) + 1) // 2
  fig = subplots(rows=nrow,
                 cols=2,
                 vertical_spacing=0.11,
                 horizontal_spacing=0.09,
                 shared_xaxes=True,
                 subplot_titles=[tl.html(lab) for _, lab in rows])
  seen = set()
  for n, (base, _) in enumerate(rows):
    r, cc = n // 2 + 1, n % 2 + 1
    keys = [(base, 'ion' if base == 'mach' else None)
            ] if base in qs else [(f'{base}_{s}', s) for s in run.species]
    means = set()  # (region, key) drawn: each region's mean once
    for m, (c, (b, i, j, reg, _, _), cb) in enumerate(zip(cs, cells, near)):
      who = f'{pick_letter(m)} ({b},{i},{j})' if several else ''
      for key, s in keys:
        _, _, unit, scale, _ = qs[key]
        col = pick_colour(
            pal, m) if several else species_colour(pal, s) if s else pal.ink2
        ions = several and s == 'ion' and len(run.species) > 1
        dash = 'dash' if ions else 'solid'  # as the key says
        name = gv.species_tag(s)[0] + 's' if s else qs[key][0]
        if several:  # the legend names the cells (their first curve); the line styles say the species
          show, group = who not in seen, who
          seen.add(who)
        else:
          show, group = name not in seen and s is not None, name
          seen.add(name)
        fig.add_trace(
            go.Scatter(x=t,
                       y=summ[f'fld|{key}'][:, c] * scale,
                       mode='lines',
                       line=dict(color=col, width=2, dash=dash),
                       name=who if several else name,
                       legendgroup=group,
                       showlegend=show,
                       meta=dict(pgkyl=pc.cell_history(run, b, i, j, key),
                                 curve=curve_tag(run, s)),
                       hovertemplate=(f'{who} {name}' if several else name) +
                       f': %{{y:.4g}} {unit}<extra></extra>'),
            row=r,
            col=cc)
        if base in ('n', 'T') and (reg, key) not in means:
          means.add((reg, key))
          fig.add_trace(go.Scatter(
              x=t,
              y=gv.region_mean(run, summ, key, reg) * scale,
              mode='lines',
              line=dict(color=col, width=1.4, dash='dot'),
              opacity=0.7,
              name=f'{name}, {REGION_NAME[reg]} mean',
              showlegend=False,
              meta=dict(pgkyl=pc.NONE['region'], curve=curve_tag(run, s)),
              hovertemplate=
              f'{REGION_NAME[reg]} mean: %{{y:.4g}} {unit}<extra></extra>'),
                        row=r,
                        col=cc)
        if cb >= 0 and key in qb:
          tb, yb = in_span(cmp.summ['t'], summ['t'],
                           cmp.summ[f'fld|{key}'][:, cb] * qb[key][3])
          fig.add_trace(go.Scatter(
              x=tb * ts,
              y=yb,
              mode='lines',
              line=cmp_line(dict(color=col, width=2, dash=dash)),
              name=cmp.label,
              legendgroup='cmp',
              showlegend='cmp' not in seen,
              meta=dict(pgkyl=pc.cell_history(cmp.run,
                                              *probe_cell(cmp.run, cb)[:3],
                                              key),
                        curve=curve_tag(cmp.run, s)),
              hovertemplate=
              f'{cmp.label}, {who + " " if several else ""}{name}: %{{y:.4g}} {unit}<extra></extra>'
          ),
                        row=r,
                        col=cc)
          seen.add('cmp')
      if base == 'q_par' and 'q_perp' in qs:  # the part of q_par carried by perpendicular energy, same axes
        _, _, unit, scale, _ = qs['q_perp']
        fig.add_trace(go.Scatter(
            x=t,
            y=summ['fld|q_perp'][:, c] * scale,
            mode='lines',
            line=dict(color=pick_colour(pal, m) if several else pal.ink2,
                      width=1.6,
                      dash='dash'),
            name=qs['q_perp'][0],
            showlegend=False,
            meta=dict(pgkyl=pc.cell_history(run, b, i, j, 'q_perp'),
                      curve=curve_tag(run)),
            hovertemplate=(f'{who} q_perp' if several else 'q_perp') +
            f': %{{y:.4g}} {unit}<extra></extra>'),
                      row=r,
                      col=cc)
    if r == nrow:
      fig.update_xaxes(title_text=tl.html(f'$t$ ({tu})'), row=r, col=cc)
  _cursor(fig, t_now, ts, [(n // 2 + 1, n % 2 + 1) for n in range(len(rows))],
          pal)
  if several and len(run.species) > 1:
    for s, dash in (('elc', 'solid'), ('ion', 'dash')):
      legend_key(fig,
                 gv.species_tag(s)[0] + 's',
                 line=dict(color=pal.ink2, width=2, dash=dash),
                 curve=curve_tag(run, s))
  regions = sorted({reg for _, _, _, reg, _, _ in cells})
  legend_key(fig,
             ' / '.join(REGION_NAME[g] for g in regions) + ' volume mean',
             line=dict(color=pal.ink2, width=1.4, dash='dot'),
             curve=curve_tag(run))
  if 'q_perp' in qs and any(base == 'q_par' for base, _ in rows):
    legend_key(fig,
               tl.html(r'$q_\perp$ part of $q_\parallel$'),
               line=dict(color=pal.ink2, width=1.6, dash='dash'),
               curve=curve_tag(run))
  return _layout(fig,
                 250 * ((len(rows) + 1) // 2) + 90,
                 pal,
                 hovermode='x unified')


def probe_note(run, cs, cmp=None, pal=LOOKS['dark']):
  """The probed cells (one, or several compared: each its letter, in its colour), and the overlay's cell nearest each
    (markdown, for the page above the probe chart)."""
  cs = list(cs)
  lines = []
  for m, c in enumerate(cs):
    b, i, j, reg, R, Z = probe_cell(run, c)
    head = '**Cell:**'
    if len(cs) > 1:
      col = pick_colour(pal, m)
      head = f'<span style="color: {col}">■</span> **Cell {pick_letter(m)}:**'
    txt = f'{head} block {b}, i = {i} (psi), j = {j} (theta): {REGION_NAME[reg]}, R = {R:.4f} m, Z = {Z:.4f} m'
    psin, lth, start = gv.cell_flux_coords(run, b, run.file_row(b, i), j)
    txt += (f', ψ<sub>N</sub> = {psin:.5f}' if np.isfinite(psin) else
            '') + (f', L<sub>θ</sub> = {lth:.4f} m from the {start}'
                   if np.isfinite(lth) else '') + '.'
    if cmp is not None:
      cb, cd = gv.nearest_cell(cmp.run, R, Z, reg)
      if cb >= 0:
        bb, ib, jb, rb, _, _ = probe_cell(cmp.run, cb)
        txt += (
            f' **Overlay** ({CMP_LEGEND}): {cmp.label}, its nearest cell: block {bb}, i = {ib}, j = {jb} '
            f'({REGION_NAME[rb]}, {cd * 1e3:.3g} mm away).')
    lines.append(txt)
  if len(cs) > 1:
    lines.append(
        'Each cell its colour (the movie\'s outline); ions dashed. Ctrl-click (⌘-click) a cell on the movie: '
        'add it or take it away; a click: that cell alone.')
  return '<br>'.join(lines)


def page_box(run, pick):
  """The gkview.BoxPick of the movie's gesture (Movie.box_pick: {'a': a cell, 'b': the opposite cell} or {'a': a
    cell, 'line': 'psi' | 'theta'}, cell_offsets order; no cell 'a': none). Its 'add' (Ctrl or Cmd held): page_boxes."""
  a = (pick or {}).get('a', -1)
  if a is None or a < 0:
    return None
  corner = probe_cell(run, a)[:3]
  if pick.get('line') in gv.BOX_LINES:
    return gv.BoxPick(corner, line=pick['line'])
  b = pick.get('b', -1)
  return gv.BoxPick(
      corner,
      probe_cell(run, b)[:3] if b is not None and 0 <= b != a else None)


def page_boxes(run, boxes, pick):
  """The boxes (gkview.BoxPick, in order) after the movie's gesture (Movie.box_pick): its box alone, or none (Esc, the
    background); with 'add' (Ctrl or Cmd held), the boxes with its box added (MAX_PICKS at most: the earliest goes),
    or taken away where it is one of them, the background leaving them as they are."""
  p, boxes = page_box(run, pick), tuple(boxes)
  if not (pick or {}).get('add'):
    return () if p is None else (p, )
  if p is None:
    return boxes
  if p in boxes:
    return tuple(b for b in boxes if b != p)
  return (boxes + (p, ))[-MAX_PICKS:]


def probe_cells_text(run, cs):
  """Probe cells (cell_offsets order) as typed: 'b,i,j; b,i,j' (the files' indices); '' for none."""
  return '; '.join(','.join(map(str, probe_cell(run, c)[:3])) for c in cs)


def box_species(bt):
  """The one species a box's quantity is of (its colour and curve switch), else None (phi, a sum over species)."""
  sp = bt.spec.get('species')
  return sp[0] if sp and len(sp) == 1 else 'ion' if bt.qty == 'mach' else None


def _block_edges(xs, where):
  """(x of the face between two neighbours of different blocks, 'b<k> | b<m>') along a profile: the first one's upper
    edge (xs: each cell's lower and upper edges' positions, (n, 2))."""
  return [(xs[n][1], f'b{where[n][0]} | b{where[n + 1][0]}')
          for n in range(len(where) - 1) if where[n][0] != where[n + 1][0]]


def box_figure(run, bts, k, pal=LOOKS['dark'], static=None):
  """The quantity across boxes of cells (gkview.BoxTraces: one, or several compared) at frame k, following the movie:
    along psi (a box of more than one row), against the distance from the separatrix along the box, and along theta
    (more than one theta cell), against the length along the box from its lower theta edge; each cell's average a dot
    and its segment from one edge value to the other a line (a jump between cells: a break), the first frame computed
    dotted, block faces dotted, the separatrix dashed. Several boxes: each its letter and colour (pick_colour, as the
    movie shades it), drawn over one another (along psi each from its own separatrix crossing, along theta each from
    its own lower edge). static: a StaticFrames: its frames' averages instead (those computed), coloured by time;
    several boxes, a row of panels each. The traces that follow the movie: gkview.box_tag(n)'s (BoxTraces.on).

    Raises:
      ValueError: no box with a profile (a box of one cell: its time traces are the probe's).
  """
  bts = list(bts)
  several = len(bts) > 1
  label, sym, unit, scale, _ = gv.quantities(run)[bts[0].qty]
  panels = [
      p for p, d in (('psi', 0), ('theta', 1))
      if any(bt.shape[d] > 1 for bt in bts)
  ]
  if not panels:
    raise ValueError(
        'a box of one cell has no profile: click the cell for its time traces')
  s = box_species(bts[0])
  named = lambda n: f'{pick_letter(n)}: {gv.box_pick_text(bts[n].pick)}'  # noqa: E731
  if several:
    titles = {
        'psi': 'along ψ: each box\'s rows (each the mean of its θ cells)',
        'theta': 'along θ: each box\'s θ cells (each the mean of its rows)'
    }
  else:
    nr, nt = bts[0].shape
    titles = {
        'psi':
        f'along ψ: each row, the mean of its {nt} θ cells'
        if nt > 1 else 'along ψ: its cells',
        'theta':
        f'along θ: each θ cell, the mean of its {nr} rows'
        if nr > 1 else 'along θ: its cells'
    }
  # static, several boxes: a row of panels per box, one radial axis down the rows
  nrows = len(bts) if static is not None and several else 1
  subs = [titles[p] for p in panels]
  if nrows > 1:
    subs = [
        f'{named(n)}, {titles[p].split(":")[0]}' for n in range(nrows)
        for p in panels
    ]
  fig = subplots(rows=nrows,
                 cols=len(panels),
                 horizontal_spacing=0.1,
                 vertical_spacing=0.3 / nrows,
                 shared_xaxes=nrows > 1,
                 subplot_titles=subs)
  plain_unit = tl.plain(f'${unit}$') if unit else ''
  seps, faces = set(), False
  for n, bt in enumerate(bts):
    row = n + 1 if nrows > 1 else 1
    col = pick_colour(
        pal, n) if several else species_colour(pal, s) if s else pal.ink2
    at = {int(f): q for q, f in enumerate(bt.frames)}
    cmd = pc.box_profiles(run, bt.qty, bt.pick)
    tag, who = gv.box_tag(n), f'{pick_letter(n)}, ' if several else ''
    shown = False  # this box named in the legend (several: on its first panel)
    for c, p in enumerate(panels, 1):
      n_along = bt.shape[0 if p == 'psi' else 1]
      if n_along < 2:  # no profile along there (a line the other way)
        continue
      if p == 'psi':
        x, V, where = bt.distance * 1e3, bt.along_psi, bt.rows
        xs, E = bt.distance_edges * 1e3, bt.psi_edges
        sides, idx = ('inner', 'outer'), 'i'
      else:
        x, V, where = bt.length, bt.along_theta, bt.cols
        xs, E = bt.length_edges, bt.theta_edges
        sides, idx = ('lower', 'upper'), 'j'
      custom = [list(w) for w in where]
      hover = (f'{who}block %{{customdata[0]}}, {idx} = %{{customdata[1]}}: '
               f'%{{y:.4g}} {plain_unit}<extra></extra>')
      if static is not None:
        ts, tu = time_unit(np.array(static.t))
        for k_, t in zip(static.frames, static.t):
          if k_ not in at:
            continue
          fig.add_trace(go.Scatter(
              x=x,
              y=V[at[k_]] * scale,
              mode='lines',
              line=dict(color=time_colour(static, t), width=1.5),
              name=f'frame {k_}',
              showlegend=False,
              customdata=custom,
              meta=dict(pgkyl=cmd.replace('{frame}', str(k_)),
                        curve=curve_tag(run, s)),
              hovertemplate=f'frame {k_} ({t * ts:.4g} {tu}), ' + hover),
                        row=row,
                        col=c)
      else:
        fig.add_trace(go.Scatter(
            x=x,
            y=V[0] * scale,
            mode='lines',
            line=dict(color=col, width=1.5, dash='dot'),
            opacity=0.6,
            name='first frame',
            showlegend=False,
            customdata=custom,
            meta=dict(pgkyl=cmd.replace('{frame}', str(int(bt.frames[0]))),
                      curve=curve_tag(run, s)),
            hovertemplate=f'frame {int(bt.frames[0])}, ' + hover),
                      row=row,
                      col=c)
        fig.add_trace(go.Scatter(
            x=gv.edge_segments(xs),
            y=gv.edge_segments(E[at[k]]) *
            scale if k in at else np.full(3 * len(x), np.nan),
            mode='lines',
            line=dict(color=col, width=1.6),
            name=f'{who}{label}: cell edges',
            showlegend=False,
            customdata=[[*w, side] for w in where for side in (*sides, '')],
            meta=dict(live=f'{tag}|{p}|edges',
                      scale=scale,
                      pgkyl=cmd,
                      curve=curve_tag(run, s)),
            hovertemplate=
            (f'{who}block %{{customdata[0]}}, {idx} = %{{customdata[1]}}, '
             f'its %{{customdata[2]}} edge: %{{y:.4g}} {plain_unit}<extra></extra>'
             )),
                      row=row,
                      col=c)
        now = V[at[k]] if k in at else np.full(len(x), np.nan)
        fig.add_trace(go.Scatter(x=x,
                                 y=now * scale,
                                 mode='markers',
                                 marker=dict(size=5, color=col),
                                 name=named(n) if several else label,
                                 showlegend=not shown,
                                 customdata=custom,
                                 meta=dict(live=f'{tag}|{p}',
                                           scale=scale,
                                           pgkyl=cmd,
                                           curve=curve_tag(run, s)),
                                 hovertemplate=hover),
                      row=row,
                      col=c)
        shown = True
      if p == 'psi' and len(x) and x.min() < 0 < x.max() and (row,
                                                              c) not in seps:
        seps.add((row, c))
        fig.add_vline(x=0.0,
                      line=dict(color=pal.muted, width=1, dash='dash'),
                      row=row,
                      col=c)
      for xe, _ in _block_edges(xs, where):
        if p == 'theta' or abs(
            xe
        ) > 1e-9:  # (along psi, the separatrix is the face between the bands)
          faces = True
          fig.add_vline(x=xe,
                        line=dict(color=col if several else pal.muted,
                                  width=1,
                                  dash='dot'),
                        row=row,
                        col=c)
  (b0, j0) = bts[0].cols[0]
  xlab = {
      'psi':
      f'distance from the separatrix along {"each" if several else "the"} box (mm)',
      'theta':
      'length along each box from its lower θ edge (m)' if several else
      f'length along the box from block {b0}, j = {j0}\'s lower edge (m)'
  }
  for c, p in enumerate(panels, 1):
    fig.update_xaxes(title_text=xlab[p], row=nrows, col=c)
  for row in range(1, nrows + 1):
    fig.update_yaxes(title_text=tl.html(tl.unit(f'${sym}$', unit)),
                     row=row,
                     col=1)
  if static is None:
    key = pal.ink2 if several else species_colour(pal, s) if s else pal.ink2
    legend_key(fig,
               'each cell: its average (dot) and its edge values (line)',
               line=dict(color=key, width=1.6),
               curve=curve_tag(run, s))
    legend_key(fig,
               f'first frame computed ({int(bts[0].frames[0])}): averages',
               line=dict(color=pal.ink2, width=1.5, dash='dot'),
               curve=curve_tag(run, s))
  elif static.rows:
    time_colourbar(fig, static)
  if seps:
    legend_key(fig,
               'separatrix',
               line=dict(color=pal.muted, width=1, dash='dash'))
  if faces:
    legend_key(fig,
               'block face',
               line=dict(color=pal.muted, width=1, dash='dot'))
  return _layout(fig,
                 380 if nrows == 1 else 300 * nrows + 80,
                 pal,
                 hovermode='closest' if static is not None else 'x unified')


def box_note(run, bts, pal=LOOKS['dark']):
  """The boxes (gkview.BoxTraces: one, or several compared, each its letter in its colour) and how their profiles are
    made (markdown, above their chart)."""
  bts = list(bts)
  span = lambda a, z: f'{a}' if a == z else f'{a}–{z}'  # noqa: E731
  lines = []
  for n, bt in enumerate(bts):
    nr, nt = bt.shape
    pick = bt.pick
    what = (
        f'{gv.box_pick_text(pick)}, the whole {"ψ" if pick.line == "psi" else "θ"} line through block '
        f'{pick.corner[0]}' if pick.line else f'{gv.box_pick_text(pick)}')
    bands = []
    for b, i in bt.rows:
      if not bands or bands[-1][0] != b:
        bands.append([b, i, i])
      bands[-1][2] = i
    cols = []
    for b, j in bt.cols:
      if not cols or cols[-1][0] != b:
        cols.append([b, j, j])
      cols[-1][2] = j
    head = (
        f'<span style="color: {pick_colour(pal, n)}">■</span> **Box {pick_letter(n)}:**'
        if len(bts) > 1 else '**Box:**')
    lines.append(
        f'{head} {what}: {nr} × {nt} cells; rows (ψ, the files\' i): ' +
        ', '.join(f'block {b} {span(a, z)}' for b, a, z in bands) +
        '; θ cells (j): ' + ', '.join(f'block {b} {span(a, z)}'
                                      for b, a, z in cols) + '.')
  whose = ' Their' if len(bts) > 1 else ' Its'
  return '<br>'.join(lines) + whose + (
      ' profiles are postgkyl\'s (gk_box_profiles; click a curve for the command): along ψ each row is the '
      'volume mean (∫J dx) of its θ cells, along θ each θ cell the volume mean of its rows; a line one cell wide '
      'shows its cells\' own averages. Beside each average (a dot), its edge values (a line from one edge to the '
      'other): the same means of the cells\' face means, so a jump between two cells shows as a break. Values '
      'whatever the toolbar\'s mode, at the movie\'s frames; n and φ are the cell averages the movie shows, T, '
      'u<sub>∥</sub> and the Mach number postgkyl\'s (of its DG quantity: close to the movie\'s ratios of '
      'cell-averaged moments). The overlay run is not drawn here. Alt-drag on the movie: another box; Alt-click: a '
      'cell\'s ψ line, Alt-Shift-click its θ line; with Ctrl (⌘) held as well, the box is added to the ones shown '
      '(or taken away if it is one); Esc or an Alt-click on the background: no box.'
  )


def page_png(fig):
  """A matplotlib figure as the notebook shows one (marimo's own rendering: twice its dpi, cut to what it draws), and
    its width on the page in px (100 per inch, as marimo sizes it): for mo.image, which the page fetches once as a
    file instead of the whole picture inside each output that shows it."""
  import io
  buf = io.BytesIO()
  dpi = fig.dpi * 2
  fig.savefig(buf, format='png', bbox_inches='tight', dpi=dpi)
  png = buf.getvalue()
  return png, round(int.from_bytes(png[16:20], 'big') * 100 / dpi)


# --------------------------------------------------------------------------------------------------- exports
def save_figure(fig, path, dpi=200):
  """Write a matplotlib figure by the path's extension (png / pdf / svg; a slide's PNG at SLIDE_DPI); the SVG names
    each theme font first and the stand-in it was drawn in after it (map_figure's fig.gkv_fonts), so PowerPoint
    uses the real font where it is installed. Returns the path."""
  ext = os.path.splitext(path)[1].lower().lstrip('.')
  with plt.rc_context({'svg.fonttype': 'none', 'pdf.fonttype': 42}):
    fig.savefig(path,
                dpi=(SLIDE_DPI if getattr(fig, 'gkv_slide', None) else dpi)
                if ext == 'png' else None,
                format=ext)
  if ext == 'svg':
    txt = open(path).read()
    for drawn, real in getattr(fig, 'gkv_fonts', {}).items():
      txt = txt.replace(f"'{drawn}'",
                        f"'{real}', '{drawn}'").replace(f'"{drawn}"',
                                                        f'"{real}", "{drawn}"')
    open(path, 'w').write(txt)
  return path


def render_movie(run,
                 summ,
                 frames,
                 qty,
                 mode,
                 log,
                 zoom,
                 pal,
                 path,
                 fps=10,
                 progress=None,
                 title='',
                 blocks=None,
                 slide=None,
                 background=None,
                 mirror=False,
                 layers=Layers(),
                 drifts=None,
                 box=None):
  """An MP4 of the map over the given frame numbers, one colour scale for all of them, the time and frame on each.
    H.264 from imageio-ffmpeg's ffmpeg (the system ffmpeg has no H.264 encoder). progress(iterable, total) wraps the
    loop. slide, background, mirror, layers, box: map_figure's (frames drawn at 110 dpi x 1.5 for a slide). drifts: a
    DriftLayer (one key for every frame), or None. Returns the path."""
  import imageio_ffmpeg
  allf = [int(k) for k in summ['frames']]
  rows = [allf.index(k) for k in frames]
  label, sym, unit, scale_, kind = gv.quantities(run)[qty]
  V = mode_values(summ[f'fld|{qty}'].astype(np.float64), rows, mode, kind,
                  scale_)
  sel = shown_blocks(run, blocks)
  if len(sel) < run.nb:  # one colour scale over the chosen blocks' cells
    V = V[:, gv.region_cells(run, sel)]
  scale = fixed_scale(run,
                      V,
                      qty,
                      mode,
                      log,
                      step_first=(mode == 'step' and rows[0] == 0))
  ts, tu = time_unit(summ['t'])
  fr0 = gv.frame(run, allf[0])
  writer = None
  try:
    it = progress(list(zip(frames, rows)), len(frames)) if progress else zip(
        frames, rows)
    for k, row in it:
      fig = map_figure(
          run,
          gv.frame(run, k),
          fr0,
          qty,
          mode,
          False,
          log,
          None,
          zoom,
          pal=pal,
          fr_prev=gv.frame(run, allf[max(row - 1, 0)]),
          scale=scale,
          blocks=blocks,
          title=f'{title}   t = {summ["t"][row] * ts:.4g} {tu}   (frame {k})',
          slide=slide,
          background=background,
          mirror=mirror,
          layers=layers,
          drifts=None if drifts is None else (drifts, k),
          box=box)
      if slide:
        fig.set_dpi(165)  # 1980 px across a full-width slide
      fig.canvas.draw()
      img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
      plt.close(fig)
      h, w = img.shape[:2]
      img = np.pad(img, ((0, h % 2), (0, w % 2), (0, 0)),
                   mode='edge')  # yuv420p needs even sizes
      if writer is None:
        writer = imageio_ffmpeg.write_frames(path, (img.shape[1], img.shape[0]),
                                             fps=fps,
                                             codec='libx264',
                                             pix_fmt_out='yuv420p',
                                             quality=8,
                                             macro_block_size=1)
        writer.send(None)
      writer.send(np.ascontiguousarray(img))
  finally:
    if writer is not None:
      writer.close()
  return path


# ---------------------------------------------------------------------------------------------- live updates
def _axis_key(ref):
  """'y3' -> 'yaxis3' (a trace's axis reference -> its layout key)."""
  return ref[0] + 'axis' + ref[1:]


def _far_out_kept(ext, upper):
  """The extreme over the frames whose own extreme ext is not far out (Tukey: beyond 3 interquartile ranges past
    the quartile): a few frames standing far from the rest (a start-up transient) do not set the axis."""
  q1, q3 = np.percentile(ext, [25, 75])
  keep = ext <= q3 + 3 * (q3 - q1) if upper else ext >= q1 - 3 * (q3 - q1)
  return float(ext[keep].max() if upper else ext[keep].min())


def _is_measured(tr):
  return 'experiment' in (_tag(tr) or ())


def _measured_span(lo, hi, points):
  """[lo, hi], the span of an axis's curves, widened to the measured points (value, error bar). Not to a point whose
    bar is longer than that span: it could be anywhere on the axis, and would stretch it for nothing."""
  kept = [
      v for v, bar in points
      if np.isfinite(v) and not bar > hi - lo  # (no bar, nan: kept)
  ]
  return min([lo, *kept]), max([hi, *kept])


def mark_off_scale(fig, key):
  """A small arrowhead at the edge of the y axis key's panel over (under) each measured point outside the axis's
    range, its value on hover (modifies fig): it goes with its curve."""
  lo, hi = fig.layout[key].range
  for tr in fig.data:
    if not (_axis_key(tr.yaxis or 'y') == key and _is_measured(tr)
            and tr.mode == 'markers'):
      continue
    for i, (x, v) in enumerate(zip(tr.x, tr.y)):
      if not np.isfinite(v) or lo <= v <= hi:
        continue
      up = v > hi
      note = tr.customdata[i][1] if tr.customdata is not None else ''
      fig.add_annotation(x=x,
                         y=1 if up else 0,
                         xref=tr.xaxis or 'x',
                         yref=f'{tr.yaxis or "y"} domain',
                         yanchor='top' if up else 'bottom',
                         text='▲' if up else '▼',
                         hovertext=f'{tr.name}: {v:.3g} {note} (off this axis)',
                         showarrow=False,
                         name=curve_label(_tag(tr)),
                         font=dict(color=tr.marker.color, size=9))


def _live_range(lo, hi, other, extra, tozero, points):
  """A live axis's range: the frames' span lo..hi, widened to hold the axis's other curves, extra (one frame's
    values) and the measured points (_measured_span), and to 0 (tozero); padded 5 %, but at a 0 it reaches."""
  o = np.r_[np.ravel(other), np.ravel(extra)]
  o = o[np.isfinite(o)]
  if len(o):
    lo, hi = min(lo, float(o.min())), max(hi, float(o.max()))
  lo, hi = _measured_span(lo, hi, points)
  if tozero:
    lo, hi = min(lo, 0.0), max(hi, 0.0)
  pad = 0.05 * (hi - lo) if hi > lo else max(abs(hi) * 0.05, 1e-30)
  return [lo if (tozero and lo == 0) else lo - pad, hi + pad]


def live_spec(fig, summ, frames=None, shown=None):
  """What a LivePlot (movie_widget.py) changes per frame while the movie plays, read from the figure's tags:
    traces with meta {'live': a per-frame summary key, 'scale'} (their y at every frame), shapes named 'cursor-x' /
    'cursor-y' (the frame's time, in the figure's unit layout.meta.tscale) and 'lam|<target>' (its lambda_q; drawn
    at op, transparent where undefined). So that the axes hold still while the curves and lines move (modifies fig):
    each axis a live trace is on gets a fixed range spanning it over frames (the movie's; default every frame),
    leaving out frames that stand far out (_far_out_kept), and the axis's other curves (the first frame dotted; the
    measured points, but a too uncertain one is marked at the axis's end: _measured_span, mark_off_scale): base, by
    axis; over[j]: frame j runs past such an axis, fit[j] (str(j)): the ranges that hold it too, which the page sets
    while paused there (the figure is drawn with those of the frame shown). Each axis a live shape moves along, where some frame's position lies
    outside the curves (plotly's autorange counts shapes, so that frame's figure would have other axes), gets one
    spanning the curves and every position."""
  import base64
  import warnings
  allf = [int(k) for k in summ['frames']]
  span = [
      allf.index(int(f))
      for f in (frames if frames is not None else allf) if int(f) in allf
  ] or list(range(len(allf)))
  tscale = (fig.layout.meta or {}).get('tscale', 1.0)
  traces, shapes, live, other, measured = [], [], {}, {}, {}
  for i, tr in enumerate(fig.data):
    m = tr.meta if isinstance(tr.meta, dict) else None
    if m and m.get(
        'live') and m['live'] in summ:  # a meta may hold only a pgkyl command
      Y = np.asarray(summ[m['live']], dtype=float)
      if m.get('keep') is not None:  # the rows of the chosen blocks
        Y = Y[:, m['keep']]
      Y = np.ascontiguousarray(Y * m.get('scale', 1.0), dtype=np.float32)
      traces.append(
          dict(index=i,
               n=int(Y.shape[1]),
               y=base64.b64encode(Y.tobytes()).decode('ascii')))
      live.setdefault(_axis_key(tr.yaxis or 'y'), []).append(Y.astype(float))
  for i, tr in enumerate(fig.data):
    key = _axis_key(tr.yaxis or 'y')
    if tr.type == 'scatter' and key in live and tr.y is not None and i not in [
        t['index'] for t in traces
    ]:
      y = np.asarray(tr.y, dtype=float).ravel()
      if _is_measured(tr):
        bar = tr.error_y.array
        measured.setdefault(key, []).extend(
            zip(y,
                np.zeros(len(y)) if bar is None else np.asarray(bar, float)))
      else:
        other.setdefault(key, []).append(y)
  over = np.zeros(len(allf), dtype=bool)
  base, fit = {}, {}
  at = allf.index(
      int(shown)) if shown is not None and int(shown) in allf else None
  for key, Ys in live.items():
    ax = fig.layout[key]
    if ax.range is not None or not span:  # (no frame at all, the empty run: nothing to span)
      continue
    log, tozero = ax.type == 'log', ax.rangemode == 'tozero'
    A, o = np.hstack(Ys), np.concatenate(other.get(key, [np.array([])]))
    with np.errstate(divide='ignore',
                     invalid='ignore'), warnings.catch_warnings():
      warnings.simplefilter('ignore',
                            RuntimeWarning)  # a frame with no finite value
      if log:
        A, o = np.where(A > 0, np.log10(A), np.nan), np.log10(o[o > 0])
      hi_f, lo_f = np.nanmax(A[span], axis=1), np.nanmin(A[span], axis=1)
    hi_f, lo_f = hi_f[np.isfinite(hi_f)], lo_f[np.isfinite(lo_f)]
    if not len(hi_f):
      continue
    frames_span = (_far_out_kept(lo_f,
                                 upper=False), _far_out_kept(hi_f, upper=True))
    pts = () if log else measured.get(
        key, ())  # (a log axis's measured points stay the chart's own to place)
    rng = base[key] = _live_range(*frames_span, o, (), tozero and not log, pts)
    with np.errstate(invalid='ignore'):
      past = ((A < rng[0]) | (A > rng[1])).any(axis=1)
    for j in np.flatnonzero(past):
      fit.setdefault(str(j), {})[key] = _live_range(*frames_span, o, A[j],
                                                    tozero and not log, pts)
    over |= past
    shown_rng = fit.get(str(at), {}).get(key, rng)
    fig.layout[key].update(range=shown_rng, autorange=False)
    if key in measured:
      mark_off_scale(fig, key)
  moves = {}
  for i, sh in enumerate(fig.layout.shapes or ()):
    if sh.name in ('cursor-x', 'cursor-y'):
      vals, axis = summ['t'] * tscale, sh.name[-1]
    elif sh.name and sh.name.startswith(
        ('lam|', 'cmp|lam|')) and sh.name in summ:
      vals, axis = summ[sh.name], 'x'
    else:
      continue
    op = sh.opacity if sh.opacity else 1.0  # 0: hidden at the figure's frame only
    shapes.append(
        dict(index=i,
             axis=axis,
             op=float(op),
             v=[float(v) if np.isfinite(v) else None for v in vals]))
    ref = sh.xref if axis == 'x' else sh.yref
    if ref and ' ' not in ref and ref != 'paper':
      moves.setdefault(_axis_key(ref), []).append(np.asarray(vals, dtype=float))
  for key, arrs in moves.items():
    ax = fig.layout[key]
    if ax.range is not None or ax.type == 'log':
      continue
    ref, along = key[0] + key[5:], key[0]  # 'xaxis2' -> 'x2', 'x'
    data, markers = [], False
    for tr in fig.data:
      if (getattr(tr, f'{along}axis') or along) == ref and getattr(
          tr, along) is not None:
        c = np.asarray(getattr(tr, along), dtype=float).ravel()
        c = np.sort(c[np.isfinite(c)])
        if tr.type == 'heatmap' and len(
            c) > 1:  # its cells reach half a cell past the end centres
          c = np.r_[c[0] - (c[1] - c[0]) / 2, c, c[-1] + (c[-1] - c[-2]) / 2]
        data.append(c)
        markers |= 'markers' in (getattr(tr, 'mode', None) or '')
    v = np.concatenate(arrs)
    v, d = v[np.isfinite(v)], np.concatenate(data) if data else np.array([])
    # a line on or near the curves' end widens the axis too (by half its width): inside = 1 % of the span clear
    clear = 0.01 * (d.max() - d.min()) if len(d) else 0.0
    if not len(v) or not len(d) or (v.min() > d.min() + clear
                                    and v.max() < d.max() - clear):
      continue
    lo, hi = min(v.min(), d.min()), max(v.max(), d.max())
    pad = 0.05 * (
        hi - lo
    ) if markers else 0.0  # plotly pads an axis with markers on it, not one with lines only
    fig.layout[key].update(range=[float(lo - pad),
                                  float(hi + pad)],
                           autorange=False)
  # the overlay's frame matched to each of the first run's (pgkyl commands of its curves), -1 where none
  cmp_frames = ([int(summ.b['frames'][j]) if j >= 0 else -1
                 for j in summ.idx] if isinstance(summ, gv.Compared) else None)
  return dict(frames=allf,
              traces=traces,
              shapes=shapes,
              over=[int(v) for v in over],
              base=base,
              fit=fit,
              cmp_frames=cmp_frames)
