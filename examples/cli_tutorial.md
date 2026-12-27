# `pgkyl` CLI tutorial

Every command below is real: it runs against fixture files under
`tests/test_data/` -- Gkeyll outputs committed in one directory per
simulation, a few under `tests/test_data/generated/` synthesized by
`tests/generate_test_data.py`
(run once, or on the first `pytest` invocation, which does it automatically)
-- and `tests/test_examples.py` replays each one (via `click.testing.CliRunner`,
from the repository root) as a regression check. If the CLI's surface ever
changes in a way that breaks one of these commands, that test fails -- this
file cannot silently drift out of date the way a hand-maintained tutorial can.

Follow [Developer installation](../docs/source/installation.md#developer-installation),
then run any line yourself from the repository root. For the
`tests/test_data/generated/` fixtures, first run `python tests/generate_test_data.py`.

## 1. Inspect a file

`info` shows the current dimensions, components, grid, value range, and
effective DG basis/order. Its metadata sources section separates the original
`.gkyl` file header and metadata (with original key names) from explicit load
overrides, inferred defaults, and identity parsed from the filename. For example,
a file with `basisType` and `polyOrder` but no `value_form` is assumed to contain
modal coefficients; `info` labels that assumption as inferred. Source metadata
describes the file at load time, even after transformations change the dataset.

```bash
pgkyl tests/test_data/rt_gk_tcv_iwl_adapt_source_1x2v_p1/rt_gk_tcv_iwl_adapt_source_1x2v_p1-ion_HamiltonianMoments_250.gkyl info
```

`print` displays stored values with 16-digit precision and singleton
dimensions squeezed. For DG files, these are modal coefficients; run
`interpolate` first to print field values. Use `--grid` (or `-g`) to print
each grid axis, or `--use TAG` to print only datasets with that tag.
Printing leaves the datasets available for the rest of the chain.

```bash
pgkyl tests/test_data/generated/energy_dynvec.gkyl print
pgkyl tests/test_data/generated/distf_p2_0.gkyl interpolate print
pgkyl tests/test_data/generated/distf_p2_0.gkyl print --grid
pgkyl tests/test_data/generated/energy_dynvec.gkyl --tag energy print --use energy
```

## 2. The chain: interpolate -> select -> plot

Raw `.gkyl` files hold DG *coefficients*; `interpolate` bridges them onto a
uniform mesh of plain values, `select` narrows down to one component (or one
coordinate slice), and `plot` renders it. Boolean options default to `False`
and imply `True` when supplied without a value; an explicit `True` or `False`
is also accepted. The CLI mirrors the Python API exactly. A default-on
behavior therefore has a negative, default-`False` API parameter and CLI
name, so `no_show=False` / `--no_show False` displays a Matplotlib plot while
`--no_show` (or `--no_show True`) runs headless. `--saveas` writes a
PNG.

```bash
pgkyl tests/test_data/rt_gk_tcv_iwl_adapt_source_1x2v_p1/rt_gk_tcv_iwl_adapt_source_1x2v_p1-ion_HamiltonianMoments_250.gkyl \
    interpolate select --comp 0 plot --no_show --saveas out.png
```

Any unambiguous command-name prefix is accepted as a spelling-only alias
(`interp` -> `interpolate`, `sel` -> `select`):

```bash
pgkyl tests/test_data/rt_gk_tcv_iwl_adapt_source_1x2v_p1/rt_gk_tcv_iwl_adapt_source_1x2v_p1-ion_HamiltonianMoments_250.gkyl \
    interp sel --comp 0 info
```

## 3. Discontinuity-preserving plots with `local_poly`

`interpolate` produces a continuous refined mesh; `local_poly` instead
evaluates the DG polynomial cell-by-cell and splices a NaN at every
inter-cell interface, so a plot shows genuine discontinuities instead of
smoothing over them -- useful for shocks or anything with jumps at cell
boundaries.

```bash
pgkyl tests/test_data/generated/distf_p2_0.gkyl \
    local_poly select --z1 0.0 --z2 0.0 plot --no_show --saveas out.png
```

## 4. DynVector inspection and `fit`

`.gkyl` files without a spatial grid (diagnostics like a field-energy history)
are DynVectors: `info` summarizes the data, and `fit` fits a model to it (here,
a straight line to the series vs. time -- a basic fit, not an exponential growth-rate measurement).

```bash
pgkyl tests/test_data/generated/energy_dynvec.gkyl info
pgkyl tests/test_data/generated/energy_dynvec.gkyl fit --fit_type linear
```

## 5. Combining datasets: `evaluate`

`evaluate` runs a Reverse Polish Notation expression over every dataset
currently loaded: `fN` refers to the `N`-th one in load order (`f` alone
means `f0`), so `"f0 f1 -"` subtracts the second dataset from the first --
e.g. two frames of the same field, to see how it changed between them.
(`fN[c]` selects component `c` of dataset `N`; don't confuse that with
indexing datasets themselves -- there is no `f[N]` form.) Data must be
`interpolate`d first, same as `select`/`plot`.

```bash
pgkyl tests/test_data/generated/distf_p2_0.gkyl tests/test_data/generated/distf_p2_1.gkyl \
    interpolate evaluate "f0 f1 -" info
```

## 6. Setting datasets aside: `activate`

Every command applies to every loaded dataset. That is wrong for a dataset
that only serves as an option of another command, such as the weight of a
weighted average: it would be averaged and plotted too, and a second
weighted step would silently use the already-averaged weight. `activate
--tags` keeps only the datasets with those tags in the working set; the
others are set aside, skipped by later commands but still found by tag.
Here the electron density, tagged `weight`, weights its own y-z average
(a density-weighted average), and only the averaged data is left:

```bash
pgkyl tests/test_data/rt_gk_tcv_nt_iwl_3x2v_p1/rt_gk_tcv_nt_iwl_3x2v_p1-elc_M0_5.gkyl --tag weight \
    tests/test_data/rt_gk_tcv_nt_iwl_3x2v_p1/rt_gk_tcv_nt_iwl_3x2v_p1-elc_M0_5.gkyl \
    activate --tags default average --dims 1,2 --weight weight info
```

A bare `activate` makes every loaded dataset active again.

## 7. Gyrokinetics: pre-named quantities and distribution functions

`gk_load_quantity` loads one of a registry of named gyrokinetic
quantities (listed in its generated `--quantity` choices) straight from a simulation's naming convention --
no manual file paths. `--name` is the simulation's *name prefix* (not a path);
`--path` is the directory to look in.

```bash
pgkyl gk_load_quantity --help
pgkyl gk_load_quantity --quantity geo_int_jacobtot_inv --species "" \
    --name rt_gk_tcv_iwl_1x2v_p1 --path tests/test_data/rt_gk_tcv_iwl_1x2v_p1 info
```

`gk_load_distf` reconstructs a full distribution function from the saved
`Jf`-times-Jacobian(s) files (here `--name` *does* include the directory, since
the simulation name itself includes the directory):

```bash
pgkyl gk_load_distf --name tests/test_data/rt_gk_tcv_iwl_1x2v_p1/rt_gk_tcv_iwl_1x2v_p1 \
    --species elc --frame 250 \
    --jacobtot_inv_file tests/test_data/rt_gk_tcv_iwl_1x2v_p1/rt_gk_tcv_iwl_1x2v_p1-geo_int_jacobtot_inv.gkyl \
    info
```

## 8. Map a field to R-Z

`map_to_torus_rz` is an equation-independent mapping: it interpolates one raw DG component and
maps it onto the physical poloidal plane. Geometry is inferred from the
field's filename, preferring nodal geometry and falling back to modal
`mapc2p` geometry. The CLI and Python calls below use the same operation and
defaults:

```bash
pgkyl tests/test_data/rt_gk_tcv_nt_iwl_3x2v_p1/rt_gk_tcv_nt_iwl_3x2v_p1-elc_M0_5.gkyl \
    map_to_torus_rz --nz_interp 2 info
```

```python
import postgkyl as pg

data = pg.load(
    "tests/test_data/rt_gk_tcv_nt_iwl_3x2v_p1/rt_gk_tcv_nt_iwl_3x2v_p1-elc_M0_5.gkyl"
)
mapped = pg.map_to_torus_rz(data, nz_interp=2)
```

## 9. Saving to another format

`save` writes the current dataset(s) out as `gkyl`/`txt`/`npy`/`vtk`.

```bash
pgkyl tests/test_data/generated/distf_p2_0.gkyl save --out_name distf --extension npy
```

## 10. One API-derived command inventory

Every loaded file becomes a dataset in the current chain. The command list is
compiled from the script API, so `--help` is the authoritative inventory and
every Python underscore remains an underscore in the CLI.

```bash
pgkyl --help
```

## 11. One isosurface with Plotly or PyVista

Use the generated `tests/test_data/generated/gaussian_volume.gkyl` fixture
(run `python tests/generate_test_data.py` if needed). Its density is
`exp(-(x² + 2y² + 0.5z²))`; `--clevels 0.5` selects just the density-0.5
ellipsoid. The Python equivalent is `clevels="0.5"`. Explicit levels override
the automatic surface count (`surface_count` for Plotly, `contour_levels`
for PyVista).

Plotly saves an interactive HTML figure:

```bash
pgkyl tests/test_data/generated/gaussian_volume.gkyl interpolate \
    plotly --clevels 0.5 --opacity 1.0 --background light \
    --title 'Gaussian density = 0.5' --saveas gaussian_isosurface.html
```

PyVista saves a screenshot (a working OpenGL context is required):

```bash
pgkyl tests/test_data/generated/gaussian_volume.gkyl interpolate \
    pyvista --clevels 0.5 --no_show --no_spin --theme document \
    --title 'Gaussian density = 0.5' --saveas gaussian_isosurface.png
```

Omit `--no_show` from the PyVista command to open an interactive window.
Use contour mode for this example; `--clevels` cannot be combined with `--volume`.

## 11. Comparing two simulations: `compare_sims`

`compare_sims` finds the output quantities two simulation directories share,
ranks them by how much they differ, and plots the biggest differences --
always including anything named in `--must_include`.
`tests/test_data/generated/compare_sims/{baseline,candidate}/toy_sim` is a
toy two-quantity sim pair (run `python tests/generate_test_data.py` if
needed): `field_energy` differs between the two, `elc_integrated_moms`
does not.

```bash
pgkyl compare_sims --path0 tests/test_data/generated/compare_sims/baseline/toy_sim \
    --path1 tests/test_data/generated/compare_sims/candidate/toy_sim \
    --must_include field_energy -l 'before,after' --out_dir /tmp/compare_sims_tutorial
```

`-l`/`--labels` takes the two legend labels for `path0`/`path1` as one
comma-separated string (there is no way to place it between the two paths
the way `load`'s own `-l` sits right after its file, since `compare_sims` is
a single chained command, not two). For a multi-component quantity (e.g.
`elc_integrated_moms`'s three moments), each label gets a `_c<i>` suffix per
component (`before_c0`, `before_c1`, ...) so every subplot stays
distinguishable; a single-component quantity like `field_energy` keeps the
plain label.

`--z0`..`--z5` reduce a 3-D+ field the same way `select`'s selectors do; any
axis left unpinned is pinned automatically instead, at the point where the
two sims differ most, along whichever directions the difference itself
changes fastest there -- so a 3-D, 4-D, 5-D, or 6-D field always plots with
no selectors at all. `--batch` runs the same comparison across every
simulation two directories-of-sims
share (e.g. a CI run's accepted-vs-candidate trees) -- `path0`/`path1` are
now each a directory holding one subdirectory per simulation, and each
pair's figures go to their own subfolder:

```bash
pgkyl compare_sims --path0 tests/test_data/generated/compare_sims/baseline \
    --path1 tests/test_data/generated/compare_sims/candidate --batch \
    --out_dir /tmp/compare_sims_batch_tutorial
```

By default every figure is collected into one combined, multi-page PDF, with
a title page naming the compared directories so the PDF is self-contained
(`--format` is then unused). `--out_dir` is optional; omitting it writes the
PDF directly in the current directory as `postgkyl_compare_sims.pdf`, unless
`--pdf_name` gives it another name:

```bash
pgkyl compare_sims --path0 tests/test_data/generated/compare_sims/baseline/toy_sim \
    --path1 tests/test_data/generated/compare_sims/candidate/toy_sim \
    --pdf_name toy_sim_comparison.pdf
```

`compare_sims` keeps at most six panels (two rows by three columns) on each
figure. Complete components continue on numbered PDF pages when needed;
`--diff` panels count toward the six. `--fig_per_quantity` restores the
unlimited, single-figure layout for each quantity (or multiblock patch).
The combined PDF's title page lists the page number or range for each
simulation.

`--file_per_fig` opts into individual image files instead, ignoring
`--pdf_name`. A quantity needing multiple figures gets `_p1`, `_p2`, ...
file suffixes; an unsplit quantity keeps its original filename. Without
`--out_dir`, these go under
`./postgkyl_compare_sims/` in the current directory:

```bash
pgkyl compare_sims --path0 tests/test_data/generated/compare_sims/baseline/toy_sim \
    --path1 tests/test_data/generated/compare_sims/candidate/toy_sim \
    --file_per_fig --out_dir /tmp/compare_sims_tutorial
```

Use `--fig_per_quantity` with either output mode to keep all components
of each quantity in one figure.

`--diff` additionally plots `baseline - candidate`: one more
overlay-adjacent panel per component for a dynvector, or one more
side-by-side panel per component -- with its own independent color scale --
for a 2-D field. Labeled `"<label0> - <label1>"` for a single-component
quantity, or `"<label0>_c<i> - <label1>_c<i>"` per component for a
multi-component one:

```bash
pgkyl compare_sims --path0 tests/test_data/generated/compare_sims/baseline/toy_sim \
    --path1 tests/test_data/generated/compare_sims/candidate/toy_sim \
    --must_include field_energy -l 'before,after' --diff \
    --out_dir /tmp/compare_sims_tutorial
```

By default the CLI prints a one-line-per-sim summary (quantities plotted,
quantities skipped, output directory), not the full per-quantity report --
a sim with many quantities can produce a report hundreds of lines long.
`-v`/`--verbose` prints the full report instead:

```bash
pgkyl compare_sims --path0 tests/test_data/generated/compare_sims/baseline/toy_sim \
    --path1 tests/test_data/generated/compare_sims/candidate/toy_sim \
    --must_include field_energy --verbose --out_dir /tmp/compare_sims_tutorial
```

## See also

- `pgkyl --help` lists every registered command, grouped by section
  (Verbs / Diagnostics / Render / Utility).
- `pgkyl <command> --help` documents that command's options -- most carry a
  worked example in their docstring, e.g. `pgkyl local_poly --help`.
- `examples/scripts/` is the Python-script equivalent of this tutorial (the
  fluent `GData` API instead of the chained CLI).
