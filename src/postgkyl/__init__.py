"""postgkyl -- a small, layered post-processing library for Gkeyll data.

Public surface (the facade). The golden script::

    import postgkyl as pg
    pg.load('elc_M0_0.gkyl').interpolate().select(z0=0.0).plot()

The facade is **pure re-export** -- every public name is defined in the layer that
owns it and simply gathered here:

    load, GData, GDataGroup            <- api/       (fluent surface)
    collect, evaluate, relchange, sort <- api/       (module-level multi-dataset
                                                      verbs with no single ``self``)
    plot, animate, plotly,             <- render/    (canonical render callables)
    plotly_animate, pyvista
    group_blocks                     <- gdatastate/ (multiblock family partition)
    info                             <- operations/ (the info verb, one-or-many)
    integrate                        <- operations/ (grid integral, via Gkeyll)
    average, fluctuation             <- operations/ (mean over directions, and the
                                                      field minus that mean)
    interpolate, select              <- operations/ (functional verb spellings)
    map_to_torus_rz, map_to_torus_3d,         <- operations/ (coordinate mapping)
    map_to_torus_phitheta, resolve_geometry
    represent, apply                 <- operations/ (value_form verbs)
    available_evaluate_operators     <- operations/ (``evaluate``'s RPN token vocabulary)
    save                             <- io/        (file output)
    gk                              <- diagnostics/ (equation namespace)
    version_report                    <- _version.py  (``pgkyl --version``'s
                                                      commit/build-info report)

Every computational fluent ``GData`` method delegates to one of these
``operations`` functions, so ``pg.select(a, z0=0.0)`` and
``a.select(z0=0.0)`` are the same call -- the functional and fluent spellings
can never drift apart. ``GData.load(...)`` is the one lifecycle method: it
loads a literal file into an existing object and returns that same object for
chaining. The rest of the
domain-independent ``operations`` verb inventory (``fft``, ``magsq``, ``mask``,
``val2coord``, ``extract_input``, ``fit``, ``differentiate``, ``integrate``,
``map``, plus ``grid`` -- see ``api/gdata.py`` for why ``grid`` has no fluent
spelling) is reachable as a ``GData`` fluent method and via
``postgkyl.operations.<verb>``; this facade does not additionally promote each one to
a bare top-level name (one home per verb-vocabulary fact, not three).

Architecture (strict, cycle-free DAG; see REFACTOR_GKEYLL_FFI.md)::

    floor      gpython/    compiled _gpython extension -> libg0core.so (the only foreign code)
    leaves     numerics/   (pure NumPy; imports nothing internal)
    engine     dg/         interpolation bridge + modal ops -> gpython
    leaves     io/         readers (C-native first)    -> gpython
    container  gdatastate/ GDataState {gkyl|numpy} backend
    seam       operations/ one verb each
    backend    render/     Matplotlib, Plotly, PyVista
    fluent     api/        GData(GDataState) + operators   <- above operations
    facade     __init__    re-exports only
"""

from postgkyl.gdata import GData, load, GDataGroup, collect, evaluate, relchange, sort
from postgkyl.operations import (
    activate,
    apply,
    available_evaluate_operators,
    average,
    differentiate,
    eval_at_coord_proj,
    extract_input,
    fft,
    fit,
    fluctuation,
    grid,
    growth,
    frequency,
    info,
    integrate,
    interpolate,
    local_poly,
    magsq,
    units,
    map,
    map_interp,
    mask,
    print,
    represent,
    select,
    val2coord,
)
from postgkyl.operations import (Geometry, RzProjection, TorusProjection,
                                 PhiThetaProjection, resolve_geometry,
                                 map_to_torus_rz, resolve_rz_projection,
                                 map_to_torus_3d, resolve_torus_projection,
                                 map_to_torus_phitheta,
                                 resolve_phitheta_projection)
from postgkyl.render import animate, plot, plotly, plotly_animate, pyvista
from postgkyl.gdatastate import group_blocks
from postgkyl.cli_spec import hidden
from postgkyl.io import save
from postgkyl.diagnostics import gk
from postgkyl.diagnostics.multib import topo as multib_topo
from postgkyl._version import version_report

__version__ = "2.0.0"

hidden("collection helper is a Python API, not a pipeline command")(
    group_blocks)

__all__ = [
    "multib_topo", "GData", "load", "GDataGroup", "plot", "group_blocks",
    "info", "print", "integrate", "interpolate", "local_poly", "select",
    "average", "fluctuation", "eval_at_coord_proj", "fft", "magsq", "units",
    "mask", "grid", "val2coord", "extract_input", "fit", "growth", "frequency",
    "differentiate", "map", "map_interp", "represent", "apply", "Geometry",
    "RzProjection", "TorusProjection", "PhiThetaProjection", "map_to_torus_rz",
    "resolve_rz_projection", "map_to_torus_3d", "resolve_torus_projection",
    "map_to_torus_phitheta", "resolve_phitheta_projection", "resolve_geometry",
    "save", "collect", "evaluate", "relchange", "animate", "plotly_animate",
    "sort", "activate", "available_evaluate_operators", "plotly", "pyvista",
    "gk", "__version__", "version_report"
]
