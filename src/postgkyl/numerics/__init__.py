"""Pure NumPy/SciPy helpers -- no internal imports (the leaf-most layer)."""

from .idx_parser import idx_parser, is_index
from .elementwise import grids_compatible, grid_is_prefix
from .calculus import integrate
from .mag_sq import mag_sq
from .rel_change import rel_change
from .diff_metrics import max_abs_rel_diff
from .rotation_matrix import rotation_matrix
from .fft import fft, init_polar, polar_isotropic
from .fourier import (COMPLEX_PARTS, axis_edges, complex_from_pairs, fourier,
                      pairs_from_complex, uniform_axis)
from .fit import (
    FIT_FUNCTIONS,
    FIT_NDIM,
    RPN_OPERATORS,
    RPN_FUNCTIONS,
    linear,
    quadratic,
    plane,
    quadratic2d,
    exp_plateau,
    gaussian,
    power,
    sinusoid,
    tanh_transition,
    exp2,
    rpn_param_names,
    rpn_ndim,
    fit_evaluate,
    fit_model,
    fit_best_model,
    fit_coefficients,
    fit,
    auto_guess,
    fit_best_window,
)
from .filters import fft_filtering, butter_filtering
from .ev_ops import cmds as ev_cmds
from .grid_centering import gauss_points, nodal_to_cell_centered_grid
from .downsample import downsample
from .natural_sort import natural_sort_key

__all__ = [
    "idx_parser",
    "is_index",
    "grids_compatible",
    "grid_is_prefix",
    "integrate",
    "mag_sq",
    "rel_change",
    "max_abs_rel_diff",
    "rotation_matrix",
    "fft",
    "init_polar",
    "polar_isotropic",
    "COMPLEX_PARTS",
    "axis_edges",
    "complex_from_pairs",
    "fourier",
    "pairs_from_complex",
    "uniform_axis",
    "FIT_FUNCTIONS",
    "FIT_NDIM",
    "RPN_OPERATORS",
    "RPN_FUNCTIONS",
    "linear",
    "quadratic",
    "plane",
    "quadratic2d",
    "exp_plateau",
    "gaussian",
    "power",
    "sinusoid",
    "tanh_transition",
    "exp2",
    "rpn_param_names",
    "rpn_ndim",
    "fit_evaluate",
    "fit_model",
    "fit_best_model",
    "fit_coefficients",
    "fit",
    "auto_guess",
    "fit_best_window",
    "fft_filtering",
    "butter_filtering",
    "ev_cmds",
    "gauss_points",
    "nodal_to_cell_centered_grid",
    "downsample",
    "natural_sort_key",
]
