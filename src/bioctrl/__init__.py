"""bioctrl: AI-guided control of multicellular bioelectric patterns."""
from .control import FULL_DESIGN, HOMOGENEOUS_TISSUE, ControlProblem, Evaluation, Param, perturb
from .model import Constants, ModelParams, SimResult, simulate, single_cell_fixed_points
from .optimize import OptimizeResult, cma_es, differential_evolution, optimize, random_search
from .robustness import MonteCarloReport, SensitivityReport, monte_carlo, sensitivity
from .patterns import TargetPattern
from .tissue import Tissue

# Submodules (imported on demand to keep optional dependencies optional):
#   bioctrl.biophys     full electrodiffusion physics, channel/connexin library, calibration, presets
#   bioctrl.jaxmodel    differentiable fast model, gradient-based control
#   bioctrl.ai          Bayesian optimization, NN surrogate, learned feedback policy, MPC
#   bioctrl.uq          Sobol indices, basins of attraction, bifurcation, hysteresis
#   bioctrl.geometry    tissues from segmentation images, 3-D aggregates, cell division
#   bioctrl.omics       scRNA-seq / spatial transcriptomics -> parameter priors
#   bioctrl.interop     BETSE YAML import/export, SBML export
#   bioctrl.validation  autoscale-invariant pattern statistics for Vmem imaging

__version__ = "0.3.1"

__all__ = [
    "Tissue", "Constants", "ModelParams", "SimResult", "simulate", "single_cell_fixed_points",
    "ControlProblem", "Param", "Evaluation", "FULL_DESIGN", "HOMOGENEOUS_TISSUE", "perturb",
    "optimize", "cma_es", "differential_evolution", "random_search", "OptimizeResult",
    "monte_carlo", "sensitivity", "MonteCarloReport", "SensitivityReport", "TargetPattern",
]
