"""Full-physics bioelectric engine: ion concentrations, GHK electrodiffusion, Na/K-ATPase,
voltage-gated channels and connexin-specific gap junctions; differentiable (JAX)."""
from .engine import (Biophysics, BioResult, Geometry, State, adapt_state, compile_model, ghk_voltage, initial_state, solve_steady_state,
                     membrane_fluxes, nernst, resting_potentials, simulate_biophys, steady_state)
from .library import CHANNELS, CONNEXINS, D_FREE, IONS, ION_PROFILES, Channel, Connexin, IonProfile

__all__ = ["solve_steady_state", "adapt_state", "Biophysics", "BioResult", "Geometry", "State", "compile_model", "ghk_voltage", "initial_state",
           "membrane_fluxes", "nernst", "resting_potentials", "simulate_biophys", "steady_state",
           "CHANNELS", "CONNEXINS", "D_FREE", "IONS", "ION_PROFILES", "Channel", "Connexin", "IonProfile"]
