"""Helpers for deriving model dimensions from transcription timing."""

from math import ceil, isfinite
from numbers import Integral, Real


DEFAULT_POL_II_ELONGATION_RATE_BP_PER_S = 50.0


def calculate_model_configuration(
    K,
    gene_length,
    t_MS2,
    deltaT,
    pol_ii_elongation_rate=DEFAULT_POL_II_ELONGATION_RATE_BP_PER_S,
):
    """Return ``(W, kappa, compound_states)`` from model timing inputs.

    Gene length is in base pairs, elongation rate in base pairs per second,
    and ``t_MS2`` and ``deltaT`` in seconds. ``W`` is rounded up so the window
    covers the full elongation time.
    """
    if isinstance(K, bool) or not isinstance(K, Integral):
        raise TypeError("K must be a positive integer")
    if K <= 0:
        raise ValueError("K must be a positive integer")
    if K != 2:
        raise ValueError("K must be 2")

    values = {}
    for name, value in (
        ("gene_length", gene_length),
        ("t_MS2", t_MS2),
        ("deltaT", deltaT),
        ("pol_ii_elongation_rate", pol_ii_elongation_rate),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a positive finite number")
        value = float(value)
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")
        values[name] = value

    t_elon = values["gene_length"] / values["pol_ii_elongation_rate"]
    W_float = t_elon / values["deltaT"]
    kappa = values["t_MS2"] / values["deltaT"]
    if not isfinite(t_elon) or not isfinite(W_float) or not isfinite(kappa):
        raise ValueError("Timing ratios must be finite")

    W = ceil(W_float)
    if W > 63:
        raise ValueError("W must not exceed 63 for the model's 64-bit state encoding")
    if kappa > W:
        raise ValueError("kappa must not exceed W")

    return W, kappa, K**W
