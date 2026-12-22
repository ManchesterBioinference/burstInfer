"""Shared validation and scoring helpers for EM fitting paths."""

from numbers import Integral

import numpy as np

from burstInfer.calcObservationLikelihood import calcObservationLikelihood
from burstInfer.ms2_loading_coeff import ms2_loading_coeff


def validate_fit_inputs(signal_struct, n_steps, n_traces):
    """Validate a non-empty fit and return its fitted observation count."""
    if isinstance(n_steps, (bool, np.bool_)) or not isinstance(n_steps, Integral):
        raise TypeError("n_steps must be a positive integer")
    if n_steps <= 0:
        raise ValueError("n_steps must be a positive integer")
    if isinstance(n_traces, (bool, np.bool_)) or not isinstance(n_traces, Integral):
        raise TypeError("n_traces must be a positive integer")
    if n_traces <= 0:
        raise ValueError("n_traces must be a positive integer")
    if n_traces > len(signal_struct):
        raise ValueError("n_traces exceeds the number of available traces")

    observation_count = 0
    for trace in signal_struct[:n_traces]:
        trace_length = len(np.transpose(trace))
        if trace_length == 0:
            raise ValueError("fits require at least one observation per trace")
        observation_count += trace_length
    if observation_count == 0:
        raise ValueError("fits require at least one observation")
    return observation_count


def initial_noise_scale(matrix_mean, matrix_max):
    """Return a finite positive fluorescence scale for noise initialization."""
    mean = float(matrix_mean)
    if np.isfinite(mean) and mean > 0:
        return mean
    if np.isfinite(mean) and mean < 0:
        return -mean

    maximum = float(matrix_max)
    if np.isfinite(maximum) and maximum != 0:
        return abs(maximum)
    return 1.0


def scale_normalized_change(old_value, new_value):
    """Measure a parameter change relative to that parameter's own scale."""
    old_value = np.asarray(old_value, dtype=float)
    new_value = np.asarray(new_value, dtype=float)
    scale = max(float(np.linalg.norm(old_value)), np.finfo(float).tiny)
    return float(np.linalg.norm(new_value - old_value) / scale)


def should_stop_em(parameter_changes, scores, observation_count, tolerance):
    """Stop only after consecutive likelihood scores and small parameter changes."""
    if parameter_changes is None or len(scores) < 2:
        return False
    score_change = abs(float(scores[-1]) - float(scores[-2])) / observation_count
    return max(parameter_changes.values()) < tolerance and score_change < tolerance


def score_history(
    scores,
    evaluated_count,
    final_score,
    observation_count,
    final_already_evaluated=False,
):
    """Return evaluated likelihood history and signed successive score changes."""
    history = np.asarray(scores[:evaluated_count], dtype=float).copy()
    if final_already_evaluated and history.size:
        history[-1] = float(final_score)
    else:
        history = np.concatenate((history, [float(final_score)]))
    changes = np.diff(history)
    return {
        "logL": float(final_score),
        "logL_history": history,
        "logL_changes": changes,
        "logL_normalized_changes": changes / observation_count,
    }


def forward_only_log_likelihood(
    signal_struct,
    n_traces,
    K,
    W,
    kappa,
    pi0,
    transition,
    loadings,
    noise,
    permitted_memory=None,
):
    """Score parameters with a forward pass using the fit's beam policy."""
    if K != 2:
        raise ValueError("K must be 2")

    coefficients = ms2_loading_coeff(kappa, W)
    transition_log = np.log(np.asarray(transition, dtype=float))
    initial_log = np.log(np.asarray(pi0, dtype=float).reshape(2))
    loading_column = np.asarray(loadings, dtype=float).reshape(2, 1)
    noise = float(noise)
    lambda_log = -2 * np.log(noise)
    state_mask = (1 << W) - 1
    total_log_likelihood = 0.0

    def emission_log_likelihood(state, observation):
        return float(
            calcObservationLikelihood(
                lambda_log,
                noise,
                observation,
                loading_column,
                state,
                K,
                W,
                coefficients,
            )
        )

    def expand_unmasked(alphas, time, observations):
        expanded = {}
        for source, source_score in alphas.items():
            for current in (0, 1):
                target = (source << 1) + current
                candidate = (
                    source_score
                    + transition_log[current, source & 1]
                    + emission_log_likelihood(target, observations[time])
                )
                if target in expanded:
                    expanded[target] = np.logaddexp(expanded[target], candidate)
                else:
                    expanded[target] = candidate
        return expanded

    def expand_masked(alphas, time, observations):
        expanded = {}
        for source, source_score in alphas.items():
            for current in (0, 1):
                target = ((source << 1) + current) & state_mask
                candidate = (
                    source_score + transition_log[current, source & 1]
                )
                if target in expanded:
                    expanded[target] = np.logaddexp(expanded[target], candidate)
                else:
                    expanded[target] = candidate
        for target in expanded:
            expanded[target] += emission_log_likelihood(
                target, observations[time]
            )
        return expanded

    def retain_best(alphas, beam_width):
        if beam_width is None or len(alphas) <= beam_width:
            return alphas
        ordered_states = sorted(alphas)
        values = np.asarray([alphas[state] for state in ordered_states])
        retained_indices = np.argsort(values)[::-1][:beam_width]
        return {
            ordered_states[index]: values[index]
            for index in retained_indices
        }

    for trace in signal_struct[:n_traces]:
        observations = np.asarray(trace, dtype=float)[0]
        trace_length = len(observations)
        alphas = {
            0: initial_log[0] + emission_log_likelihood(0, observations[0]),
            1: initial_log[1] + emission_log_likelihood(1, observations[0]),
        }

        if trace_length > 1:
            alphas = expand_unmasked(alphas, 1, observations)

        if permitted_memory is None:
            for time in range(2, trace_length):
                alphas = expand_masked(alphas, time, observations)
        else:
            time = 1
            ram = 4
            while ram < permitted_memory and time < trace_length - 1:
                ram = 2 * len(alphas)
                time += 1
                alphas = expand_unmasked(alphas, time, observations)
            if time < trace_length - 1:
                time += 1
                alphas = retain_best(
                    expand_unmasked(alphas, time, observations), permitted_memory
                )
            for time in range(time + 1, trace_length):
                alphas = retain_best(
                    expand_masked(alphas, time, observations), permitted_memory
                )

        values = np.asarray(list(alphas.values()))
        maximum = np.max(values)
        total_log_likelihood += maximum + np.log(
            np.sum(np.exp(values - maximum))
        )
    return float(total_log_likelihood)
