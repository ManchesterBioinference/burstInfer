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


def solve_nonnegative_weighted_least_squares(gram, rhs):
    """Solve a two-parameter weighted least-squares problem for x >= 0."""
    gram = np.asarray(gram, dtype=float)
    rhs = np.asarray(rhs, dtype=float).reshape(-1)
    if gram.shape != (2, 2) or rhs.shape != (2,):
        raise ValueError("the emission model requires two loading parameters")
    if not np.all(np.isfinite(gram)) or not np.all(np.isfinite(rhs)):
        raise ValueError("weighted least-squares moments must be finite")

    gram = 0.5 * (gram + gram.T)
    eigenvalues = np.linalg.eigvalsh(gram)
    if eigenvalues[0] < -1e-10 * max(1.0, float(np.linalg.norm(gram))):
        raise ValueError("weighted least-squares Gram matrix must be positive semidefinite")

    candidates = [np.zeros(2)]
    unconstrained = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    tolerance = 64 * np.finfo(float).eps * max(
        1.0, float(np.linalg.norm(unconstrained))
    )
    if np.all(unconstrained >= -tolerance):
        candidates.append(np.maximum(unconstrained, 0.0))

    for index in range(2):
        diagonal = gram[index, index]
        if diagonal > 0:
            candidate = np.zeros(2)
            candidate[index] = max(0.0, rhs[index] / diagonal)
            if np.all(np.isfinite(candidate)):
                candidates.append(candidate)

    def objective(candidate):
        return float(candidate @ gram @ candidate - 2 * rhs @ candidate)

    return min(candidates, key=objective)


def solve_nonnegative_weighted_least_squares_from_logs(
    log_gram, log_rhs, rhs_sign
):
    log_gram = np.asarray(log_gram, dtype=float)
    log_rhs = np.asarray(log_rhs, dtype=float).reshape(-1)
    rhs_sign = np.asarray(rhs_sign, dtype=float).reshape(-1)
    if log_gram.shape != (2, 2) or log_rhs.shape != (2,) or rhs_sign.shape != (2,):
        raise ValueError("the emission model requires two loading parameters")
    if (
        np.any(np.isnan(log_gram))
        or np.any(np.isnan(log_rhs))
        or np.any(np.isposinf(log_gram))
        or np.any(np.isposinf(log_rhs))
        or not np.all(np.isfinite(rhs_sign))
    ):
        raise ValueError("weighted least-squares moments must be valid")

    finite_gram = np.isfinite(log_gram)
    if not np.any(finite_gram):
        if np.any(np.isfinite(log_rhs) & (rhs_sign != 0)):
            raise ValueError("nonzero loading terms require a nonzero Gram matrix")
        return np.zeros(2)

    gram_scale = float(np.max(log_gram[finite_gram]))
    gram = np.zeros((2, 2))
    gram[finite_gram] = np.exp(log_gram[finite_gram] - gram_scale)

    finite_rhs = np.isfinite(log_rhs) & (rhs_sign != 0)
    if not np.any(finite_rhs):
        return np.zeros(2)

    rhs_scale = float(np.max(log_rhs[finite_rhs]))
    rhs = np.zeros(2)
    rhs[finite_rhs] = rhs_sign[finite_rhs] * np.exp(
        log_rhs[finite_rhs] - rhs_scale
    )
    scaled_solution = solve_nonnegative_weighted_least_squares(gram, rhs)
    variable_scale_log = rhs_scale - gram_scale
    solution = np.zeros(2)
    positive = scaled_solution > 0
    log_solution = variable_scale_log + np.log(scaled_solution[positive])
    if np.any(log_solution > np.log(np.finfo(float).max)):
        raise FloatingPointError("the fitted loading is not finite")
    representable = log_solution >= np.log(np.finfo(float).tiny)
    positive_indices = np.flatnonzero(positive)
    solution[positive_indices[representable]] = np.exp(
        log_solution[representable]
    )
    return solution


def gaussian_emission_m_step(
    log_gram,
    log_rhs,
    rhs_sign,
    log_expected_sse,
    old_loadings,
    observation_count,
):
    """Update nonnegative loadings and noise from one E-step's posteriors."""
    if observation_count <= 0:
        raise ValueError("observation_count must be positive")

    log_gram = np.asarray(log_gram, dtype=float)
    log_rhs = np.asarray(log_rhs, dtype=float).reshape(-1)
    rhs_sign = np.asarray(rhs_sign, dtype=float).reshape(-1)
    old_loadings = np.asarray(old_loadings, dtype=float).reshape(-1)
    if old_loadings.shape != (2,) or not np.all(np.isfinite(old_loadings)):
        raise ValueError("old loadings must be finite and contain two values")
    if np.isnan(log_expected_sse) or np.isposinf(log_expected_sse):
        raise ValueError(
            "expected residual sum of squares must not be NaN or positive infinity"
        )

    loadings = solve_nonnegative_weighted_least_squares_from_logs(
        log_gram, log_rhs, rhs_sign
    )
    delta = loadings - old_loadings

    scale_candidates = []
    if np.isfinite(log_expected_sse):
        scale_candidates.append(float(log_expected_sse))
    for index in range(2):
        if delta[index] != 0 and np.isfinite(log_rhs[index]) and rhs_sign[index] != 0:
            scale_candidates.append(
                log_rhs[index] + np.log(abs(delta[index]))
            )
        for other in range(2):
            if not np.isfinite(log_gram[index, other]) or delta[index] == 0:
                continue
            if old_loadings[other] != 0:
                scale_candidates.append(
                    log_gram[index, other]
                    + np.log(abs(delta[index]))
                    + np.log(abs(old_loadings[other]))
                )
            if delta[other] != 0:
                scale_candidates.append(
                    log_gram[index, other]
                    + np.log(abs(delta[index]))
                    + np.log(abs(delta[other]))
                )

    if not scale_candidates:
        noise = np.sqrt(np.finfo(float).tiny)
        return loadings, noise

    scale = max(scale_candidates)
    gram_scaled = np.zeros((2, 2))
    finite_gram = np.isfinite(log_gram)
    gram_scaled[finite_gram] = np.exp(log_gram[finite_gram] - scale)
    gram_scaled = 0.5 * (gram_scaled + gram_scaled.T)
    rhs_scaled = np.zeros(2)
    finite_rhs = np.isfinite(log_rhs) & (rhs_sign != 0)
    rhs_scaled[finite_rhs] = rhs_sign[finite_rhs] * np.exp(
        log_rhs[finite_rhs] - scale
    )
    sse_old_scaled = (
        np.exp(float(log_expected_sse) - scale)
        if np.isfinite(log_expected_sse)
        else 0.0
    )

    linear_change = -2 * float(delta @ rhs_scaled) + 2 * float(
        delta @ gram_scaled @ old_loadings
    )
    quadratic_change = float(delta @ gram_scaled @ delta)
    sse_scaled = sse_old_scaled + linear_change + quadratic_change
    roundoff_tolerance = 1e-10 * max(
        1.0,
        sse_old_scaled
        + abs(linear_change)
        + abs(quadratic_change),
    )
    if sse_scaled < -roundoff_tolerance:
        raise FloatingPointError("updated expected residual sum of squares is negative")
    sse_scaled = max(0.0, sse_scaled)

    if sse_scaled == 0:
        log_noise = 0.5 * np.log(np.finfo(float).tiny)
    else:
        log_sse = scale + np.log(sse_scaled)
        log_noise = 0.5 * (
            log_sse - np.log(float(observation_count))
        )
        log_noise = max(log_noise, 0.5 * np.log(np.finfo(float).tiny))
    if log_noise > np.log(np.finfo(float).max):
        raise FloatingPointError("the fitted noise scale is not finite")
    return loadings, float(np.exp(log_noise))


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
