"""Compiled forward-backward and E-step kernels shared by all fitting paths.

A compound state is the promoter history packed into an integer, with bit 0 the
current promoter state. Retained states are kept in ascending order, which lets
their successors be merged in linear time. When more than ``max_states``
successors exist (from the third observation onwards), the highest forward
scores are retained; ``max_states >= 2**W`` therefore gives exact inference.
"""

import numpy as np
from numba import njit

from burstInfer.log_sum_exp import log_sum_exp
from burstInfer.ms2_loading_coeff import ms2_loading_coeff

_LOG_2 = np.log(2.0)
_LOG_2PI = np.log(2 * np.pi)
# Rows of the per-trace statistics: xi[current, previous], residual sum of
# squares, loading Gram matrix and loading right-hand side.
_XI, _SSE, _GRAM, _RHS, _N_STATS = 0, 4, 5, 8, 10


@njit(cache=True)
def _logaddexp(x, y):
    if x == y:
        return x + _LOG_2
    difference = x - y
    if difference > 0:
        return x + np.log1p(np.exp(-difference))
    if difference <= 0:
        return y + np.log1p(np.exp(difference))
    return difference


@njit(cache=True)
def _logsumexp(values):
    maximum = -np.inf
    for value in values:
        if value > maximum or value != value:
            maximum = value
    if not np.isfinite(maximum):
        return maximum
    total = 0.0
    for value in values:
        total += np.exp(value - maximum)
    return maximum + np.log(total)


@njit(cache=True)
def _loading_sums(state, coefficients):
    """Return the summed MS2 coefficients of the off and on window positions."""
    off = 0.0
    on = 0.0
    for position in range(coefficients.size):
        bit = (state >> position) & 1
        on += coefficients[position] * bit
        off += coefficients[position] * (1 - bit)
    return off, on


@njit(cache=True)
def _emission(state, observation, lambda_log, noise, loadings, coefficients):
    off, on = _loading_sums(state, coefficients)
    mean = off * loadings[0] + on * loadings[1]
    return 0.5 * (lambda_log - _LOG_2PI) - 0.5 * (1 / noise**2) * (
        observation - mean
    ) ** 2


@njit(cache=True)
def _expand(states, alpha, count, observation, transition, lambda_log, noise,
            loadings, coefficients, out_states, out_alpha, out_emission,
            children):
    """Advance sorted states by one observation, merging shared successors."""
    top = 1 << (coefficients.size - 1)
    split = 0
    while split < count and states[split] < top:
        split += 1
    low = 0
    high = split
    size = 0
    while low < split or high < count:
        low_key = states[low] if low < split else top
        high_key = states[high] - top if high < count else top
        key = min(low_key, high_key)
        for current in range(2):
            score = -np.inf
            if low_key == key:
                score = alpha[low] + transition[current, states[low] & 1]
                children[low, current] = size
            if high_key == key:
                other = alpha[high] + transition[current, states[high] & 1]
                score = _logaddexp(score, other) if low_key == key else other
                children[high, current] = size
            state = (key << 1) | current
            emission = _emission(state, observation, lambda_log, noise,
                                 loadings, coefficients)
            out_states[size] = state
            out_emission[size] = emission
            out_alpha[size] = score + emission
            size += 1
        if low_key == key:
            low += 1
        if high_key == key:
            high += 1
    return size


@njit(cache=True)
def _select_best(alpha, size, limit, keep):
    """Mark the ``limit`` highest scores, breaking ties by state order."""
    if size <= limit:
        keep[:size] = True
        return
    threshold = np.partition(alpha[:size], size - limit)[size - limit]
    selected = 0
    for index in range(size):
        keep[index] = alpha[index] > threshold
        if keep[index]:
            selected += 1
    for index in range(size):
        if selected == limit:
            break
        if alpha[index] == threshold:
            keep[index] = True
            selected += 1


@njit(cache=True)
def _forward(observations, pi0_log, transition, lambda_log, noise, loadings,
             coefficients, max_states, store_history):
    """Run the beam forward pass.

    With ``store_history`` false only the current time step is held in memory.
    """
    length = observations.size
    n_compound = 1 << min(coefficients.size, 62)
    capacity = min(max(max_states, 4), n_compound)
    rows = length if store_history else 2

    states = np.zeros((rows, capacity), np.int64)
    alpha = np.full((rows, capacity), -np.inf)
    emissions = np.zeros((rows, capacity))
    links = np.full((rows, capacity, 2), -1, np.int64)
    counts = np.zeros(rows, np.int64)

    next_states = np.zeros(2 * capacity, np.int64)
    next_alpha = np.zeros(2 * capacity)
    next_emissions = np.zeros(2 * capacity)
    children = np.zeros((capacity, 2), np.int64)
    keep = np.zeros(2 * capacity, np.bool_)
    new_index = np.zeros(2 * capacity, np.int64)

    for state in range(2):
        states[0, state] = state
        emissions[0, state] = _emission(state, observations[0], lambda_log,
                                        noise, loadings, coefficients)
        alpha[0, state] = pi0_log[state] + emissions[0, state]
    counts[0] = 2

    row = 0
    for time in range(1, length):
        previous = row
        row = time if store_history else time % 2
        size = _expand(states[previous], alpha[previous], counts[previous],
                       observations[time], transition, lambda_log, noise,
                       loadings, coefficients, next_states, next_alpha,
                       next_emissions, children)
        if time >= 2:
            _select_best(next_alpha, size, max_states, keep)
        else:
            keep[:size] = True
        kept = 0
        for index in range(size):
            if keep[index]:
                states[row, kept] = next_states[index]
                alpha[row, kept] = next_alpha[index]
                emissions[row, kept] = next_emissions[index]
                new_index[index] = kept
                kept += 1
            else:
                new_index[index] = -1
        counts[row] = kept
        if store_history:
            for source in range(counts[previous]):
                for current in range(2):
                    links[previous, source, current] = new_index[
                        children[source, current]
                    ]

    log_likelihood = _logsumexp(alpha[row, : counts[row]])
    return states, counts, alpha, emissions, links, log_likelihood


@njit(cache=True)
def _backward(states, counts, emissions, links, transition):
    """Exact backward recursion over the trellis retained by the forward pass."""
    length = counts.size
    beta = np.full(states.shape, -np.inf)
    beta[length - 1, : counts[length - 1]] = 0.0
    for time in range(length - 2, -1, -1):
        for source in range(counts[time]):
            previous = states[time, source] & 1
            score = -np.inf
            for current in range(2):
                child = links[time, source, current]
                if child >= 0:
                    term = (
                        transition[current, previous] + beta[time + 1, child]
                    ) + emissions[time + 1, child]
                    score = _logaddexp(score, term)
            beta[time, source] = score
    return beta


@njit(cache=True)
def _statistics(observations, states, counts, alpha, beta, gamma, emissions,
                links, transition, log_likelihood, loadings, coefficients):
    """Return max-scaled log-domain sufficient statistics for one trace."""
    length = counts.size
    width = coefficients.size
    n_rows = counts.sum()
    terms = np.full((n_rows, _N_STATS), -np.inf)
    signs = np.ones(n_rows)
    row = 0
    for time in range(length):
        observation = observations[time]
        log_observation = (
            np.log(abs(observation)) if observation != 0 else -np.inf
        )
        for index in range(counts[time]):
            state = states[time, index]
            posterior = gamma[time, index]
            signs[row] = np.sign(observation)
            off, on = _loading_sums(state, coefficients)
            log_off = np.log(off) if off > 0 else -np.inf
            log_on = np.log(on) if on > 0 else -np.inf
            residual = abs(
                observation - (off * loadings[0] + on * loadings[1])
            )
            if residual != 0:
                terms[row, _SSE] = posterior + 2 * np.log(residual)
            terms[row, _GRAM] = posterior + log_off + log_off
            terms[row, _GRAM + 1] = posterior + log_off + log_on
            terms[row, _GRAM + 2] = posterior + log_on + log_on
            terms[row, _RHS] = log_observation + posterior + log_off
            terms[row, _RHS + 1] = log_observation + posterior + log_on
            if time > 0 and width >= 2:
                current = state & 1
                previous = (state >> 1) & 1
                terms[row, _XI + 2 * current + previous] = posterior
            row += 1

    totals = np.full(_N_STATS, -np.inf)
    total_signs = np.ones(_N_STATS)
    for stat in range(_N_STATS):
        maximum = -np.inf
        for row in range(n_rows):
            maximum = max(maximum, terms[row, stat])
        if maximum == -np.inf:
            continue
        total = 0.0
        for row in range(n_rows):
            value = np.exp(terms[row, stat] - maximum)
            total += signs[row] * value if stat >= _RHS else value
        if total == 0:
            total_signs[stat] = 0.0
            continue
        totals[stat] = maximum + np.log(abs(total))
        total_signs[stat] = np.sign(total)

    if width == 1:
        # A one-bit window does not record the previous state, so the
        # transition posteriors have to be taken from the trellis edges.
        for time in range(1, length):
            for source in range(counts[time - 1]):
                previous = states[time - 1, source] & 1
                for current in range(2):
                    child = links[time - 1, source, current]
                    if child >= 0:
                        xi = (alpha[time - 1, source]
                              + transition[current, previous]
                              + emissions[time, child]
                              + beta[time, child] - log_likelihood)
                        stat = _XI + 2 * current + previous
                        totals[stat] = _logaddexp(totals[stat], xi)
    return totals, total_signs


@njit(cache=True)
def _promoter_posteriors(states, counts, gamma):
    posteriors = np.full((2, counts.size), -np.inf)
    for time in range(counts.size):
        for index in range(counts[time]):
            current = states[time, index] & 1
            posteriors[current, time] = _logaddexp(
                posteriors[current, time], gamma[time, index]
            )
    return posteriors


def _model_arrays(pi0_log, transition_log, loadings, coefficients,
                  max_states):
    coefficients = np.ascontiguousarray(coefficients, dtype=float).reshape(-1)
    width = coefficients.size
    if not 1 <= width <= 63:
        raise ValueError("W must be between 1 and 63")
    n_compound = 1 << min(width, 62)  # keeps the count within int64
    if max_states is None:
        max_states = n_compound
    if max_states < 1:
        raise ValueError("the permitted number of states must be positive")
    return (
        np.array(pi0_log, dtype=float).reshape(2),
        np.array(transition_log, dtype=float, order="C").reshape(2, 2),
        np.array(loadings, dtype=float).reshape(2),
        coefficients,
        int(min(np.ceil(max_states), n_compound)),
    )


def _observations(trace):
    observations = np.ascontiguousarray(np.asarray(trace, dtype=float)[0])
    if observations.size == 0:
        raise ValueError("traces require at least one observation")
    return observations


def _trace_pass(observations, pi0_log, transition, lambda_log, noise,
                loadings, coefficients, max_states):
    states, counts, alpha, emissions, links, log_likelihood = _forward(
        observations, pi0_log, transition, float(lambda_log), float(noise),
        loadings, coefficients, max_states, True,
    )
    beta = _backward(states, counts, emissions, links, transition)
    gamma = alpha + beta - log_likelihood
    return states, counts, alpha, beta, gamma, emissions, links, log_likelihood


def forward_backward_results(pi0_log, lambda_log, data, noise, loadings,
                             coefficients, transition_log, max_states):
    """Return one trace's posteriors in the dictionary layout of the public API."""
    pi0_log, transition, loadings, coefficients, max_states = _model_arrays(
        pi0_log, transition_log, loadings, coefficients, max_states
    )
    observations = _observations(data)
    states, counts, alpha, beta, gamma, emissions, links, log_likelihood = (
        _trace_pass(observations, pi0_log, transition, lambda_log, noise,
                    loadings, coefficients, max_states)
    )
    gammas = [
        dict(zip(states[time, : counts[time]].tolist(),
                 gamma[time, : counts[time]]))
        for time in range(observations.size)
    ]
    xi = {key: [] for key in ((0, 0), (1, 0), (0, 1), (1, 1))}
    if coefficients.size >= 2:
        for posteriors in gammas[1:]:
            for state, value in posteriors.items():
                xi[(state & 1, (state >> 1) & 1)].append(value)
    else:
        for time in range(1, observations.size):
            for source in range(counts[time - 1]):
                previous = states[time - 1, source] & 1
                for current in range(2):
                    child = links[time - 1, source, current]
                    if child >= 0:
                        xi[(current, previous)].append(
                            alpha[time - 1, source]
                            + transition[current, previous]
                            + emissions[time, child]
                            + beta[time, child] - log_likelihood
                        )
    gammas.reverse()
    return {
        "Gamma": gammas,
        "off_off_results": xi[(0, 0)],
        "off_on_results": xi[(1, 0)],
        "on_off_results": xi[(0, 1)],
        "on_on_results": xi[(1, 1)],
    }, log_likelihood


def e_step(traces, pi0_log, transition_log, lambda_log, noise, loadings,
           coefficients, max_states, keep_posteriors=False,
           report_trace=False):
    """Accumulate the expected sufficient statistics of every trace."""
    pi0_log, transition, loadings, coefficients, max_states = _model_arrays(
        pi0_log, transition_log, loadings, coefficients, max_states
    )
    pi0_terms = np.full((1, 2), -np.inf)
    a_terms = np.full((2, 2), -np.inf)
    lambda_terms = -np.inf
    v_m_terms = np.full((2, 2), -np.inf)
    v_b_terms_log = np.full((1, 2), -np.inf)
    v_b_terms_sign = np.ones((1, 2))
    log_likelihood_total = 0.0
    posteriors = {}

    for index, trace in enumerate(traces):
        if report_trace:
            print(index)
        observations = _observations(trace)
        states, counts, alpha, beta, gamma, emissions, links, score = (
            _trace_pass(observations, pi0_log, transition, lambda_log, noise,
                        loadings, coefficients, max_states)
        )
        totals, signs = _statistics(
            observations, states, counts, alpha, beta, gamma, emissions,
            links, transition, score, loadings, coefficients,
        )
        log_likelihood_total += score
        pi0_terms[0] = np.logaddexp(pi0_terms[0], gamma[0, :2])
        a_terms = np.logaddexp(a_terms, totals[_XI:_SSE].reshape(2, 2))
        lambda_terms = np.logaddexp(lambda_terms, totals[_SSE])
        off_off, off_on, on_on = totals[_GRAM:_RHS]
        v_m_terms = np.logaddexp(
            v_m_terms, np.array([[off_off, off_on], [off_on, on_on]])
        )
        for loading in range(2):
            v_b_terms_log[0, loading], v_b_terms_sign[0, loading] = log_sum_exp(
                [v_b_terms_log[0, loading], totals[_RHS + loading]],
                [v_b_terms_sign[0, loading], signs[_RHS + loading]],
            )
        if keep_posteriors:
            posteriors[index] = _promoter_posteriors(states, counts, gamma)

    return {
        "pi0_terms": pi0_terms,
        "A_terms": a_terms,
        "lambda_terms": lambda_terms,
        "v_M_terms": v_m_terms,
        "v_b_terms_log": v_b_terms_log,
        "v_b_terms_sign": v_b_terms_sign,
        "logL": log_likelihood_total,
        "posteriors": posteriors,
    }


def log_likelihood(traces, pi0, transition, loadings, noise, kappa, W,
                   max_states=None):
    """Score traces with a memory-light forward pass."""
    pi0_log, transition_log, loadings, coefficients, max_states = _model_arrays(
        np.log(np.asarray(pi0, dtype=float).reshape(2)),
        np.log(np.asarray(transition, dtype=float)),
        loadings,
        ms2_loading_coeff(kappa, W),
        max_states,
    )
    noise = float(noise)
    lambda_log = -2 * np.log(noise)
    total = 0.0
    for trace in traces:
        total += _forward(
            _observations(trace), pi0_log, transition_log, lambda_log, noise,
            loadings, coefficients, max_states, False,
        )[-1]
    return float(total)
