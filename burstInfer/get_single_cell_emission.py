# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 20:09:03 2020

@author: Jon
"""
import numpy as np
import scipy.special
from numba import njit

from burstInfer._kernels import _loading_sums
from burstInfer.log_sum_exp import log_sum_exp
from burstInfer.ms2_loading_coeff import ms2_loading_coeff
from burstInfer.em_helpers import solve_nonnegative_weighted_least_squares_from_logs


@njit(cache=True)
def _window_loadings(cells, coefficients):
    """Off and on loading sums at each time of one cell's promoter sequence.

    As in the HMM, the promoter is off before the first observation.
    """
    mask = (1 << coefficients.size) - 1
    state = 0
    off = np.zeros(cells.size)
    on = np.zeros(cells.size)
    for time in range(cells.size):
        state = ((state << 1) | (cells[time] != 0)) & mask
        off[time], on[time] = _loading_sums(state, coefficients)
    return off, on


def get_single_cell_emission(K, W, kappa, posterior, signals):

    coefficients = ms2_loading_coeff(kappa, W)[0]

    mu_container = []

    for p in np.arange(0, len(posterior)):
        cells = posterior[p,:]
        cells = np.ascontiguousarray(cells[~np.isnan(cells)], dtype=float)
        if cells.size == 0:
            raise ValueError("each cell requires at least one posterior value")
        signal = signals[p,:]
        signal = signal[~np.isnan(signal)][:cells.size]

        with np.errstate(divide="ignore"):
            features = np.log(np.stack(_window_loadings(cells, coefficients)))
            signal_logs = np.log(np.abs(signal))

        v_M_terms = np.zeros((K,K))
        for m in range(K):
            for n in range(K):
                v_M_terms[m,n] = scipy.special.logsumexp(
                    features[n] + features[m]
                )

        v_b_terms_log = np.full((1, K), -np.inf)
        v_b_terms_sign = np.ones((1, K))
        for m in range(K):
            v_b_terms_log[0,m], v_b_terms_sign[0,m] = log_sum_exp(
                signal_logs + features[m], np.sign(signal)
            )

        mu_in = solve_nonnegative_weighted_least_squares_from_logs(
            v_M_terms, v_b_terms_log, v_b_terms_sign
        )
        mu_container.append(mu_in[1])

    return np.array(mu_container)
