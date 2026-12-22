# -*- coding: utf-8 -*-
"""
Created on Sat Apr 18 16:54:52 2020

@author: Jon
"""
from burstInfer._kernels import forward_backward_results


def forward_backward(pi0_log, lambda_log, data, noise_temp, v, K, W,
                     ms2_coeff_flipped, states_container, off_off, off_on,
                     on_off, on_on, PERMITTED_MEMORY, trace_length,
                     log_likelihoods, logL_tot, baum_welch, i_tr):
    """Beam forward-backward for one trace.

    Returns the log posteriors in reverse time order under ``'Gamma'`` and
    records the trace log likelihood in ``log_likelihoods`` and ``logL_tot``.
    """
    results, ll = forward_backward_results(
        pi0_log, lambda_log, data, noise_temp, v, ms2_coeff_flipped,
        [[off_off, on_off], [off_on, on_on]], PERMITTED_MEMORY,
    )
    log_likelihoods[0, i_tr] = ll
    logL_tot[0, baum_welch] = logL_tot[0, baum_welch] + ll
    return results
