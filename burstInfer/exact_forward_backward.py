# -*- coding: utf-8 -*-
"""
Created on Fri Sep 11 15:48:33 2020

@author: Jon
"""
from burstInfer._kernels import forward_backward_results


def exact_forward_backward(pi0_log, lambda_log, data, noise_temp, v, K, W,
                           ms2_coeff_flipped, states_container, off_off, off_on,
                           on_off, on_on, trace_length,
                           log_likelihoods, logL_tot, baum_welch, i_tr):
    """Exact forward-backward for one trace over all ``K**W`` states.

    Returns the log posteriors in reverse time order under ``'Gamma'`` and
    records the trace log likelihood in ``log_likelihoods`` and ``logL_tot``.
    """
    results, ll = forward_backward_results(
        pi0_log, lambda_log, data, noise_temp, v, ms2_coeff_flipped,
        [[off_off, on_off], [off_on, on_on]], None,
    )
    log_likelihoods[0, i_tr] = ll
    logL_tot[0, baum_welch] = logL_tot[0, baum_welch] + ll
    return results
