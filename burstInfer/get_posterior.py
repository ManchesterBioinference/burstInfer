# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 18:00:10 2020

@author: Jon
"""
from burstInfer.HMM import HMM


def get_posterior_long_v2(initialised_parameters, n_steps, n_traces, signal_struct, compound_states, K, PERMITTED_MEMORY,
                     W, eps, seed_setter, kappa):
    """Functional form of ``HMM.get_promoter_traces``."""
    model = HMM(K, W, None, None, kappa, compound_states,
                {'Processed Signals': signal_struct})
    return model.get_promoter_traces(
        initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY, eps,
        seed_setter,
    )
