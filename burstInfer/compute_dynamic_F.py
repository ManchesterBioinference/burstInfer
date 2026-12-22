# -*- coding: utf-8 -*-
"""
Created on Wed Sep  9 08:45:09 2020

@author: Jon
"""
from numba import jit
import numpy as np
from burstInfer.get_adjusted import get_adjusted

@jit(nopython=True)
def compute_dynamic_F(state, length, W, K, ms2_coeff_flipped, count_reduction_manual):
    
    adjusted = get_adjusted(state, K, W, ms2_coeff_flipped)
    off_log = np.log(adjusted[1])
    on_log = np.log(adjusted[0])

    off_terms = np.full((1, length), off_log)
    on_terms = np.full((1, length), on_log)
    return [off_terms, on_terms]
