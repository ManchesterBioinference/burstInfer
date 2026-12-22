# -*- coding: utf-8 -*-
"""
Created on Mon Nov 11 14:51:55 2019

@author: Jon
"""
import numpy as np

def log_sum_exp(arr, signs):
    arr = np.asarray(arr, dtype=float)
    signs = np.asarray(signs, dtype=float)
    if np.any(np.isnan(arr)) or np.any(np.isposinf(arr)):
        raise ValueError("log-sum-exp inputs must not contain NaN or positive infinity")
    if not np.all(np.isfinite(signs)):
        raise ValueError("log-sum-exp signs must be finite")
    finite = np.isfinite(arr)
    if not np.any(finite):
        return np.asarray([-np.inf, 0.0])

    arr_max = np.max(arr[finite])
    term2_array = np.multiply(signs, np.exp(arr-arr_max))
    term2 = np.sum(term2_array)
    if term2 == 0:
        return np.asarray([-np.inf, 0.0])
    logsum = np.array([arr_max + np.log(np.abs(term2)), np.sign(term2)])
    return logsum
