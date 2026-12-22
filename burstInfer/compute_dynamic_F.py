# -*- coding: utf-8 -*-
"""
Created on Wed Sep  9 08:45:09 2020

@author: Jon
"""
from numba import jit
import numpy as np
from burstInfer.get_adjusted import get_adjusted


_DYNAMIC_F_CACHE_MAX_SIZE = 16384


class _DynamicFFeatureCache:
    def __init__(self, W, K, ms2_coeff_flipped):
        self.W = W
        self.K = K
        self.ms2_coeff_flipped = ms2_coeff_flipped
        self._features = {}

    def get(self, state, frame_age):
        age = min(int(frame_age), self.W)
        if age < 1:
            raise ValueError("frame_age must be positive")

        key = (int(state), age)
        features = self._features.get(key)
        if features is not None:
            return features

        adjusted = get_adjusted(
            key[0], self.K, self.W, self.ms2_coeff_flipped
        )
        with np.errstate(divide="ignore"):
            features = (float(np.log(adjusted[1])), float(np.log(adjusted[0])))

        if len(self._features) == _DYNAMIC_F_CACHE_MAX_SIZE:
            oldest_key = next(iter(self._features))
            del self._features[oldest_key]
        self._features[key] = features
        return features


@jit(nopython=True)
def compute_dynamic_F(state, length, W, K, ms2_coeff_flipped, count_reduction_manual):
    
    adjusted = get_adjusted(state, K, W, ms2_coeff_flipped)
    off_log = np.log(adjusted[1])
    on_log = np.log(adjusted[0])

    off_terms = np.full((1, length), off_log)
    on_terms = np.full((1, length), on_log)
    return [off_terms, on_terms]
