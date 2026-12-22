# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 11:10:19 2020

@author: Jon
"""
from burstInfer.HMM import HMM


class HMMnumba(HMM):
    """Alias of ``HMM``, whose kernels are all compiled with Numba."""
