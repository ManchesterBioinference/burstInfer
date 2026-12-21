# -*- coding: utf-8 -*-
"""
Created on Wed Sep  9 08:02:22 2020

@author: Jon
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from numpy import genfromtxt
from scipy import special
from burstInfer.process_raw_data import process_raw_data
from burstInfer.HMM import HMM
from burstInfer.export_em_parameters import export_em_parameters
from burstInfer.model_configuration import (
    DEFAULT_POL_II_ELONGATION_RATE_BP_PER_S,
    calculate_model_configuration,
)

# Basic configuration
seed_setter = 963456000 # Use specific seed for this demo
#seed_setter = np.random.randint(0,1000000000) # When actually training set random seed
np.random.seed(seed_setter)
np.seterr(divide='ignore')
plt.style.use('dark_background')

#%%
# Import and process data (synthetic fluorescent traces)
ms2_signals = genfromtxt('uwt_e1_no_bd.csv', delimiter=',', skip_header=1) # TODO
# Strip away leading column of row indices
signal_holder = ms2_signals[:,1:]

# Sort signals by mean value (to identify very weak signals)
sorted_by_means = signal_holder[signal_holder[:,2].argsort()]
# Filter out weak signals
weak_signals_removed = sorted_by_means[20:,:]
# Select only cluster / region of interest from whole embryo
filtered_by_cluster = weak_signals_removed[weak_signals_removed[:,1] == 0]
# Generate dict of signals for input to model
processed_signals = process_raw_data(filtered_by_cluster, 11)

#%%
# Set up HMM parameters. 
K = 2 # Number of allowed promoter states - always 2 ATM.
n_traces = len(processed_signals['Processed Signals'])
eps = 10**(-3) # Error tolerance
n_steps = 1 # Number of maximum EM steps
PERMITTED_MEMORY = 256 # Number of allowed compound states

# The parameters will probably need to be altered.
gene_length = 19000 # Effective length for the previous W=19; replace with annotation
pol_ii_elongation_rate = DEFAULT_POL_II_ELONGATION_RATE_BP_PER_S
t_MS2 = 30 # Time for Pol II to traverse MS2 probe (s)
deltaT = 20 # Time resolution (s)
W, kappa, compound_states = calculate_model_configuration(
    K, gene_length, t_MS2, deltaT, pol_ii_elongation_rate
)

#%%
# Create HMM object
demoHMM = HMM(K, W, t_MS2, deltaT, kappa, compound_states, processed_signals)

# initialise parameters
initialised_parameters = demoHMM.initialise_parameters()


# Method A
# Use initialised parameters to train model with no further estimates
#learned_parameters = demoHMM.EM(initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY,
#                         eps, seed_setter)


# Method B
# Fix transitions and improve initialised emission and noise parameter estimates
#parameter_priors = demoHMM.EM_fixed(initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY,
#                         eps*10, seed_setter)

# Use these estimates to train model
#learned_parameters = demoHMM.EM_with_priors(parameter_priors, n_steps, n_traces, PERMITTED_MEMORY,
#                         eps, seed_setter)


# This section replaces training with pre-learned parameters for demo purposes.
# 'learned_parameters' would be the normal output of the model.
# Delete this when using your own data! 
learned_parameters = {}
transitions = np.ones((2,2))
transitions[0,0] = 0.914861029765
transitions[1,0] = 0.0851389702354
transitions[1,1] = 0.875354906924
transitions[0,1] = 1 - 0.124645093076
learned_parameters['A'] = transitions
pi0 = np.ones((1,2))
pi0[0,0] = 1
pi0[0,1] = 0
learned_parameters['pi0'] = pi0
v = np.ones((2,))
v[0,] = 231.649392395
v[1,] = 10018.9581482
learned_parameters['v'] = v
learned_parameters['noise'] = 17142.7186506
learned_parameters['logL'] = -60449.4492842
learned_parameters['EM seed'] = seed_setter

#%%
# Export inferred parameters as csv. The file name includes the seed used.
# Each separate script will generate one results file, which can then be
# collected together and processed.
parameters_for_export = export_em_parameters(learned_parameters)
results_df = pd.DataFrame(parameters_for_export)
results_df.to_csv('result_' + str(seed_setter) + '.csv', header=True, index=False)