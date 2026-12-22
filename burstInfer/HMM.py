# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 11:10:19 2020

@author: Jon
"""
import numpy as np

from burstInfer._kernels import e_step
from burstInfer.ms2_loading_coeff import ms2_loading_coeff
from burstInfer.em_helpers import (
    forward_only_log_likelihood,
    gaussian_emission_m_step,
    initial_noise_scale,
    scale_normalized_change,
    score_history,
    should_stop_em,
    validate_fit_inputs,
)


class HMM:

    def __init__(self, K, W, t_MS2, deltaT, kappa, compound_states,
                 processed_signals):
        if K != 2:
            raise ValueError("K must be 2")
        self.K = K
        self.W = W
        self.t_MS2 = t_MS2
        self.deltaT = deltaT
        self.kappa = kappa
        self.compound_states = compound_states
        self.processed_signals = processed_signals

    def initialise_parameters(self):

        W = self.W
        K = self.K
        matrix_max = self.processed_signals['Matrix Max']
        matrix_mean = self.processed_signals['Matrix Mean']

        v_init = np.ones((K, 1))
        v_init[0, 0] = np.random.uniform(0,0.1) * (2/(W)) * matrix_max
        v_init[1,0] = np.random.uniform(0.2,0.6) * (2/(W)) * matrix_max
        noise_init = np.random.uniform(0.2,0.8) * initial_noise_scale(
            matrix_mean, matrix_max
        )
        pi0_init = np.zeros((2,1))
        pi0_init[0,0] = np.random.uniform(0.2,0.8)
        pi0_init[1,0] = 1 - pi0_init[0,0]

        A_init = np.zeros((2,2))
        A_init[0,0] = np.random.uniform(0.2,0.8)
        A_init[1,0] = 1 - A_init[0,0]
        A_init[0,1] = np.random.uniform(0.2,0.8)
        A_init[1,1] = 1- A_init[0,1]

        lambda_init = -2 * np.log(noise_init)

        # Further initialisation
        pi0_log = np.log(pi0_init)
        A_temp = A_init
        A_log = np.log(A_temp)
        v = v_init
        lambda_log = lambda_init
        noise_temp = noise_init
        v_logs = np.log(abs(v_init))

        print('v_init')
        print(v_init)
        print('A_init')
        print(A_init)
        print('noise_init')
        print(noise_init)

        parameter_dict = {}
        parameter_dict['pi0_log'] = pi0_log
        parameter_dict['A_temp'] = A_temp
        parameter_dict['A_log'] = A_log
        parameter_dict['v'] = v
        parameter_dict['lambda_log'] = lambda_log
        parameter_dict['noise_temp'] = noise_temp
        parameter_dict['v_logs'] = v_logs

        return parameter_dict

    def _run_em(self, parameters, n_steps, n_traces, PERMITTED_MEMORY, eps,
                header=None, fixed_transitions=False, keep_posteriors=False):
        """Iterate EM from ``parameters``; ``PERMITTED_MEMORY=None`` is exact."""
        K = self.K
        signal_struct = self.processed_signals['Processed Signals']
        n_observations = validate_fit_inputs(signal_struct, n_steps, n_traces)
        coefficients = ms2_loading_coeff(self.kappa, self.W)

        A_log = parameters['A_log']
        lambda_log = parameters['lambda_log']
        noise_temp = parameters['noise_temp']
        pi0_log = parameters['pi0_log']
        v = parameters['v']
        v_logs = parameters['v_logs']
        noise_log = np.log(noise_temp)

        logL_tot = np.full((1, n_steps), -np.inf)
        previous_parameter_changes = None
        converged = False

        for baum_welch in range(n_steps):
            if header is not None:
                print(header)
                print(baum_welch)
            pi0_log = np.reshape(pi0_log, (2,1))
            v = np.reshape(v, (2,1))

            expectations = e_step(
                signal_struct[:n_traces], pi0_log, A_log, lambda_log,
                noise_temp, v, coefficients, PERMITTED_MEMORY,
                keep_posteriors=keep_posteriors, report_trace=keep_posteriors,
            )
            logL_tot[0, baum_welch] = expectations['logL']

            if should_stop_em(
                previous_parameter_changes,
                logL_tot[0, :baum_welch + 1],
                n_observations,
                eps,
            ):
                converged = True
                break

            # Maximisation Step
            # pi0_log
            pi0_old = np.exp(pi0_log)
            pi0_log = expectations['pi0_terms'] - np.log(n_traces)

            pi0_norm_rel_change = scale_normalized_change(pi0_old, np.exp(pi0_log))

            # A_log
            A_old = np.exp(A_log)
            A_log = np.log(A_old) if fixed_transitions else expectations['A_terms']
            for n in np.arange(0, K):
                arr = A_log[:,n]
                arr_max = max(arr)
                A_log[:,n] = A_log[:,n] - (arr_max + np.log(np.sum(np.exp(arr[:,] - arr_max))))

            A_norm_rel_change = scale_normalized_change(A_old, np.exp(A_log))

            # lambda_log
            noise_log_old = -0.5 * lambda_log

            # v
            v_logs_old = v_logs
            v_updated, noise_temp = gaussian_emission_m_step(
                expectations['v_M_terms'],
                expectations['v_b_terms_log'],
                expectations['v_b_terms_sign'],
                expectations['lambda_terms'],
                np.exp(v_logs_old),
                n_observations,
            )
            with np.errstate(divide="ignore"):
                v_logs = np.log(v_updated)
            v = np.reshape(v_updated, (2, 1))
            noise_log = np.log(noise_temp)
            lambda_log = -2 * noise_log
            noise_rel_change = scale_normalized_change(
                np.exp(noise_log_old), noise_temp
            )

            v_norm_rel_change = scale_normalized_change(
                np.exp(v_logs_old), np.exp(v_logs)
            )
            previous_parameter_changes = {
                "pi0": pi0_norm_rel_change,
                "A": A_norm_rel_change,
                "noise": noise_rel_change,
                "v": v_norm_rel_change,
            }

            # Change in logL per time step
            logL_norm_change = 0
            if baum_welch > 0:
                logL_norm_change = logL_tot[0,baum_welch] - logL_tot[0,baum_welch - 1]
                logL_norm_change = abs(logL_norm_change) / n_observations

            print(pi0_norm_rel_change)
            print(A_norm_rel_change)
            print(noise_rel_change)
            print(v_norm_rel_change)
            print(logL_norm_change)
            print('A: ')
            print(np.exp(A_log))
            print('pi0: ')
            print(np.exp(pi0_log))
            print('noise: ')
            print(np.exp(noise_log))
            print('v: ')
            print(np.exp(v_logs))
            print('lltot: ')
            print(logL_tot[0,baum_welch])

        return {
            'A_log': A_log,
            'pi0_log': pi0_log,
            'v_logs': v_logs,
            'noise_log': noise_log,
            'noise_temp': noise_temp,
            'lambda_log': lambda_log,
            'logL_history': logL_tot[0],
            'evaluated_count': baum_welch + 1,
            'converged': converged,
            'n_observations': n_observations,
            'posteriors': expectations['posteriors'],
        }

    def _fit_output(self, fit, n_traces, PERMITTED_MEMORY, seed_setter):
        """Score the final parameters and assemble a fit's result dictionary."""
        output_dict = {}
        output_dict['A'] = np.exp(fit['A_log'])
        output_dict['pi0'] = np.exp(fit['pi0_log'])
        output_dict['v'] = np.exp(fit['v_logs'])
        output_dict['noise'] = np.exp(fit['noise_log'])
        final_log_likelihood = forward_only_log_likelihood(
            self.processed_signals['Processed Signals'], n_traces, self.K,
            self.W, self.kappa, output_dict['pi0'], output_dict['A'],
            output_dict['v'], output_dict['noise'], PERMITTED_MEMORY
        )
        output_dict.update(
            score_history(
                fit['logL_history'], fit['evaluated_count'],
                final_log_likelihood, fit['n_observations'], fit['converged']
            )
        )
        output_dict['EM seed'] = seed_setter
        return output_dict

    def EM(self, initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY,
                         eps, seed_setter):
        fit = self._run_em(
            initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY, eps,
            header='EM step number: ',
        )
        return self._fit_output(fit, n_traces, PERMITTED_MEMORY, seed_setter)

    def EM_fixed(self, initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY,
                         eps, seed_setter):
        """Fit like ``EM`` but hold the transition matrix fixed."""
        fit = self._run_em(
            initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY, eps,
            header='EM (fixed) step number: ', fixed_transitions=True,
        )
        output_dict = self._fit_output(fit, n_traces, PERMITTED_MEMORY, seed_setter)
        output_dict['lambda_log'] = fit['lambda_log']
        output_dict['v_logs'] = fit['v_logs']
        output_dict['noise_temp'] = fit['noise_temp']
        output_dict['pi0_log'] = fit['pi0_log']
        return output_dict

    def EM_with_priors(self, initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY,
                         eps, seed_setter):
        """Fit from a random perturbation of ``initialised_parameters``."""
        A_init = np.zeros((2,2))
        A_init[0,0] = np.random.uniform(0.2,0.8)
        A_init[1,0] = 1 - A_init[0,0]
        A_init[0,1] = np.random.uniform(0.2,0.8)
        A_init[1,1] = 1- A_init[0,1]
        A_log = np.log(A_init)
        print('Main EM A init')
        print(np.exp(A_log))

        noise_init = initialised_parameters['noise_temp']
        noise_min = 0.5 * noise_init
        noise_max = 2.0 * noise_init
        noise_range = noise_max - noise_min
        noise_temp = noise_min + np.random.uniform(0.1, 1) * noise_range

        v = np.array(initialised_parameters['v'], dtype=float).reshape(2,1)
        v[0,0] = (v[0,0] * (0.7 + 0.6 * np.random.uniform(0.1, 1))) * np.random.uniform(0.1, 0.2)
        v[1,0] = (v[1,0] * (0.7 + 0.6 * np.random.uniform(0.1, 1))) * np.random.uniform(0.1, 0.6)
        with np.errstate(divide="ignore"):
            v_logs = np.log(v)

        parameters = {
            'A_log': A_log,
            'lambda_log': -2 * np.log(noise_temp),
            'noise_temp': noise_temp,
            'pi0_log': initialised_parameters['pi0_log'],
            'v': v,
            'v_logs': v_logs,
        }
        fit = self._run_em(
            parameters, n_steps, n_traces, PERMITTED_MEMORY, eps,
            header='EM step number: ',
        )
        return self._fit_output(fit, n_traces, PERMITTED_MEMORY, seed_setter)

    def get_promoter_traces(self, initialised_parameters, n_steps, n_traces, PERMITTED_MEMORY,
                         eps, seed_setter):
        """Return ``{trace: log posteriors}`` with rows for promoter off and on."""
        noise_temp = initialised_parameters['noise']
        v = initialised_parameters['v']
        parameters = {
            'A_log': np.log(initialised_parameters['A']),
            'lambda_log': -2 * np.log(noise_temp),
            'noise_temp': noise_temp,
            'pi0_log': np.log(initialised_parameters['pi0']),
            'v': v,
            'v_logs': np.reshape(np.log(v), (2,1)),
        }
        fit = self._run_em(
            parameters, n_steps, n_traces, PERMITTED_MEMORY, eps,
            keep_posteriors=True,
        )
        return fit['posteriors']

    def exact_EM(self, initialised_parameters, n_steps, n_traces,
                     eps, seed_setter):
        """Fit with exact inference over all ``2**W`` compound states."""
        fit = self._run_em(
            initialised_parameters, n_steps, n_traces, None, eps,
            header='EM step number: ',
        )
        return self._fit_output(fit, n_traces, None, seed_setter)
