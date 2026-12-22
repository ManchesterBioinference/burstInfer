import unittest

import numpy as np

from burstInfer.HMM import HMM
from burstInfer.HMMnumba import HMMnumba
from burstInfer.em_helpers import (
    forward_only_log_likelihood,
    scale_normalized_change,
    score_history,
)
from burstInfer.get_single_cell_emission import get_single_cell_emission
from burstInfer.ms2_loading_coeff import ms2_loading_coeff


def _parameters():
    transition = np.asarray([[0.82, 0.24], [0.18, 0.76]])
    pi0 = np.asarray([[0.61], [0.39]])
    loadings = np.asarray([[0.31], [1.08]])
    noise = 0.74
    return {
        "A_log": np.log(transition),
        "A_temp": transition.copy(),
        "pi0_log": np.log(pi0),
        "v": loadings,
        "v_logs": np.log(loadings),
        "lambda_log": -2 * np.log(noise),
        "noise_temp": noise,
    }


def _model(traces, matrix_mean=2.0, matrix_max=4.0):
    signals = {
        "Processed Signals": [np.asarray(trace, dtype=float).reshape(1, -1) for trace in traces],
        "Matrix Mean": matrix_mean,
        "Matrix Max": matrix_max,
    }
    return HMM(2, 2, 1.5, 1.0, 1.5, 4, signals)


class EMBookkeepingTests(unittest.TestCase):
    def test_score_history_preserves_decreases_and_parameter_scales(self):
        history = score_history([5.0, 4.0], 2, 3.0, 10)
        np.testing.assert_allclose(history["logL_history"], [5.0, 4.0, 3.0])
        np.testing.assert_allclose(history["logL_changes"], [-1.0, -1.0])
        np.testing.assert_allclose(
            history["logL_normalized_changes"], [-0.1, -0.1]
        )
        self.assertAlmostEqual(scale_normalized_change([1.0], [1.1]), 0.1)
        self.assertAlmostEqual(scale_normalized_change([100.0], [100.1]), 0.001)

    def test_n_steps_one_score_rescales_exported_parameters_at_the_same_beam(self):
        traces = [[0.25, 1.4, 2.0, 3.7]]
        model = _model(traces)
        fitted = model.EM(_parameters(), 1, 1, 4, 1e6, 7)

        rescored = forward_only_log_likelihood(
            model.processed_signals["Processed Signals"],
            1,
            2,
            2,
            1.5,
            fitted["pi0"],
            fitted["A"],
            fitted["v"],
            fitted["noise"],
            4,
        )
        self.assertAlmostEqual(fitted["logL"], rescored, places=12)
        self.assertEqual(len(fitted["logL_history"]), 2)
        self.assertEqual(len(fitted["logL_changes"]), 1)
        self.assertAlmostEqual(
            fitted["logL_changes"][0],
            fitted["logL_history"][1] - fitted["logL_history"][0],
            places=12,
        )
        self.assertAlmostEqual(
            fitted["logL_normalized_changes"][0],
            fitted["logL_changes"][0] / 4,
            places=12,
        )

    def test_experimental_fit_scores_its_updated_parameters(self):
        signals = _model([[0.25, 1.4, 2.0, 3.7]]).processed_signals
        model = HMMnumba(2, 2, 1.5, 1.0, 1.5, 4, signals)
        fitted = model.EM(_parameters(), 1, 1, 4, 1e6, 7)
        rescored = forward_only_log_likelihood(
            signals["Processed Signals"],
            1,
            2,
            2,
            1.5,
            fitted["pi0"],
            fitted["A"],
            fitted["v"],
            fitted["noise"],
            4,
        )
        self.assertAlmostEqual(fitted["logL"], rescored, places=12)

    def test_fixed_transition_fit_keeps_the_initial_transition_matrix(self):
        traces = [[0.25, 1.4, 2.0, 3.7]]
        model = _model(traces)
        initial = _parameters()
        fitted = model.EM_fixed(initial, 1, 1, 4, 1e6, 7)
        np.testing.assert_allclose(fitted["A"], initial["A_temp"], atol=1e-12)
        rescored = forward_only_log_likelihood(
            model.processed_signals["Processed Signals"],
            1,
            2,
            2,
            1.5,
            fitted["pi0"],
            fitted["A"],
            fitted["v"],
            fitted["noise"],
            4,
        )
        self.assertAlmostEqual(fitted["logL"], rescored, places=12)

    def test_first_stopping_decision_waits_for_two_scores(self):
        traces = [[0.25, 1.4, 2.0, 3.7]]
        one_step = _model(traces).exact_EM(_parameters(), 1, 1, 1e6, 7)
        two_steps = _model(traces).exact_EM(_parameters(), 2, 1, 1e6, 7)

        for key in ("A", "pi0", "v", "noise"):
            np.testing.assert_allclose(
                np.asarray(two_steps[key]).ravel(),
                np.asarray(one_step[key]).ravel(),
            )
        self.assertEqual(len(two_steps["logL_history"]), 2)

    def test_unequal_trace_lengths_are_order_independent(self):
        traces = [
            [0.25, 1.4, 2.0, 3.7],
            [1.1, 0.6, 2.8, 1.9, 3.2],
        ]
        outputs = []
        for ordered_traces in (traces, list(reversed(traces))):
            model = _model(ordered_traces)
            outputs.append(model.exact_EM(_parameters(), 1, 2, 0.0, 7))

        for key in ("A", "pi0", "v", "noise", "logL"):
            np.testing.assert_allclose(outputs[0][key], outputs[1][key], rtol=1e-10)
        self.assertAlmostEqual(
            outputs[0]["logL_normalized_changes"][0],
            outputs[0]["logL_changes"][0] / 9,
            places=12,
        )

    def test_fit_stops_once_skewed_parameters_stop_changing(self):
        # Both traces start off, so pi0 is far from uniform.
        traces = [
            [0.3, 0.4, 2.1, 3.8, 3.9, 2.2, 0.5, 0.3, 0.4],
            [0.2, 0.5, 0.4, 2.0, 3.7, 4.1, 3.9, 2.3, 0.6],
        ]
        fitted = _model(traces).exact_EM(_parameters(), 500, 2, 1e-3, 7)

        self.assertLess(len(fitted["logL_history"]), 500)
        self.assertLess(abs(fitted["logL_normalized_changes"][-1]), 1e-3)

    def test_prior_fit_uses_its_perturbed_noise_and_leaves_priors_unchanged(self):
        model = _model([[0.25, 1.4, 2.0, 3.7]])
        histories = []
        for stale_lambda_log in (-3.0, 5.0):
            priors = {
                "v": np.asarray([0.31, 1.08]),
                "noise_temp": 0.74,
                "lambda_log": stale_lambda_log,
                "pi0_log": np.log([0.6, 0.4]),
            }
            np.random.seed(3)
            fitted = model.EM_with_priors(priors, 1, 1, 4, 1e-3, 7)
            histories.append(fitted["logL_history"])
            np.testing.assert_array_equal(priors["v"], [0.31, 1.08])

        np.testing.assert_allclose(histories[0], histories[1], rtol=1e-12)

    def test_single_cell_emission_starts_every_trace_with_the_promoter_off(self):
        # Noise-free signals generated by the model's own loading convention.
        W, kappa, off_rate, on_rate = 3, 1.5, 0.4, 2.5
        coefficients = ms2_loading_coeff(kappa, W)[0]
        promoter = np.asarray(
            [[1, 1, 0, 0, 1, 1, 1], [0, 1, 1, 0, 1, np.nan, np.nan]]
        )
        signals = np.full(promoter.shape, np.nan)
        for cell, path in enumerate(promoter):
            for time in range(int(np.sum(~np.isnan(path)))):
                on = sum(
                    coefficients[lag] * path[time - lag]
                    for lag in range(min(W, time + 1))
                )
                signals[cell, time] = (
                    off_rate * (coefficients.sum() - on) + on_rate * on
                )

        fitted = get_single_cell_emission(2, W, kappa, promoter, signals)

        np.testing.assert_allclose(fitted, [on_rate, on_rate], rtol=1e-10)

    def test_rejects_empty_fits_and_unsupported_hmm_state_counts(self):
        empty_model = _model([])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            empty_model.EM(_parameters(), 1, 0, 4, 1e-3, 7)

        empty_trace_model = _model([[]])
        with self.assertRaisesRegex(ValueError, "at least one observation"):
            empty_trace_model.EM(_parameters(), 1, 1, 4, 1e-3, 7)

        with self.assertRaisesRegex(ValueError, "K must be 2"):
            HMM(3, 2, 1.5, 1.0, 1.5, 9, {})
        with self.assertRaisesRegex(ValueError, "K must be 2"):
            HMMnumba(3, 2, 1.5, 1.0, 1.5, 9, {})

    def test_noise_initialization_is_finite_and_positive_for_nonpositive_means(self):
        for matrix_mean, matrix_max in ((0.0, 5.0), (-3.0, 5.0)):
            with self.subTest(matrix_mean=matrix_mean):
                model = _model([], matrix_mean, matrix_max)
                parameters = model.initialise_parameters()
                self.assertGreater(parameters["noise_temp"], 0.0)
                self.assertTrue(np.isfinite(parameters["noise_temp"]))
                self.assertTrue(np.isfinite(parameters["lambda_log"]))


if __name__ == "__main__":
    unittest.main()
