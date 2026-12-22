import itertools
import math
import unittest

import numpy as np

from burstInfer.HMM import HMM
from burstInfer.em_helpers import forward_only_log_likelihood
from burstInfer.exact_forward_backward import exact_forward_backward
from burstInfer.forward_backward import forward_backward
from burstInfer.ms2_loading_coeff import ms2_loading_coeff


def _logsumexp(values):
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def _independent_coefficients(kappa, width):
    """Build the MS2 ramp directly, without the production coefficient helper."""
    result = []
    floor = math.floor(kappa)
    ceil = math.ceil(kappa)
    for position in range(width):
        if position < floor:
            result.append((position + 0.5) / kappa)
        elif position == ceil - 1:
            result.append(
                ceil - kappa + (kappa**2 - (ceil - 1) ** 2) / (2 * kappa)
            )
        else:
            result.append(1.0)
    return np.asarray(result)


def _brute_force(data, width, kappa, pi0, transition, loadings, noise):
    """Enumerate every promoter path using only the model's stated equations."""
    coefficients = _independent_coefficients(kappa, width)
    paths = list(itertools.product((0, 1), repeat=len(data)))
    log_weights = []
    features_by_path = []

    for path in paths:
        log_weight = math.log(pi0[path[0]])
        for time in range(1, len(data)):
            log_weight += math.log(transition[path[time], path[time - 1]])

        path_features = []
        for time, observed in enumerate(data):
            on_loading = sum(
                coefficients[lag] * path[time - lag]
                for lag in range(min(width, time + 1))
            )
            off_loading = sum(coefficients) - on_loading
            features = np.asarray([off_loading, on_loading])
            mean = float(features @ loadings)
            residual = observed - mean
            log_weight += (
                -math.log(noise)
                - 0.5 * math.log(2 * math.pi)
                - 0.5 * (residual / noise) ** 2
            )
            path_features.append(features)
        log_weights.append(log_weight)
        features_by_path.append(path_features)

    log_likelihood = _logsumexp(log_weights)
    path_probabilities = np.asarray(
        [math.exp(value - log_likelihood) for value in log_weights]
    )
    promoter_marginals = np.zeros((len(data), 2))
    transition_counts = np.zeros((2, 2))
    loading_gram = np.zeros((2, 2))
    loading_rhs = np.zeros(2)
    weighted_observation_squares = 0.0

    for path, probability, path_features in zip(
        paths, path_probabilities, features_by_path
    ):
        for time, promoter_state in enumerate(path):
            promoter_marginals[time, promoter_state] += probability
            features = path_features[time]
            loading_gram += probability * np.outer(features, features)
            loading_rhs += probability * data[time] * features
            weighted_observation_squares += probability * data[time] ** 2
            if time:
                transition_counts[promoter_state, path[time - 1]] += probability

    return {
        "log_likelihood": log_likelihood,
        "promoter_marginals": promoter_marginals,
        "transition_counts": transition_counts,
        "loading_gram": loading_gram,
        "loading_rhs": loading_rhs,
        "weighted_observation_squares": weighted_observation_squares,
    }


def _production_exact_result(data, width, kappa, pi0, transition, loadings, noise):
    ms2_coeff = ms2_loading_coeff(kappa, width)
    log_likelihoods = np.full((1, 1), -np.inf)
    total_log_likelihood = np.zeros((1, 1))
    log_transition = np.log(transition)
    result = exact_forward_backward(
        np.log(pi0).reshape(2, 1),
        -2 * np.log(noise),
        np.asarray([data], dtype=float),
        noise,
        loadings.reshape(2, 1),
        2,
        width,
        ms2_coeff,
        [],
        log_transition[0, 0],
        log_transition[1, 0],
        log_transition[0, 1],
        log_transition[1, 1],
        len(data),
        log_likelihoods,
        total_log_likelihood,
        0,
        0,
    )
    return log_likelihoods[0, 0], result


def _beam_result(data, width, kappa, pi0, transition, loadings, noise, memory):
    log_likelihoods = np.full((1, 1), -np.inf)
    total_log_likelihood = np.zeros((1, 1))
    log_transition = np.log(transition)
    result = forward_backward(
        np.log(pi0).reshape(2, 1),
        -2 * np.log(noise),
        np.asarray([data], dtype=float),
        noise,
        loadings.reshape(2, 1),
        2,
        width,
        ms2_loading_coeff(kappa, width),
        [],
        log_transition[0, 0],
        log_transition[1, 0],
        log_transition[0, 1],
        log_transition[1, 1],
        memory,
        len(data),
        log_likelihoods,
        total_log_likelihood,
        0,
        0,
    )
    return log_likelihoods[0, 0], result


class ExactPathOracleTests(unittest.TestCase):
    def test_beam_holding_every_state_matches_full_path_enumeration(self):
        pi0 = np.asarray([0.63, 0.37])
        transition = np.asarray([[0.83, 0.21], [0.17, 0.79]])
        loadings = np.asarray([0.28, 1.12])
        data = [0.25, -0.4, 2.0, 0.0, 1.1]

        for width, kappa, length in itertools.product((1, 2, 3), (1.0,), (1, 2, 5)):
            with self.subTest(width=width, length=length):
                model = (width, kappa, pi0, transition, loadings, 0.72)
                expected = _brute_force(data[:length], *model)
                actual_likelihood, actual = _beam_result(
                    data[:length], *model, 1 << width
                )
                np.testing.assert_allclose(
                    actual_likelihood, expected["log_likelihood"], rtol=1e-11
                )
                for name, current, previous in (
                    ("off_off_results", 0, 0),
                    ("off_on_results", 1, 0),
                    ("on_off_results", 0, 1),
                    ("on_on_results", 1, 1),
                ):
                    self.assertAlmostEqual(
                        sum(math.exp(value) for value in actual[name]),
                        expected["transition_counts"][current, previous],
                        places=10,
                    )

    def test_pruned_beam_respects_its_width_and_matches_forward_scoring(self):
        pi0 = np.asarray([0.63, 0.37])
        transition = np.asarray([[0.83, 0.21], [0.17, 0.79]])
        loadings = np.asarray([0.28, 1.12])
        data = [0.25, 1.4, 2.0, 3.7, 1.1, 0.2, 2.5, 3.0, 0.4]

        likelihood, result = _beam_result(
            data, 5, 1.5, pi0, transition, loadings, 0.72, 6
        )

        for time, posteriors in enumerate(reversed(result["Gamma"])):
            self.assertLessEqual(len(posteriors), 4 if time < 2 else 6)
            self.assertAlmostEqual(
                sum(math.exp(value) for value in posteriors.values()), 1.0
            )
        self.assertAlmostEqual(
            likelihood,
            forward_only_log_likelihood(
                [np.asarray([data])], 1, 2, 5, 1.5, pi0, transition,
                loadings, 0.72, 6,
            ),
            places=10,
        )

    def test_w2_and_w3_match_full_path_likelihood_marginals_and_transitions(self):
        pi0 = np.asarray([0.63, 0.37])
        transition = np.asarray([[0.83, 0.21], [0.17, 0.79]])
        loadings = np.asarray([0.28, 1.12])
        noise = 0.72
        kappa = 1.5

        for width, data in (
            (2, [0.25, 1.4, 2.0, 3.7]),
            (3, [0.25, 1.4, 2.0, 3.7, 1.1]),
        ):
            with self.subTest(width=width):
                expected = _brute_force(
                    data, width, kappa, pi0, transition, loadings, noise
                )
                actual_likelihood, actual = _production_exact_result(
                    data, width, kappa, pi0, transition, loadings, noise
                )
                np.testing.assert_allclose(
                    actual_likelihood, expected["log_likelihood"], rtol=1e-11
                )

                gammas_in_time_order = list(reversed(actual["Gamma"]))
                actual_marginals = np.zeros((len(data), 2))
                for time, state_posteriors in enumerate(gammas_in_time_order):
                    for state, log_probability in state_posteriors.items():
                        actual_marginals[time, state & 1] += math.exp(
                            log_probability
                        )
                np.testing.assert_allclose(
                    actual_marginals,
                    expected["promoter_marginals"],
                    rtol=1e-10,
                    atol=1e-12,
                )

                actual_transition_counts = np.asarray(
                    [
                        [
                            sum(math.exp(value) for value in actual["off_off_results"]),
                            sum(math.exp(value) for value in actual["on_off_results"]),
                        ],
                        [
                            sum(math.exp(value) for value in actual["off_on_results"]),
                            sum(math.exp(value) for value in actual["on_on_results"]),
                        ],
                    ]
                )
                np.testing.assert_allclose(
                    actual_transition_counts,
                    expected["transition_counts"],
                    rtol=1e-10,
                    atol=1e-12,
                )

    def test_one_exact_em_update_matches_enumerated_path_expectations(self):
        data = np.asarray([0.25, 1.4, 2.0, 3.7])
        width = 2
        kappa = 1.5
        pi0 = np.asarray([0.61, 0.39])
        transition = np.asarray([[0.82, 0.24], [0.18, 0.76]])
        loadings = np.asarray([0.31, 1.08])
        noise = 0.74
        expected = _brute_force(
            data, width, kappa, pi0, transition, loadings, noise
        )

        expected_loadings = np.linalg.solve(
            expected["loading_gram"], expected["loading_rhs"]
        )
        expected_sse = (
            expected["weighted_observation_squares"]
            - 2 * expected_loadings @ expected["loading_rhs"]
            + expected_loadings
            @ expected["loading_gram"]
            @ expected_loadings
        )
        expected_noise = math.sqrt(expected_sse / len(data))
        expected_transition = expected["transition_counts"].copy()
        expected_transition /= expected_transition.sum(axis=0, keepdims=True)

        signals = {
            "Processed Signals": [data.reshape(1, -1)],
            "Matrix Mean": float(np.mean(data)),
            "Matrix Max": float(np.max(data)),
        }
        fitted = HMM(2, width, 1.5, 1.0, kappa, 1 << width, signals).exact_EM(
            {
                "A_log": np.log(transition),
                "pi0_log": np.log(pi0).reshape(2, 1),
                "v": loadings.reshape(2, 1),
                "v_logs": np.log(loadings).reshape(2, 1),
                "lambda_log": -2 * np.log(noise),
                "noise_temp": noise,
            },
            1,
            1,
            0.0,
            7,
        )

        np.testing.assert_allclose(fitted["pi0"].reshape(2), expected["promoter_marginals"][0])
        np.testing.assert_allclose(fitted["A"], expected_transition, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(fitted["v"].reshape(2), expected_loadings, rtol=1e-9, atol=1e-11)
        self.assertAlmostEqual(fitted["noise"], expected_noise, places=9)
        self.assertAlmostEqual(
            fitted["logL_history"][0], expected["log_likelihood"], places=10
        )
        expected_final_score = _brute_force(
            data,
            width,
            kappa,
            expected["promoter_marginals"][0],
            expected_transition,
            expected_loadings,
            expected_noise,
        )["log_likelihood"]
        self.assertAlmostEqual(fitted["logL"], expected_final_score, places=9)

    def test_first_frame_uses_the_implicit_off_history(self):
        width = 3
        kappa = 1.5
        coefficients = _independent_coefficients(kappa, width)
        initial_on_mean = (
            coefficients[0] * 1.12
            + sum(coefficients[1:]) * 0.28
        )
        mean_if_history_were_omitted = coefficients[0] * 1.12
        self.assertNotAlmostEqual(initial_on_mean, mean_if_history_were_omitted)

        expected = _brute_force(
            [0.25, 1.4, 2.0, 3.7, 1.1],
            width,
            kappa,
            np.asarray([0.63, 0.37]),
            np.asarray([[0.83, 0.21], [0.17, 0.79]]),
            np.asarray([0.28, 1.12]),
            0.72,
        )
        actual_likelihood, _ = _production_exact_result(
            [0.25, 1.4, 2.0, 3.7, 1.1],
            width,
            kappa,
            np.asarray([0.63, 0.37]),
            np.asarray([[0.83, 0.21], [0.17, 0.79]]),
            np.asarray([0.28, 1.12]),
            0.72,
        )
        self.assertAlmostEqual(actual_likelihood, expected["log_likelihood"])


if __name__ == "__main__":
    unittest.main()
