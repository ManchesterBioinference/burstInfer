import unittest

import numpy as np

from burstInfer.em_helpers import (
    gaussian_emission_m_step,
    solve_nonnegative_weighted_least_squares,
)
from burstInfer.log_sum_exp import log_sum_exp


class GaussianEmissionMstepTests(unittest.TestCase):
    def test_weighted_least_squares_interior_solution(self):
        gram = np.asarray([[4.0, 1.0], [1.0, 2.0]])
        expected = np.asarray([1.5, 0.5])
        solution = solve_nonnegative_weighted_least_squares(
            gram, gram @ expected
        )
        np.testing.assert_allclose(solution, expected, rtol=1e-12)

    def test_weighted_least_squares_boundary_solution(self):
        gram = np.asarray([[4.0, 1.0], [1.0, 2.0]])
        solution = solve_nonnegative_weighted_least_squares(
            gram, np.asarray([-1.0, 2.0])
        )
        np.testing.assert_allclose(solution, [0.0, 1.0], atol=1e-12)

    def test_weighted_least_squares_rank_deficient_solution(self):
        gram = np.ones((2, 2))
        solution = solve_nonnegative_weighted_least_squares(
            gram, np.asarray([2.0, 2.0])
        )
        np.testing.assert_allclose(solution, [1.0, 1.0], atol=1e-12)

    def test_noise_uses_new_loadings_and_the_same_sufficient_statistics(self):
        gram = np.asarray([[2.0, 1.0], [1.0, 2.0]])
        rhs = np.asarray([5.5, 4.5])
        old_loadings = np.asarray([1.0, 0.5])
        old_residual_sum_squares = 5.25

        loadings, noise = gaussian_emission_m_step(
            np.log(gram),
            np.log(rhs),
            np.ones(2),
            np.log(old_residual_sum_squares),
            old_loadings,
            3,
        )

        np.testing.assert_allclose(loadings, [13 / 6, 7 / 6], rtol=1e-12)
        self.assertAlmostEqual(noise, 1 / 6, places=12)

    def test_exact_fit_keeps_a_finite_positive_noise_scale(self):
        loadings, noise = gaussian_emission_m_step(
            np.asarray([[0.0, -np.inf], [-np.inf, 0.0]]),
            np.log([1.0, 2.0]),
            np.ones(2),
            -np.inf,
            [1.0, 2.0],
            2,
        )
        np.testing.assert_allclose(loadings, [1.0, 2.0])
        self.assertTrue(np.isfinite(noise))
        self.assertGreater(noise, 0.0)
        self.assertGreater(noise * noise, 0.0)

    def test_zero_signed_log_sum_has_zero_sign(self):
        result = log_sum_exp(
            np.asarray([[-np.inf, -np.inf]]),
            np.asarray([[1.0, -1.0]]),
        )
        np.testing.assert_array_equal(result, [-np.inf, 0.0])


if __name__ == "__main__":
    unittest.main()
