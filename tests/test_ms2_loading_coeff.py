import unittest

import numpy as np

from burstInfer.ms2_loading_coeff import ms2_loading_coeff


class MS2LoadingCoeffTests(unittest.TestCase):
    def test_fractional_kappa_preserves_fractional_bin_weights(self):
        coeff = ms2_loading_coeff(1.5, 5)

        np.testing.assert_allclose(coeff, [[1 / 3, 11 / 12, 1, 1, 1]])

    def test_integer_kappa_populates_multiple_history_positions(self):
        coeff = ms2_loading_coeff(3, 5)

        np.testing.assert_allclose(coeff, [[1 / 6, 1 / 2, 5 / 6, 1, 1]])

    def test_kappa_equal_to_window_width_is_supported(self):
        coeff = ms2_loading_coeff(5, 5)

        np.testing.assert_allclose(coeff, [[0.1, 0.3, 0.5, 0.7, 0.9]])

    def test_kappa_larger_than_window_width_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "kappa must not exceed W"):
            ms2_loading_coeff(5.1, 5)


if __name__ == "__main__":
    unittest.main()
