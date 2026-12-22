import unittest

from burstInfer.model_configuration import calculate_model_configuration


class ModelConfigurationTests(unittest.TestCase):
    def test_derives_existing_integer_windows(self):
        self.assertEqual(calculate_model_configuration(2, 5000, 30, 20), (5, 1.5, 32))
        self.assertEqual(calculate_model_configuration(2, 13000, 30, 20), (13, 1.5, 8192))
        self.assertEqual(calculate_model_configuration(2, 19000, 30, 20), (19, 1.5, 524288))

    def test_rounds_window_up_to_cover_elongation_time(self):
        self.assertEqual(calculate_model_configuration(2, 5050, 30, 20), (6, 1.5, 64))

    def test_custom_elongation_rate_changes_window(self):
        self.assertEqual(
            calculate_model_configuration(2, 10000, 30, 20, pol_ii_elongation_rate=25),
            (20, 1.5, 1048576),
        )

    def test_rejects_window_beyond_state_encoding_limit(self):
        with self.assertRaisesRegex(ValueError, "64-bit state encoding"):
            calculate_model_configuration(2, 64000, 30, 20)

    def test_rejects_unsupported_state_counts(self):
        with self.assertRaisesRegex(ValueError, "K must be 2"):
            calculate_model_configuration(3, 5000, 30, 20)

    def test_rejects_ms2_duration_that_exceeds_window(self):
        with self.assertRaisesRegex(ValueError, "kappa must not exceed W"):
            calculate_model_configuration(2, 500, 30, 20)

    def test_rejects_non_positive_or_non_finite_durations(self):
        for args in (
            (2, 0, 30, 20),
            (2, 5000, float("inf"), 20),
            (2, 5000, 30, 0),
            (2, 5000, 30, 20, 0),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                calculate_model_configuration(*args)


if __name__ == "__main__":
    unittest.main()
