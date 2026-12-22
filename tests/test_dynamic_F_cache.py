import unittest

import numpy as np

from burstInfer.compute_dynamic_F import (
    _DYNAMIC_F_CACHE_MAX_SIZE,
    _DynamicFFeatureCache,
    compute_dynamic_F,
)
from burstInfer.ms2_loading_coeff import ms2_loading_coeff


class DynamicFFeatureCacheTests(unittest.TestCase):
    def test_features_match_dynamic_F_for_early_and_full_frame_ages(self):
        width = 4
        coefficients = ms2_loading_coeff(1.5, width)
        cache = _DynamicFFeatureCache(width, 2, coefficients)

        for age in range(1, width + 1):
            for state in range(1 << age):
                expected = compute_dynamic_F(
                    state, width, width, 2, coefficients, np.empty((0, 1))
                )
                with self.subTest(age=age, state=state):
                    self.assertEqual(
                        cache.get(state, age),
                        (expected[0][0, age - 1], expected[1][0, age - 1]),
                    )

    def test_cache_keeps_full_state_id_and_frame_age_in_its_key(self):
        width = 4
        coefficients = ms2_loading_coeff(1.5, width)
        cache = _DynamicFFeatureCache(width, 2, coefficients)

        state_1 = cache.get(1, 2)
        state_3 = cache.get(3, 2)
        self.assertNotEqual(state_1, state_3)
        cache.get(1, 3)
        self.assertEqual(len(cache._features), 3)

    def test_cache_is_bounded_for_large_state_spaces(self):
        width = 13
        coefficients = ms2_loading_coeff(1.5, width)
        cache = _DynamicFFeatureCache(width, 2, coefficients)

        for state in range(_DYNAMIC_F_CACHE_MAX_SIZE + 1):
            cache.get(state, 1)

        self.assertEqual(len(cache._features), _DYNAMIC_F_CACHE_MAX_SIZE)
        self.assertNotIn((0, 1), cache._features)
        self.assertIn((_DYNAMIC_F_CACHE_MAX_SIZE, 1), cache._features)


if __name__ == "__main__":
    unittest.main()
