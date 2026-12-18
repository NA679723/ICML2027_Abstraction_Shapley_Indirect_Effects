"""Tests: fast_search reproduces thirdperson_abstraction.greedy_abstraction.

    python -m unittest -v test_fast_search.py
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fast_search as fs
import additional_experiments as rx
from thirdperson_abstraction import greedy_abstraction
from test_additional_experiments import tiny_model_and_tokenizer


def random_game(n_mediators: int, n_inputs: int, seed: int):
    rng = random.Random(seed)
    weights = [[rng.uniform(-1, 1) for _ in range(n_mediators)] for _ in range(n_inputs)]
    pairs = [[(rng.randrange(n_mediators), rng.randrange(n_mediators), rng.uniform(-1, 1)) for _ in range(6)] for _ in range(n_inputs)]

    def value(k, coalition):
        total = sum(weights[k][i] for i in coalition)
        total += sum(w for i, j, w in pairs[k] if i in coalition and j in coalition)
        return float(np.tanh(total))

    return value


class GameEquivalenceTests(unittest.TestCase):
    def test_same_result_as_original_greedy(self):
        for n_mediators, n_groups, samples, seed in [(6, 3, 8, 0), (9, 3, 16, 1), (12, 4, 8, 2), (10, 2, 200, 3)]:
            game = random_game(n_mediators, 2, seed)
            kwargs = dict(n_groups=n_groups, permutation_samples=samples, distinctness_target=1.0, penalty=10.0,
                          distinctness_mode="paper", seed=seed, epsilon=1e-8)
            original = greedy_abstraction(n_mediators, 2, game, **kwargs)
            fast = fs.greedy_abstraction_fast_adapter(n_mediators, 2, game, **kwargs)
            self.assertEqual(fast.partition, original.partition)
            np.testing.assert_allclose(fast.effects, original.effects, atol=1e-12)
            np.testing.assert_allclose(fast.total_effects, original.total_effects, atol=1e-12)
            self.assertEqual(len(fast.history), len(original.history))


class ModelEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.model, self.tokenizer = tiny_model_and_tokenizer()
        self.original_loader = rx.load_model
        rx.load_model = lambda name, device: (self.model, self.tokenizer)
        self.original_greedy = rx.greedy_abstraction
        self.directory = tempfile.TemporaryDirectory()

    def tearDown(self):
        rx.load_model = self.original_loader
        rx.greedy_abstraction = self.original_greedy
        self.directory.cleanup()

    def run_compare(self, fast: bool, extra):
        rx.greedy_abstraction = fs.greedy_abstraction_fast_adapter if fast else self.original_greedy
        args = ["compare", "--task", "agreement", "--layer", "1", "--n-mediators", "8", "--n-groups", "3",
                "--permutations", "8", "--device", "cpu", "--methods", "ours", "--null-samples", "5",
                "--references", "paper", "--output-dir", self.directory.name,
                "--tag", "fast" if fast else "slow", *extra]
        payload = json.loads(Path(rx.run_compare(rx.parse_args(args))).read_text())
        return payload["methods"]["ours_greedy_shapley"]

    def test_same_partition_and_effects_as_original(self):
        for extra in ([], ["--basis", "permuted", "--basis-seed", "3"], ["--outcome-mode", "logit-difference"]):
            slow = self.run_compare(False, extra)
            fast = self.run_compare(True, extra)
            self.assertEqual(fast["partition"], slow["partition"], extra)
            np.testing.assert_allclose(fast["train"]["shapley_ie"], slow["train"]["shapley_ie"], atol=1e-6)
            self.assertTrue(fast["search_compute"]["fast_search"])
            self.assertLess(fast["search_compute"]["fast_check_max_error"], 1e-4)

    def test_clearing_the_cache_does_not_change_results(self):
        slow = self.run_compare(False, [])
        limit = fs.MAX_CACHED_KEYS
        fs.MAX_CACHED_KEYS = 10
        try:
            fast = self.run_compare(True, [])
        finally:
            fs.MAX_CACHED_KEYS = limit
        self.assertEqual(fast["partition"], slow["partition"])
        self.assertGreater(fast["search_compute"]["cache_cleared"], 0)
        np.testing.assert_allclose(fast["train"]["shapley_ie"], slow["train"]["shapley_ie"], atol=1e-6)

    def test_boundary_at_final_layer_norm(self):
        slow = self.run_compare(False, ["--layer", "2"])
        fast = self.run_compare(True, ["--layer", "2"])
        self.assertEqual(fast["partition"], slow["partition"])


if __name__ == "__main__":
    unittest.main()
