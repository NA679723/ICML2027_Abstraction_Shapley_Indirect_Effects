"""Tests for the synthetic ground-truth experiment.

    python -m unittest -v test_synthetic_ground_truth.py

Set PAPER_CODE_DIR to the folder with thirdperson_abstraction.py, fast_search.py
and additional_experiments.py to also check that paper_algorithm.py is a verbatim
copy and, when torch is installed, that it gives the same partitions as the
original greedy_abstraction.
"""

from __future__ import annotations

import itertools
import math
import os
import random
import re
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

import paper_algorithm as pa
import synthetic_ground_truth as sg
import vendor_paper_code as vendor

HERE = Path(__file__).resolve().parent


def original_dir():
    for candidate in [os.environ.get("PAPER_CODE_DIR"), HERE.parent]:
        if candidate and (Path(candidate) / "thirdperson_abstraction.py").exists():
            return Path(candidate)
    return None


def small_config(**changes):
    cfg = sg.SyntheticConfig(n_mediators=10, group_sizes=(4, 3), references=4, seed=3)
    return replace(cfg, **changes)


def random_game(n_mediators: int, n_inputs: int, seed: int):
    """The random game of test_fast_search.py."""
    rng = random.Random(seed)
    weights = [[rng.uniform(-1, 1) for _ in range(n_mediators)] for _ in range(n_inputs)]
    pairs = [[(rng.randrange(n_mediators), rng.randrange(n_mediators), rng.uniform(-1, 1)) for _ in range(6)] for _ in range(n_inputs)]

    def value(k, coalition):
        total = sum(weights[k][i] for i in coalition)
        total += sum(w for i, j, w in pairs[k] if i in coalition and j in coalition)
        return float(np.tanh(total))

    return value


class VendoredCodeTests(unittest.TestCase):
    def test_copy_is_verbatim(self):
        directory = original_dir()
        if directory is None:
            self.skipTest("set PAPER_CODE_DIR to check paper_algorithm.py against the original files")
        vendored = (HERE / "paper_algorithm.py").read_text()
        for filename, names in vendor.SOURCES.items():
            block = vendor.extract(directory / filename, names)
            self.assertIn(block, vendored, f"{filename} changed since paper_algorithm.py was generated")

    def test_same_partitions_as_original_greedy(self):
        directory = original_dir()
        if directory is None:
            self.skipTest("set PAPER_CODE_DIR")
        sys.path.insert(0, str(directory))
        try:
            import thirdperson_abstraction as tp  # needs torch and transformers
        except ImportError as error:
            self.skipTest(f"original module not importable here: {error}")
        model = sg.SyntheticModel(small_config(offgroup=0.3, interaction=0.8))
        kwargs = dict(n_groups=3, permutation_samples=16, distinctness_target=1.0, penalty=10.0,
                      distinctness_mode="paper", seed=0, epsilon=1e-8)
        original = tp.greedy_abstraction(model.n_mediators, 2, sg.SyntheticGame(model), **kwargs)
        copied = pa.fast_greedy_abstraction(model.n_mediators, 2, sg.SyntheticGame(model), **kwargs)
        self.assertEqual(copied.partition, original.partition)
        np.testing.assert_allclose(copied.effects, original.effects, atol=1e-12)

    def test_fast_greedy_equals_original_greedy_on_random_games(self):
        # The equivalence test of test_fast_search.py, on the copied code.
        for n_mediators, n_groups, samples, seed in [(6, 3, 8, 0), (9, 3, 16, 1), (12, 4, 8, 2), (10, 2, 200, 3)]:
            game = random_game(n_mediators, 2, seed)
            kwargs = dict(n_groups=n_groups, permutation_samples=samples, distinctness_target=1.0, penalty=10.0,
                          distinctness_mode="paper", seed=seed, epsilon=1e-8)
            original = pa.greedy_abstraction(n_mediators, 2, game, **kwargs)
            fast = pa.fast_greedy_abstraction(n_mediators, 2, pa.GameValues(game, n_mediators), **kwargs)
            self.assertEqual(fast.partition, original.partition)
            np.testing.assert_allclose(fast.effects, original.effects, atol=1e-12)


class SyntheticModelTests(unittest.TestCase):
    def setUp(self):
        self.model = sg.SyntheticModel(small_config(interaction=0.7, offgroup=0.3, n_mixed=1))

    def test_vectorised_values_equal_direct_hybrid_mediators(self):
        rng = np.random.default_rng(0)
        n = self.model.n_mediators
        for k in range(2):
            coalitions = [frozenset(np.flatnonzero(rng.random(n) < 0.5).tolist()) for _ in range(50)]
            coalitions += [frozenset(), frozenset(range(n))]
            bits = np.zeros((len(coalitions), n), dtype=bool)
            for row, c in enumerate(coalitions):
                bits[row, list(c)] = True
            fast = self.model.values_from_bits(k, bits)
            direct = [self.model.direct_value(k, c) for c in coalitions]
            np.testing.assert_allclose(fast, direct, atol=1e-12)

    def test_values_do_not_depend_on_the_batch(self):
        rng = np.random.default_rng(1)
        n = self.model.n_mediators
        bits = rng.random((200, n)) < 0.5
        together = self.model.values_from_bits(0, bits)
        alone = np.array([self.model.values_from_bits(0, bits[i : i + 1])[0] for i in range(len(bits))])
        np.testing.assert_array_equal(together, alone)
        masks = np.array([pa.group_mask(np.flatnonzero(row)) for row in bits], dtype=np.uint64)
        np.testing.assert_array_equal(self.model.values_from_masks(0, masks), together)

    def test_empty_and_full_coalitions_are_control_and_treatment(self):
        game = sg.SyntheticGame(self.model)
        n = self.model.n_mediators
        for k in range(2):
            control = self.model.outcome(self.model.control[k]).mean()
            treated = self.model.outcome(self.model.treated[k]).mean()
            self.assertAlmostEqual(game(k, frozenset()), control, places=12)
            self.assertAlmostEqual(game(k, frozenset(range(n))), treated, places=12)

    def test_sampled_permutations_decompose_the_total_effect_exactly(self):
        game = sg.SyntheticGame(self.model)
        n = self.model.n_mediators
        permutations = pa.sampled_permutations(n, 7, random.Random(0))
        singletons = tuple((i,) for i in range(n))
        effects, totals = pa.permutation_shapley(singletons, 2, game, permutations)
        np.testing.assert_allclose(effects.sum(axis=1), totals, atol=1e-12)

    def test_null_mediators_get_exactly_zero(self):
        model = sg.SyntheticModel(small_config(offgroup=0.0, interaction=1.0))
        game = sg.SyntheticGame(model)
        n = model.n_mediators
        permutations = pa.sampled_permutations(n, 11, random.Random(2))
        effects, _ = pa.permutation_shapley(tuple((i,) for i in range(n)), 2, game, permutations)
        self.assertTrue(np.all(effects[:, model.s0] == 0.0))
        self.assertTrue(np.all(effects[0, model.s2] == 0.0))
        self.assertTrue(np.all(effects[1, model.s1] == 0.0))

    def test_planted_partition_has_zero_leakage_without_offgroup_effects(self):
        # The eta = 0 case of the identifiability argument: the planted partition is complete.
        for interaction in (0.0, 1.0):
            model = sg.SyntheticModel(small_config(offgroup=0.0, interaction=interaction))
            record = sg.evaluate(model.planted_partition(), model, sg.SearchConfig(), null=False, seed=0)
            self.assertLess(record["leakage_L"], 1e-9)
            self.assertEqual(record["distinctness_D"], 1.0)
            self.assertTrue(record["exact_recovery"])

    def test_gate_suppresses_single_mediator_effects(self):
        # Without context noise, so the gate's operating point is fixed at z = 0.
        additive = sg.SyntheticModel(small_config(offgroup=0.0, interaction=0.0, heterogeneity=0.0, context_noise=0.0))
        gated = sg.SyntheticModel(small_config(offgroup=0.0, interaction=1.0, heterogeneity=0.0, context_noise=0.0))
        n = additive.n_mediators
        ratios = []
        for model in (additive, gated):
            effects, totals = pa.single_block_ie(sg.SyntheticGame(model), 2, n)
            ratios.append(effects[0, model.s1].sum() / totals[0])
        self.assertGreater(ratios[0], 0.8)   # additive: single IEs nearly sum to TE
        self.assertLess(ratios[1], 0.5)      # gated: single IEs miss much of TE


class MetricTests(unittest.TestCase):
    def test_ari_matches_sklearn(self):
        try:
            from sklearn.metrics import adjusted_rand_score
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(0)
        for _ in range(200):
            size = int(rng.integers(2, 20))
            a, b = rng.integers(0, 3, size), rng.integers(0, 4, size)
            self.assertAlmostEqual(sg.adjusted_rand_index(a, b), adjusted_rand_score(a, b), places=12)

    def test_recovery_scores(self):
        model = sg.SyntheticModel(small_config(n_mixed=1))
        self.assertTrue(sg.recovery_scores(model.planted_partition(), model)["exact_recovery"])
        # Moving a mixed mediator does not matter; splitting S_2 does.
        mixed = int(model.mixed[0])
        moved = [[i for i in g if i != mixed] for g in model.planted_partition()]
        moved = [g for g in moved if g]
        moved[-1].append(mixed)
        self.assertTrue(sg.recovery_scores(moved, model)["exact_recovery"])
        s2 = [int(i) for i in model.s2]
        split = [list(model.s1), s2[:1], [*s2[1:], *map(int, model.s0)]]
        scores = sg.recovery_scores(split, model)
        self.assertFalse(scores["exact_recovery"])
        self.assertLess(scores["ari_signal"], 1.0)


class EndToEndTests(unittest.TestCase):
    def test_run_one_small(self):
        cfg = small_config(interaction=1.0, offgroup=0.2)
        scfg = sg.SearchConfig(permutations=16, null_samples=20)
        row = sg.run_one(cfg, scfg)
        self.assertEqual(set(row["methods"]), set(sg.METHOD_KEYS.values()))
        for method in row["methods"].values():
            partition = method["partition"]
            self.assertEqual(len(partition), 3)
            self.assertEqual(sorted(i for g in partition for i in g), list(range(cfg.n_mediators)))
            efficiency = np.abs(method["eval"]["efficiency_residual"]).max()
            self.assertLess(efficiency, 1e-12)


if __name__ == "__main__":
    unittest.main()
