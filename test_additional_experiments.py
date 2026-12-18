"""Tests for additional_experiments.py.

Toy cooperative games check the estimators; a tiny randomly initialised GPT-2
with a word-level tokenizer checks the subspace evaluator and runs every
subcommand end to end without downloading anything.

    python -m unittest -v test_additional_experiments.py
"""

from __future__ import annotations

import functools
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import additional_experiments as rx
from thirdperson_abstraction import (
    GPT2CoalitionEvaluator,
    InputComponent,
    ReferencePair,
    permutation_shapley,
    sampled_permutations,
)


class ToyGame:
    """v_k(S) = sum_{i in S} a[k, i] + pairwise synergies (i, j, k, weight)."""

    def __init__(self, additive: np.ndarray, synergies=()):
        self.additive = np.asarray(additive, dtype=float)
        self.synergies = tuple(synergies)

    def __call__(self, k: int, coalition) -> float:
        coalition = set(coalition)
        value = sum(self.additive[k, i] for i in coalition)
        for i, j, kk, weight in self.synergies:
            if kk == k and i in coalition and j in coalition:
                value += weight
        return float(value)


def separable_game() -> ToyGame:
    # Attribute 0 flows through mediators 0, 1; attribute 1 through 2, 3; 4, 5 inert.
    additive = np.array([[0.3, 0.2, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.1, 0.4, 0.0, 0.0]])
    return ToyGame(additive)


CONFIG = rx.EvalConfig(distinctness_target=1.0, penalty=10.0, epsilon=1e-8)


class EstimatorTests(unittest.TestCase):
    def test_exact_group_shapley_matches_all_permutations(self):
        game = ToyGame(
            np.array([[0.1, -0.2, 0.3, 0.05, 0.0], [0.2, 0.1, -0.1, 0.0, 0.3]]),
            synergies=[(0, 2, 0, 0.4), (1, 4, 1, -0.25), (2, 3, 1, 0.15)],
        )
        partition = ((0, 1), (2,), (3, 4))
        exact, totals, _values = rx.exact_group_effects(partition, 2, game)
        permutations = sampled_permutations(len(partition), math.factorial(len(partition)), random.Random(0))
        reference, reference_totals = permutation_shapley(partition, 2, game, permutations)
        np.testing.assert_allclose(exact, reference, atol=1e-12)
        np.testing.assert_allclose(totals, reference_totals, atol=1e-12)
        np.testing.assert_allclose(exact.sum(axis=1), totals, atol=1e-12)  # efficiency

    def test_separable_game_scores_perfectly(self):
        record = rx.evaluate_partition(((0, 1), (2, 3), (4, 5)), separable_game(), 2, CONFIG)
        self.assertAlmostEqual(record["leakage_L"], 0.0, places=9)
        self.assertEqual(record["distinctness_D"], 1.0)
        np.testing.assert_allclose(record["cause"], [1.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(record["necessity"], [1.0, 1.0], atol=1e-9)
        np.testing.assert_allclose(record["iso"], [1.0, 1.0], atol=1e-9)
        self.assertAlmostEqual(record["disentangle"], 1.0, places=6)  # epsilon in denominators

    def test_shared_dominant_group_gets_zero_iso(self):
        record = rx.evaluate_partition(((0, 1, 2, 3), (4,), (5,)), separable_game(), 2, CONFIG)
        self.assertEqual(record["distinctness_D"], 0.0)
        self.assertEqual(record["iso"], [0.0, 0.0])

    def test_random_null_ranks_true_partition_first(self):
        game = separable_game()
        observed = rx.evaluate_partition(((0, 1), (2, 3), (4, 5)), game, 2, CONFIG)
        summary = rx.random_partition_null(
            ((0, 1), (2, 3), (4, 5)), game, 2, 6, CONFIG, samples=200, seed=1, observed=observed
        )
        self.assertLess(summary["leakage_L"]["median"], 2.0)
        self.assertGreater(summary["leakage_L"]["median"], observed["leakage_L"])
        self.assertLess(summary["disentangle"]["p_value"], 0.2)

    def test_random_partition_like_preserves_sizes(self):
        rng = random.Random(3)
        for _ in range(50):
            partition = rx.random_partition_like(((0, 4, 7), (1,), (2, 3, 5, 6)), 8, rng)
            self.assertEqual(sorted(len(g) for g in partition), [1, 3, 4])
            self.assertEqual(sorted(i for g in partition for i in g), list(range(8)))

    def test_greedy_variants_recover_separable_groups(self):
        game = separable_game()
        partition, _ = rx.greedy_search(6, 3, rx.conventional_group_effects(game, 2), CONFIG)
        record = rx.evaluate_partition(partition, game, 2, CONFIG)
        self.assertAlmostEqual(record["leakage_L"], 0.0, places=9)
        self.assertEqual(record["distinctness_D"], 1.0)

    def test_conventional_ie_misses_synergy_that_shapley_splits(self):
        # Attribute 0 passes only if mediators 0 AND 1 both switch: each single IE is 0,
        # while Shapley assigns half of the effect to each.
        game = ToyGame(np.zeros((1, 3)), synergies=[(0, 1, 0, 1.0)])
        singles = [game(0, {i}) - game(0, set()) for i in range(3)]
        self.assertEqual(singles, [0.0, 0.0, 0.0])
        effects, totals, _ = rx.exact_group_effects(((0,), (1,), (2,)), 1, game)
        np.testing.assert_allclose(effects[0], [0.5, 0.5, 0.0])
        self.assertEqual(totals[0], 1.0)

    def test_kmeans_returns_requested_number_of_groups(self):
        features = np.array([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 4)
        partition = rx.kmeans_partition(features, 3, seed=0)
        self.assertEqual(len(partition), 3)
        self.assertEqual(sorted(i for g in partition for i in g), list(range(8)))
        separated = rx.kmeans_partition(features, 2, seed=0)
        self.assertEqual(sorted(separated), [(0, 1, 2, 3), (4, 5, 6, 7)])

    def test_empirical_p_value(self):
        self.assertAlmostEqual(rx.empirical_p_value(0.1, [0.2, 0.3, 0.4], True), 0.25)
        self.assertAlmostEqual(rx.empirical_p_value(0.1, [0.0, 0.3, 0.4], True), 0.5)
        self.assertAlmostEqual(rx.empirical_p_value(0.9, [0.2, 0.3, 0.95], False), 0.5)

    def test_balanced_shuffle_mixes_attributes_evenly(self):
        components = (
            InputComponent("a", "t", "c", tuple(ReferencePair(f"a{i}", f"x{i}") for i in range(8))),
            InputComponent("b", "t", "c", tuple(ReferencePair(f"b{i}", f"y{i}") for i in range(8))),
        )
        for seed in range(5):
            pseudo, purity, counts = rx.shuffled_components(components, random.Random(seed), "balanced")
            self.assertEqual([len(c.references) for c in pseudo], [8, 8])
            self.assertEqual(purity, [0.5, 0.5])
            self.assertEqual(counts, [[4, 4], [4, 4]])
        pseudo, purity, _ = rx.shuffled_components(components, random.Random(0), "random")
        self.assertEqual(sorted(p.treatment for c in pseudo for p in c.references), sorted(
            p.treatment for c in components for p in c.references))
        self.assertTrue(all(0.5 <= value <= 1.0 for value in purity))

    def test_methods_argument(self):
        args = rx.parse_args(["compare", "--methods", "kmeans-conventional,ours", "--skip-shapley-kmeans"])
        self.assertEqual(rx.selected_methods(args), ["kmeans-conventional", "ours"])
        args = rx.parse_args(["compare", "--skip-shapley-kmeans"])
        self.assertNotIn("kmeans-shapley", rx.selected_methods(args))
        with self.assertRaises(SystemExit):
            rx.selected_methods(rx.parse_args(["compare", "--methods", "acdc"]))

    def test_cost_upper_bound_small_case(self):
        # I=4, J=2, N large: n=4 -> 6 candidates x 3! x 4; n=3 -> 3 x 2! x 3; final 2! x 3.
        bound = rx.greedy_cost_upper_bound(4, 2, 1000, 1)
        self.assertEqual(bound["candidate_partitions"], 9)
        self.assertEqual(bound["coalition_evaluations_uncached_per_reference"], 6 * 6 * 4 + 3 * 2 * 3 + 2 * 3)


# ---------------------------------------------------------------------------
# Tiny GPT-2 with a word-level tokenizer (no downloads)
# ---------------------------------------------------------------------------


class WordTokenizer:
    """Splits on spaces and keeps GPT-2's leading-space convention (" reads")."""

    def __init__(self, texts):
        vocabulary = sorted({token for text in texts for token in self.split(text)})
        self.ids = {token: index for index, token in enumerate(vocabulary)}

    @staticmethod
    def split(text: str):
        parts = text.split(" ")
        return [token for token in [parts[0]] + [" " + part for part in parts[1:]] if token]

    def encode(self, text: str, add_special_tokens: bool = False):
        return [self.ids[token] for token in self.split(text)]

    def __call__(self, text: str, return_tensors=None, add_special_tokens: bool = False):
        return SimpleNamespace(input_ids=torch.tensor([self.encode(text)]))


@functools.lru_cache(maxsize=1)
def all_task_texts():
    texts = [" " + value for pairs in rx.GENDER_CUE_PAIRS.values() for pair in pairs for value in pair]
    for task in rx.TASKS.values():
        for templates in (task.paper_templates, task.heldout_templates):
            for component in task.build(templates):
                for pair in component.references:
                    texts += [pair.treatment, pair.control]
        texts += [task.target_token, task.alternative_token]
    return tuple(texts)


def tiny_model_and_tokenizer():
    from transformers import GPT2Config, GPT2LMHeadModel

    tokenizer = WordTokenizer(all_task_texts())
    torch.manual_seed(0)
    config = GPT2Config(vocab_size=len(tokenizer.ids), n_positions=32, n_embd=32, n_layer=2, n_head=4)
    model = GPT2LMHeadModel(config).eval()
    return model, tokenizer


class TinyGPT2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.tokenizer = tiny_model_and_tokenizer()
        task = rx.TASKS["agreement"]
        cls.components, _ = rx.prepare_components(task, task.paper_templates, cls.tokenizer, "all", 8, 0)

    def evaluator(self, cls=rx.SubspaceCoalitionEvaluator, basis=None):
        evaluator = cls(
            self.model,
            self.tokenizer,
            self.components,
            layer=1,
            n_mediators=8,
            target_token=" reads",
            alternative_token=" read",
            outcome_mode="logit-difference",
            device=torch.device("cpu"),
            batch_size=16,
        )
        if basis is not None or cls is rx.SubspaceCoalitionEvaluator:
            evaluator.set_basis(basis)
        return evaluator

    def test_identity_basis_matches_paper_evaluator(self):
        ours, paper = self.evaluator(), self.evaluator(GPT2CoalitionEvaluator)
        coalitions = [frozenset(), frozenset({0}), frozenset({2, 5}), frozenset(range(8)), frozenset({1, 3, 6})]
        for k in range(2):
            for coalition in coalitions:
                self.assertAlmostEqual(ours(k, coalition), paper(k, coalition), places=4)
        self.assertGreater(ours.counters()["forward_rows"], 0)

    def test_every_basis_keeps_the_cut_complete(self):
        paper = self.evaluator(GPT2CoalitionEvaluator)
        source = self.evaluator()
        for kind in ("permuted", "rotation", "pca", "delta-pca"):
            basis = rx.build_basis(kind, source, seed=0)
            np.testing.assert_allclose((basis.T @ basis).numpy(), np.eye(32), atol=1e-4)
            evaluator = self.evaluator(basis=basis)
            for k in range(2):
                self.assertAlmostEqual(evaluator(k, frozenset()), paper(k, frozenset()), places=4)
                self.assertAlmostEqual(evaluator(k, frozenset(range(8))), paper(k, frozenset(range(8))), places=3)
            effects, totals, _ = rx.exact_group_effects(((0, 1, 2), (3, 4), (5, 6, 7)), 2, evaluator)
            np.testing.assert_allclose(effects.sum(axis=1), totals, atol=1e-5)

    def test_permuted_basis_equals_coordinate_subsets(self):
        source = self.evaluator()
        basis = rx.build_basis("permuted", source, seed=3)
        permuted = self.evaluator(basis=basis)
        order = torch.argmax(basis, dim=0)  # column j is e_{order[j]}
        block = 32 // 8
        dims = [int(d) for d in order[2 * block : 3 * block]]
        reference = source.reference_cache[0][0]
        control_ids, treatment_hidden, control_hidden = reference
        patched = control_hidden.clone()
        patched[0, :, dims] = treatment_hidden[0, :, dims]
        module = self.model.transformer.h[1]
        handle = module.register_forward_pre_hook(lambda _m, args: (patched, *args[1:]))
        try:
            logits = self.model(input_ids=control_ids, use_cache=False).logits
        finally:
            handle.remove()
        expected = (logits[0, -1, permuted.target_id] - logits[0, -1, permuted.alternative_id]).item()
        value = permuted._evaluate_reference(control_ids, treatment_hidden, control_hidden, [frozenset({2})])[0]
        self.assertAlmostEqual(value, expected, places=4)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.model, self.tokenizer = tiny_model_and_tokenizer()
        self.original_loader = rx.load_model
        rx.load_model = lambda name, device: (self.model, self.tokenizer)
        self.directory = tempfile.TemporaryDirectory()

    def tearDown(self):
        rx.load_model = self.original_loader
        self.directory.cleanup()

    def common(self, task):
        return [
            "--task", task, "--layer", "1", "--n-mediators", "8", "--n-groups", "3",
            "--permutations", "8", "--device", "cpu", "--output-dir", self.directory.name,
        ]

    def test_compare_and_shuffle_control_and_summary(self):
        for task in ("agreement", "gender"):
            path = rx.run_compare(rx.parse_args(["compare", *self.common(task), "--null-samples", "20", "--reference-samples", "6"]))
            payload = json.loads(Path(path).read_text())
            self.assertEqual(set(payload["methods"]), {
                "ours_greedy_shapley", "greedy_conventional_ie", "kmeans_conventional_ie", "kmeans_low_level_shapley",
            })
            for method in payload["methods"].values():
                for split in ("train", "test"):
                    record = method[split]
                    self.assertEqual(len(record["partition"]), 3)
                    np.testing.assert_allclose(record["efficiency_residual"], 0.0, atol=1e-5)
                    self.assertIn("p_value", record["random_partition_null"]["leakage_L"])
                self.assertGreater(method["search_compute"]["forward_rows"], 0)
        rx.run_compare(rx.parse_args(["compare", *self.common("agreement"), "--basis", "rotation",
                                      "--outcome-mode", "logit-difference", "--no-heldout",
                                      "--methods", "ours", "--null-samples", "10"]))
        fine = self.common("agreement")
        fine[fine.index("--n-mediators") + 1] = "16"
        path = rx.run_compare(rx.parse_args(["compare", *fine, "--methods", "kmeans-conventional",
                                             "--null-samples", "10"]))
        self.assertEqual(set(json.loads(Path(path).read_text())["methods"]), {"kmeans_conventional_ie"})
        path = rx.run_shuffle_control(rx.parse_args(["shuffle-control", *self.common("agreement"), "--shuffles", "2"]))
        payload = json.loads(Path(path).read_text())
        self.assertEqual(len(payload["shuffled"]), 2)
        self.assertEqual(payload["shuffle_mode"], "balanced")
        self.assertEqual(payload["shuffled"][0]["purity"], [0.5, 0.5])

        import summarize_experiments

        payloads = summarize_experiments.load(Path(self.directory.name))
        compare_rows = summarize_experiments.compare_rows(payloads)
        shuffle_rows = summarize_experiments.shuffle_rows(payloads)
        self.assertEqual(len(compare_rows), 2 * 4 * 2 + 1 + 2)
        self.assertEqual(len(shuffle_rows), 1)
        text = summarize_experiments.markdown(compare_rows, shuffle_rows)
        for heading in ("Ours vs. baselines", "Sensitivity", "Attribute-shuffled control", "Search cost"):
            self.assertIn(heading, text)


class ThreeAttributeTests(unittest.TestCase):
    def test_factorial_components_change_one_slot(self):
        slots = {"a": (("A1", "A2"),), "b": (("B1", "B2"), ("B3", "B4")), "c": (("C1", "C2"),)}
        components = rx.factorial_components(("{a} {b} {c}",), slots)
        self.assertEqual([c.name for c in components], ["a", "b", "c"])
        # attribute b: 2 pairs x (2 values of a) x (2 values of c)
        self.assertEqual(len(components[1].references), 2 * 2 * 2)
        for component, slot in zip(components, "abc"):
            for pair in component.references:
                t, c = pair.treatment.split(), pair.control.split()
                changed = [i for i in range(3) if t[i] != c[i]]
                self.assertEqual(changed, ["abc".index(slot)])

    def test_gender3_end_to_end(self):
        model, tokenizer = tiny_model_and_tokenizer()
        original = rx.load_model
        rx.load_model = lambda name, device: (model, tokenizer)
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = rx.run_compare(rx.parse_args([
                    "compare", "--task", "gender3", "--layer", "1", "--n-mediators", "8", "--n-groups", "3",
                    "--permutations", "8", "--device", "cpu", "--output-dir", directory,
                    "--methods", "ours,kmeans-conventional", "--null-samples", "10", "--reference-samples", "4",
                ]))
                payload = json.loads(Path(path).read_text())
                self.assertEqual(len(payload["train_components"]), 3)
                for method in payload["methods"].values():
                    for split in ("train", "test"):
                        record = method[split]
                        self.assertEqual(len(record["total_effects"]), 3)
                        self.assertEqual(len(record["shapley_ie"]), 3)
                        self.assertEqual(len(record["iso"]), 6)  # K(K-1) ordered pairs
                        np.testing.assert_allclose(record["efficiency_residual"], 0.0, atol=1e-5)
        finally:
            rx.load_model = original


class GenderCueTests(unittest.TestCase):
    def test_cue_templates_reproduce_gender3(self):
        cues = ("occupation", "adjective", "hobby")
        self.assertEqual(rx.gender_cue_templates(rx.GENDER_FRAMES, cues), rx.GENDER3_TEMPLATES)
        self.assertEqual(rx.gender_cue_templates(rx.GENDER_HELDOUT_FRAMES, cues), rx.GENDER3_HELDOUT_TEMPLATES)

    def test_gender5_changes_exactly_one_cue(self):
        task = rx.TASKS["gender5"]
        self.assertEqual(task.paper_templates[0], "The {adjective} {occupation} with {hair} hair in a {clothing} who loves {hobby} said that")
        components = task.build(task.paper_templates[:1])
        self.assertEqual([c.name for c in components], list(rx.DEFAULT_GENDER5_CUES))
        n_values = {cue: 2 * len(rx.GENDER_CUE_PAIRS[cue]) for cue in rx.DEFAULT_GENDER5_CUES}
        for component in components:
            others = [n_values[cue] for cue in rx.DEFAULT_GENDER5_CUES if cue != component.name]
            self.assertEqual(len(component.references), len(rx.GENDER_CUE_PAIRS[component.name]) * int(np.prod(others)))
            for pair in component.references[:50]:
                changed = rx.changed_words(pair).split(" -> ")
                self.assertEqual(len(changed), 2)
                male, female = changed
                self.assertIn((male, female), rx.GENDER_CUE_PAIRS[component.name])

    def test_custom_cues_and_validation(self):
        task = rx.gender_cue_task("occupation,adjective,clothing,color")
        self.assertEqual(task.name, "gender_occupation+adjective+clothing+color")
        self.assertIn("in a {color} {clothing}", task.paper_templates[0])
        for bad in ("occupation,adjective,color", "occupation,hobby", "occupation,adjective,shoes", "occupation,adjective,hobby,hobby"):
            with self.assertRaises(SystemExit):
                rx.parse_cues(bad)


class ProbeAndGender5EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.model, self.tokenizer = tiny_model_and_tokenizer()
        self.original_loader = rx.load_model
        rx.load_model = lambda name, device: (self.model, self.tokenizer)
        self.directory = tempfile.TemporaryDirectory()

    def tearDown(self):
        rx.load_model = self.original_loader
        self.directory.cleanup()

    def test_probe_total_effects_match_the_evaluator(self):
        path = rx.run_probe(rx.parse_args([
            "probe", "--task", "gender3", "--reference-samples", "6", "--device", "cpu", "--output-dir", self.directory.name,
        ]))
        payload = json.loads(Path(path).read_text())
        self.assertEqual(payload["experiment"], "probe")
        task = rx.TASKS["gender3"]
        components, _ = rx.prepare_components(task, task.paper_templates, self.tokenizer, "sample", 6, 0)
        evaluator = rx.SubspaceCoalitionEvaluator(
            self.model, self.tokenizer, components, layer=1, n_mediators=8, target_token=" he",
            alternative_token=" she", outcome_mode="pair-probability", device=torch.device("cpu"), batch_size=16,
        )
        evaluator.set_basis(None)
        for k, row in enumerate(payload["splits"]["train"]):
            expected = evaluator(k, frozenset(range(8))) - evaluator(k, frozenset())
            self.assertAlmostEqual(row["total_effect"], expected, places=5)
            self.assertEqual(sum(v["n"] for v in row["by_pair"].values()), 6)

    def test_probe_with_custom_cues(self):
        path = rx.run_probe(rx.parse_args([
            "probe", "--cues", "occupation,adjective,clothing,color", "--reference-samples", "4",
            "--device", "cpu", "--output-dir", self.directory.name, "--tag", "colors",
        ]))
        self.assertTrue(Path(path).name.endswith("_colors.json"))
        payload = json.loads(Path(path).read_text())
        self.assertEqual([row["name"] for row in payload["splits"]["test"]], ["occupation", "adjective", "clothing", "color"])

    def test_gender5_compare_end_to_end(self):
        path = rx.run_compare(rx.parse_args([
            "compare", "--task", "gender5", "--layer", "1", "--n-mediators", "8", "--n-groups", "5",
            "--permutations", "8", "--device", "cpu", "--output-dir", self.directory.name, "--tag", "ours",
            "--methods", "ours,kmeans-conventional", "--null-samples", "10", "--reference-samples", "4",
        ]))
        self.assertTrue(Path(path).name.startswith("gender5_compare_L1_I8_J5"))
        self.assertTrue(Path(path).name.endswith("_ours.json"))
        payload = json.loads(Path(path).read_text())
        self.assertEqual(len(payload["train_components"]), 5)
        for method in payload["methods"].values():
            for split in ("train", "test"):
                record = method[split]
                self.assertEqual(len(record["partition"]), 5)
                self.assertEqual(len(record["shapley_ie"]), 5)
                self.assertEqual(len(record["iso"]), 20)
                np.testing.assert_allclose(record["efficiency_residual"], 0.0, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
