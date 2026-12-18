"""Faster Algorithm 1 for many low-level mediators (|I| = 32 or 64).

Same algorithm, same random permutations and same objective as
``thirdperson_abstraction.greedy_abstraction``; only the bookkeeping and the
model calls are faster:

* every coalition needed in one greedy step (all candidate merges, all
  permutations) is collected first and evaluated in large GPU batches;
* coalitions are 64-bit masks held in sorted numpy arrays instead of frozensets
  in a dict;
* the model is run only from the intervention layer upward, and only the two
  outcome logits at the last position are computed;
* identical reference pairs (the paper's draw is with replacement) are
  evaluated once and reused in the original order.

At start-up the fast forward pass is checked against the original evaluator on
random coalitions; the run stops if they disagree.

Usage: exactly like additional_experiments.py, e.g.

    python fast_search.py compare --task agreement --layer 5 --n-mediators 32 --n-groups 3 \\
        --references paper --methods ours --null-samples 200 --basis permuted --basis-seed 0 \\
        --tag permcheck_bs0 --device cuda --batch-size 4096

Only the search of "ours" is replaced; evaluation, nulls and output files are
unchanged.  Requires |I| <= 64.  Add --tf32 for faster (slightly less exact)
matrix products on A100/H100/H200 GPUs.
"""

from __future__ import annotations

import random
import sys
import time
from itertools import combinations
from typing import Sequence

import numpy as np
import torch

import additional_experiments as rx
from thirdperson_abstraction import (
    SearchResult,
    abstraction_quality,
    merge_partition,
    sampled_permutations,
)

MAX_MEDIATORS = 64
CHECK_TOLERANCE = 1e-4
MAX_CACHED_KEYS = 40_000_000  # cached coalition values (all inputs); beyond this the cache is cleared between greedy steps
TF32 = False  # set by --tf32: faster matrix products on Ampere/Hopper GPUs, slightly less exact


def group_mask(group: Sequence[int]) -> np.uint64:
    value = 0
    for mediator in group:
        value |= 1 << int(mediator)
    return np.uint64(value)


def mask_to_coalition(mask: np.uint64) -> frozenset:
    value = int(mask)
    return frozenset(i for i in range(MAX_MEDIATORS) if value >> i & 1)


class FastCoalitionValues:
    """Coalition values v_k(S) for 64-bit coalition masks, backed by a model evaluator."""

    def __init__(self, evaluator) -> None:
        if evaluator.n_mediators > MAX_MEDIATORS:
            raise ValueError(f"fast search supports at most {MAX_MEDIATORS} low-level mediators.")
        self.base = evaluator
        self.n = evaluator.n_mediators
        self.device = evaluator.device
        self.batch_size = evaluator.batch_size
        model = evaluator.model
        self.blocks = list(model.transformer.h[evaluator.layer :])
        self.ln_f = model.transformer.ln_f
        self.unembed = model.lm_head.weight  # (V, d)
        hidden = evaluator.hidden_size
        width = evaluator.block_size
        indicator = torch.zeros(self.n, hidden, device=self.device)
        for i in range(self.n):
            indicator[i, i * width : (i + 1) * width] = 1.0
        self.indicator = indicator
        self.shifts = np.arange(self.n, dtype=np.uint64)
        # Unique reference pairs per input component, plus the original order.
        self.references = []
        for rows in evaluator.reference_cache:
            unique, order, seen = [], [], {}
            for control_ids, treatment_hidden, control_hidden in rows:
                key = (tuple(control_ids.flatten().tolist()), treatment_hidden.cpu().numpy().tobytes())
                if key not in seen:
                    seen[key] = len(unique)
                    unique.append((control_ids, treatment_hidden, control_hidden))
                order.append(seen[key])
            self.references.append((unique, order))
        self.keys = [np.empty(0, dtype=np.uint64) for _ in self.references]
        self.values = [np.empty(0, dtype=float) for _ in self.references]
        self.rows = 0
        self.calls = 0
        self.evaluated = 0
        self.cleared = 0
        self.max_check_error = self._check_against_original()

    # ----------------------------------------------------------------- model
    @torch.inference_mode()
    def _forward_from_boundary(self, hidden: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            output = block(hidden)
            hidden = output[0] if isinstance(output, (tuple, list)) else output
        last = self.ln_f(hidden[:, -1, :])
        base = self.base
        if base.outcome_mode == "probability":
            return torch.softmax((last @ self.unembed.T).float(), dim=-1)[:, base.target_id]
        pair = (last @ self.unembed[[base.target_id, base.alternative_id]].T).float()
        if base.outcome_mode == "pair-probability":
            return torch.softmax(pair, dim=-1)[:, 0]
        return pair[:, 0] - pair[:, 1]

    @torch.inference_mode()
    def _evaluate_reference(self, reference, masks: np.ndarray) -> np.ndarray:
        _control_ids, treatment_hidden, control_hidden = reference
        delta = (treatment_hidden - control_hidden).float()  # (1, T, d)
        basis = self.base.basis
        rotated = delta @ basis if basis is not None else None
        out = np.empty(len(masks), dtype=float)
        for start in range(0, len(masks), self.batch_size):
            chunk = masks[start : start + self.batch_size]
            bits = ((chunk[:, None] >> self.shifts) & np.uint64(1)).astype(np.float32)
            dims = torch.from_numpy(bits).to(self.device) @ self.indicator  # (B, d)
            dims = dims[:, None, :]
            patch = delta * dims if basis is None else (rotated * dims) @ basis.T
            patched = control_hidden.expand(len(chunk), -1, -1) + patch.to(control_hidden.dtype)
            out[start : start + len(chunk)] = self._forward_from_boundary(patched).float().cpu().numpy()
            self.rows += len(chunk)
            self.calls += 1
        return out

    def _check_against_original(self) -> float:
        rng = np.random.default_rng(0)
        masks = rng.integers(0, 2, size=(24, self.n)).astype(np.uint64)
        masks = (masks << self.shifts).sum(axis=1).astype(np.uint64)
        masks = np.concatenate([np.array([0, group_mask(range(self.n))], dtype=np.uint64), masks])
        reference = self.references[0][0][0]
        fast = self._evaluate_reference(reference, masks)
        rows_before, calls_before = self.base.forward_rows, self.base.forward_calls
        slow = self.base._evaluate_reference(*reference, [mask_to_coalition(m) for m in masks])
        self.base.forward_rows, self.base.forward_calls = rows_before, calls_before
        error = float(np.max(np.abs(fast - slow)))
        print(f"fast_search: fast vs original forward pass, max |difference| = {error:.2e}", flush=True)
        if not error <= CHECK_TOLERANCE:
            raise RuntimeError(
                f"The fast forward pass disagrees with the original evaluator (max difference {error:.2e}); "
                "run additional_experiments.py instead."
            )
        return error

    # ----------------------------------------------------------------- cache
    def ensure(self, input_index: int, masks: np.ndarray) -> None:
        """Evaluate (and cache) every mask in `masks` not cached yet."""

        masks = np.unique(masks)
        have = self.keys[input_index]
        if have.size:
            position = np.minimum(np.searchsorted(have, masks), have.size - 1)
            masks = masks[have[position] != masks]
        if not masks.size:
            return
        unique, order = self.references[input_index]
        per_reference = [self._evaluate_reference(reference, masks) for reference in unique]
        sums = np.zeros(len(masks), dtype=float)
        for index in order:  # same summation order as the original evaluator
            sums += per_reference[index]
        means = sums / len(order)
        self.evaluated += len(masks)
        keys = np.concatenate([have, masks])
        values = np.concatenate([self.values[input_index], means])
        sort = np.argsort(keys, kind="stable")
        self.keys[input_index] = keys[sort]
        self.values[input_index] = values[sort]

    def get(self, input_index: int, masks: np.ndarray) -> np.ndarray:
        keys = self.keys[input_index]
        position = np.searchsorted(keys, masks)
        return self.values[input_index][position]

    def unique_coalitions(self) -> int:
        return self.evaluated

    def trim(self) -> None:
        """Clear the cache when it grows too large (|I| = 64); results are unchanged."""

        if sum(len(keys) for keys in self.keys) > MAX_CACHED_KEYS:
            self.keys = [np.empty(0, dtype=np.uint64) for _ in self.keys]
            self.values = [np.empty(0, dtype=float) for _ in self.values]
            self.cleared += 1


class GameValues:
    """The same interface for a plain coalition-value function (used in tests)."""

    def __init__(self, coalition_value, n_mediators: int) -> None:
        self.coalition_value = coalition_value
        self.n = n_mediators
        self.cache: dict = {}

    def ensure(self, input_index: int, masks: np.ndarray) -> None:
        for mask in np.unique(masks):
            key = (input_index, int(mask))
            if key not in self.cache:
                self.cache[key] = self.coalition_value(input_index, mask_to_coalition(mask))

    def get(self, input_index: int, masks: np.ndarray) -> np.ndarray:
        flat = [self.cache[input_index, int(mask)] for mask in masks.ravel()]
        return np.asarray(flat, dtype=float).reshape(masks.shape)


def _prefix_masks(partition, permutations) -> tuple:
    groups = np.array([group_mask(group) for group in partition], dtype=np.uint64)
    order = np.asarray(permutations, dtype=np.int64)
    prefixes = np.bitwise_or.accumulate(groups[order], axis=1)  # (N, m)
    return order, prefixes


def _shapley_from_cache(values, partition, order, prefixes, n_inputs: int, full: np.uint64) -> tuple:
    m = len(partition)
    effects = np.zeros((n_inputs, m), dtype=float)
    totals = np.zeros(n_inputs, dtype=float)
    empty = np.array([0], dtype=np.uint64)
    for k in range(n_inputs):
        v_empty = values.get(k, empty)[0]
        after = values.get(k, prefixes)  # (N, m)
        before = np.concatenate([np.full((after.shape[0], 1), v_empty), after[:, :-1]], axis=1)
        effects[k] = np.bincount(order.ravel(), weights=(after - before).ravel(), minlength=m) / len(order)
        totals[k] = values.get(k, np.array([full], dtype=np.uint64))[0] - v_empty
    return effects, totals


def fast_greedy_abstraction(
    n_mediators: int,
    n_inputs: int,
    values,
    *,
    n_groups: int,
    permutation_samples: int,
    distinctness_target: float,
    penalty: float,
    distinctness_mode: str,
    seed: int,
    epsilon: float = 1e-8,
) -> SearchResult:
    """thirdperson_abstraction.greedy_abstraction with batched coalition evaluation."""

    if n_mediators > MAX_MEDIATORS:
        raise ValueError(f"fast search supports at most {MAX_MEDIATORS} low-level mediators.")
    rng = random.Random(seed)
    partition = tuple((i,) for i in range(n_mediators))
    full = group_mask(range(n_mediators))
    started = time.time()
    history: list = [{"event": "initialization", "partition": [list(group) for group in partition]}]

    def quality_of(effects, totals):
        return abstraction_quality(
            effects,
            totals,
            distinctness_target=distinctness_target,
            penalty=penalty,
            distinctness_mode=distinctness_mode,
            epsilon=epsilon,
        )

    while len(partition) > n_groups:
        candidates = []
        for first, second in combinations(range(len(partition)), 2):
            candidate = merge_partition(partition, first, second)
            permutations = sampled_permutations(len(candidate), permutation_samples, rng)  # same RNG stream
            order, prefixes = _prefix_masks(candidate, permutations)
            candidates.append((candidate, order, prefixes))
        needed = np.concatenate(
            [np.array([0, full], dtype=np.uint64)] + [prefixes.ravel() for _, _, prefixes in candidates]
        )
        if hasattr(values, "trim"):
            values.trim()
        for k in range(n_inputs):
            values.ensure(k, needed)
        best = None
        for candidate, order, prefixes in candidates:
            effects, totals = _shapley_from_cache(values, candidate, order, prefixes, n_inputs, full)
            quality = quality_of(effects, totals)
            if best is None or quality.objective < best[0]:  # first minimum, as min() in the original
                best = (quality.objective, candidate, effects, totals, quality)
        _, partition, effects, totals, quality = best
        history.append(
            {
                "event": "merge",
                "groups_remaining": len(partition),
                "partition": [list(group) for group in partition],
                "leakage": quality.leakage,
                "paper_distinctness": quality.paper_distinctness,
                "robust_distinctness": quality.robust_distinctness,
                "profile_distinctness": quality.profile_distinctness,
                "objective_distinctness": quality.objective_distinctness,
                "objective": quality.objective,
            }
        )
        rows = getattr(values, "rows", 0)
        print(
            f"fast_search: {len(partition)} groups, objective {quality.objective:.4f}, "
            f"{time.time() - started:.0f} s, {rows:,} forward rows so far",
            flush=True,
        )

    final_rng = random.Random(rng.randrange(2**63))
    permutations = sampled_permutations(len(partition), permutation_samples, final_rng)
    order, prefixes = _prefix_masks(partition, permutations)
    needed = np.concatenate([np.array([0, full], dtype=np.uint64), prefixes.ravel()])
    for k in range(n_inputs):
        values.ensure(k, needed)
    effects, totals = _shapley_from_cache(values, partition, order, prefixes, n_inputs, full)
    quality = quality_of(effects, totals)
    history.append(
        {
            "event": "final_reestimate",
            "partition": [list(group) for group in partition],
            "leakage": quality.leakage,
            "paper_distinctness": quality.paper_distinctness,
            "robust_distinctness": quality.robust_distinctness,
            "profile_distinctness": quality.profile_distinctness,
            "objective_distinctness": quality.objective_distinctness,
            "dominance_confidence": quality.dominance_confidence.tolist(),
            "normalized_profiles": quality.normalized_profiles.tolist(),
            "objective": quality.objective,
        }
    )
    return SearchResult(partition, effects, totals, quality, tuple(history))


def greedy_abstraction_fast_adapter(n_mediators, n_inputs, coalition_value, **kwargs) -> SearchResult:
    """Drop-in replacement for greedy_abstraction inside additional_experiments.run_searches."""

    if hasattr(coalition_value, "reference_cache"):
        values = FastCoalitionValues(coalition_value)
        result = fast_greedy_abstraction(n_mediators, n_inputs, values, **kwargs)
        base_counters = coalition_value.counters

        def counters() -> dict:
            counts = base_counters()
            counts.update(
                forward_rows=int(values.rows),
                forward_calls=int(values.calls),
                unique_coalitions=values.unique_coalitions(),
                cache_cleared=values.cleared,
                fast_search=True,
                fast_check_max_error=values.max_check_error,
                tf32=TF32,
            )
            return counts

        coalition_value.counters = counters
        return result
    return fast_greedy_abstraction(n_mediators, n_inputs, GameValues(coalition_value, n_mediators), **kwargs)


def main(argv=None) -> None:
    global TF32
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--tf32" in argv:
        argv.remove("--tf32")
        TF32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("fast_search: TF32 matrix products enabled", flush=True)
    rx.greedy_abstraction = greedy_abstraction_fast_adapter
    rx.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
