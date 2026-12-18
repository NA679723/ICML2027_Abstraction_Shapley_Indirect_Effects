"""Ground-truth test of Algorithm 1 on a synthetic model with planted mediator groups.

The low-level model has the form of Eq. (1) of the paper: I causally
non-ordered mediators M^i = f_i(X, U) and an output Y = f_Y(M^1, ..., M^I)
with no direct effect.  Two binary input attributes X^1, X^2 are planted in
disjoint mediator sets S_1 and S_2; the remaining mediators S_0 carry context
only (or, with --offgroup > 0, a weak share of one attribute).  Within each
planted set the output can depend on the mediators jointly (a soft majority
gate), so single mediators can have near-zero conventional indirect effects
while the set as a whole carries the attribute's whole effect.

Mediator i has two coordinates, one per attribute:
    M^i_c = A_{i,c} X^c + sigma_u U_{i,c},        c = 1, 2,
and the output reads them through
    z_c = sum_i W_{i,c} M^i_c                     (planted readouts, weights sum to 1)
    n   = sum_{i in S_0} r_i (M^i_1 + M^i_2)      (context readout of S_0)
    Y   = sigmoid(c_0 + a_1 h(z_1) + a_2 h(z_2) + n),
    h(z) = (1 - alpha) z + alpha g(z),   g = sigmoid gate normalised so g(0)=0, g(1)=1.
alpha = 0 makes each planted set additive; alpha = 1 makes it a soft majority
gate.  A mediator in S_1 is "mixed" if it also carries X^2 (A_{i,2} = 1, read
by z_2).

Every method (Algorithm 1 and the baselines) is the paper's own code, copied
unchanged into paper_algorithm.py; only the coalition values come from this
synthetic model instead of GPT-2.  The ground truth is the planted grouping of
the pure signal mediators (S_1 without mixed mediators, and S_2).  Context
mediators S_0 are (near) null players, which the paper notes may sit in any
group, so recovery is scored on the signal mediators only.

Usage
    python synthetic_ground_truth.py single --interaction 1.0 --seed 0
    python synthetic_ground_truth.py run --sweep all --seeds 20 --jobs 8 --out results/synthetic.jsonl
    python synthetic_ground_truth.py summarize results/synthetic.jsonl --latex results/synthetic_tables.tex
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import random
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # also under python -P / -I
import paper_algorithm as pa  # noqa: E402

K_INPUTS = 2

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticConfig:
    n_mediators: int = 32            # |I|, as in the paper
    group_sizes: tuple = (10, 6)     # |S_1|, |S_2|; the other mediators form S_0
    interaction: float = 0.5         # alpha in [0, 1]: 0 additive, 1 soft majority gate
    sharpness: float = 12.0          # beta of the gate
    threshold: float = 0.5           # theta: fraction of a set's readout weight that must switch
    heterogeneity: float = 0.5       # readout weights ~ U[1-h, 1+h] before normalisation
    offgroup: float = 0.25           # eta: loading of each S_0 mediator on one attribute
    counteracting: float = 0.0       # share of S_0 mediators whose off-group effect has the opposite sign
    n_mixed: int = 0                 # mediators of S_1 that also carry X^2
    context_noise: float = 0.2       # sigma_u
    context_weight: float = 0.5      # std of r_i (S_0 readout into the output logit)
    gains: tuple = (4.0, 2.5)        # a_1, a_2 (output logit scale)
    references: int = 8              # B reference samples per attribute, as in the paper
    seed: int = 0                    # model draw (roles, weights, references)


@dataclass(frozen=True)
class SearchConfig:
    n_groups: int = 3                # J, as in the paper
    permutations: int = 64           # N
    distinctness_target: float = 1.0 # delta
    penalty: float = 10.0            # lambda
    epsilon: float = 1e-8
    null_samples: int = 200          # random partitions for the null / random baseline
    methods: tuple = ("ours", "greedy-conventional", "kmeans-conventional", "kmeans-shapley")


BASE = SyntheticConfig()

# One factor at a time from BASE: name -> (knob, values, other settings changed from BASE).
SWEEPS = {
    "base": ("interaction", [BASE.interaction], {}),
    "interaction": ("interaction", [0.0, 0.25, 0.5, 0.75, 1.0], {}),
    # From a soft majority gate (0.5) to a near-unanimity (AND-like) gate (0.95), fully gated.
    "threshold": ("threshold", [0.5, 0.65, 0.8, 0.9, 0.95], {"interaction": 1.0}),
    "heterogeneity": ("heterogeneity", [0.0, 0.25, 0.5, 0.75, 0.9], {}),
    "offgroup": ("offgroup", [0.0, 0.25, 0.5, 1.0, 2.0], {}),
    "mixed": ("n_mixed", [0, 1, 2, 3, 4], {}),
    "counteracting": ("counteracting", [0.0, 0.25, 0.5], {}),
}

METHOD_KEYS = {
    "ours": "ours_greedy_shapley",
    "greedy-conventional": "greedy_conventional_ie",
    "kmeans-conventional": "kmeans_conventional_ie",
    "kmeans-shapley": "kmeans_low_level_shapley",
}


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=float)))


# ---------------------------------------------------------------------------
# Synthetic low-level causal model
# ---------------------------------------------------------------------------


class SyntheticModel:
    """Deterministic low-level model with planted mediator sets and fixed reference samples."""

    def __init__(self, cfg: SyntheticConfig) -> None:
        self.cfg = cfg
        n, (n1, n2) = cfg.n_mediators, cfg.group_sizes
        if n1 < 1 or n2 < 1 or n1 + n2 > n:
            raise ValueError("group_sizes must be positive and fit in n_mediators.")
        if not 0 <= cfg.n_mixed < n1:
            raise ValueError("n_mixed must lie in [0, |S_1|).")
        if not 0.0 <= cfg.heterogeneity < 1.0:
            raise ValueError("heterogeneity must lie in [0, 1).")
        if n > pa.MAX_MEDIATORS:
            raise ValueError(f"at most {pa.MAX_MEDIATORS} mediators (64-bit coalition masks).")
        rng = np.random.default_rng(cfg.seed)
        self.n_mediators = n

        # Planted roles at random indices, so index order carries no information.
        order = rng.permutation(n)
        self.s1 = np.sort(order[:n1])
        self.s2 = np.sort(order[n1 : n1 + n2])
        self.s0 = np.sort(order[n1 + n2 :])
        self.mixed = np.sort(rng.choice(self.s1, size=cfg.n_mixed, replace=False)) if cfg.n_mixed else np.array([], dtype=int)
        self.pure1 = np.setdiff1d(self.s1, self.mixed)

        # Loadings A (I x 2): which attribute each mediator coordinate carries.
        A = np.zeros((n, K_INPUTS))
        A[self.s1, 0] = 1.0
        A[self.s2, 1] = 1.0
        A[self.mixed, 1] = 1.0
        # Each S_0 mediator carries one attribute weakly.  By default its effect has the
        # attribute's own sign (condition (ii) of the identifiability argument: nothing
        # counteracts); --counteracting flips the sign for that share of S_0.
        self.offgroup_attribute = rng.integers(0, K_INPUTS, size=len(self.s0))
        self.offgroup_sign = np.where(rng.random(len(self.s0)) < cfg.counteracting, -1.0, 1.0)
        A[self.s0, self.offgroup_attribute] = cfg.offgroup * self.offgroup_sign
        self.A = A

        # Readouts: z_1 reads coordinate 1 of S_1, z_2 reads coordinate 2 of S_2 and the mixed mediators.
        h = cfg.heterogeneity
        W = np.zeros((n, K_INPUTS))
        w1 = rng.uniform(1 - h, 1 + h, size=n)
        w2 = rng.uniform(1 - h, 1 + h, size=n)
        members2 = np.union1d(self.s2, self.mixed)
        W[self.s1, 0] = w1[self.s1] / w1[self.s1].sum()
        W[members2, 1] = w2[members2] / w2[members2].sum()
        self.W = W
        r = np.zeros(n)
        r[self.s0] = np.abs(rng.normal(0.0, cfg.context_weight, size=len(self.s0)))
        self.r = r
        self.c0 = -0.5 * (cfg.gains[0] + cfg.gains[1])
        lo, hi = sigmoid(-cfg.sharpness * cfg.threshold), sigmoid(cfg.sharpness * (1 - cfg.threshold))
        self._gate_lo, self._gate_span = lo, hi - lo

        # Reference samples (X^{-k}, U) ~ P_{-k,U}: B draws per attribute, reused for every coalition,
        # with control x'^k = 0 and treatment x^k = 1 sharing the same (X^{-k}, U).
        B = cfg.references
        self.treated, self.control = [], []
        for k in range(K_INPUTS):
            x = rng.integers(0, 2, size=(B, K_INPUTS)).astype(float)
            u = rng.normal(size=(B, n, K_INPUTS))
            x_treat, x_ctrl = x.copy(), x.copy()
            x_treat[:, k], x_ctrl[:, k] = 1.0, 0.0
            self.treated.append(self.mediators(x_treat, u))
            self.control.append(self.mediators(x_ctrl, u))
        # Linear readouts of the control run and the per-mediator readout changes (B x I x 3).
        self._base = [self.readouts(m) for m in self.control]
        self._delta = [self._mediator_readouts(t - c) for t, c in zip(self.treated, self.control)]
        self._delta_flat = [d.transpose(1, 0, 2).reshape(n, -1) for d in self._delta]
        self._tables: dict = {}

    # ---- structural equations --------------------------------------------
    def mediators(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """M (B x I x 2) for inputs x (B x 2) and context u (B x I x 2)."""
        return self.A[None, :, :] * x[:, None, :] + self.cfg.context_noise * u

    def _mediator_readouts(self, m: np.ndarray) -> np.ndarray:
        """Per-mediator contributions to (z_1, z_2, n): (B x I x 3)."""
        return np.stack([self.W[:, 0] * m[..., 0], self.W[:, 1] * m[..., 1], self.r * (m[..., 0] + m[..., 1])], axis=-1)

    def readouts(self, m: np.ndarray) -> np.ndarray:
        return self._mediator_readouts(m).sum(axis=-2)

    def _h(self, z):
        gate = (sigmoid(self.cfg.sharpness * (z - self.cfg.threshold)) - self._gate_lo) / self._gate_span
        return (1.0 - self.cfg.interaction) * z + self.cfg.interaction * gate

    def outcome_from_readouts(self, R: np.ndarray) -> np.ndarray:
        a1, a2 = self.cfg.gains
        return sigmoid(self.c0 + a1 * self._h(R[..., 0]) + a2 * self._h(R[..., 1]) + R[..., 2])

    def outcome(self, m: np.ndarray) -> np.ndarray:
        """Y = f_Y(M) for mediator configurations m (... x I x 2)."""
        return self.outcome_from_readouts(self.readouts(m))

    # ---- coalition values v_k^L(S) -------------------------------------------
    def _byte_tables(self, k: int) -> list:
        """For each byte of a coalition mask, the summed readout change of every bit pattern.

        A coalition's readout change is then the sum of a few table rows, added in a
        fixed order, so a coalition gets bit-identical values in any batch; the fast
        and the original greedy implementations therefore see exactly the same game.
        """
        if k not in self._tables:
            delta = self._delta_flat[k]
            tables = []
            for start in range(0, self.n_mediators, 8):
                table = np.zeros((256, delta.shape[1]))
                for pattern in range(256):
                    for bit in range(8):
                        if pattern >> bit & 1 and start + bit < self.n_mediators:
                            table[pattern] += delta[start + bit]
                tables.append(table)
            self._tables[k] = tables
        return self._tables[k]

    def values_from_masks(self, k: int, masks: np.ndarray, chunk: int = 131072) -> np.ndarray:
        """v_k(S) for coalitions given as 64-bit masks (bit i = mediator i takes its treatment value)."""
        masks = np.ascontiguousarray(np.asarray(masks, dtype=np.uint64).ravel())
        out = np.empty(len(masks))
        tables = self._byte_tables(k)
        B = self.cfg.references
        base = self._base[k].reshape(1, -1)
        for start in range(0, len(masks), chunk):
            part = masks[start : start + chunk]
            octets = part.astype("<u8").view(np.uint8).reshape(len(part), 8)
            change = tables[0][octets[:, 0]]
            for byte in range(1, len(tables)):
                change = change + tables[byte][octets[:, byte]]
            R = (base + change).reshape(len(part), B, 3)
            out[start : start + chunk] = self.outcome_from_readouts(R).mean(axis=1)
        return out

    def values_from_bits(self, k: int, bits: np.ndarray) -> np.ndarray:
        """v_k(S) for coalitions given as a boolean matrix (n_coalitions x I)."""
        bits = np.asarray(bits, dtype=bool)
        weights = np.uint64(1) << np.arange(self.n_mediators, dtype=np.uint64)
        masks = np.bitwise_or.reduce(np.where(bits, weights[None, :], np.uint64(0)), axis=1) if len(bits) else np.zeros(0, np.uint64)
        return self.values_from_masks(k, masks)

    def direct_value(self, k: int, coalition: Iterable[int]) -> float:
        """Slow reference implementation: build the hybrid mediators of Eq. (5) explicitly."""
        inside = np.zeros(self.n_mediators, dtype=bool)
        inside[list(coalition)] = True
        hybrid = np.where(inside[None, :, None], self.treated[k], self.control[k])
        return float(self.outcome(hybrid).mean())

    # ---- planted structure ---------------------------------------------------
    def planted_partition(self) -> tuple:
        """The planted abstraction with J = 3: S_1 (with mixed mediators), S_2, S_0."""
        groups = [tuple(int(i) for i in self.s1), tuple(int(i) for i in self.s2)]
        if len(self.s0):
            groups.append(tuple(int(i) for i in self.s0))
        return pa.normalize_partition(groups)

    def roles(self) -> dict:
        return {
            "S1": self.s1.tolist(),
            "S2": self.s2.tolist(),
            "S0": self.s0.tolist(),
            "mixed": self.mixed.tolist(),
            "S0_offgroup_attribute": self.offgroup_attribute.tolist(),
            "S0_offgroup_sign": self.offgroup_sign.tolist(),
        }


class SyntheticGame:
    """Coalition values in both interfaces the paper's code uses.

    * fast_search interface: ``ensure(k, masks)`` / ``get(k, masks)`` on 64-bit masks
      (used by ``fast_greedy_abstraction``);
    * callable interface: ``evaluator(k, frozenset)`` with optional ``prefetch``
      (used by ``greedy_search``, ``single_block_ie``, ``permutation_shapley`` and
      ``evaluate_partition``).
    Values are exact expectations over the model's fixed B reference samples.
    """

    def __init__(self, model: SyntheticModel) -> None:
        self.model = model
        self.n = model.n_mediators
        self.n_mediators = model.n_mediators
        self.rows = 0
        self._cache: dict = {}

    # fast_search interface (values are cheap, so nothing needs caching)
    def ensure(self, input_index: int, masks: np.ndarray) -> None:
        return None

    def get(self, input_index: int, masks: np.ndarray) -> np.ndarray:
        masks = np.asarray(masks, dtype=np.uint64)
        self.rows += masks.size
        return self.model.values_from_masks(input_index, masks).reshape(masks.shape)

    # callable interface
    def prefetch(self, input_index: int, coalitions) -> None:
        missing = []
        for coalition in coalitions:
            key = (input_index, frozenset(coalition))
            if key not in self._cache:
                missing.append(key)
        missing = list(dict.fromkeys(missing))
        if not missing:
            return
        bits = np.zeros((len(missing), self.n), dtype=bool)
        for row, (_, coalition) in enumerate(missing):
            bits[row, list(coalition)] = True
        values = self.model.values_from_bits(input_index, bits)
        self.rows += len(missing)
        for key, value in zip(missing, values):
            self._cache[key] = float(value)

    def __call__(self, input_index: int, coalition) -> float:
        key = (input_index, frozenset(coalition))
        if key not in self._cache:
            self.prefetch(input_index, [key[1]])
        return self._cache[key]

    def counters(self) -> dict:
        return {"coalition_rows": int(self.rows), "cached_coalitions": len(self._cache)}


# ---------------------------------------------------------------------------
# Recovery metrics
# ---------------------------------------------------------------------------


def adjusted_rand_index(truth: Sequence[int], predicted: Sequence[int]) -> float:
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if len(truth) != len(predicted):
        raise ValueError("label vectors differ in length")
    _, t = np.unique(truth, return_inverse=True)
    _, p = np.unique(predicted, return_inverse=True)
    table = np.zeros((t.max() + 1, p.max() + 1))
    np.add.at(table, (t, p), 1.0)
    pairs = lambda x: x * (x - 1) / 2.0
    index = pairs(table).sum()
    rows, cols = pairs(table.sum(axis=1)).sum(), pairs(table.sum(axis=0)).sum()
    expected = rows * cols / pairs(len(truth))
    maximum = 0.5 * (rows + cols)
    if maximum == expected:  # both labelings trivial (one cluster, or all singletons)
        return 1.0
    return float((index - expected) / (maximum - expected))


def recovery_scores(partition, model: SyntheticModel) -> dict:
    """Does the partition recover the planted grouping of the pure signal mediators?"""
    label = {int(i): j for j, group in enumerate(partition) for i in group}
    pure1, pure2 = [int(i) for i in model.pure1], [int(i) for i in model.s2]
    truth = [0] * len(pure1) + [1] * len(pure2)
    predicted = [label[i] for i in pure1 + pure2]
    groups1, groups2 = {label[i] for i in pure1}, {label[i] for i in pure2}
    exact = len(groups1) == 1 and len(groups2) == 1 and groups1 != groups2
    return {
        "exact_recovery": bool(exact),
        "ari_signal": adjusted_rand_index(truth, predicted),
        "s1_split_into": len(groups1),
        "s2_split_into": len(groups2),
        "s1_s2_share_a_group": bool(groups1 & groups2),
    }


# ---------------------------------------------------------------------------
# Methods (the paper's code, called as in additional_experiments.run_searches)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def quiet(enabled: bool = True):
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def run_methods(model: SyntheticModel, scfg: SearchConfig, seed: int, verbose: bool = False) -> dict:
    n, J = model.n_mediators, scfg.n_groups
    config = pa.EvalConfig(scfg.distinctness_target, scfg.penalty, scfg.epsilon)
    methods = {}
    for name in scfg.methods:
        game = SyntheticGame(model)
        started = time.time()
        extra = {}
        if name == "ours":
            with quiet(not verbose):
                result = pa.fast_greedy_abstraction(
                    n, K_INPUTS, game,
                    n_groups=J,
                    permutation_samples=scfg.permutations,
                    distinctness_target=scfg.distinctness_target,
                    penalty=scfg.penalty,
                    distinctness_mode="paper",
                    seed=seed,
                    epsilon=scfg.epsilon,
                )
            partition = result.partition
            extra["search_history"] = [
                {key: row[key] for key in ("groups_remaining", "leakage", "paper_distinctness", "objective") if key in row}
                for row in result.history if row.get("event") == "merge"
            ]
        elif name == "greedy-conventional":
            partition, _history = pa.greedy_search(n, J, pa.conventional_group_effects(game, K_INPUTS), config)
        elif name == "kmeans-conventional":
            effects, totals = pa.single_block_ie(game, K_INPUTS, n)
            partition = pa.kmeans_partition(pa.effect_profiles(effects, totals, scfg.epsilon), J, seed)
            extra["low_level_effects"] = effects.tolist()
        elif name == "kmeans-shapley":
            permutations = pa.sampled_permutations(n, scfg.permutations, random.Random(seed))
            singletons = tuple((i,) for i in range(n))
            effects, totals = pa.permutation_shapley(singletons, K_INPUTS, game, permutations)
            partition = pa.kmeans_partition(pa.effect_profiles(effects, totals, scfg.epsilon), J, seed)
            extra["low_level_effects"] = effects.tolist()
        else:
            raise ValueError(f"unknown method {name}")
        methods[METHOD_KEYS[name]] = {
            "partition": [list(map(int, group)) for group in pa.normalize_partition(partition)],
            "seconds": time.time() - started,
            "compute": game.counters(),
            **extra,
        }
    return methods


def evaluate(partition, model: SyntheticModel, scfg: SearchConfig, null: bool, seed: int) -> dict:
    """Exact high-level Shapley IEs, L, D, Cause/Iso/Disentangle (paper code) plus recovery."""
    game = SyntheticGame(model)
    config = pa.EvalConfig(scfg.distinctness_target, scfg.penalty, scfg.epsilon)
    partition = pa.normalize_partition(partition)
    record = pa.evaluate_partition(partition, game, K_INPUTS, config)
    record.update(recovery_scores(partition, model))
    if null:
        record["random_partition_null"] = pa.random_partition_null(
            partition, game, K_INPUTS, model.n_mediators, config,
            samples=scfg.null_samples, seed=seed + 7919, observed=record,
        )
    return record


def random_baseline(reference_partition, model: SyntheticModel, scfg: SearchConfig, seed: int) -> dict:
    """Recovery of random partitions with the same group sizes as ``reference_partition``."""
    rng = random.Random(seed + 7919)  # the same draws as random_partition_null
    rows = [recovery_scores(pa.random_partition_like(reference_partition, model.n_mediators, rng), model)
            for _ in range(scfg.null_samples)]
    return {
        "samples": scfg.null_samples,
        "exact_recovery_rate": float(np.mean([row["exact_recovery"] for row in rows])),
        "ari_signal_mean": float(np.mean([row["ari_signal"] for row in rows])),
        "ari_signal_median": float(np.median([row["ari_signal"] for row in rows])),
    }


def run_one(cfg: SyntheticConfig, scfg: SearchConfig, *, null_for: Sequence[str] = ("ours_greedy_shapley",), verbose: bool = False) -> dict:
    started = time.time()
    model = SyntheticModel(cfg)
    methods = run_methods(model, scfg, cfg.seed, verbose=verbose)
    for key, method in methods.items():
        method["eval"] = evaluate(method["partition"], model, scfg, null=key in null_for, seed=cfg.seed)
    planted = evaluate(model.planted_partition(), model, scfg, null=False, seed=cfg.seed)
    reference = methods.get("ours_greedy_shapley", {}).get("partition") or [list(g) for g in model.planted_partition()]
    return {
        "config": asdict(cfg),
        "search": asdict(scfg),
        "roles": model.roles(),
        "planted": planted,
        "methods": methods,
        "random_partitions": random_baseline(reference, model, scfg, cfg.seed),
        "seconds": time.time() - started,
    }


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


def sweep_jobs(sweeps: Sequence[str], seeds: Sequence[int], base: SyntheticConfig) -> list:
    jobs, seen = [], set()
    for sweep in sweeps:
        knob, values, fixed = SWEEPS[sweep]
        for value in values:
            for seed in seeds:
                cfg = replace(base, **{**fixed, knob: value, "seed": seed})
                key = (sweep, knob, value, seed)
                if key not in seen:
                    seen.add(key)
                    jobs.append((sweep, knob, value, cfg))
    return jobs


def _work(job) -> list:
    """Run one configuration once and label it for every sweep that contains it."""
    cfg, scfg, labels = job
    row = run_one(cfg, scfg)
    lines = []
    for sweep, knob, value in labels:
        row.update({"sweep": sweep, "knob": knob, "value": value})
        lines.append(json.dumps(to_jsonable(row)))
    return lines


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def done_keys(path: Path) -> set:
    keys = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                keys.add((row["sweep"], row["knob"], json.dumps(row["value"]), row["config"]["seed"]))
    return keys


def command_run(args) -> None:
    sweeps = list(SWEEPS) if args.sweep == ["all"] else args.sweep
    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    base = replace(BASE, references=args.references)
    scfg = SearchConfig(permutations=args.permutations, null_samples=args.null_samples,
                        methods=tuple(args.methods))
    jobs = sweep_jobs(sweeps, seeds, base)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    finished = done_keys(args.out)
    # A configuration that appears in several sweeps (BASE does) is run once and labelled for each.
    pending: dict = {}
    for s, k, v, c in jobs:
        if (s, k, json.dumps(v), c.seed) not in finished:
            pending.setdefault(c, []).append((s, k, v))
    todo = [(c, scfg, labels) for c, labels in pending.items()]
    n_rows = sum(len(labels) for labels in pending.values())
    print(f"{len(jobs)} rows requested, {len(jobs) - n_rows} already in {args.out}; running {len(todo)} distinct "
          f"configurations with {args.jobs} worker(s)", flush=True)
    started = time.time()
    with args.out.open("a") as handle:
        def write(count, lines):
            handle.write("".join(line + "\n" for line in lines))
            handle.flush()
            print(f"  {count}/{len(todo)} done, {time.time() - started:.0f} s", flush=True)

        if args.jobs > 1:
            with mp.get_context("spawn").Pool(args.jobs) as pool:
                for count, lines in enumerate(pool.imap_unordered(_work, todo), 1):
                    write(count, lines)
        else:
            for count, job in enumerate(todo, 1):
                write(count, _work(job))
    print(f"wrote {args.out}")


def command_single(args) -> None:
    cfg = replace(BASE, seed=args.seed, references=args.references, interaction=args.interaction,
                  heterogeneity=args.heterogeneity, offgroup=args.offgroup, n_mixed=args.n_mixed,
                  counteracting=args.counteracting, threshold=args.threshold, sharpness=args.sharpness)
    scfg = SearchConfig(permutations=args.permutations, null_samples=args.null_samples, methods=tuple(args.methods))
    row = run_one(cfg, scfg, verbose=args.verbose)
    print(json.dumps(row["config"]))
    print("roles:", json.dumps(row["roles"]))
    planted = row["planted"]
    print(f"total effects: {np.round(planted['total_effects'], 4).tolist()}")
    print(f"{'partition':28s} {'exact':>5s} {'ARI':>6s} {'L':>6s} {'D':>4s} {'Disent.':>7s} {'s':>6s}")
    print(f"{'planted':28s} {'yes':>5s} {1.0:6.3f} {planted['leakage_L']:6.3f} {planted['distinctness_D']:4.1f} "
          f"{planted['disentangle']:7.3f} {'':>6s}")
    for key, method in row["methods"].items():
        e = method["eval"]
        print(f"{key:28s} {'yes' if e['exact_recovery'] else 'no':>5s} {e['ari_signal']:6.3f} {e['leakage_L']:6.3f} "
              f"{e['distinctness_D']:4.1f} {e['disentangle']:7.3f} {method['seconds']:6.1f}")
    rnd = row["random_partitions"]
    print(f"{'random (same sizes as ours)':28s} {rnd['exact_recovery_rate']:5.2f} {rnd['ari_signal_mean']:6.3f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(to_jsonable(row), indent=1))
        print(f"wrote {args.out}")


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------

LABELS = {
    "ours_greedy_shapley": "Algorithm~1 (ours)",
    "greedy_conventional_ie": "Greedy, conventional IE",
    "kmeans_low_level_shapley": "$k$-means, low-level Shapley IE",
    "kmeans_conventional_ie": "$k$-means, conventional IE",
    "random": "Random partitions",
    "planted": "Planted partition",
}
KNOB_LABELS = {
    "interaction": r"Interaction $\alpha$",
    "heterogeneity": r"Weight heterogeneity $h$",
    "offgroup": r"Off-group loading $\eta$",
    "n_mixed": r"Mixed mediators",
    "counteracting": r"Counteracting share",
    "threshold": r"Gate threshold $\theta$ ($\alpha=1$)",
}


def aggregate(rows: list) -> dict:
    """(sweep, value) -> method -> mean metrics over seeds."""
    table: dict = {}
    for row in rows:
        cell = table.setdefault((row["sweep"], json.dumps(row["value"])), {"_value": row["value"], "_knob": row["knob"]})
        for key, method in row["methods"].items():
            e = method["eval"]
            entry = cell.setdefault(key, {"exact": [], "ari": [], "L": [], "D": [], "disentangle": [], "seconds": []})
            entry["exact"].append(float(e["exact_recovery"]))
            entry["ari"].append(e["ari_signal"])
            entry["L"].append(e["leakage_L"])
            entry["D"].append(e["distinctness_D"])
            entry["disentangle"].append(e["disentangle"])
            entry["seconds"].append(method["seconds"])
        p = row["planted"]
        entry = cell.setdefault("planted", {"exact": [], "ari": [], "L": [], "D": [], "disentangle": [], "seconds": []})
        entry["exact"].append(1.0); entry["ari"].append(1.0); entry["L"].append(p["leakage_L"])
        entry["D"].append(p["distinctness_D"]); entry["disentangle"].append(p["disentangle"]); entry["seconds"].append(0.0)
        r = row["random_partitions"]
        entry = cell.setdefault("random", {"exact": [], "ari": [], "L": [], "D": [], "disentangle": [], "seconds": []})
        entry["exact"].append(r["exact_recovery_rate"]); entry["ari"].append(r["ari_signal_mean"])
        null = row["methods"].get("ours_greedy_shapley", {}).get("eval", {}).get("random_partition_null")
        if null:
            entry["L"].append(null["leakage_L"]["mean"]); entry["D"].append(null["distinctness_D"]["mean"])
            entry["disentangle"].append(null["disentangle"]["mean"])
    out = {}
    for key, cell in table.items():
        out[key] = {"_value": cell["_value"], "_knob": cell["_knob"]}
        for method, entry in cell.items():
            if method.startswith("_"):
                continue
            out[key][method] = {metric: (float(np.mean(v)) if v else float("nan")) for metric, v in entry.items()}
            out[key][method]["n"] = len(entry["ari"])
    return out


ORDER = ["ours_greedy_shapley", "greedy_conventional_ie", "kmeans_low_level_shapley", "kmeans_conventional_ie", "random", "planted"]


def command_summarize(args) -> None:
    rows = [json.loads(line) for path in args.results for line in Path(path).read_text().splitlines() if line.strip()]
    agg = aggregate(rows)
    lines_md, lines_tex = [], []
    by_sweep: dict = {}
    for (sweep, _), cell in agg.items():
        by_sweep.setdefault(sweep, []).append(cell)
    for sweep, cells in by_sweep.items():
        cells.sort(key=lambda c: c["_value"])
        knob = cells[0]["_knob"]
        lines_md.append(f"\n## {sweep} (knob: {knob})\n")
        lines_md.append("| method | " + " | ".join(f"{knob}={c['_value']}" for c in cells) + " |")
        lines_md.append("|---|" + "---|" * len(cells))
        for method in ORDER:
            if method not in cells[0]:
                continue
            values = []
            for c in cells:
                m = c.get(method, {})
                values.append(f"{m.get('exact', float('nan')):.2f} / {m.get('ari', float('nan')):.2f} / L={m.get('L', float('nan')):.3f}")
            lines_md.append(f"| {method} (n={cells[0][method]['n']}) | " + " | ".join(values) + " |")
        if sweep == "base":
            continue
        cols = len(cells)
        lines_tex.append(f"% sweep: {sweep}; cells are exact-recovery rate / mean ARI over seeds")
        lines_tex.append(r"\begin{tabular}{l" + "c" * cols + "}")
        lines_tex.append(r"\toprule")
        lines_tex.append(KNOB_LABELS.get(knob, knob) + " & " + " & ".join(f"${c['_value']}$" for c in cells) + r" \\")
        lines_tex.append(r"\midrule")
        for method in ORDER[:-1]:
            if method not in cells[0]:
                continue
            values = [f"{c[method]['exact']:.2f} / {c[method]['ari']:.2f}" for c in cells]
            lines_tex.append(LABELS[method] + " & " + " & ".join(values) + r" \\")
        lines_tex.append(r"\midrule")
        lines_tex.append(r"Leakage $L$ of planted partition & " + " & ".join(f"{c['planted']['L']:.3f}" for c in cells) + r" \\")
        lines_tex.append(r"\bottomrule")
        lines_tex.append(r"\end{tabular}")
        lines_tex.append("")
    if ("base", json.dumps(BASE.interaction)) in agg:
        cell = agg[("base", json.dumps(BASE.interaction))]
        lines_tex.append("% base configuration: exact recovery / ARI / L / D / Disentangle")
        lines_tex.append(r"\begin{tabular}{lccccc}")
        lines_tex.append(r"\toprule")
        lines_tex.append(r"Method & Exact recovery & ARI & $L$ & $D$ & Disentangle \\")
        lines_tex.append(r"\midrule")
        for method in ORDER:
            if method in cell:
                m = cell[method]
                lines_tex.append(f"{LABELS[method]} & {m['exact']:.2f} & {m['ari']:.2f} & {m['L']:.3f} & {m['D']:.2f} & {m['disentangle']:.3f} \\\\")
        lines_tex.append(r"\bottomrule")
        lines_tex.append(r"\end{tabular}")
    text = "\n".join(lines_md)
    print(text)
    if args.markdown:
        args.markdown.write_text(text + "\n")
        print(f"\nwrote {args.markdown}")
    if args.latex:
        args.latex.write_text("\n".join(lines_tex) + "\n")
        print(f"wrote {args.latex}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--permutations", type=int, default=64, help="N (paper: 64)")
        p.add_argument("--references", type=int, default=BASE.references, help="B (paper: 8)")
        p.add_argument("--null-samples", type=int, default=200)
        p.add_argument("--methods", nargs="+", default=list(SearchConfig().methods), choices=list(METHOD_KEYS))

    run = sub.add_parser("run", help="run sweeps over seeds (resumable; appends to --out)")
    run.add_argument("--sweep", nargs="+", default=["all"], choices=["all", *SWEEPS])
    run.add_argument("--seeds", type=int, default=20)
    run.add_argument("--seed-offset", type=int, default=0)
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument("--out", type=Path, default=Path("results/synthetic.jsonl"))
    common(run)

    single = sub.add_parser("single", help="one configuration, printed in detail")
    single.add_argument("--seed", type=int, default=0)
    single.add_argument("--interaction", type=float, default=BASE.interaction)
    single.add_argument("--threshold", type=float, default=BASE.threshold)
    single.add_argument("--sharpness", type=float, default=BASE.sharpness)
    single.add_argument("--heterogeneity", type=float, default=BASE.heterogeneity)
    single.add_argument("--offgroup", type=float, default=BASE.offgroup)
    single.add_argument("--n-mixed", type=int, default=BASE.n_mixed)
    single.add_argument("--counteracting", type=float, default=BASE.counteracting)
    single.add_argument("--verbose", action="store_true", help="print Algorithm 1's progress")
    single.add_argument("--out", type=Path, default=None)
    common(single)

    summarize = sub.add_parser("summarize", help="tables from one or more results files")
    summarize.add_argument("results", nargs="+", type=Path)
    summarize.add_argument("--markdown", type=Path, default=None)
    summarize.add_argument("--latex", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    {"run": command_run, "single": command_single, "summarize": command_summarize}[args.command](args)


if __name__ == "__main__":
    main()
