#Expermental Code


"""Reproduce Algorithm 1 of the mediator-abstraction paper.

The low-level mediators are equally sized blocks of a GPT-2 residual-stream
representation at one layer boundary.  This is a causally complete cut: the
empty coalition reproduces the control input and the full coalition reproduces
the treatment input.  Consequently, Shapley efficiency gives an exact
decomposition of the model's total effect, as required by Equations (9) and
(16) of the paper.

The motivating experiment studies the two semantic attributes of English
subject-verb agreement: number (singular/plural) and person (third/first).
Coalition outcomes are averaged over prompt templates and the other attribute.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "output" / "shapley_abstraction" / "gpt2_agreement.json"
Coalition = frozenset[int]
Group = tuple[int, ...]
Partition = tuple[Group, ...]
CoalitionValue = Callable[[int, Coalition], float]


@dataclass(frozen=True)
class ReferencePair:
    treatment: str
    control: str


@dataclass(frozen=True)
class InputComponent:
    name: str
    treatment_value: str
    control_value: str
    references: tuple[ReferencePair, ...]


@dataclass(frozen=True)
class Quality:
    leakage: float
    paper_distinctness: float
    robust_distinctness: float
    profile_distinctness: float
    objective_distinctness: float
    objective: float
    leakage_by_input: np.ndarray
    dominant_groups: np.ndarray
    dominance_confidence: np.ndarray
    normalized_profiles: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    partition: Partition
    effects: np.ndarray
    total_effects: np.ndarray
    quality: Quality
    history: tuple[dict, ...]


PROMPT_TEMPLATES = (
    "Every day, {pronoun}",
    "At the library, {pronoun}",
    "After lunch, {pronoun}",
    "When there is time, {pronoun}",
)


def agreement_components(
    templates: Sequence[str] = PROMPT_TEMPLATES,
) -> tuple[InputComponent, ...]:
    """Build the paper's (number, person) characterization experiment.

    Each component averages over both values of the other component and over
    the lexical/context templates U, implementing the reference distribution
    in Definitions 1 and 3.
    """

    number_pairs = []
    person_pairs = []
    for template in templates:
        number_pairs.extend(
            (
                ReferencePair(template.format(pronoun="he"), template.format(pronoun="they")),
                ReferencePair(template.format(pronoun="I"), template.format(pronoun="we")),
            )
        )
        person_pairs.extend(
            (
                ReferencePair(template.format(pronoun="he"), template.format(pronoun="I")),
                ReferencePair(template.format(pronoun="they"), template.format(pronoun="we")),
            )
        )
    return (
        InputComponent("number", "singular", "plural", tuple(number_pairs)),
        InputComponent("person", "third", "first", tuple(person_pairs)),
    )


def draw_reference_samples(
    components: Sequence[InputComponent], samples: int, seed: int
) -> tuple[InputComponent, ...]:
    """Draw the B reference samples in Algorithm 1 with replacement."""

    if samples < 1:
        raise ValueError("reference samples B must be positive.")
    rng = random.Random(seed)
    return tuple(
        InputComponent(
            component.name,
            component.treatment_value,
            component.control_value,
            tuple(rng.choices(component.references, k=samples)),
        )
        for component in components
    )


def normalize_partition(groups: Iterable[Iterable[int]]) -> Partition:
    normalized = [tuple(sorted(group)) for group in groups]
    if any(not group for group in normalized):
        raise ValueError("Every abstract mediator must be non-empty.")
    flat = [item for group in normalized for item in group]
    if len(flat) != len(set(flat)):
        raise ValueError("A partition cannot contain a mediator more than once.")
    return tuple(sorted(normalized, key=lambda group: group[0]))


def merge_partition(partition: Partition, first: int, second: int) -> Partition:
    if first == second:
        raise ValueError("Cannot merge a group with itself.")
    groups = [group for index, group in enumerate(partition) if index not in (first, second)]
    groups.append(tuple(sorted(partition[first] + partition[second])))
    return normalize_partition(groups)


def sampled_permutations(size: int, samples: int, rng: random.Random) -> tuple[tuple[int, ...], ...]:
    """Draw permutations, enumerating exactly when that is cheaper."""

    if size < 1 or samples < 1:
        raise ValueError("size and samples must be positive.")
    if math.factorial(size) <= samples:
        from itertools import permutations

        return tuple(permutations(range(size)))
    result = []
    base = list(range(size))
    for _ in range(samples):
        permutation = base.copy()
        rng.shuffle(permutation)
        result.append(tuple(permutation))
    return tuple(result)


def permutation_shapley(
    partition: Partition,
    n_inputs: int,
    coalition_value: CoalitionValue,
    permutations: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate high-level Shapley IEs using paper Algorithm 1, lines 10-28."""

    partition = normalize_partition(partition)
    if not permutations:
        raise ValueError("At least one permutation is required.")
    effects = np.zeros((n_inputs, len(partition)), dtype=float)
    empty = frozenset()
    complete = frozenset(item for group in partition for item in group)
    for input_index in range(n_inputs):
        # Model-backed evaluators can batch all cache misses needed by this
        # estimate. Plain callable games used in tests need no special method.
        needed: set[Coalition] = {empty, complete}
        for permutation in permutations:
            coalition = empty
            needed.add(coalition)
            for group_index in permutation:
                coalition = coalition.union(partition[group_index])
                needed.add(coalition)
        prefetch = getattr(coalition_value, "prefetch", None)
        if prefetch is not None:
            prefetch(input_index, needed)
        for permutation in permutations:
            if sorted(permutation) != list(range(len(partition))):
                raise ValueError("Each permutation must contain every group index once.")
            coalition = empty
            before = coalition_value(input_index, coalition)
            for group_index in permutation:
                updated = coalition.union(partition[group_index])
                after = coalition_value(input_index, updated)
                effects[input_index, group_index] += after - before
                coalition, before = updated, after
        effects[input_index] /= len(permutations)
    total_effects = np.array(
        [coalition_value(k, complete) - coalition_value(k, empty) for k in range(n_inputs)]
    )
    return effects, total_effects


def abstraction_quality(
    effects: np.ndarray,
    total_effects: np.ndarray,
    *,
    distinctness_target: float,
    penalty: float,
    distinctness_mode: str = "paper",
    epsilon: float = 1e-8,
) -> Quality:
    """Compute leakage and strict, robust, and profile distinctness.

    Profile distinctness is the average pairwise total-variation distance
    between normalized absolute-IE profiles. For the paper experiment K=2,
    this is exactly 1/2 sum_j |p_number,j - p_person,j|.
    """

    effects = np.asarray(effects, dtype=float)
    total_effects = np.asarray(total_effects, dtype=float)
    if effects.ndim != 2 or total_effects.shape != (effects.shape[0],):
        raise ValueError("Expected effects (K,J) and total_effects (K,).")
    if not 0.0 <= distinctness_target <= 1.0:
        raise ValueError("distinctness_target must lie in [0, 1].")
    if penalty < 0.0 or epsilon <= 0.0:
        raise ValueError("penalty must be non-negative and epsilon positive.")
    if distinctness_mode not in {"profile", "robust", "paper"}:
        raise ValueError("distinctness_mode must be 'profile', 'robust', or 'paper'.")

    absolute_effects = np.abs(effects)
    normalized_profiles = absolute_effects / (
        absolute_effects.sum(axis=1, keepdims=True) + epsilon
    )
    dominant = np.argmax(absolute_effects, axis=1)
    nondominant = absolute_effects.sum(axis=1) - absolute_effects.max(axis=1)
    leakage_by_input = nondominant / (np.abs(total_effects) + epsilon)
    if effects.shape[1] == 1:
        confidence = np.ones(effects.shape[0], dtype=float)
    else:
        ordered = np.sort(absolute_effects, axis=1)
        confidence = (ordered[:, -1] - ordered[:, -2]) / (
            absolute_effects.sum(axis=1) + epsilon
        )
    k = effects.shape[0]
    if k < 2:
        paper_distinctness = 1.0
        robust_distinctness = 1.0
        profile_distinctness = 1.0
    else:
        pairs = tuple(combinations(range(k), 2))
        paper_pair_scores = np.array(
            [float(dominant[a] != dominant[b]) for a, b in pairs]
        )
        robust_pair_scores = np.array(
            [
                paper_score * min(confidence[a], confidence[b])
                for paper_score, (a, b) in zip(paper_pair_scores, pairs)
            ]
        )
        paper_distinctness = float(paper_pair_scores.mean())
        robust_distinctness = float(robust_pair_scores.mean())
        profile_distinctness = float(
            np.mean(
                [
                    0.5
                    * np.abs(normalized_profiles[a] - normalized_profiles[b]).sum()
                    for a, b in pairs
                ]
            )
        )
    distinctness_values = {
        "profile": profile_distinctness,
        "robust": robust_distinctness,
        "paper": paper_distinctness,
    }
    objective_distinctness = distinctness_values[distinctness_mode]
    leakage = float(leakage_by_input.mean())
    objective = leakage + penalty * max(
        0.0, distinctness_target - objective_distinctness
    )
    return Quality(
        leakage,
        paper_distinctness,
        robust_distinctness,
        profile_distinctness,
        objective_distinctness,
        objective,
        leakage_by_input,
        dominant,
        confidence,
        normalized_profiles,
    )


def greedy_abstraction(
    n_mediators: int,
    n_inputs: int,
    coalition_value: CoalitionValue,
    *,
    n_groups: int,
    permutation_samples: int,
    distinctness_target: float,
    penalty: float,
    distinctness_mode: str,
    seed: int,
    epsilon: float = 1e-8,
) -> SearchResult:
    """Run the original singleton-initialized greedy merge algorithm."""

    if not 1 <= n_groups <= n_mediators:
        raise ValueError("n_groups must lie between 1 and n_mediators.")
    if permutation_samples < 1:
        raise ValueError("permutation_samples N must be positive.")
    if penalty < 0.0:
        raise ValueError("penalty lambda must be non-negative.")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")

    rng = random.Random(seed)
    partition: Partition = tuple((i,) for i in range(n_mediators))
    history: list[dict] = []
    history.append(
        {
            "event": "initialization",
            "partition": [list(group) for group in partition],
        }
    )
    while len(partition) > n_groups:
        candidates = []
        for first, second in combinations(range(len(partition)), 2):
            candidate = merge_partition(partition, first, second)
            permutations = sampled_permutations(
                len(candidate), permutation_samples, rng
            )
            effects, totals = permutation_shapley(
                candidate, n_inputs, coalition_value, permutations
            )
            quality = abstraction_quality(
                effects,
                totals,
                distinctness_target=distinctness_target,
                penalty=penalty,
                distinctness_mode=distinctness_mode,
                epsilon=epsilon,
            )
            candidates.append((quality.objective, candidate, effects, totals, quality))
        selected = min(candidates, key=lambda row: row[0])
        partition, effects, totals, quality = (
            selected[1], selected[2], selected[3], selected[4]
        )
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

    final_rng = random.Random(rng.randrange(2**63))
    final_permutations = sampled_permutations(
        len(partition), permutation_samples, final_rng
    )
    effects, totals = permutation_shapley(
        partition, n_inputs, coalition_value, final_permutations
    )
    quality = abstraction_quality(
        effects,
        totals,
        distinctness_target=distinctness_target,
        penalty=penalty,
        distinctness_mode=distinctness_mode,
        epsilon=epsilon,
    )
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


class GPT2CoalitionEvaluator:
    """Cached low-level coalition values v^L_k(S) for GPT-2."""

    def __init__(
        self,
        model,
        tokenizer,
        components: Sequence[InputComponent],
        *,
        layer: int,
        n_mediators: int,
        target_token: str,
        alternative_token: str | None,
        outcome_mode: str,
        device: torch.device,
        batch_size: int,
    ) -> None:
        hidden_size = model.config.n_embd
        if hidden_size % n_mediators:
            raise ValueError("GPT-2 hidden size must be divisible by n_mediators.")
        if not 0 <= layer <= model.config.n_layer:
            raise ValueError(f"layer must lie in [0, {model.config.n_layer}].")
        self.model = model
        self.tokenizer = tokenizer
        self.components = tuple(components)
        self.layer = layer
        self.n_mediators = n_mediators
        self.block_size = hidden_size // n_mediators
        self.device = device
        self.batch_size = batch_size
        self.target_id = self._one_token_id(target_token)
        self.alternative_id = (
            self._one_token_id(alternative_token) if alternative_token is not None else None
        )
        if outcome_mode not in {"pair-probability", "probability", "logit-difference"}:
            raise ValueError("Unknown outcome mode.")
        if outcome_mode != "probability" and self.alternative_id is None:
            raise ValueError(f"{outcome_mode} requires --alternative-token.")
        self.outcome_mode = outcome_mode
        self.cache: dict[tuple[int, Coalition], float] = {}
        self.reference_cache = self._prepare_references()

    def _one_token_id(self, text: str) -> int:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text!r} must tokenize to one token; got {ids}.")
        return ids[0]

    def _encode(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    @torch.inference_mode()
    def _capture_boundary(self, ids: torch.Tensor) -> torch.Tensor:
        captured = {}

        def hook(_module, args):
            captured["hidden"] = args[0].detach().clone()

        if self.layer == self.model.config.n_layer:
            module = self.model.transformer.ln_f
        else:
            module = self.model.transformer.h[self.layer]
        handle = module.register_forward_pre_hook(hook)
        try:
            self.model(input_ids=ids, use_cache=False)
        finally:
            handle.remove()
        return captured["hidden"]

    def _prepare_references(self):
        prepared = []
        for component in self.components:
            rows = []
            for pair in component.references:
                treatment_ids = self._encode(pair.treatment)
                control_ids = self._encode(pair.control)
                if treatment_ids.shape != control_ids.shape:
                    raise ValueError(
                        "Interchange interventions require token-aligned prompts: "
                        f"{pair.treatment!r} -> {tuple(treatment_ids.shape)}, "
                        f"{pair.control!r} -> {tuple(control_ids.shape)}"
                    )
                rows.append(
                    (
                        control_ids,
                        self._capture_boundary(treatment_ids),
                        self._capture_boundary(control_ids),
                    )
                )
            prepared.append(tuple(rows))
        return tuple(prepared)

    @torch.inference_mode()
    def _evaluate_reference(
        self,
        control_ids: torch.Tensor,
        treatment_hidden: torch.Tensor,
        control_hidden: torch.Tensor,
        coalitions: Sequence[Coalition],
    ) -> np.ndarray:
        values = np.empty(len(coalitions), dtype=float)
        for start in range(0, len(coalitions), self.batch_size):
            chunk = coalitions[start : start + self.batch_size]
            ids = control_ids.expand(len(chunk), -1)
            if self.layer == self.model.config.n_layer:
                module = self.model.transformer.ln_f
            else:
                module = self.model.transformer.h[self.layer]

            def patch(_module, args):
                hidden = control_hidden.expand(len(chunk), -1, -1).clone()
                for row, coalition in enumerate(chunk):
                    for mediator in coalition:
                        start_dim = mediator * self.block_size
                        stop_dim = start_dim + self.block_size
                        hidden[row, :, start_dim:stop_dim] = treatment_hidden[0, :, start_dim:stop_dim]
                return (hidden, *args[1:])

            handle = module.register_forward_pre_hook(patch)
            try:
                logits = self.model(input_ids=ids, use_cache=False).logits
            finally:
                handle.remove()
            if self.outcome_mode == "probability":
                score = torch.softmax(logits[:, -1, :].float(), dim=-1)[:, self.target_id]
            elif self.outcome_mode == "pair-probability":
                pair_logits = logits[:, -1, [self.target_id, self.alternative_id]].float()
                score = torch.softmax(pair_logits, dim=-1)[:, 0]
            else:
                score = logits[:, -1, self.target_id] - logits[:, -1, self.alternative_id]
            values[start : start + len(chunk)] = score.detach().float().cpu().numpy()
        return values

    def prefetch(self, input_index: int, coalitions: Iterable[Coalition]) -> None:
        unique = tuple(
            sorted(
                {frozenset(coalition) for coalition in coalitions if (input_index, frozenset(coalition)) not in self.cache},
                key=lambda value: (len(value), tuple(sorted(value))),
            )
        )
        if not unique:
            return
        sums = np.zeros(len(unique), dtype=float)
        references = self.reference_cache[input_index]
        for control_ids, treatment_hidden, control_hidden in references:
            sums += self._evaluate_reference(control_ids, treatment_hidden, control_hidden, unique)
        means = sums / len(references)
        for coalition, value in zip(unique, means):
            self.cache[input_index, coalition] = float(value)

    def __call__(self, input_index: int, coalition: Coalition) -> float:
        coalition = frozenset(coalition)
        key = (input_index, coalition)
        if key not in self.cache:
            self.prefetch(input_index, (coalition,))
        return self.cache[key]


def quality_dict(quality: Quality) -> dict:
    return {
        "leakage_L": quality.leakage,
        "paper_distinctness_D": quality.paper_distinctness,
        "robust_distinctness_D": quality.robust_distinctness,
        "profile_distinctness_D": quality.profile_distinctness,
        "objective_distinctness_D": quality.objective_distinctness,
        "normalized_effect_profiles": quality.normalized_profiles.tolist(),
        "dominance_confidence": quality.dominance_confidence.tolist(),
        "objective_Phi": quality.objective,
        "leakage_by_input": quality.leakage_by_input.tolist(),
        "dominant_groups": quality.dominant_groups.tolist(),
    }

#Setting

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--layer", type=int, default=10, help="Residual-stream boundary (0..n_layer).")
    parser.add_argument("--n-mediators", type=int, default=12, help="Equal representation blocks I.")
    parser.add_argument("--n-groups", type=int, default=3, help="Target abstract mediators J.")
    parser.add_argument("--permutations", type=int, default=64, help="Permutation samples N.")
    parser.add_argument("--reference-samples", type=int, default=8, help="Reference samples B.")
    parser.add_argument(
        "--distinctness-target",
        type=float,
        default=1.0,
        help="Distinctness target delta.",
    )
    parser.add_argument("--penalty", type=float, default=10, help="Penalty lambda.")
    parser.add_argument(
        "--distinctness-mode",
        choices=("paper", "robust", "profile"),
        default="paper",
        help="D used in the penalized objective; paper matches the algorithm.",
    )
    parser.add_argument(
        "--stabilization-epsilon",
        type=float,
        default=1e-8,
        help="Positive profile-normalization constant epsilon.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--outcome-mode",
        choices=("pair-probability", "probability", "logit-difference"),
        default="pair-probability",
        help="Response variable; pair probability is appropriate for GPT-2 BPE.",
    )
    parser.add_argument("--target-token", default=" reads")
    parser.add_argument(
        "--alternative-token",
        default=" read",
        help="Contrasting canonical token for pair probability or logit difference.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    components = draw_reference_samples(
        agreement_components(), args.reference_samples, args.seed
    )
    print(f"Loading {args.model!r} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.eval()

    started = time.time()
    evaluator = GPT2CoalitionEvaluator(
        model,
        tokenizer,
        components,
        layer=args.layer,
        n_mediators=args.n_mediators,
        target_token=args.target_token,
        alternative_token=args.alternative_token,
        outcome_mode=args.outcome_mode,
        device=device,
        batch_size=args.batch_size,
    )
    result = greedy_abstraction(
        args.n_mediators,
        len(components),
        evaluator,
        n_groups=args.n_groups,
        permutation_samples=args.permutations,
        distinctness_target=args.distinctness_target,
        penalty=args.penalty,
        distinctness_mode=args.distinctness_mode,
        epsilon=args.stabilization_epsilon,
        seed=args.seed,
    )
    payload = {
        "paper": "Shapley value-based indirect effects for mediator abstraction",
        "model": args.model,
        "device": str(device),
        "layer_boundary": args.layer,
        "n_low_level_mediators": args.n_mediators,
        "n_abstract_mediators": args.n_groups,
        "permutation_samples": args.permutations,
        "distinctness_target": args.distinctness_target,
        "penalty": args.penalty,
        "distinctness_mode": args.distinctness_mode,
        "stabilization_epsilon": args.stabilization_epsilon,
        "reference_samples_per_input": [len(component.references) for component in components],
        "seed": args.seed,
        "outcome": (
            f"P({args.target_token!r}) / "
            f"(P({args.target_token!r}) + P({args.alternative_token!r}))"
            if args.outcome_mode == "pair-probability"
            else (
                f"P({args.target_token!r})"
                if args.outcome_mode == "probability"
                else f"logit({args.target_token!r}) - logit({args.alternative_token!r})"
            )
        ),
        "components": [
            {
                "name": component.name,
                "treatment": component.treatment_value,
                "control": component.control_value,
            }
            for component in components
        ],
        "partition": [list(group) for group in result.partition],
        "shapley_indirect_effects": result.effects.tolist(),
        "total_effects": result.total_effects.tolist(),
        "efficiency_residual": (result.effects.sum(axis=1) - result.total_effects).tolist(),
        "quality": quality_dict(result.quality),
        "coalition_cache_entries": len(evaluator.cache),
        "history": list(result.history),
        "elapsed_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")

    print("\nSelected abstraction")
    for index, group in enumerate(result.partition):
        print(f"  H{index + 1}: representation blocks {group}")
    for index, component in enumerate(components):
        print(
            f"  {component.name}: TE={result.total_effects[index]:.6f}, "
            f"IE={result.effects[index].tolist()}, "
            f"dominant=H{result.quality.dominant_groups[index] + 1}"
        )
    print(
        f"  L={result.quality.leakage:.6f}, "
        f"D_paper={result.quality.paper_distinctness:.6f}, "
        f"D_robust={result.quality.robust_distinctness:.6f}, "
        f"D_profile={result.quality.profile_distinctness:.6f}, "
        f"Phi={result.quality.objective:.6f}"
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
