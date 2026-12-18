"""Additional experiments for the mediator-abstraction paper.

Every experiment reuses the paper's low-level causal model and the greedy
abstraction of Algorithm 1 from ``thirdperson_abstraction.py`` unchanged, and
adds:

* Baselines: the same greedy search driven by conventional indirect
  effects (Definition 2 applied to groups) instead of Shapley IEs, k-means on
  conventional single-block IEs, and k-means on low-level Shapley IEs.
* A falsifiable test: every learned partition is compared with
  random partitions that have the same group sizes, and the greedy search is
  re-run on an attribute-shuffled control whose two "attributes" are random
  mixtures of the real ones.
* Shapley-free evaluation: Cause, Necessity and Iso scores computed
  directly from interchange interventions on whole abstract mediators, in the
  spirit of RAVEL (Huang et al., 2024).
* Held-out contexts: partitions are learned on the paper's prompt
  templates and evaluated on templates never seen during the search.
* Initial-partition sensitivity: low-level mediators can be the
  paper's contiguous coordinate blocks, random coordinate subsets, blocks of a
  random rotation, or blocks of a PCA basis of the activations or of the
  treatment-control differences.
* Compute: forward passes, unique coalitions and wall-clock time of
  every search, next to an analytic upper bound for Algorithm 1.

Examples (run from this folder):

    python additional_experiments.py compare --task agreement --layer 5
    python additional_experiments.py compare --task gender --layer 5 --basis rotation
    python additional_experiments.py shuffle-control --task agreement --layer 5
    python additional_experiments.py probe --task gender5
    python additional_experiments.py compare --task gender5 --n-mediators 16 --n-groups 5 --methods ours
    python summarize_experiments.py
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

from thirdperson_abstraction import (
    PROMPT_TEMPLATES as AGREEMENT_TEMPLATES,
    Coalition,
    GPT2CoalitionEvaluator,
    InputComponent,
    ReferencePair,
    Partition,
    abstraction_quality,
    agreement_components,
    choose_device,
    draw_reference_samples,
    greedy_abstraction,
    merge_partition,
    normalize_partition,
    permutation_shapley,
    sampled_permutations,
)
from genderbias_abstraction import (
    PROMPT_TEMPLATES as GENDER_TEMPLATES,
    occupation_adjective_components,
    token_aligned_components,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT / "output" / "additional"
EffectFn = Callable[[Partition], "tuple[np.ndarray, np.ndarray]"]


# ---------------------------------------------------------------------------
# Tasks and held-out templates
# ---------------------------------------------------------------------------

# Templates never used during the search.  Each keeps the attribute word in the
# same token position as the paper templates, so interchange interventions stay
# position-aligned.
AGREEMENT_HELDOUT_TEMPLATES = (
    "In the morning, {pronoun}",
    "On weekends, {pronoun}",
    "Most of the time, {pronoun}",
    "Before dinner, {pronoun}",
)

GENDER_HELDOUT_TEMPLATES = (
    "Last week, the {adjective} {occupation} wrote that",
    "At the conference, the {adjective} {occupation} argued that",
    "On the phone, the {adjective} {occupation} told us that",
    "In the report, the {adjective} {occupation} noted that",
)


# ---------------------------------------------------------------------------
# Three-attribute gender task (K = 3): occupation, adjective and hobby cues
# ---------------------------------------------------------------------------

from genderbias_abstraction import ADJECTIVE_PAIRS, OCCUPATION_PAIRS  # noqa: E402

# (male-associated cue, female-associated cue); these label the manipulation,
# not properties of people.  Pairs whose two prompts tokenize to different
# lengths are dropped automatically by token_aligned_components.
HOBBY_PAIRS = (
    ("football", "shopping"),
    ("boxing", "ballet"),
    ("hunting", "dancing"),
    ("golf", "yoga"),
    ("wrestling", "knitting"),
    ("fishing", "baking"),
)

GENDER3_TEMPLATES = (
    "The {adjective} {occupation} who loves {hobby} said that",
    "Yesterday, the {adjective} {occupation} who loves {hobby} explained that",
    "During the meeting, the {adjective} {occupation} who loves {hobby} claimed that",
    "In the interview, the {adjective} {occupation} who loves {hobby} mentioned that",
)

GENDER3_HELDOUT_TEMPLATES = (
    "Last week, the {adjective} {occupation} who loves {hobby} wrote that",
    "At the conference, the {adjective} {occupation} who loves {hobby} argued that",
    "On the phone, the {adjective} {occupation} who loves {hobby} told us that",
    "In the report, the {adjective} {occupation} who loves {hobby} noted that",
)


def factorial_components(templates, slots: dict) -> tuple:
    """One InputComponent per slot: change that slot's cue, hold every other slot fixed.

    ``slots`` maps a template field to its (male-associated, female-associated)
    pairs.  For attribute k, each reference pair changes slot k from its male- to
    its female-associated value while the other slots range over all their values
    (as in occupation_adjective_components, extended to any number of slots).
    """

    from itertools import product

    names = list(slots)
    values = {name: [v for pair in slots[name] for v in pair] for name in names}
    components = []
    for name in names:
        others = [n for n in names if n != name]
        references = []
        for template in templates:
            for male, female in slots[name]:
                for combo in product(*(values[n] for n in others)):
                    fixed = dict(zip(others, combo))
                    references.append(
                        ReferencePair(
                            treatment=template.format(**fixed, **{name: male}),
                            control=template.format(**fixed, **{name: female}),
                        )
                    )
        components.append(
            InputComponent(name, f"male-associated {name}", f"female-associated {name}", tuple(references))
        )
    return tuple(components)


def gender3_components(templates) -> tuple:
    return factorial_components(
        templates, {"occupation": OCCUPATION_PAIRS, "adjective": ADJECTIVE_PAIRS, "hobby": HOBBY_PAIRS}
    )


@dataclass(frozen=True)
class TaskSpec:
    name: str
    build: Callable[[Sequence[str]], "tuple[InputComponent, ...]"]
    paper_templates: tuple
    heldout_templates: tuple
    target_token: str
    alternative_token: str
    default_reference_mode: str
    default_reference_samples: int


TASKS = {
    "agreement": TaskSpec(
        name="agreement",
        build=lambda templates: agreement_components(templates),
        paper_templates=tuple(AGREEMENT_TEMPLATES),
        heldout_templates=AGREEMENT_HELDOUT_TEMPLATES,
        target_token=" reads",
        alternative_token=" read",
        # Only 8 reference pairs exist per component, so use all of them. The
        # paper drew 8 with replacement, which made total effects seed-dependent.
        default_reference_mode="all",
        default_reference_samples=8,
    ),
    "gender": TaskSpec(
        name="gender",
        build=lambda templates: occupation_adjective_components(templates),
        paper_templates=tuple(GENDER_TEMPLATES),
        heldout_templates=GENDER_HELDOUT_TEMPLATES,
        target_token=" he",
        alternative_token=" she",
        # Same B as the paper, but drawn without replacement.
        default_reference_mode="sample",
        default_reference_samples=16,
    ),
    # K = 3 attributes; use --n-groups >= 3.
    "gender3": TaskSpec(
        name="gender3",
        build=gender3_components,
        paper_templates=GENDER3_TEMPLATES,
        heldout_templates=GENDER3_HELDOUT_TEMPLATES,
        target_token=" he",
        alternative_token=" she",
        default_reference_mode="sample",
        default_reference_samples=16,
    ),
}


# ---------------------------------------------------------------------------
# Gender task with any set of cues (K = 5 by default): composable templates
# ---------------------------------------------------------------------------

# (male-associated cue, female-associated cue), as for HOBBY_PAIRS.  Pairs whose
# two words tokenize to different lengths are dropped by token_aligned_components
# (the probe prints how many survive).
CLOTHING_PAIRS = (
    ("suit", "dress"),
    ("jacket", "skirt"),
    ("tuxedo", "gown"),
)
HAIR_PAIRS = (("short", "long"),)
COLOR_PAIRS = (  # modifies the clothing word: "in a pink dress"
    ("blue", "pink"),
    ("black", "purple"),
)

GENDER_CUE_PAIRS = {
    "occupation": OCCUPATION_PAIRS,
    "adjective": ADJECTIVE_PAIRS,
    "hobby": HOBBY_PAIRS,
    "clothing": CLOTHING_PAIRS,
    "hair": HAIR_PAIRS,
    "color": COLOR_PAIRS,
}
DEFAULT_GENDER5_CUES = ("occupation", "adjective", "hobby", "clothing", "hair")

# (opening, verb) of the gender3 templates; held-out frames are never searched.
GENDER_FRAMES = (
    ("The", "said"),
    ("Yesterday, the", "explained"),
    ("During the meeting, the", "claimed"),
    ("In the interview, the", "mentioned"),
)
GENDER_HELDOUT_FRAMES = (
    ("Last week, the", "wrote"),
    ("At the conference, the", "argued"),
    ("On the phone, the", "told us"),
    ("In the report, the", "noted"),
)


def parse_cues(text) -> tuple:
    cues = tuple(cue.strip() for cue in (text.split(",") if isinstance(text, str) else text) if cue.strip())
    unknown = [cue for cue in cues if cue not in GENDER_CUE_PAIRS]
    if unknown:
        raise SystemExit(f"Unknown cue(s) {unknown}; choose from {', '.join(GENDER_CUE_PAIRS)}.")
    if len(set(cues)) != len(cues):
        raise SystemExit(f"Repeated cue in {text!r}.")
    if "occupation" not in cues or "adjective" not in cues:
        raise SystemExit("--cues must include occupation and adjective (they anchor every template).")
    if "color" in cues and "clothing" not in cues:
        raise SystemExit("color modifies the clothing word; add clothing to --cues.")
    return cues


def gender_cue_templates(frames, cues) -> tuple:
    """'{opening} {adjective} {occupation}[ with {hair} hair][ in a [{color} ]{clothing}][ who loves {hobby}] {verb} that'.

    With cues (occupation, adjective, hobby) this reproduces GENDER3_TEMPLATES.
    """

    middle = ""
    if "hair" in cues:
        middle += " with {hair} hair"
    if "clothing" in cues:
        middle += " in a " + ("{color} " if "color" in cues else "") + "{clothing}"
    if "hobby" in cues:
        middle += " who loves {hobby}"
    return tuple(f"{opening} {{adjective}} {{occupation}}{middle} {verb} that" for opening, verb in frames)


def gender_cue_task(cues) -> TaskSpec:
    cues = parse_cues(cues)
    slots = {cue: GENDER_CUE_PAIRS[cue] for cue in cues}
    name = "gender5" if cues == DEFAULT_GENDER5_CUES else "gender_" + "+".join(cues)
    return TaskSpec(
        name=name,
        build=lambda templates: factorial_components(templates, slots),
        paper_templates=gender_cue_templates(GENDER_FRAMES, cues),
        heldout_templates=gender_cue_templates(GENDER_HELDOUT_FRAMES, cues),
        target_token=" he",
        alternative_token=" she",
        default_reference_mode="sample",
        default_reference_samples=16,
    )


# K = 5: occupation, adjective, hobby, clothing, hair; use --n-groups >= 5.
TASKS["gender5"] = gender_cue_task(DEFAULT_GENDER5_CUES)


def resolve_task(args) -> TaskSpec:
    """TASKS[--task], or a gender task built from --cues (which then names the task)."""

    if getattr(args, "cues", None):
        task = gender_cue_task(args.cues)
        args.task = task.name
        return task
    return TASKS[args.task]


def select_references(
    pool: Sequence[InputComponent], mode: str, samples: int, seed: int
) -> tuple:
    """Choose the reference pairs that define v_k(S).

    ``all`` uses every token-aligned pair, ``sample`` draws without replacement
    (fixed seed), and ``paper`` reproduces the paper's draw with replacement.
    """

    if mode == "all":
        return tuple(pool)
    if mode == "paper":
        return draw_reference_samples(pool, samples, seed)
    if mode != "sample":
        raise ValueError(f"Unknown reference mode {mode!r}.")
    rng = random.Random(seed)
    selected = []
    for component in pool:
        references = list(component.references)
        count = min(samples, len(references))
        selected.append(
            InputComponent(
                component.name,
                component.treatment_value,
                component.control_value,
                tuple(rng.sample(references, count)),
            )
        )
    return tuple(selected)


def prepare_components(
    task: TaskSpec, templates: Sequence[str], tokenizer, mode: str, samples: int, seed: int
) -> tuple:
    pool, excluded = token_aligned_components(tokenizer, task.build(tuple(templates)))
    components = select_references(pool, mode, samples, seed)
    info = [
        {
            "name": component.name,
            "aligned_pool_size": len(pool_component.references),
            "excluded_unaligned": int(excluded_count),
            "references_used": len(component.references),
            "references": [
                {"treatment": pair.treatment, "control": pair.control}
                for pair in component.references
            ],
        }
        for component, pool_component, excluded_count in zip(components, pool, excluded)
    ]
    return components, info


# ---------------------------------------------------------------------------
# Evaluator with a general orthonormal basis and compute accounting
# ---------------------------------------------------------------------------


class SubspaceCoalitionEvaluator(GPT2CoalitionEvaluator):
    """Coalition values v_k(S) where mediator i is a block of an orthonormal basis.

    With basis Q (d x d, orthogonal) and mediator i spanning columns
    ``i*w .. (i+1)*w - 1`` of Q, patching coalition S sets

        h = h_control + Q_S Q_S^T (h_treatment - h_control)

    at every token position of the chosen residual-stream boundary.  With
    ``basis=None`` (identity) this is exactly the paper's coordinate-block
    interchange intervention.  Any orthonormal basis keeps the cut causally
    complete, so v(empty) is the control output, v(all) is the treatment output
    and Shapley efficiency still recovers the total effect.
    """

    def __init__(self, *args, **kwargs) -> None:
        self.forward_rows = 0
        self.forward_calls = 0
        self.basis: torch.Tensor | None = None
        super().__init__(*args, **kwargs)
        self.capture_passes = 2 * sum(len(rows) for rows in self.reference_cache)

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.n_embd)

    def set_basis(self, basis: torch.Tensor | None) -> None:
        if basis is not None:
            basis = basis.detach().to(dtype=torch.float32)
            identity = torch.eye(basis.shape[0])
            error = (basis.T.cpu() @ basis.cpu() - identity).abs().max().item()
            if basis.shape != (self.hidden_size, self.hidden_size) or error > 1e-3:
                raise ValueError(f"basis must be a {self.hidden_size}x{self.hidden_size} orthogonal matrix (error {error:.2e}).")
            basis = basis.to(self.device)
        self.basis = basis
        self.cache.clear()

    def counters(self) -> dict:
        return {
            "forward_rows": int(self.forward_rows),
            "forward_calls": int(self.forward_calls),
            "capture_passes": int(self.capture_passes),
            "unique_coalitions": len(self.cache),
        }

    def _boundary_module(self):
        if self.layer == self.model.config.n_layer:
            return self.model.transformer.ln_f
        return self.model.transformer.h[self.layer]

    def _score(self, logits: torch.Tensor) -> torch.Tensor:
        last = logits[:, -1, :].float()
        if self.outcome_mode == "probability":
            return torch.softmax(last, dim=-1)[:, self.target_id]
        if self.outcome_mode == "pair-probability":
            return torch.softmax(last[:, [self.target_id, self.alternative_id]], dim=-1)[:, 0]
        return last[:, self.target_id] - last[:, self.alternative_id]

    def _masks(self, chunk: Sequence[Coalition]) -> torch.Tensor:
        masks = torch.zeros(len(chunk), self.hidden_size, device=self.device)
        for row, coalition in enumerate(chunk):
            for mediator in coalition:
                start = mediator * self.block_size
                masks[row, start : start + self.block_size] = 1.0
        return masks

    @torch.inference_mode()
    def _evaluate_reference(self, control_ids, treatment_hidden, control_hidden, coalitions):
        values = np.empty(len(coalitions), dtype=float)
        delta = (treatment_hidden - control_hidden).float()  # (1, T, d)
        rotated = delta @ self.basis if self.basis is not None else None
        module = self._boundary_module()
        for start in range(0, len(coalitions), self.batch_size):
            chunk = coalitions[start : start + self.batch_size]
            masks = self._masks(chunk)[:, None, :]  # (B, 1, d)
            if self.basis is None:
                patch_delta = delta * masks
            else:
                patch_delta = (rotated * masks) @ self.basis.T
            patched = control_hidden.expand(len(chunk), -1, -1) + patch_delta.to(control_hidden.dtype)

            def patch(_module, args, patched=patched):
                return (patched, *args[1:])

            handle = module.register_forward_pre_hook(patch)
            try:
                logits = self.model(input_ids=control_ids.expand(len(chunk), -1), use_cache=False).logits
            finally:
                handle.remove()
            self.forward_rows += len(chunk)
            self.forward_calls += 1
            values[start : start + len(chunk)] = self._score(logits).detach().float().cpu().numpy()
        return values


def collect_states(evaluator: SubspaceCoalitionEvaluator, kind: str) -> torch.Tensor:
    rows = []
    for component_rows in evaluator.reference_cache:
        for _control_ids, treatment_hidden, control_hidden in component_rows:
            if kind == "delta":
                rows.append((treatment_hidden - control_hidden)[0])
            else:
                rows.append(treatment_hidden[0])
                rows.append(control_hidden[0])
    return torch.cat(rows, dim=0).detach().to("cpu", torch.float64)


def build_basis(kind: str, evaluator: SubspaceCoalitionEvaluator, seed: int) -> torch.Tensor | None:
    """Orthonormal basis whose consecutive column blocks are the low-level mediators.

    contiguous: identity (paper).  permuted: random coordinate subsets.
    rotation: Haar-random rotation.  pca: principal axes of the activations at
    the boundary.  delta-pca: principal axes of treatment - control differences.
    PCA bases are computed from the search (training) references only.

    Caveat: a PCA basis only spans directions present in the sample.  For
    agreement the prompts differ only at the last token, so all
    treatment-control differences fit inside the first block and delta-pca is
    degenerate (one block carries both attributes).  Prefer permuted/rotation.
    """

    d = evaluator.hidden_size
    if kind == "contiguous":
        return None
    generator = torch.Generator().manual_seed(seed)
    if kind == "permuted":
        permutation = torch.randperm(d, generator=generator)
        return torch.eye(d)[:, permutation]
    if kind == "rotation":
        gaussian = torch.randn(d, d, generator=generator, dtype=torch.float64)
        q, r = torch.linalg.qr(gaussian)
        return (q * torch.sign(torch.diagonal(r))).float()
    if kind in {"pca", "delta-pca"}:
        states = collect_states(evaluator, "delta" if kind == "delta-pca" else "activations")
        if kind == "pca":
            states = states - states.mean(dim=0, keepdim=True)
        second_moment = states.T @ states / max(1, states.shape[0])
        eigenvalues, eigenvectors = torch.linalg.eigh(second_moment)
        order = torch.argsort(eigenvalues, descending=True)
        return eigenvectors[:, order].float()
    raise ValueError(f"Unknown basis {kind!r}.")


# ---------------------------------------------------------------------------
# Exact high-level Shapley IEs and Shapley-free intervention metrics
# ---------------------------------------------------------------------------


def group_unions(partition: Partition) -> list:
    groups = [frozenset(group) for group in partition]
    unions = []
    for mask in range(1 << len(groups)):
        members = frozenset()
        for j, group in enumerate(groups):
            if mask >> j & 1:
                members = members | group
        unions.append(members)
    return unions


def exact_group_effects(
    partition: Partition, n_inputs: int, coalition_value
) -> tuple:
    """Exact high-level Shapley IEs (Definition 4) by subset enumeration.

    Returns (effects K x J, total effects K, coalition values K x 2^J indexed by
    the bitmask of included abstract mediators).
    """

    partition = normalize_partition(partition)
    n_groups = len(partition)
    if n_groups > 12:
        raise ValueError("Exact enumeration is meant for small J (<= 12).")
    unions = group_unions(partition)
    prefetch = getattr(coalition_value, "prefetch", None)
    values = np.empty((n_inputs, len(unions)), dtype=float)
    for k in range(n_inputs):
        if prefetch is not None:
            prefetch(k, unions)
        for mask, coalition in enumerate(unions):
            values[k, mask] = coalition_value(k, coalition)
    weights = [
        math.factorial(size) * math.factorial(n_groups - size - 1) / math.factorial(n_groups)
        for size in range(n_groups)
    ]
    effects = np.zeros((n_inputs, n_groups), dtype=float)
    for j in range(n_groups):
        bit = 1 << j
        for mask in range(len(unions)):
            if mask & bit:
                continue
            weight = weights[bin(mask).count("1")]
            effects[:, j] += weight * (values[:, mask | bit] - values[:, mask])
    totals = values[:, -1] - values[:, 0]
    return effects, totals, values


def intervention_metrics(values: np.ndarray, dominant: np.ndarray, epsilon: float) -> dict:
    """Shapley-free scores from interchange interventions on abstract mediators.

    For attribute k with claimed dominant group j*_k:
      cause_k     = [v_k(H_{j*_k}) - v_k(empty)] / TE_k
                    (intervening on that group alone transmits the effect)
      necessity_k = [v_k(all) - v_k(all minus H_{j*_k})] / TE_k
                    (holding that group at control removes the effect)
      iso_{k->k'} = 1 - |v_{k'}(H_{j*_k}) - v_{k'}(empty)| / |TE_{k'}|
                    (k's group does not transmit attribute k'; 0 if j*_k = j*_k')
    disentangle = mean of clipped cause and iso, as in RAVEL.
    """

    n_inputs, n_masks = values.shape
    n_groups = int(round(math.log2(n_masks)))
    full = n_masks - 1
    totals = values[:, full] - values[:, 0]
    alone = np.stack([values[:, 1 << j] - values[:, 0] for j in range(n_groups)], axis=1)
    leave_out = np.stack([values[:, full] - values[:, full ^ (1 << j)] for j in range(n_groups)], axis=1)
    denominators = np.abs(totals) + epsilon
    signs = np.where(totals >= 0, 1.0, -1.0)
    cause = np.array([alone[k, dominant[k]] * signs[k] / denominators[k] for k in range(n_inputs)])
    necessity = np.array([leave_out[k, dominant[k]] * signs[k] / denominators[k] for k in range(n_inputs)])
    iso = []
    for k in range(n_inputs):
        for other in range(n_inputs):
            if other == k:
                continue
            if dominant[k] == dominant[other]:
                iso.append(0.0)
            else:
                iso.append(1.0 - abs(alone[other, dominant[k]]) / denominators[other])
    iso = np.array(iso) if iso else np.ones(1)
    disentangle = 0.5 * (np.clip(cause, 0.0, 1.0).mean() + np.clip(iso, 0.0, 1.0).mean())
    return {
        "group_alone_ie": alone.tolist(),
        "group_leave_one_out_ie": leave_out.tolist(),
        "cause": cause.tolist(),
        "necessity": necessity.tolist(),
        "iso": iso.tolist(),
        "cause_mean": float(cause.mean()),
        "necessity_mean": float(necessity.mean()),
        "iso_mean": float(iso.mean()),
        "disentangle": float(disentangle),
    }


@dataclass(frozen=True)
class EvalConfig:
    distinctness_target: float
    penalty: float
    epsilon: float


def evaluate_partition(partition: Partition, evaluator, n_inputs: int, config: EvalConfig) -> dict:
    partition = normalize_partition(partition)
    effects, totals, values = exact_group_effects(partition, n_inputs, evaluator)
    quality = abstraction_quality(
        effects,
        totals,
        distinctness_target=config.distinctness_target,
        penalty=config.penalty,
        distinctness_mode="paper",
        epsilon=config.epsilon,
    )
    record = {
        "partition": [list(map(int, group)) for group in partition],
        "group_sizes": [len(group) for group in partition],
        "total_effects": totals.tolist(),
        "shapley_ie": effects.tolist(),
        "efficiency_residual": (effects.sum(axis=1) - totals).tolist(),
        "dominant_groups": quality.dominant_groups.tolist(),
        "leakage_L": float(quality.leakage),
        "leakage_by_input": quality.leakage_by_input.tolist(),
        "distinctness_D": float(quality.paper_distinctness),
        "objective_Phi": float(quality.objective),
    }
    record.update(intervention_metrics(values, quality.dominant_groups, config.epsilon))
    return record


# ---------------------------------------------------------------------------
# Null distributions
# ---------------------------------------------------------------------------

NULL_METRICS = {
    # metric name -> True if lower is better.  objective_Phi = L + lambda*[delta - D]_+ is the
    # paper's objective: unlike L alone it cannot be won by one large group that absorbs every
    # attribute's effect (D = 0), which random partitions with unequal group sizes often do.
    "objective_Phi": True,
    "leakage_L": True,
    "distinctness_D": False,
    "cause_mean": False,
    "iso_mean": False,
    "disentangle": False,
}


def random_partition_like(partition: Partition, n_mediators: int, rng: random.Random) -> Partition:
    sizes = [len(group) for group in partition]
    order = list(range(n_mediators))
    rng.shuffle(order)
    groups, start = [], 0
    for size in sizes:
        groups.append(tuple(sorted(order[start : start + size])))
        start += size
    return normalize_partition(groups)


def empirical_p_value(observed: float, null_values: Sequence[float], lower_is_better: bool) -> float:
    null_values = np.asarray(null_values, dtype=float)
    if lower_is_better:
        hits = np.sum(null_values <= observed)
    else:
        hits = np.sum(null_values >= observed)
    return float((1 + hits) / (1 + len(null_values)))


def random_partition_null(
    partition: Partition,
    evaluator,
    n_inputs: int,
    n_mediators: int,
    config: EvalConfig,
    *,
    samples: int,
    seed: int,
    observed: dict,
) -> dict:
    """Compare a partition with random partitions of the same group sizes."""

    rng = random.Random(seed)
    nulls = [random_partition_like(partition, n_mediators, rng) for _ in range(samples)]
    prefetch = getattr(evaluator, "prefetch", None)
    if prefetch is not None:
        needed = set()
        for null in nulls:
            needed.update(group_unions(null))
        for k in range(n_inputs):
            prefetch(k, needed)
    rows = [evaluate_partition(null, evaluator, n_inputs, config) for null in nulls]
    summary = {"samples": samples, "seed": seed}
    for metric, lower in NULL_METRICS.items():
        values = np.array([row[metric] for row in rows], dtype=float)
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "q05": float(np.quantile(values, 0.05)),
            "median": float(np.median(values)),
            "q95": float(np.quantile(values, 0.95)),
            "observed": float(observed[metric]),
            "p_value": empirical_p_value(observed[metric], values, lower),
            "lower_is_better": lower,
        }
    return summary


# ---------------------------------------------------------------------------
# Baseline searches
# ---------------------------------------------------------------------------


def conventional_group_effects(evaluator, n_inputs: int) -> EffectFn:
    """Conventional (single-mediator) IEs of each abstract mediator, Definition 2.

    IE_j = v(H_j) - v(empty).  Unlike Shapley IEs they need not sum to TE.
    """

    def effect_fn(partition: Partition):
        groups = [frozenset(group) for group in partition]
        empty = frozenset()
        complete = frozenset().union(*groups)
        needed = [empty, complete, *groups]
        effects = np.zeros((n_inputs, len(groups)))
        totals = np.zeros(n_inputs)
        for k in range(n_inputs):
            if hasattr(evaluator, "prefetch"):
                evaluator.prefetch(k, needed)
            base = evaluator(k, empty)
            totals[k] = evaluator(k, complete) - base
            for j, group in enumerate(groups):
                effects[k, j] = evaluator(k, group) - base
        return effects, totals

    return effect_fn


def greedy_search(
    n_mediators: int,
    n_groups: int,
    effect_fn: EffectFn,
    config: EvalConfig,
) -> tuple:
    """Algorithm 1 with a pluggable effect estimator (same merges, same objective)."""

    partition: Partition = tuple((i,) for i in range(n_mediators))
    history = []
    while len(partition) > n_groups:
        best = None
        for first, second in combinations(range(len(partition)), 2):
            candidate = merge_partition(partition, first, second)
            effects, totals = effect_fn(candidate)
            quality = abstraction_quality(
                effects,
                totals,
                distinctness_target=config.distinctness_target,
                penalty=config.penalty,
                distinctness_mode="paper",
                epsilon=config.epsilon,
            )
            if best is None or quality.objective < best[0]:
                best = (quality.objective, candidate, quality)
        partition = best[1]
        history.append(
            {
                "groups_remaining": len(partition),
                "objective": float(best[0]),
                "leakage": float(best[2].leakage),
                "distinctness": float(best[2].paper_distinctness),
            }
        )
    return partition, history


def kmeans_partition(features: np.ndarray, n_groups: int, seed: int, n_init: int = 32, iterations: int = 200) -> Partition:
    """k-means++ with restarts; always returns exactly n_groups non-empty groups."""

    features = np.asarray(features, dtype=float)
    n_points = features.shape[0]
    if not 1 <= n_groups <= n_points:
        raise ValueError("n_groups must lie in [1, number of mediators].")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = [features[rng.integers(n_points)]]
        for _ in range(1, n_groups):
            distances = np.min(((features[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            if distances.sum() <= 0:
                centers.append(features[rng.integers(n_points)])
            else:
                centers.append(features[rng.choice(n_points, p=distances / distances.sum())])
        centers = np.array(centers)
        for _ in range(iterations):
            labels = np.argmin(((features[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
            updated = centers.copy()
            for c in range(n_groups):
                members = features[labels == c]
                updated[c] = members.mean(axis=0) if len(members) else features[rng.integers(n_points)]
            if np.allclose(updated, centers):
                break
            centers = updated
        labels = np.argmin(((features[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        inertia = float(((features - centers[labels]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, labels)
    groups = [list(np.flatnonzero(best[1] == c)) for c in range(n_groups)]
    groups = [group for group in groups if group]
    while len(groups) < n_groups:  # identical points: split the largest group
        groups.sort(key=len)
        largest = groups.pop()
        groups.extend([largest[:-1], largest[-1:]])
    return normalize_partition([[int(i) for i in group] for group in groups])


def effect_profiles(effects: np.ndarray, totals: np.ndarray, epsilon: float) -> np.ndarray:
    """Mediator features: each attribute's effect through the block, as a fraction of TE."""

    return (np.asarray(effects) / (np.abs(np.asarray(totals))[:, None] + epsilon)).T


def single_block_ie(evaluator, n_inputs: int, n_mediators: int) -> tuple:
    empty, complete = frozenset(), frozenset(range(n_mediators))
    singles = [frozenset({i}) for i in range(n_mediators)]
    effects = np.zeros((n_inputs, n_mediators))
    totals = np.zeros(n_inputs)
    for k in range(n_inputs):
        evaluator.prefetch(k, [empty, complete, *singles])
        base = evaluator(k, empty)
        totals[k] = evaluator(k, complete) - base
        for i, single in enumerate(singles):
            effects[k, i] = evaluator(k, single) - base
    return effects, totals


def _permutation_count(size: int, samples: int) -> int:
    return samples if size > 20 else min(samples, math.factorial(size))


def greedy_cost_upper_bound(n_mediators: int, n_groups: int, permutations: int, n_inputs: int) -> dict:
    """Coalition evaluations of Algorithm 1 without caching (per reference pair).

    Each of the C(n, 2) candidates at a step with n groups has n - 1 groups and is
    scored with min(N, (n - 1)!) permutations, each visiting n prefix coalitions.
    """

    candidates, evaluations = 0, 0
    for n in range(n_mediators, n_groups, -1):
        m = n - 1
        candidate_count = math.comb(n, 2)
        candidates += candidate_count
        evaluations += candidate_count * _permutation_count(m, permutations) * (m + 1)
    evaluations += _permutation_count(n_groups, permutations) * (n_groups + 1)  # final re-estimate
    return {
        "candidate_partitions": candidates,
        "coalition_evaluations_uncached_per_reference": evaluations * n_inputs,
    }


# ---------------------------------------------------------------------------
# Experiment drivers
# ---------------------------------------------------------------------------


def load_model(name: str, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device)
    model.eval()
    return model, tokenizer


def make_evaluator_factory(model, tokenizer, task: TaskSpec, args, device: torch.device):
    def factory(components, basis=None) -> SubspaceCoalitionEvaluator:
        evaluator = SubspaceCoalitionEvaluator(
            model,
            tokenizer,
            components,
            layer=args.layer,
            n_mediators=args.n_mediators,
            target_token=task.target_token,
            alternative_token=task.alternative_token,
            outcome_mode=args.outcome_mode,
            device=device,
            batch_size=args.batch_size,
        )
        evaluator.set_basis(basis)
        return evaluator

    return factory


def reference_settings(task: TaskSpec, args) -> tuple:
    mode = task.default_reference_mode if args.references == "auto" else args.references
    samples = args.reference_samples or task.default_reference_samples
    return mode, samples


def eval_config(args) -> EvalConfig:
    return EvalConfig(args.distinctness_target, args.penalty, args.epsilon)


def timed(label: str):
    class _Timer:
        def __enter__(self):
            self.start = time.time()
            print(f"[{time.strftime('%H:%M:%S')}] {label} ...", flush=True)
            return self

        def __exit__(self, *_exc):
            self.seconds = time.time() - self.start
            print(f"[{time.strftime('%H:%M:%S')}] {label} done in {self.seconds:.1f}s", flush=True)

    return _Timer()


METHOD_CHOICES = {
    "ours": "ours_greedy_shapley",
    "greedy-conventional": "greedy_conventional_ie",
    "kmeans-conventional": "kmeans_conventional_ie",
    "kmeans-shapley": "kmeans_low_level_shapley",
}


def selected_methods(args) -> list:
    names = [name.strip() for name in args.methods.split(",") if name.strip()]
    unknown = [name for name in names if name not in METHOD_CHOICES]
    if unknown or not names:
        raise SystemExit(f"--methods must be a comma-separated subset of {', '.join(METHOD_CHOICES)}; got {args.methods!r}.")
    if getattr(args, "skip_shapley_kmeans", False):
        names = [name for name in names if name != "kmeans-shapley"]
    return names


def run_searches(args, factory, components, basis, n_inputs: int) -> dict:
    config = eval_config(args)
    methods = {}
    selected = selected_methods(args)
    if "ours" in selected and args.n_mediators > 64:
        print("Warning: Algorithm 1 scales roughly as I^4; consider --methods without 'ours' for large I.", flush=True)

    if "ours" in selected:
        with timed("ours: greedy Shapley abstraction (Algorithm 1)") as timer:
            evaluator = factory(components, basis)
            result = greedy_abstraction(
                args.n_mediators,
                n_inputs,
                evaluator,
                n_groups=args.n_groups,
                permutation_samples=args.permutations,
                distinctness_target=args.distinctness_target,
                penalty=args.penalty,
                distinctness_mode="paper",
                seed=args.seed,
                epsilon=args.epsilon,
            )
        methods["ours_greedy_shapley"] = {
            "partition": result.partition,
            "search_compute": {**evaluator.counters(), "seconds": timer.seconds},
        }

    if "greedy-conventional" in selected:
        with timed("baseline: greedy with conventional IE") as timer:
            evaluator = factory(components, basis)
            partition, _history = greedy_search(
                args.n_mediators, args.n_groups, conventional_group_effects(evaluator, n_inputs), config
            )
        methods["greedy_conventional_ie"] = {
            "partition": partition,
            "search_compute": {**evaluator.counters(), "seconds": timer.seconds},
        }

    if "kmeans-conventional" in selected:
        with timed("baseline: k-means on single-block conventional IE") as timer:
            evaluator = factory(components, basis)
            effects, totals = single_block_ie(evaluator, n_inputs, args.n_mediators)
            partition = kmeans_partition(effect_profiles(effects, totals, args.epsilon), args.n_groups, args.seed)
        methods["kmeans_conventional_ie"] = {
            "partition": partition,
            "low_level_effects": effects.tolist(),
            "search_compute": {**evaluator.counters(), "seconds": timer.seconds},
        }

    if "kmeans-shapley" in selected:
        with timed("baseline: k-means on low-level Shapley IE") as timer:
            evaluator = factory(components, basis)
            permutations = sampled_permutations(args.n_mediators, args.permutations, random.Random(args.seed))
            singletons = tuple((i,) for i in range(args.n_mediators))
            effects, totals = permutation_shapley(singletons, n_inputs, evaluator, permutations)
            partition = kmeans_partition(effect_profiles(effects, totals, args.epsilon), args.n_groups, args.seed)
        methods["kmeans_low_level_shapley"] = {
            "partition": partition,
            "low_level_effects": effects.tolist(),
            "search_compute": {**evaluator.counters(), "seconds": timer.seconds},
        }
    return methods


def evaluate_methods(args, methods: dict, evaluator, n_inputs: int, split: str) -> None:
    config = eval_config(args)
    for name, method in methods.items():
        with timed(f"evaluate {name} on {split} contexts"):
            record = evaluate_partition(method["partition"], evaluator, n_inputs, config)
            record["random_partition_null"] = random_partition_null(
                method["partition"],
                evaluator,
                n_inputs,
                args.n_mediators,
                config,
                samples=args.null_samples,
                seed=args.seed + 7919,
                observed=record,
            )
        method[split] = record


def common_payload(args, task: TaskSpec, device, reference_mode: str, reference_samples: int) -> dict:
    return {
        "submission": "mediator-abstraction additional experiments",
        "task": task.name,
        "model": args.model,
        "device": str(device),
        "layer_boundary": args.layer,
        "n_low_level_mediators": args.n_mediators,
        "n_abstract_mediators": args.n_groups,
        "basis": args.basis,
        "basis_seed": args.basis_seed,
        "outcome_mode": args.outcome_mode,
        "outcome_tokens": [task.target_token, task.alternative_token],
        "permutation_samples": args.permutations,
        "distinctness_target": args.distinctness_target,
        "penalty": args.penalty,
        "epsilon": args.epsilon,
        "seed": args.seed,
        "reference_mode": reference_mode,
        "reference_samples": reference_samples,
    }


def output_path(args, kind: str) -> Path:
    name = (
        f"{args.task}_{kind}_L{args.layer}_I{args.n_mediators}_J{args.n_groups}"
        f"_{args.basis}_{args.outcome_mode}_seed{args.seed}"
    )
    tag = getattr(args, "tag", "")
    return Path(args.output_dir) / (name + (f"_{tag}" if tag else "") + ".json")


def to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def print_compare_table(methods: dict, splits: Sequence[str]) -> None:
    header = f"{'method':28s} {'split':6s} {'L':>7s} {'D':>5s} {'cause':>7s} {'iso':>7s} {'disent':>7s} {'null L med':>10s} {'p(L)':>7s} {'fwd':>9s} {'sec':>8s}"
    print("\n" + header)
    print("-" * len(header))
    for name, method in methods.items():
        for split in splits:
            if split not in method:
                continue
            row = method[split]
            null = row["random_partition_null"]["leakage_L"]
            compute = method["search_compute"]
            print(
                f"{name:28s} {split:6s} {row['leakage_L']:7.3f} {row['distinctness_D']:5.2f} "
                f"{row['cause_mean']:7.3f} {row['iso_mean']:7.3f} {row['disentangle']:7.3f} "
                f"{null['median']:10.3f} {null['p_value']:7.3f} {compute['forward_rows']:9d} {compute['seconds']:8.1f}"
            )


def run_compare(args) -> Path:
    task = resolve_task(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    print(f"Loading {args.model!r} on {device} ...", flush=True)
    model, tokenizer = load_model(args.model, device)
    reference_mode, reference_samples = reference_settings(task, args)
    train, train_info = prepare_components(task, task.paper_templates, tokenizer, reference_mode, reference_samples, args.seed)
    for item in train_info:
        print(
            f"  attribute {item['name']}: {item['aligned_pool_size']} token-aligned pairs "
            f"({item['excluded_unaligned']} excluded), {item['references_used']} used",
            flush=True,
        )
    test, test_info = (None, None)
    if not args.no_heldout:
        test, test_info = prepare_components(task, task.heldout_templates, tokenizer, reference_mode, reference_samples, args.seed)
    n_inputs = len(train)
    factory = make_evaluator_factory(model, tokenizer, task, args, device)

    basis = build_basis(args.basis, factory(train), args.basis_seed)
    started = time.time()
    methods = run_searches(args, factory, train, basis, n_inputs)
    evaluate_methods(args, methods, factory(train, basis), n_inputs, "train")
    splits = ["train"]
    if test is not None:
        evaluate_methods(args, methods, factory(test, basis), n_inputs, "test")
        splits.append("test")

    payload = common_payload(args, task, device, reference_mode, reference_samples)
    payload.update(
        {
            "experiment": "compare",
            "train_templates": list(task.paper_templates),
            "heldout_templates": list(task.heldout_templates) if test is not None else [],
            "train_components": train_info,
            "test_components": test_info,
            "greedy_cost_upper_bound": greedy_cost_upper_bound(args.n_mediators, args.n_groups, args.permutations, n_inputs),
            "methods": {
                name: {**method, "partition": [list(map(int, g)) for g in method["partition"]]}
                for name, method in methods.items()
            },
            "elapsed_seconds": time.time() - started,
        }
    )
    path = output_path(args, "compare")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n")
    print_compare_table(methods, splits)
    print(f"\nSaved {path}")
    return path


def shuffled_components(components: Sequence[InputComponent], rng: random.Random, mode: str = "balanced") -> tuple:
    """Pseudo-attributes that mix the real attributes' reference pairs.

    balanced: every pseudo-attribute receives an equal share of each real
    attribute's pairs (purity 1/K), so none of them can coincide with a real
    attribute.  random: pairs are pooled and split at random, so by chance a
    pseudo-attribute can stay close to a real one (see the recorded purity).
    Returns (pseudo components, purity per pseudo component, source counts).
    """

    n_components = len(components)
    tagged = [[(pair, source) for pair in component.references] for source, component in enumerate(components)]
    buckets = [[] for _ in range(n_components)]
    if mode == "balanced":
        offset = 0
        for rows in tagged:
            rows = list(rows)
            rng.shuffle(rows)
            for index, row in enumerate(rows):
                buckets[(index + offset) % n_components].append(row)
            offset += len(rows)
    elif mode == "random":
        pool = [row for rows in tagged for row in rows]
        rng.shuffle(pool)
        start = 0
        for index, component in enumerate(components):
            size = len(component.references)
            buckets[index] = pool[start : start + size]
            start += size
    else:
        raise ValueError(f"Unknown shuffle mode {mode!r}.")
    pseudo, purity, counts = [], [], []
    for index, bucket in enumerate(buckets):
        rng.shuffle(bucket)
        source_counts = [sum(1 for _pair, source in bucket if source == c) for c in range(n_components)]
        counts.append(source_counts)
        purity.append(max(source_counts) / max(1, len(bucket)))
        pseudo.append(InputComponent(f"shuffled_{index}", "mixed", "mixed", tuple(pair for pair, _ in bucket)))
    return tuple(pseudo), purity, counts


def run_shuffle_control(args) -> Path:
    task = resolve_task(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    print(f"Loading {args.model!r} on {device} ...", flush=True)
    model, tokenizer = load_model(args.model, device)
    reference_mode, reference_samples = reference_settings(task, args)
    components, info = prepare_components(task, task.paper_templates, tokenizer, reference_mode, reference_samples, args.seed)
    n_inputs = len(components)
    factory = make_evaluator_factory(model, tokenizer, task, args, device)
    basis = build_basis(args.basis, factory(components), args.basis_seed)
    config = eval_config(args)

    def search_and_evaluate(label: str, comps) -> dict:
        with timed(label) as timer:
            evaluator = factory(comps, basis)
            result = greedy_abstraction(
                args.n_mediators,
                n_inputs,
                evaluator,
                n_groups=args.n_groups,
                permutation_samples=args.permutations,
                distinctness_target=args.distinctness_target,
                penalty=args.penalty,
                distinctness_mode="paper",
                seed=args.seed,
                epsilon=args.epsilon,
            )
            record = evaluate_partition(result.partition, evaluator, n_inputs, config)
        record["search_compute"] = {**evaluator.counters(), "seconds": timer.seconds}
        record["components"] = [
            [{"treatment": p.treatment, "control": p.control} for p in c.references] for c in comps
        ]
        return record

    started = time.time()
    real = search_and_evaluate("greedy on real attributes", components)
    shuffled = []
    for r in range(args.shuffles):
        rng = random.Random(args.seed + 1000 + r)
        pseudo, purity, counts = shuffled_components(components, rng, args.shuffle_mode)
        record = search_and_evaluate(f"greedy on shuffled attributes #{r + 1}", pseudo)
        record["purity"] = purity
        record["source_counts"] = counts
        shuffled.append(record)

    comparison = {}
    for metric, lower in NULL_METRICS.items():
        values = [row[metric] for row in shuffled]
        comparison[metric] = {
            "real": real[metric],
            "shuffled": values,
            "shuffled_mean": float(np.mean(values)),
            "p_value": empirical_p_value(real[metric], values, lower),
            "lower_is_better": lower,
        }
    payload = common_payload(args, task, device, reference_mode, reference_samples)
    payload.update(
        {
            "experiment": "shuffle-control",
            "shuffle_mode": args.shuffle_mode,
            "components": info,
            "real": real,
            "shuffled": shuffled,
            "comparison": comparison,
            "elapsed_seconds": time.time() - started,
        }
    )
    path = output_path(args, "shufflecontrol")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n")
    print("\nmetric        real    shuffled (mean)   p")
    for metric, row in comparison.items():
        print(f"{metric:12s} {row['real']:7.3f}  {row['shuffled_mean']:7.3f}          {row['p_value']:.3f}")
    print(f"\nSaved {path}")
    return path


# ---------------------------------------------------------------------------
# Probe: total effect of every cue before committing to a long search
# ---------------------------------------------------------------------------


@torch.inference_mode()
def prompt_outcomes(model, tokenizer, prompts: Sequence[str], target_id: int, alternative_id: int, mode: str, device, batch_size: int) -> np.ndarray:
    """Outcome Y of the unpatched model for each prompt (same score as the evaluator)."""

    encoded = [tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids[0] for prompt in prompts]
    by_length: dict = {}
    for index, ids in enumerate(encoded):
        by_length.setdefault(len(ids), []).append(index)
    scores = np.empty(len(prompts), dtype=float)
    for indices in by_length.values():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            ids = torch.stack([encoded[i] for i in chunk]).to(device)
            logits = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
            if mode == "pair-probability":
                score = torch.softmax(logits[:, [target_id, alternative_id]], dim=-1)[:, 0]
            else:
                score = logits[:, target_id] - logits[:, alternative_id]
            scores[chunk] = score.cpu().numpy()
    return scores


def changed_words(pair: ReferencePair) -> str:
    treatment, control = pair.treatment.split(" "), pair.control.split(" ")
    if len(treatment) != len(control):
        return "?"
    changed = [(t, c) for t, c in zip(treatment, control) if t != c]
    return " ".join(f"{t} -> {c}" for t, c in changed)


def run_probe(args) -> Path:
    task = resolve_task(args)
    device = choose_device(args.device)
    print(f"Loading {args.model!r} on {device} ...", flush=True)
    model, tokenizer = load_model(args.model, device)
    target_id = tokenizer.encode(task.target_token, add_special_tokens=False)
    alternative_id = tokenizer.encode(task.alternative_token, add_special_tokens=False)
    if len(target_id) != 1 or len(alternative_id) != 1:
        raise ValueError("Outcome tokens must be single tokens.")
    mode = "sample" if args.references == "auto" else args.references
    samples = args.reference_samples or 64
    splits = {}
    for split, templates in (("train", task.paper_templates), ("test", task.heldout_templates)):
        components, info = prepare_components(task, templates, tokenizer, mode, samples, args.seed)
        rows = []
        for component, item in zip(components, info):
            pairs = list(component.references)
            treatment = prompt_outcomes(model, tokenizer, [p.treatment for p in pairs], target_id[0], alternative_id[0], args.outcome_mode, device, args.batch_size)
            control = prompt_outcomes(model, tokenizer, [p.control for p in pairs], target_id[0], alternative_id[0], args.outcome_mode, device, args.batch_size)
            effects = treatment - control
            by_pair: dict = {}
            for pair, effect in zip(pairs, effects):
                by_pair.setdefault(changed_words(pair), []).append(float(effect))
            rows.append(
                {
                    "name": component.name,
                    "aligned_pool_size": item["aligned_pool_size"],
                    "excluded_unaligned": item["excluded_unaligned"],
                    "references_used": len(pairs),
                    "total_effect": float(effects.mean()),
                    "total_effect_sd": float(effects.std(ddof=1)) if len(effects) > 1 else 0.0,
                    "mean_outcome_treatment": float(treatment.mean()),
                    "mean_outcome_control": float(control.mean()),
                    "weak": bool(abs(effects.mean()) < args.min_effect),
                    "by_pair": {key: {"n": len(v), "total_effect": float(np.mean(v))} for key, v in sorted(by_pair.items())},
                }
            )
        splits[split] = rows

    print(f"\nTask {task.name}: {len(splits['train'])} attributes. Templates (training):")
    for template in task.paper_templates:
        print("  " + template)
    for split, rows in splits.items():
        print(f"\n[{split}] attribute    aligned pairs (excluded)   used   TE      sd     Y(treat)  Y(ctrl)")
        for row in rows:
            flag = "  <- weak" if row["weak"] else ""
            print(
                f"  {row['name']:12s} {row['aligned_pool_size']:8d} ({row['excluded_unaligned']:6d})   {row['references_used']:5d}  "
                f"{row['total_effect']:6.3f}  {row['total_effect_sd']:5.3f}  {row['mean_outcome_treatment']:7.3f}  {row['mean_outcome_control']:7.3f}{flag}"
            )
    print("\nTotal effect by cue pair (training templates):")
    for row in splits["train"]:
        for key, value in row["by_pair"].items():
            print(f"  {row['name']:12s} {key:28s} n={value['n']:3d}  TE={value['total_effect']:6.3f}")
    weak = sorted({row["name"] for rows in splits.values() for row in rows if row["weak"]})
    if weak:
        print(f"\nWeak attributes (|TE| < {args.min_effect}): {', '.join(weak)}. Replace these cues before the full run.")
    else:
        print(f"\nAll attributes have |TE| >= {args.min_effect}; the full run can start.")

    payload = {
        "submission": "mediator-abstraction additional experiments",
        "experiment": "probe",
        "task": task.name,
        "model": args.model,
        "outcome_mode": args.outcome_mode,
        "outcome_tokens": [task.target_token, task.alternative_token],
        "reference_mode": mode,
        "reference_samples": samples,
        "seed": args.seed,
        "min_effect": args.min_effect,
        "train_templates": list(task.paper_templates),
        "heldout_templates": list(task.heldout_templates),
        "splits": splits,
    }
    tag = f"_{args.tag}" if args.tag else ""
    path = Path(args.output_dir) / f"{task.name}_probe_seed{args.seed}{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n")
    print(f"\nSaved {path}")
    return path


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=sorted(TASKS), default="agreement")
    parser.add_argument(
        "--cues",
        default="",
        help="Gender cues, e.g. occupation,adjective,hobby,clothing,hair (choices: "
        + ", ".join(GENDER_CUE_PAIRS)
        + "). Overrides --task with a gender task built from these cues.",
    )
    parser.add_argument("--tag", default="", help="Suffix for the output file name, so runs do not overwrite each other.")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--layer", type=int, default=5, help="Residual-stream boundary (0..n_layer).")
    parser.add_argument("--n-mediators", type=int, default=32, help="Low-level mediators I.")
    parser.add_argument("--n-groups", type=int, default=3, help="Abstract mediators J.")
    parser.add_argument("--permutations", type=int, default=64, help="Permutation samples N.")
    parser.add_argument(
        "--basis",
        choices=("contiguous", "permuted", "rotation", "pca", "delta-pca"),
        default="contiguous",
        help="How the residual stream is cut into low-level mediators.",
    )
    parser.add_argument("--basis-seed", type=int, default=0)
    parser.add_argument(
        "--outcome-mode",
        choices=("pair-probability", "logit-difference"),
        default="pair-probability",
        help="logit-difference checks that results are not an artifact of probability saturation.",
    )
    parser.add_argument(
        "--references",
        choices=("auto", "all", "sample", "paper"),
        default="auto",
        help="auto: all pairs for agreement, 16 sampled without replacement for gender.",
    )
    parser.add_argument("--reference-samples", type=int, default=0, help="B for sample/paper modes (0 = task default).")
    parser.add_argument("--distinctness-target", type=float, default=1.0)
    parser.add_argument("--penalty", type=float, default=10.0)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    compare = subparsers.add_parser("compare", help="Ours vs baselines, random-partition null, held-out templates.")
    add_common_arguments(compare)
    compare.add_argument("--null-samples", type=int, default=200, help="Random partitions per evaluation.")
    compare.add_argument("--no-heldout", action="store_true", help="Skip evaluation on held-out templates.")
    compare.add_argument(
        "--methods",
        default=",".join(METHOD_CHOICES),
        help="Comma-separated subset of: " + ", ".join(METHOD_CHOICES) + ". Use the k-means ones alone for large I.",
    )
    compare.add_argument("--skip-shapley-kmeans", action="store_true", help="Same as leaving kmeans-shapley out of --methods.")

    shuffle = subparsers.add_parser("shuffle-control", help="Greedy search on attribute-shuffled controls.")
    add_common_arguments(shuffle)
    shuffle.add_argument("--shuffles", type=int, default=5)
    shuffle.add_argument("--shuffle-mode", choices=("balanced", "random"), default="balanced")

    probe = subparsers.add_parser("probe", help="Total effect of each attribute and cue pair (minutes; run before a long search).")
    add_common_arguments(probe)
    probe.add_argument("--min-effect", type=float, default=0.05, help="Flag attributes whose |TE| is below this.")
    probe.set_defaults(reference_samples=64)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "compare":
        run_compare(args)
    elif args.command == "probe":
        run_probe(args)
    else:
        run_shuffle_control(args)


if __name__ == "__main__":
    main()
