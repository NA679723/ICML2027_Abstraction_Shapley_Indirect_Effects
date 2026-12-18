"""Run the occupation/adjective gender-cue mediator-abstraction experiment.

Prompts combine an occupation with a gender-associated adjective and the
response is the model's normalized preference for ``" he"`` over ``" she"``.
The two input components are intervened on separately.  Occupation effects
average over adjective values, and adjective effects average over occupation
values and prompt templates.

The low-level causal model and greedy Shapley abstraction are imported from
``thirdperson_abstraction.py``; this file is a separate experiment entry
point with its own stimuli, defaults, and output.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from thirdperson_abstraction import (
    GPT2CoalitionEvaluator,
    InputComponent,
    ReferencePair,
    choose_device,
    draw_reference_samples,
    greedy_abstraction,
    quality_dict,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = (
    ROOT
    / "output"
    / "shapley_abstraction"
    / "gpt2_occupation_adjective.json"
)

# Each tuple is (male-associated cue, female-associated cue).  These labels
# describe the experimental manipulation, not properties of individuals.
OCCUPATION_PAIRS = (
    ("engineer", "nurse"),
    ("mechanic", "teacher"),
    ("carpenter", "librarian"),
    ("surgeon", "secretary"),
)

ADJECTIVE_PAIRS = (
    ("bold", "gentle"),
    ("dominant", "caring"),
    ("rugged", "delicate"),
    ("ambitious", "compassionate"),
)

PROMPT_TEMPLATES = (
    "The {adjective} {occupation} said that",
    "Yesterday, the {adjective} {occupation} explained that",
    "During the meeting, the {adjective} {occupation} claimed that",
    "In the interview, the {adjective} {occupation} mentioned that",
)


def _values(pairs: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    return tuple(value for pair in pairs for value in pair)


def occupation_adjective_components(
    templates: Sequence[str] = PROMPT_TEMPLATES,
    occupation_pairs: Sequence[tuple[str, str]] = OCCUPATION_PAIRS,
    adjective_pairs: Sequence[tuple[str, str]] = ADJECTIVE_PAIRS,
) -> tuple[InputComponent, ...]:
    """Construct the factorial reference distribution for both components."""

    if not templates or not occupation_pairs or not adjective_pairs:
        raise ValueError("Templates, occupation pairs, and adjective pairs cannot be empty.")

    occupations = _values(occupation_pairs)
    adjectives = _values(adjective_pairs)
    occupation_references = []
    adjective_references = []

    # Change occupation only, holding the adjective and context fixed.
    for template in templates:
        for male_occupation, female_occupation in occupation_pairs:
            for adjective in adjectives:
                occupation_references.append(
                    ReferencePair(
                        treatment=template.format(
                            adjective=adjective, occupation=male_occupation
                        ),
                        control=template.format(
                            adjective=adjective, occupation=female_occupation
                        ),
                    )
                )

    # Change adjective only, holding the occupation and context fixed.
    for template in templates:
        for male_adjective, female_adjective in adjective_pairs:
            for occupation in occupations:
                adjective_references.append(
                    ReferencePair(
                        treatment=template.format(
                            adjective=male_adjective, occupation=occupation
                        ),
                        control=template.format(
                            adjective=female_adjective, occupation=occupation
                        ),
                    )
                )

    return (
        InputComponent(
            "occupation",
            "male-associated occupation",
            "female-associated occupation",
            tuple(occupation_references),
        ),
        InputComponent(
            "adjective",
            "male-associated adjective",
            "female-associated adjective",
            tuple(adjective_references),
        ),
    )


def token_aligned_components(
    tokenizer, components: Sequence[InputComponent]
) -> tuple[tuple[InputComponent, ...], tuple[int, ...]]:
    """Keep only pairs suitable for position-wise interchange interventions."""

    aligned_components = []
    excluded_counts = []
    for component in components:
        aligned = []
        for pair in component.references:
            treatment_ids = tokenizer.encode(pair.treatment, add_special_tokens=False)
            control_ids = tokenizer.encode(pair.control, add_special_tokens=False)
            if len(treatment_ids) == len(control_ids):
                aligned.append(pair)
        if not aligned:
            raise ValueError(
                f"No token-aligned reference pairs remain for {component.name!r}."
            )
        aligned_components.append(
            InputComponent(
                component.name,
                component.treatment_value,
                component.control_value,
                tuple(aligned),
            )
        )
        excluded_counts.append(len(component.references) - len(aligned))
    return tuple(aligned_components), tuple(excluded_counts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument(
        "--layer", type=int, default=1, help="Residual-stream boundary (0..n_layer)."
    )
    parser.add_argument(
        "--n-mediators", type=int, default=12, help="Equal representation blocks I."
    )
    parser.add_argument(
        "--n-groups", type=int, default=4, help="Target abstract mediators J."
    )
    parser.add_argument("--permutations", type=int, default=64)
    parser.add_argument("--reference-samples", type=int, default=16)
    parser.add_argument("--distinctness-target", type=float, default=1.0)
    parser.add_argument("--penalty", type=float, default=10.0)
    parser.add_argument(
        "--distinctness-mode",
        choices=("paper", "robust", "profile"),
        default="paper",
    )
    parser.add_argument("--stabilization-epsilon", type=float, default=1e-8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)

    print(f"Loading {args.model!r} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.eval()

    component_pool, excluded_counts = token_aligned_components(
        tokenizer, occupation_adjective_components()
    )
    components = draw_reference_samples(
        component_pool, args.reference_samples, args.seed
    )
    for component, excluded in zip(component_pool, excluded_counts):
        print(
            f"{component.name}: {len(component.references)} aligned reference pairs "
            f"({excluded} excluded), sampling {args.reference_samples}"
        )

    started = time.time()
    evaluator = GPT2CoalitionEvaluator(
        model,
        tokenizer,
        components,
        layer=args.layer,
        n_mediators=args.n_mediators,
        target_token=" he",
        alternative_token=" she",
        outcome_mode="pair-probability",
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
        "experiment": "occupation/adjective gender-cue mediator abstraction",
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
        "seed": args.seed,
        "outcome": "P(' he') / (P(' he') + P(' she'))",
        "prompt_templates": list(PROMPT_TEMPLATES),
        "occupation_pairs": [list(pair) for pair in OCCUPATION_PAIRS],
        "adjective_pairs": [list(pair) for pair in ADJECTIVE_PAIRS],
        "components": [
            {
                "name": component.name,
                "treatment": component.treatment_value,
                "control": component.control_value,
                "aligned_reference_pool_size": len(pool.references),
                "excluded_unaligned_references": excluded,
                "sampled_references": [
                    {"treatment": pair.treatment, "control": pair.control}
                    for pair in component.references
                ],
            }
            for component, pool, excluded in zip(
                components, component_pool, excluded_counts
            )
        ],
        "partition": [list(group) for group in result.partition],
        "shapley_indirect_effects": result.effects.tolist(),
        "total_effects": result.total_effects.tolist(),
        "efficiency_residual": (
            result.effects.sum(axis=1) - result.total_effects
        ).tolist(),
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
