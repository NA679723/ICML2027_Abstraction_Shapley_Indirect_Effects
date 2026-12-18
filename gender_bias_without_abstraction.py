"""Compute low-level Shapley IEs for occupation and adjective gender cues.

This is the occupation/adjective experiment without mediator abstraction. The
GPT-2 residual representation at a selected layer input is partitioned into |I|
contiguous blocks (|I| = 4 to 32). Each block remains a separate low-level Shapley
player. Because these blocks form a complete causal cut, their Shapley indirect
effects sum exactly to the total effect for both occupation and adjective.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from genderbias_abstraction import (
    occupation_adjective_components,
    token_aligned_components,
)
from thirdperson_abstraction import (
    GPT2CoalitionEvaluator,
    InputComponent,
    choose_device,
    draw_reference_samples,
    permutation_shapley,
    sampled_permutations,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = (
    ROOT
    / "output"
    / "low_level_shapley"
    / "gpt2_occupation_adjective_blocks.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument(
        "--layer",
        type=int,
        default=10,
        help="One layer input to evaluate when --layers is not supplied.",
    )
    parser.add_argument(
        "--layers",
        help=(
            "Comma-separated layer inputs (for example 1,3,5,7,10), or 'all' "
            "for every transformer layer. Takes precedence over --layer."
        ),
    )
    parser.add_argument(
        "--n-mediators",
        type=int,
        default=4,
        help="Contiguous residual-stream blocks (paper: 4 to 32).",
    )
    parser.add_argument("--permutations", type=int, default=64)
    parser.add_argument(
        "--reference-samples",
        type=int,
        default=16,
        help="Reference pairs sampled with replacement for each component.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target-token", default=" he")
    parser.add_argument("--alternative-token", default=" she")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--csv-output",
        type=Path,
        help="Per-mediator CSV path; defaults to the JSON path with .csv.",
    )
    return parser.parse_args()


def resolve_layers(
    layer: int, layers: str | None, n_transformer_layers: int
) -> tuple[int, ...]:
    """Resolve a single layer, a comma-separated selection, or all layers."""

    if layers is None:
        selected = (layer,)
    elif layers.strip().lower() == "all":
        selected = tuple(range(n_transformer_layers))
    else:
        try:
            selected = tuple(
                int(value.strip())
                for value in layers.split(",")
                if value.strip()
            )
        except ValueError as error:
            raise ValueError(
                "--layers must be 'all' or comma-separated integers."
            ) from error
        if not selected:
            raise ValueError("--layers must select at least one layer.")
        selected = tuple(dict.fromkeys(selected))
    invalid = [
        value for value in selected if not 0 <= value < n_transformer_layers
    ]
    if invalid:
        raise ValueError(
            f"Layer inputs must lie in [0, {n_transformer_layers - 1}]; "
            f"invalid values: {invalid}."
        )
    return selected


def write_mediator_csv(
    path: Path,
    components: Sequence[InputComponent],
    block_width: int,
    layer_results: Sequence[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "component",
                "treatment",
                "control",
                "layer_input",
                "mediator",
                "dimension_start",
                "dimension_stop_exclusive",
                "shapley_indirect_effect",
            ),
        )
        writer.writeheader()
        for result in layer_results:
            layer = result["layer_input"]
            effects = result["effects"]
            for component_index, component in enumerate(components):
                for mediator, effect in enumerate(effects[component_index]):
                    start = mediator * block_width
                    writer.writerow(
                        {
                            "component": component.name,
                            "treatment": component.treatment_value,
                            "control": component.control_value,
                            "layer_input": layer,
                            "mediator": f"M{mediator}",
                            "dimension_start": start,
                            "dimension_stop_exclusive": start + block_width,
                            "shapley_indirect_effect": float(effect),
                        }
                    )


def main() -> None:
    args = parse_args()
    if args.n_mediators < 1:
        raise ValueError("n_mediators must be positive.")
    if args.permutations < 1:
        raise ValueError("permutations must be positive.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)

    print(f"Loading {args.model!r} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.eval()
    if model.config.n_embd % args.n_mediators:
        raise ValueError(
            f"Hidden size {model.config.n_embd} is not divisible by "
            f"{args.n_mediators} mediators."
        )
    block_width = model.config.n_embd // args.n_mediators
    layers = resolve_layers(args.layer, args.layers, model.config.n_layer)
    print(f"Layer inputs: {layers}")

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
    singleton_partition = tuple(
        (mediator,) for mediator in range(args.n_mediators)
    )
    permutations = sampled_permutations(
        args.n_mediators,
        args.permutations,
        random.Random(args.seed),
    )
    empty = frozenset()
    full = frozenset(range(args.n_mediators))
    layer_results = []
    for layer in layers:
        layer_started = time.time()
        evaluator = GPT2CoalitionEvaluator(
            model,
            tokenizer,
            components,
            layer=layer,
            n_mediators=args.n_mediators,
            target_token=args.target_token,
            alternative_token=args.alternative_token,
            outcome_mode="pair-probability",
            device=device,
            batch_size=args.batch_size,
        )
        effects, total_effects = permutation_shapley(
            singleton_partition,
            len(components),
            evaluator,
            permutations,
        )
        v_empty = np.asarray(
            [evaluator(index, empty) for index in range(len(components))]
        )
        v_full = np.asarray(
            [evaluator(index, full) for index in range(len(components))]
        )
        endpoint_total_effects = v_full - v_empty
        efficiency_residual = effects.sum(axis=1) - total_effects
        endpoint_residual = total_effects - endpoint_total_effects

        if not np.allclose(efficiency_residual, 0.0, atol=2e-6, rtol=0.0):
            raise RuntimeError(
                f"Layer {layer} Shapley effects failed to sum to TE: "
                f"residual={efficiency_residual.tolist()}."
            )
        if not np.allclose(endpoint_residual, 0.0, atol=2e-6, rtol=0.0):
            raise RuntimeError(
                f"Layer {layer} coalition total does not equal "
                f"v(full)-v(empty): residual={endpoint_residual.tolist()}."
            )
        layer_results.append(
            {
                "layer_input": layer,
                "effects": effects,
                "total_effects": total_effects,
                "v_empty": v_empty,
                "v_full": v_full,
                "efficiency_residual": efficiency_residual,
                "endpoint_residual": endpoint_residual,
                "coalition_cache_entries": len(evaluator.cache),
                "elapsed_seconds": time.time() - layer_started,
            }
        )

        print(
            f"\nLow-level Shapley IEs at the input to layer {layer} "
            f"({args.n_mediators} residual blocks x {block_width} dimensions)"
        )
        for component_index, component in enumerate(components):
            print(
                f"  {component.name}: TE={total_effects[component_index]:.6f}, "
                f"sum(IE)={effects[component_index].sum():.6f}"
            )
            for mediator, effect in enumerate(effects[component_index]):
                start = mediator * block_width
                stop = start + block_width
                print(f"    M{mediator} dims[{start}:{stop}]: {effect:.6f}")
            print(
                f"    efficiency residual: "
                f"{efficiency_residual[component_index]:.3e}"
            )

    payload = {
        "experiment": (
            "Occupation/adjective gender-cue low-level Shapley indirect effects"
        ),
        "paper_alignment": "Section 6.2 and Equations (8)-(11)",
        "model": args.model,
        "device": str(device),
        "layer_inputs": list(layers),
        "hidden_size": model.config.n_embd,
        "n_low_level_mediators": args.n_mediators,
        "mediator_width": block_width,
        "mediator_type": "contiguous residual-stream coordinate block",
        "permutation_samples": len(permutations),
        "reference_samples_per_component": args.reference_samples,
        "seed": args.seed,
        "outcome": (
            f"P({args.target_token!r}) / "
            f"(P({args.target_token!r}) + P({args.alternative_token!r}))"
        ),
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
        "mediators": [
            {
                "name": f"M{mediator}",
                "dimension_start": mediator * block_width,
                "dimension_stop_exclusive": (mediator + 1) * block_width,
            }
            for mediator in range(args.n_mediators)
        ],
        "layer_results": [
            {
                "layer_input": result["layer_input"],
                "intervention_boundary": (
                    f"input to transformer layer {result['layer_input']}"
                ),
                "v_empty_control": result["v_empty"].tolist(),
                "v_full_treatment": result["v_full"].tolist(),
                "total_effects": result["total_effects"].tolist(),
                "low_level_shapley_indirect_effects": result[
                    "effects"
                ].tolist(),
                "shapley_sums": result["effects"].sum(axis=1).tolist(),
                "shapley_efficiency_residual": result[
                    "efficiency_residual"
                ].tolist(),
                "endpoint_total_residual": result[
                    "endpoint_residual"
                ].tolist(),
                "endpoint_equalities_verified": True,
                "coalition_cache_entries": result["coalition_cache_entries"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
            for result in layer_results
        ],
        "elapsed_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    csv_output = args.csv_output or args.output.with_suffix(".csv")
    write_mediator_csv(
        csv_output,
        components,
        block_width,
        layer_results,
    )
    print(f"Saved {args.output}")
    print(f"Saved {csv_output}")


if __name__ == "__main__":
    main()
