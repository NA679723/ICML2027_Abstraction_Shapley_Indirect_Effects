"""Cluster the low-level Shapley IEs of Tables 4-6 and evaluate the groups.

This is the clustering baseline: group the low-level mediators by
their indirect effects ("grouping blocks that yield similar effects") instead
of running Algorithm 1, then measure how good the resulting abstraction is.

Step 1 (no model needed): k-means on each block's effect profile
    (IE_number / TE_number, IE_person / TE_person)
taken from Tables 4-6 (low_level_ies_tables4to6.json), into J groups.

Step 2a (no model needed, approximate): sum the low-level Shapley IEs inside
each group.  This is NOT the high-level Shapley IE of Definition 4 when the
blocks interact; it is reported only as a quick preview.

Step 2b (--exact, needs GPT-2): the exact high-level Shapley IE of each group,
computed by enumerating all 2^J coalitions of groups with the paper's
evaluator and the paper's reference pairs (B = 8, seed 0), plus L, D and the
Shapley-free Cause / Iso scores.  --check-table3 first re-evaluates the
Algorithm 1 partition from Table 3 to confirm the setup reproduces the paper.

Examples (run from this folder):

    python cluster_low_level_ies.py                                  # preview, all layers and |I|
    python cluster_low_level_ies.py --layers 0 --sizes 32 --exact --check-table3
    python cluster_low_level_ies.py --exact --null-samples 200       # + random-partition null
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from additional_experiments import (
    EvalConfig,
    evaluate_partition,
    kmeans_partition,
    random_partition_null,
    to_jsonable,
)
from thirdperson_abstraction import (
    GPT2CoalitionEvaluator,
    abstraction_quality,
    agreement_components,
    choose_device,
    draw_reference_samples,
    normalize_partition,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "low_level_ies_tables4to6.json"
OUTPUT = ROOT / "output" / "additional" / "cluster_low_level_ies.json"
ATTRIBUTES = ("number", "person")

# Algorithm 1 partitions and their high-level Shapley IEs as reported in Table 3
# (layer -> |I| -> (partition, number IEs, person IEs)), used by --check-table3.
TABLE3 = {
    0: {
        4: ([[0, 2], [1], [3]], (0.112, 0.121, 0.125), (0.081, 0.059, 0.062)),
        8: ([[0, 2, 6], [1, 4, 5, 7], [3]], (0.116, 0.113, 0.128), (0.030, 0.144, 0.028)),
        12: ([[0, 4, 6, 8], [1, 3, 10], [2, 5, 7, 9, 11]], (0.122, 0.125, 0.111), (0.062, 0.064, 0.076)),
        16: ([[0, 2, 3, 4, 5, 7, 9, 14], [1, 6, 8, 11, 12, 13, 15], [10]], (0.348, -0.003, 0.013), (0.074, 0.096, 0.031)),
        24: ([[0, 2, 3, 6, 7, 8, 14, 15, 18, 21, 23], [1, 4, 5, 9, 10, 11, 12, 13, 16, 19, 20, 22], [17]],
             (0.358, -0.008, 0.008), (0.007, 0.193, 0.001)),
        32: ([[0, 2, 5, 6, 7, 13, 14, 19, 21, 24, 26, 27, 28, 30, 31],
              [1, 3, 4, 8, 9, 11, 12, 15, 16, 17, 18, 20, 22, 23, 25, 29], [10]],
             (0.017, 0.309, 0.032), (0.192, 0.007, 0.003)),
    },
    5: {
        4: ([[0], [1], [2, 3]], (0.015, 0.028, 0.315), (0.021, 0.031, 0.150)),
        8: ([[0, 6, 7], [1], [2, 3, 4, 5]], (0.145, 0.094, 0.118), (0.029, 0.018, 0.154)),
        12: ([[0, 1, 7, 9, 11], [2, 3, 4, 5, 6, 8], [10]], (0.244, 0.063, 0.050), (0.030, 0.166, 0.005)),
        16: ([[0, 1, 5, 6, 9, 10, 12], [2, 3, 4, 7, 8, 11, 13, 15], [14]], (0.296, 0.029, 0.032), (0.039, 0.161, 0.002)),
        24: ([[0, 1, 4, 11, 14, 15, 16, 18, 19, 21, 22], [2], [3, 5, 6, 7, 8, 9, 10, 12, 13, 17, 20, 23]],
             (0.354, 0.002, 0.001), (0.031, 0.003, 0.168)),
        32: ([[0, 1, 2, 4, 13, 15, 18, 21, 24, 25, 26, 28, 29, 30],
              [3, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 17, 19, 22, 23, 27, 31], [20]],
             (0.353, -0.000, 0.005), (0.019, 0.182, 0.001)),
    },
    10: {
        4: ([[0], [1, 2], [3]], (-0.002, 0.321, 0.039), (0.029, 0.145, 0.028)),
        8: ([[0, 6, 7], [1, 3, 5], [2, 4]], (0.118, 0.114, 0.126), (0.067, 0.076, 0.058)),
        12: ([[0], [1, 2, 3, 4, 9, 10, 11], [5, 6, 7, 8]], (0.024, 0.166, 0.168), (0.008, 0.118, 0.075)),
        16: ([[0, 1, 2, 6, 7, 8, 10, 15], [3, 4, 5, 9, 11, 12, 14], [13]], (0.249, 0.108, 0.000), (0.095, 0.103, 0.003)),
        24: ([[0, 1, 4, 6, 8, 10, 11, 12, 13, 15, 16, 21], [2, 3, 5, 7, 9, 14, 17, 18, 19, 20, 22], [23]],
             (0.265, 0.090, 0.003), (0.074, 0.124, 0.004)),
        32: ([[0, 2, 4, 5, 7, 11, 13, 15, 17, 20, 21, 22, 24, 26, 27, 28, 30], [1, 6, 19, 25],
              [3, 8, 9, 10, 12, 14, 16, 18, 23, 29, 31]],
             (0.248, 0.019, 0.091), (0.092, 0.006, 0.104)),
    },
}


def load_model(name: str, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    return model, tokenizer


def load_tables(path: Path) -> dict:
    raw = json.loads(path.read_text())
    return {
        int(layer): {int(size): {a: np.array(v[a], dtype=float) for a in ATTRIBUTES} for size, v in sizes.items()}
        for layer, sizes in raw.items()
    }


def low_level_matrix(table: dict) -> np.ndarray:
    """K x I matrix of low-level Shapley IEs (rows: number, person)."""
    return np.stack([table[a] for a in ATTRIBUTES])


def cluster(effects: np.ndarray, n_groups: int, seed: int, features: str, epsilon: float) -> tuple:
    totals = effects.sum(axis=1)
    if features == "profile":
        x = (effects / (np.abs(totals)[:, None] + epsilon)).T
    elif features == "raw":
        x = effects.T
    else:
        raise ValueError(features)
    return normalize_partition(kmeans_partition(x, n_groups, seed))


def summed_quality(partition, effects: np.ndarray, config: EvalConfig) -> dict:
    """Preview only: low-level Shapley IEs summed within groups."""
    grouped = np.stack([effects[:, list(group)].sum(axis=1) for group in partition], axis=1)
    totals = effects.sum(axis=1)
    quality = abstraction_quality(
        grouped,
        totals,
        distinctness_target=config.distinctness_target,
        penalty=config.penalty,
        distinctness_mode="paper",
        epsilon=config.epsilon,
    )
    return {
        "summed_ie": grouped.round(4).tolist(),
        "dominant_groups": quality.dominant_groups.tolist(),
        "leakage_L": float(quality.leakage),
        "distinctness_D": float(quality.paper_distinctness),
    }


def print_null(label: str, record: dict) -> None:
    null = record["random_partition_null"]
    print(
        f"  null for {label} (random partitions, sizes {record['group_sizes']}): "
        f"D = 1 in {null['distinctness_D']['mean']:.1%} of them; "
        f"L median {null['leakage_L']['median']:.3f} [{null['leakage_L']['q05']:.3f}, {null['leakage_L']['q95']:.3f}]; "
        f"p(Phi) = {null['objective_Phi']['p_value']:.3f}, p(Disent.) = {null['disentangle']['p_value']:.3f} "
        f"(observed Disent. {record['disentangle']:.3f} vs median {null['disentangle']['median']:.3f})"
    )


def fmt_groups(values) -> str:
    return "(" + ", ".join(f"{v:.3f}" for v in values) + ")"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 5, 10])
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 12, 16, 24, 32], help="|I| values.")
    parser.add_argument("--n-groups", type=int, default=3)
    parser.add_argument("--features", choices=("profile", "raw"), default="profile")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exact", action="store_true", help="Compute exact group Shapley IEs with GPT-2.")
    parser.add_argument("--check-table3", action="store_true", help="Also re-evaluate the Table 3 partition.")
    parser.add_argument("--null-samples", type=int, default=0, help="Random partitions for the null (exact mode).")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--reference-samples", type=int, default=8, help="Paper: B = 8.")
    parser.add_argument(
        "--contexts",
        choices=("paper", "heldout"),
        default="paper",
        help="heldout: evaluate the same partitions on four unseen templates (generalization test).",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    config = EvalConfig(distinctness_target=1.0, penalty=10.0, epsilon=1e-8)
    tables = load_tables(args.data)

    model = tokenizer = components = device = None
    if args.exact:
        torch.manual_seed(args.seed)
        device = choose_device(args.device)
        print(f"Loading {args.model!r} on {device} ...", flush=True)
        model, tokenizer = load_model(args.model, device)
        if args.contexts == "paper":
            # Same reference pairs as the paper's thirdperson_abstraction.py (Tables 1, 3-6).
            components = draw_reference_samples(agreement_components(), args.reference_samples, args.seed)
        else:
            # Four templates never used to learn the partitions; all 8 aligned pairs per attribute.
            from additional_experiments import AGREEMENT_HELDOUT_TEMPLATES, TASKS, prepare_components

            components, _info = prepare_components(
                TASKS["agreement"], AGREEMENT_HELDOUT_TEMPLATES, tokenizer, "all", 8, args.seed
            )
            print("Evaluating on held-out templates:", ", ".join(AGREEMENT_HELDOUT_TEMPLATES), flush=True)

    results = []
    for layer in args.layers:
        for size in args.sizes:
            effects = low_level_matrix(tables[layer][size])
            partition = cluster(effects, args.n_groups, args.seed, args.features, config.epsilon)
            row = {
                "layer": layer,
                "n_mediators": size,
                "features": args.features,
                "kmeans_partition": [list(map(int, g)) for g in partition],
                "summed_preview": summed_quality(partition, effects, config),
            }
            preview = row["summed_preview"]
            print(f"\nLayer {layer}, |I| = {size}: k-means groups {row['kmeans_partition']}")
            print(
                f"  preview (summed low-level IEs): number {fmt_groups(np.array(preview['summed_ie'][0]))}, "
                f"person {fmt_groups(np.array(preview['summed_ie'][1]))}, "
                f"L = {preview['leakage_L']:.3f}, D = {preview['distinctness_D']:.0f}"
            )

            if args.exact:
                started = time.time()
                evaluator = GPT2CoalitionEvaluator(
                    model,
                    tokenizer,
                    components,
                    layer=layer,
                    n_mediators=size,
                    target_token=" reads",
                    alternative_token=" read",
                    outcome_mode="pair-probability",
                    device=device,
                    batch_size=args.batch_size,
                )
                exact = evaluate_partition(partition, evaluator, len(components), config)
                if args.null_samples:
                    exact["random_partition_null"] = random_partition_null(
                        partition, evaluator, len(components), size, config,
                        samples=args.null_samples, seed=args.seed + 7919, observed=exact,
                    )
                row["kmeans_exact"] = exact
                print(
                    f"  EXACT group Shapley IEs: number {fmt_groups(exact['shapley_ie'][0])}, "
                    f"person {fmt_groups(exact['shapley_ie'][1])}, TE = {fmt_groups(exact['total_effects'])}, "
                    f"L = {exact['leakage_L']:.3f}, D = {exact['distinctness_D']:.0f}, "
                    f"Disent. = {exact['disentangle']:.3f}"
                )
                if args.null_samples:
                    print_null("k-means partition", exact)

                if args.check_table3 and layer in TABLE3 and size in TABLE3[layer]:
                    t3_partition, t3_number, t3_person = TABLE3[layer][size]
                    t3 = evaluate_partition(normalize_partition(t3_partition), evaluator, len(components), config)
                    # Table 3 lists groups in its own order; compare after the same normalization.
                    original = [tuple(sorted(g)) for g in t3_partition]
                    order = [original.index(tuple(g)) for g in normalize_partition(t3_partition)]
                    reported = np.array([t3_number, t3_person])[:, order]
                    gap = float(np.abs(np.array(t3["shapley_ie"]) - reported).max())
                    row["table3_check"] = {"exact": t3, "reported_ie": reported.tolist(), "max_abs_gap": gap,
                                           "contexts": args.contexts}
                    if args.contexts == "paper":
                        note = (f"max gap to reported values = {gap:.3f}"
                                + ("  <-- setup does NOT reproduce the paper" if gap > 0.01 else "  (reproduces)"))
                    else:
                        note = f"TE = {fmt_groups(t3['total_effects'])}, D = {t3['distinctness_D']:.0f}, Disent. = {t3['disentangle']:.3f}"
                    print(
                        f"  Table 3 (Algorithm 1) partition on {args.contexts} templates: number {fmt_groups(t3['shapley_ie'][0])}, "
                        f"person {fmt_groups(t3['shapley_ie'][1])}, L = {t3['leakage_L']:.3f}; " + note
                    )
                    if args.null_samples:
                        t3["random_partition_null"] = random_partition_null(
                            normalize_partition(t3_partition), evaluator, len(components), size, config,
                            samples=args.null_samples, seed=args.seed + 7919, observed=t3,
                        )
                        print_null("Table 3 partition", t3)
                row["seconds"] = time.time() - started
            results.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(to_jsonable({"settings": vars(args) | {"data": str(args.data), "output": str(args.output)},
                                                   "results": results}), indent=2) + "\n")
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
