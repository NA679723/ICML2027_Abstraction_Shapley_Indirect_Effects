"""Collect the outputs of additional_experiments.py into Markdown and CSV tables.

Reads every JSON written by ``additional_experiments.py`` in output/additional/ and
writes:

  summary.md     summary tables
  compare.csv    one row per (run, method, split)
  shuffle.csv    one row per shuffle-control run
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "output" / "additional"

METHOD_LABELS = {
    "ours_greedy_shapley": "Ours (greedy, Shapley IE)",
    "greedy_conventional_ie": "Greedy, conventional IE",
    "kmeans_conventional_ie": "k-means, conventional IE",
    "kmeans_low_level_shapley": "k-means, low-level Shapley IE",
}


def load(directory: Path) -> list:
    payloads = []
    for path in sorted(directory.glob("*.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if payload.get("submission", "").endswith("additional experiments"):
            payload["_file"] = path.name
            payloads.append(payload)
    return payloads


def compare_rows(payloads: list) -> list:
    rows = []
    for payload in payloads:
        if payload.get("experiment") != "compare":
            continue
        for method, record in payload["methods"].items():
            compute = record["search_compute"]
            for split in ("train", "test"):
                if split not in record:
                    continue
                result = record[split]
                null = result["random_partition_null"]
                rows.append(
                    {
                        "task": payload["task"],
                        "layer": payload["layer_boundary"],
                        "I": payload["n_low_level_mediators"],
                        "J": payload["n_abstract_mediators"],
                        "basis": payload["basis"],
                        "outcome": payload["outcome_mode"],
                        "method": method,
                        "split": split,
                        "TE": " / ".join(f"{v:.3f}" for v in result["total_effects"]),
                        "L": result["leakage_L"],
                        "D": result["distinctness_D"],
                        "cause": result["cause_mean"],
                        "necessity": result["necessity_mean"],
                        "iso": result["iso_mean"],
                        "disentangle": result["disentangle"],
                        "null_L_median": null["leakage_L"]["median"],
                        "null_L_q05": null["leakage_L"]["q05"],
                        "null_L_q95": null["leakage_L"]["q95"],
                        "p_L": null["leakage_L"]["p_value"],
                        "null_disentangle_median": null["disentangle"]["median"],
                        "p_disentangle": null["disentangle"]["p_value"],
                        "p_Phi": null.get("objective_Phi", {}).get("p_value", float("nan")),
                        "group_sizes": "-".join(str(s) for s in result["group_sizes"]),
                        "forward_passes": compute["forward_rows"],
                        "unique_coalitions": compute["unique_coalitions"],
                        "seconds": compute["seconds"],
                        "file": payload["_file"],
                    }
                )
    return rows


def shuffle_rows(payloads: list) -> list:
    rows = []
    for payload in payloads:
        if payload.get("experiment") != "shuffle-control":
            continue
        comparison = payload["comparison"]
        rows.append(
            {
                "task": payload["task"],
                "layer": payload["layer_boundary"],
                "I": payload["n_low_level_mediators"],
                "J": payload["n_abstract_mediators"],
                "basis": payload["basis"],
                "outcome": payload["outcome_mode"],
                "shuffles": len(payload["shuffled"]),
                "shuffle_mode": payload.get("shuffle_mode", "random"),
                "mean_purity": sum(sum(row.get("purity", [0.0])) / max(1, len(row.get("purity", [0.0]))) for row in payload["shuffled"]) / max(1, len(payload["shuffled"])),
                "L_real": comparison["leakage_L"]["real"],
                "L_shuffled_mean": comparison["leakage_L"]["shuffled_mean"],
                "p_L": comparison["leakage_L"]["p_value"],
                "D_real": comparison["distinctness_D"]["real"],
                "D_shuffled_mean": comparison["distinctness_D"]["shuffled_mean"],
                "disentangle_real": comparison["disentangle"]["real"],
                "disentangle_shuffled_mean": comparison["disentangle"]["shuffled_mean"],
                "p_disentangle": comparison["disentangle"]["p_value"],
                "file": payload["_file"],
            }
        )
    return rows


def write_csv(path: Path, rows: list) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def markdown(compare: list, shuffle: list) -> str:
    lines = ["# Additional experiments", ""]
    sort_key = lambda r: (r["task"], r["basis"], r["outcome"], r["layer"], r["I"], {"train": 0, "test": 1}.get(r["split"], 2), list(METHOD_LABELS).index(r["method"]) if r["method"] in METHOD_LABELS else 99)

    main = [r for r in compare if r["basis"] == "contiguous" and r["outcome"] == "pair-probability"]
    if main:
        lines += [
            "## Ours vs. baselines, with a random-partition null",
            "",
            "L: non-dominant leakage (lower is better). D: distinctness. Cause / Iso / Disent.: Shapley-free "
            "interchange-intervention scores (higher is better). Null: random partitions with the same group sizes; "
            "p is the share of random partitions at least as good. Use p(Phi): L alone can be low for a partition whose largest group absorbs both attributes (D = 0).",
            "",
            "| Task | Layer | I | Split | Method | L | D | Cause | Iso | Disent. | Null L median [5%, 95%] | p(L) | p(Phi) | p(Disent.) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in sorted(main, key=sort_key):
            lines.append(
                f"| {r['task']} | {r['layer']} | {r['I']} | {r['split']} | {METHOD_LABELS.get(r['method'], r['method'])} | "
                f"{fmt(r['L'])} | {fmt(r['D'], 2)} | {fmt(r['cause'])} | {fmt(r['iso'])} | {fmt(r['disentangle'])} | "
                f"{fmt(r['null_L_median'])} [{fmt(r['null_L_q05'])}, {fmt(r['null_L_q95'])}] | {fmt(r['p_L'])} | {fmt(r['p_Phi'])} | {fmt(r['p_disentangle'])} |"
            )
        lines.append("")

    sensitivity = [r for r in compare if r["method"] == "ours_greedy_shapley" and r["split"] == "train" and (r["basis"] != "contiguous" or r["outcome"] != "pair-probability")]
    if sensitivity:
        base = {(r["task"], r["layer"]): r for r in main if r["method"] == "ours_greedy_shapley" and r["split"] == "train"}
        lines += [
            "## Sensitivity: low-level partition and outcome scale (ours)",
            "",
            "| Task | Layer | Mediators | Outcome | L | D | Disent. | p(L) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for (task, layer), r in sorted(base.items()):
            lines.append(f"| {task} | {layer} | contiguous (paper) | pair-probability | {fmt(r['L'])} | {fmt(r['D'], 2)} | {fmt(r['disentangle'])} | {fmt(r['p_L'])} |")
        for r in sorted(sensitivity, key=sort_key):
            lines.append(
                f"| {r['task']} | {r['layer']} | {r['basis']} | {r['outcome']} | {fmt(r['L'])} | {fmt(r['D'], 2)} | {fmt(r['disentangle'])} | {fmt(r['p_L'])} |"
            )
        lines.append("")

    if shuffle:
        lines += [
            "## Attribute-shuffled control (same greedy search)",
            "",
            "Pseudo-attributes are random mixtures of the real attributes' reference pairs. If the separation "
            "reflects the real attributes, the real run should show lower L and higher Disent.",
            "",
            "| Task | Layer | Mediators | Shuffle (purity) | L real | L shuffled (mean) | p(L) | D real | D shuffled | Disent. real | Disent. shuffled | p(Disent.) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in sorted(shuffle, key=lambda r: (r["task"], r["basis"], r["layer"])):
            lines.append(
                f"| {r['task']} | {r['layer']} | {r['basis']} | {r['shuffle_mode']} x{r['shuffles']} ({fmt(r['mean_purity'], 2)}) | {fmt(r['L_real'])} | {fmt(r['L_shuffled_mean'])} | {fmt(r['p_L'])} | "
                f"{fmt(r['D_real'], 2)} | {fmt(r['D_shuffled_mean'], 2)} | {fmt(r['disentangle_real'])} | {fmt(r['disentangle_shuffled_mean'])} | {fmt(r['p_disentangle'])} |"
            )
        lines.append("")

    compute = [r for r in compare if r["split"] == "train"]
    if compute:
        lines += [
            "## Search cost",
            "",
            "Forward passes are GPT-2 runs on one prompt with one patched coalition (search only; evaluation excluded).",
            "",
            "| Task | Layer | I | J | Mediators | Method | Forward passes | Unique coalitions | Seconds |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in sorted(compute, key=sort_key):
            lines.append(
                f"| {r['task']} | {r['layer']} | {r['I']} | {r['J']} | {r['basis']} | {METHOD_LABELS.get(r['method'], r['method'])} | "
                f"{r['forward_passes']:,} | {r['unique_coalitions']:,} | {fmt(r['seconds'], 1)} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    payloads = load(args.input_dir)
    compare, shuffle = compare_rows(payloads), shuffle_rows(payloads)
    write_csv(args.input_dir / "compare.csv", compare)
    write_csv(args.input_dir / "shuffle.csv", shuffle)
    text = markdown(compare, shuffle)
    (args.input_dir / "summary.md").write_text(text + "\n")
    print(text)
    print(f"\nWrote {args.input_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
