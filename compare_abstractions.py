"""Compare abstractions found on contiguous blocks with those found on random coordinate subsets.

We test whether the results depend on the initial partition into
contiguous coordinate blocks.  ``run_permuted.sh`` reruns Algorithm 1 for the
agreement task (J = 3, the paper's reference draw) with low-level mediators
that are random subsets of the 768 residual-stream coordinates
(``--basis permuted``), next to a contiguous-block rerun with the same code.
For |I| = 32 without a rerun, the paper's partitions (Table 3, read from
heldout_I32.json) are the reference.  The comparison has two parts:

1. Function: leakage L, distinctness D and the Shapley-free Cause / Iso /
   Disentangle scores, with random-partition nulls and unseen templates.
2. Coordinates: both abstractions assign each of the 768 coordinates to an
   abstract mediator, so we can ask whether they group the *same coordinates*:
   the overlap between each attribute's dominant groups, the full 3x3 overlap
   matrix and the adjusted Rand index (ARI).  Significance comes from a null
   that keeps the run's block structure and group sizes but assigns blocks to
   groups at random, so the p-values respect the fact that coordinates move in
   blocks of 24.

Usage (from this folder):
    python compare_abstractions.py                 # every *_permcheck* run in output/additional
    python compare_abstractions.py RUN.json ...    # specific runs
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "additional"
REFERENCE_FILE = OUT / "heldout_I32.json"
NAMES = ("number", "person")
NULL_DRAWS = 10_000

# Leakage reported in Table 3 of the paper, to check that contiguous reruns reproduce it.
PAPER_L = {(0, 16): 0.284, (5, 16): 0.186, (10, 16): 0.395,
           (0, 24): 0.042, (5, 24): 0.088, (10, 24): 0.323,
           (0, 32): 0.093, (5, 32): 0.057, (10, 32): 0.396}

# Paper partitions on the paper's training templates (Table 3, |I| = 32).
# Shapley IEs are reported in heldout_I32.json; the Shapley-free scores are the
# ones of the independent-validation table.
TRAIN_REFERENCE = {
    0: dict(L=0.093, D=1, cause=0.988, iso=0.984, disentangle=0.972, dis_null_median=0.462),
    5: dict(L=0.057, D=1, cause=0.902, iso=0.979, disentangle=0.937, dis_null_median=0.318),
    10: dict(L=0.396, D=1, cause=0.258, iso=0.935, disentangle=0.597, dis_null_median=0.154),
}


# ---------------------------------------------------------------------------
# Coordinates of each low-level mediator
# ---------------------------------------------------------------------------


def block_coordinates(n_blocks: int, d: int, basis: str, basis_seed: int) -> list[np.ndarray]:
    """Coordinates spanned by each low-level mediator, exactly as additional_experiments builds them."""

    width = d // n_blocks
    if basis == "contiguous":
        order = np.arange(d)
    elif basis == "permuted":
        from additional_experiments import build_basis  # same code path as the run

        q = build_basis("permuted", SimpleNamespace(hidden_size=d), basis_seed).numpy()
        assert np.allclose(q.sum(axis=0), 1) and np.allclose(np.abs(q).max(axis=0), 1), "not a permutation basis"
        order = q.argmax(axis=0)  # column c of Q is the unit vector e_{order[c]}
    else:
        raise ValueError(f"coordinate comparison needs contiguous or permuted blocks, not {basis!r}")
    return [order[i * width : (i + 1) * width] for i in range(n_blocks)]


def coordinate_labels(partition, blocks, d: int) -> np.ndarray:
    labels = np.full(d, -1)
    for group, members in enumerate(partition):
        for block in members:
            labels[blocks[block]] = group
    assert (labels >= 0).all(), "partition does not cover every coordinate"
    return labels


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    comb2 = lambda x: x * (x - 1) / 2.0  # noqa: E731
    index = comb2(table).sum()
    rows, cols = comb2(table.sum(axis=1)).sum(), comb2(table.sum(axis=0)).sum()
    expected = rows * cols / comb2(len(a))
    maximum = (rows + cols) / 2.0
    return float((index - expected) / (maximum - expected)) if maximum != expected else 0.0


# ---------------------------------------------------------------------------
# Loading runs
# ---------------------------------------------------------------------------


def dominant_from_ie(ie) -> list[int]:
    return [int(np.argmax(np.abs(row))) for row in ie]


def load_reference() -> dict:
    """Paper (contiguous) partitions with their train and unseen-template statistics."""

    data = json.loads(REFERENCE_FILE.read_text())
    reference = {}
    for result in data["results"]:
        check = result["table3_check"]
        exact = check["exact"]
        layer = int(result["layer"])
        reference[(layer, 32)] = {
            "label": "contiguous (paper)",
            "n_blocks": 32,
            "basis": "contiguous",
            "basis_seed": 0,
            "partition": exact["partition"],
            "dominant": dominant_from_ie(check["reported_ie"]),
            "ie": check["reported_ie"],
            "train": TRAIN_REFERENCE.get(layer, {}),
            "test": {
                "L": exact["leakage_L"],
                "D": exact["distinctness_D"],
                "disentangle": exact["disentangle"],
            },
        }
    return reference


def summarize_split(split: dict) -> dict:
    null = split.get("random_partition_null", {})
    return {
        "L": split["leakage_L"],
        "D": split["distinctness_D"],
        "cause": split.get("cause_mean"),
        "iso": split.get("iso_mean"),
        "disentangle": split.get("disentangle"),
        "L_null_median": null.get("leakage_L", {}).get("median"),
        "L_p": null.get("leakage_L", {}).get("p_value"),
        "dis_null_median": null.get("disentangle", {}).get("median"),
        "dis_p": null.get("disentangle", {}).get("p_value"),
        "TE": split.get("total_effects"),
    }


def load_run(path: Path) -> dict:
    data = json.loads(path.read_text())
    method = data["methods"]["ours_greedy_shapley"]
    train = method["train"]
    return {
        "label": f"{data['basis']} (seed {data['basis_seed']})" if data["basis"] != "contiguous" else "contiguous (rerun)",
        "path": path.name,
        "layer": int(data["layer_boundary"]),
        "n_blocks": int(data["n_low_level_mediators"]),
        "basis": data["basis"],
        "basis_seed": int(data["basis_seed"]),
        "reference_mode": data.get("reference_mode"),
        "partition": method["partition"],
        "dominant": [int(g) for g in train["dominant_groups"]],
        "ie": train["shapley_ie"],
        "train": summarize_split(train),
        "test": summarize_split(method["test"]) if "test" in method else {},
        "seconds": method.get("search_compute", {}).get("seconds"),
    }


# ---------------------------------------------------------------------------
# Coordinate-level similarity with a block-preserving null
# ---------------------------------------------------------------------------


def similarity(a: dict, b: dict, d: int = 768, draws: int = NULL_DRAWS, seed: int = 0) -> dict:
    """How similarly two abstractions group the d coordinates.

    The null keeps run b's low-level blocks and group sizes but assigns its
    blocks to groups uniformly at random (run a fixed).
    """

    blocks_a = block_coordinates(a["n_blocks"], d, a["basis"], a["basis_seed"])
    blocks_b = block_coordinates(b["n_blocks"], d, b["basis"], b["basis_seed"])
    n_blocks = b["n_blocks"]  # the null reshuffles run b's blocks
    labels_a = coordinate_labels(a["partition"], blocks_a, d)
    labels_b = coordinate_labels(b["partition"], blocks_b, d)

    def stats(lab_b):
        out = {"ari": adjusted_rand_index(labels_a, lab_b)}
        for k, name in enumerate(NAMES):
            out[f"overlap_{name}"] = int(np.sum((labels_a == a["dominant"][k]) & (lab_b == b["dominant"][k])))
        return out

    observed = stats(labels_b)
    sizes = [len(g) for g in b["partition"]]
    rng = np.random.default_rng(seed)
    null = {key: np.empty(draws) for key in observed}
    for t in range(draws):
        order = rng.permutation(n_blocks)
        shuffled, start = [], 0
        for size in sizes:
            shuffled.append(order[start : start + size].tolist())
            start += size
        values = stats(coordinate_labels(shuffled, blocks_b, d))
        for key, value in values.items():
            null[key][t] = value

    result = {"matrix": np.zeros((len(a["partition"]), len(b["partition"])), dtype=int)}
    np.add.at(result["matrix"], (labels_a, labels_b), 1)
    for key, value in observed.items():
        result[key] = value
        result[f"{key}_null_mean"] = float(null[key].mean())
        result[f"{key}_p"] = float((1 + np.sum(null[key] >= value)) / (1 + draws))
    for k, name in enumerate(NAMES):
        # Largest and smallest overlap that ANY choice of run b's blocks could give
        # (same number of blocks as b's group): b's blocks mix a's groups, so the
        # overlap cannot move far from chance whatever the model does.
        in_a = labels_a == a["dominant"][k]
        per_block = np.sort([int(in_a[coords].sum()) for coords in blocks_b])
        n_b = len(b["partition"][b["dominant"][k]])
        result[f"range_{name}"] = (int(per_block[:n_b].sum()), int(per_block[-n_b:].sum()))
        size_a = int(np.sum(labels_a == a["dominant"][k]))
        size_b = int(np.sum(labels_b == b["dominant"][k]))
        result[f"size_{name}"] = (size_a, size_b)
        union = size_a + size_b - observed[f"overlap_{name}"]
        result[f"jaccard_{name}"] = observed[f"overlap_{name}"] / union if union else 0.0
    return result


def shared_by_all(group_runs: list[dict], d: int = 768, draws: int = NULL_DRAWS, seed: int = 1) -> list[str]:
    """Coordinates that every run puts in the same attribute's group.

    Null: the first run (contiguous) is fixed; every other run's blocks are
    assigned to groups at random with its group sizes.
    """

    n_blocks = group_runs[0]["n_blocks"]
    blocks = [block_coordinates(n_blocks, d, r["basis"], r["basis_seed"]) for r in group_runs]
    labels = [coordinate_labels(r["partition"], bl, d) for r, bl in zip(group_runs, blocks)]
    rng = np.random.default_rng(seed)
    out = [
        f"**Shared by all {len(group_runs)} runs** ({', '.join(r['label'] for r in group_runs)}):",
        "",
        "|Attribute|Coordinates in every run's group|Chance (95th percentile)|p|Coordinates in at least one run's group|",
        "|---|---|---|---|---|",
    ]
    for k, name in enumerate(NAMES):
        masks = [lab == r["dominant"][k] for lab, r in zip(labels, group_runs)]
        observed = int(np.logical_and.reduce(masks).sum())
        anywhere = int(np.logical_or.reduce(masks).sum())
        null = np.empty(draws)
        for t in range(draws):
            shuffled = [masks[0]]
            for r, bl in zip(group_runs[1:], blocks[1:]):
                picked = rng.choice(n_blocks, size=len(r["partition"][r["dominant"][k]]), replace=False)
                m = np.zeros(d, dtype=bool)
                for b in picked:
                    m[bl[b]] = True
                shuffled.append(m)
            null[t] = np.logical_and.reduce(shuffled).sum()
        p = (1 + np.sum(null >= observed)) / (1 + draws)
        out.append(f"|{name}|{observed}|{null.mean():.0f} ({np.percentile(null, 95):.0f})|{fmt_p(p)}|{anywhere}|")
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def fmt(x, digits=3):
    if x is None:
        return "–"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{x:.{digits}f}"


def fmt_p(p):
    return "–" if p is None else (f"{p:.3f}" if p >= 0.001 else f"{p:.1e}")


def report(runs: list[dict], reference: dict) -> str:
    lines = ["# Contiguous blocks vs. random coordinate subsets (agreement, J = 3)", ""]
    for key in sorted({(r["layer"], r["n_blocks"]) for r in runs}, key=lambda k: (k[1], k[0])):
        layer, n_blocks = key
        group = [r for r in runs if (r["layer"], r["n_blocks"]) == key]
        reruns = [r for r in group if r["basis"] == "contiguous"]
        layer_runs = [r for r in group if r["basis"] != "contiguous"]
        if reruns:
            ref = reruns[0]
        elif key in reference:
            ref = reference[key]
        else:
            lines += [f"## Layer {layer}, |I| = {n_blocks}: no contiguous reference yet", ""]
            continue
        lines += [f"## Layer {layer}, |I| = {n_blocks}", ""]
        if ref["basis"] == "contiguous" and "path" in ref and key in PAPER_L:
            note = "matches" if abs(ref["train"]["L"] - PAPER_L[key]) < 0.005 else "DOES NOT match"
            lines += [f"Contiguous rerun: L = {ref['train']['L']:.3f}; Table 3 reports {PAPER_L[key]:.3f} ({note}).", ""]
        if not layer_runs:
            lines += ["(no random-subset runs yet)", ""]
            continue

        lines += [
            "**Function** (training templates; unseen templates in the last two columns)",
            "",
            "|Basis|Group sizes|Number IEs|Person IEs|L|D|Cause|Iso|Disentangle|L random median (p)|Disentangle random median (p)|L unseen|Disentangle unseen|",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for run in [ref] + layer_runs:
            tr, te = run["train"], run["test"]
            sizes = " / ".join(str(len(g)) for g in run["partition"])
            ies = ["(" + ", ".join(fmt(v) for v in row) + ")" for row in run["ie"]]
            l_null = f"{fmt(tr.get('L_null_median'))} ({fmt_p(tr.get('L_p'))})" if tr.get("L_null_median") is not None else "–"
            d_null = (
                f"{fmt(tr.get('dis_null_median'))} ({fmt_p(tr.get('dis_p'))})"
                if tr.get("dis_p") is not None
                else (f"{fmt(tr.get('dis_null_median'))} (0.005)" if tr.get("dis_null_median") is not None else "–")
            )
            lines.append(
                f"|{run['label']}|{sizes}|{ies[0]}|{ies[1]}|{fmt(tr.get('L'))}|{fmt(tr.get('D'))}|{fmt(tr.get('cause'))}"
                f"|{fmt(tr.get('iso'))}|{fmt(tr.get('disentangle'))}|{l_null}|{d_null}|{fmt(te.get('L'))}|{fmt(te.get('disentangle'))}|"
            )
        lines.append("")

        pairs = [(ref, r) for r in layer_runs]
        pairs += [(a, b) for i, a in enumerate(layer_runs) for b in layer_runs[i + 1 :]]
        lines += [
            "**Coordinates**: how many coordinates do two runs put in the same attribute's group? "
            "(shared = coordinates in both runs' dominant group for that attribute; chance and p from "
            f"{NULL_DRAWS:,} random block-to-group assignments with the same group sizes; possible range = "
            "smallest and largest overlap that any choice of the second run's blocks could give)",
            "",
            "|Compared|Number: shared / group sizes (chance; possible range), p|Person: shared / group sizes (chance; possible range), p|ARI (chance), p|",
            "|---|---|---|---|",
        ]
        details = []
        for a, b in pairs:
            s = similarity(a, b)
            cells = []
            for name in NAMES:
                sa, sb = s[f"size_{name}"]
                lo, hi = s[f"range_{name}"]
                cells.append(
                    f"{s[f'overlap_{name}']} / {sa}, {sb} (chance {s[f'overlap_{name}_null_mean']:.0f}; possible {lo}–{hi}), "
                    f"p = {fmt_p(s[f'overlap_{name}_p'])}"
                )
            lines.append(
                f"|{a['label']} vs {b['label']}|{cells[0]}|{cells[1]}|{s['ari']:.3f} ({s['ari_null_mean']:.3f}), {fmt_p(s['ari_p'])}|"
            )
            details.append((a, b, s))
        lines.append("")
        if len(layer_runs) >= 2:
            lines += shared_by_all([ref] + layer_runs) + [""]
        for a, b, s in details:
            lines.append(f"Overlap matrix, {a['label']} groups (rows) x {b['label']} groups (columns), in coordinates:")
            lines.append("")
            lines.append("|" + "|".join([""] + [f"H{j + 1}" for j in range(s["matrix"].shape[1])]) + "|")
            lines.append("|" + "---|" * (s["matrix"].shape[1] + 1))
            for i, row in enumerate(s["matrix"]):
                role = [NAMES[k] for k in range(len(NAMES)) if a["dominant"][k] == i]
                lines.append(f"|H{i + 1}{' (' + ', '.join(role) + ')' if role else ''}|" + "|".join(str(v) for v in row) + "|")
            roles_b = ", ".join(f"{NAMES[k]}: H{b['dominant'][k] + 1}" for k in range(len(NAMES)))
            lines += ["", f"(dominant groups of {b['label']}: {roles_b})", ""]
    lines += granularity_section(runs, reference)
    return "\n".join(lines)


def granularity_section(runs: list[dict], reference: dict) -> list[str]:
    """Contiguous abstractions at nested granularities (e.g. 16 vs 32 vs 64 blocks).

    Each coarse contiguous block is exactly a union of finer contiguous blocks, so
    a finer abstraction could reproduce a coarser one exactly: here the overlap
    can range from (almost) 0 to the whole group, unlike the random-subset
    comparison.  Uniqueness would show up as overlap near the top of that range.
    """

    contiguous = {}
    for run in runs:
        if run["basis"] == "contiguous":
            contiguous[(run["layer"], run["n_blocks"])] = run
    for key, ref in reference.items():
        contiguous.setdefault(key, ref)
    lines = []
    for layer in sorted({layer for layer, _ in contiguous}):
        sizes = sorted(n for l, n in contiguous if l == layer)
        pairs = [(m, n) for i, m in enumerate(sizes) for n in sizes[i + 1 :] if n % m == 0]
        if not pairs:
            continue
        if not lines:
            lines += [
                "# Nested granularities (contiguous blocks)",
                "",
                "Each coarse block is a union of finer blocks, so the finer abstraction could reproduce the coarser one exactly; "
                "overlap near the top of the possible range would mean the abstraction is the same.",
                "",
            ]
        lines += [
            f"## Layer {layer}",
            "",
            "|Compared|L (coarse, fine)|Number: shared / group sizes (chance; possible range), p|Person: shared / group sizes (chance; possible range), p|",
            "|---|---|---|---|",
        ]
        for m, n in pairs:
            a, b = contiguous[(layer, m)], contiguous[(layer, n)]
            s = similarity(a, b)
            cells = []
            for name in NAMES:
                sa, sb = s[f"size_{name}"]
                lo, hi = s[f"range_{name}"]
                cells.append(
                    f"{s[f'overlap_{name}']} / {sa}, {sb} (chance {s[f'overlap_{name}_null_mean']:.0f}; possible {lo}–{hi}), "
                    f"p = {fmt_p(s[f'overlap_{name}_p'])}"
                )
            l_pair = f"{fmt(a['train'].get('L'))}, {fmt(b['train'].get('L'))}"
            lines.append(f"|{m} vs {n} blocks|{l_pair}|{cells[0]}|{cells[1]}|")
        lines.append("")
    return lines


def main(argv: list[str]) -> None:
    paths = [Path(p) for p in argv] or [
        Path(p) for p in sorted(glob.glob(str(OUT / "agreement_compare_L*_permcheck*.json")))
    ]
    if not paths:
        sys.exit("No runs found; run run_permuted.sh first.")
    runs = [load_run(p) for p in paths if "ours_greedy_shapley" in json.loads(p.read_text()).get("methods", {})]
    for run in runs:
        te = run["train"]["TE"]
        if te and (abs(te[0] - 0.358) > 0.002 or abs(te[1] - 0.202) > 0.002):
            print(f"Warning: {run['path']} has total effects {te}, not the paper's (0.358, 0.202); "
                  "were the paper's references used (--references paper)?")
    text = report(runs, load_reference())
    out = OUT / "permuted_similarity.md"
    out.write_text(text + "\n")
    print(text)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
