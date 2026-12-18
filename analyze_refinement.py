"""Verify the calibration decisions and recompute paired round-two results on CPU."""
import csv
from collections import Counter

import numpy as np
import torch

from analyze import statistics, summarize
from refine import OUT, SEEDS, VARIANTS, challenger, select_routes
from train import RESULTS, load, write_json


def verify_calibration(questions):
    rows, metrics = summarize("cal", questions, [*VARIANTS, "closed", "two"], OUT)
    saved = load(OUT / "lsr_selection.json")
    for name in VARIANTS:
        assert saved["candidates"][name] == {
            "correct": sum(r["em"] for r in rows[name]),
            "F1": 100 * sum(r["f1"] for r in rows[name]) / len(questions),
            "hits": sum(r["hit"] for r in rows[name]),
        }
    assert saved["selected"] == max(
        (m for m in metrics if m["method"] in VARIANTS and m["method"] != "lsr"),
        key=lambda m: (m["correct"], m["F1"]))["method"]
    prob = torch.tensor(load(OUT / "cal_prob.json"))
    assert prob.shape == (len(questions), 3)
    torch.testing.assert_close(prob.sum(-1), torch.ones(len(questions)))
    actual = select_routes(prob, [rows[k] for k in ("closed", "lsr", "two")])
    assert actual == load(OUT / "router_selection.json")
    return metrics


def aggregate(rows, tags):
    result = [{} for _ in rows[tags[0]]]
    scores = {}
    for key in ("em", "f1"):
        values = np.array([[r[key] for r in rows[tag]] for tag in tags])
        per_seed = values.mean(1) * 100
        scores[key] = {"per_seed": per_seed.tolist(), "mean": per_seed.mean(),
                       "sd": per_seed.std(ddof=1)}
        for record, mean in zip(result, values.mean(0), strict=True):
            record[key] = mean
    return result, scores


def analyze():
    splits = load(OUT / "splits.json")
    ids = [q["id"] for g in [*load(RESULTS / "splits.json").values(), *splits.values()] for q in g]
    assert len(set(ids)) == len(ids) == 8704
    cal = verify_calibration(splits["cal"])
    variant = challenger()
    groups = {m: [m, *(f"{m}_{s}" for s in SEEDS[1:])] for m in ["lsr", variant]}
    methods = ["frozen", "rag", "ensemble", *groups["lsr"], *groups[variant], "adaptive", "gated"]
    rows, metrics = summarize("confirm", splits["confirm"], methods, OUT)
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cal + metrics)
    seeds = {}
    for name, tags in groups.items():
        rows[name + "_mean"], seeds[name] = aggregate(rows, tags)
    write_json(OUT / "seeds.json", {"seeds": SEEDS, "scores": seeds})
    pairs = [("rag", "frozen"), ("gated", "adaptive"), ("gated", "lsr"), ("adaptive", "lsr"),
             (variant + "_mean", "lsr_mean"), (variant + "_mean", "ensemble"),
             ("lsr_mean", "ensemble"), *zip(groups[variant], groups["lsr"], strict=True)]
    write_json(OUT / "paired.json", statistics(rows, pairs))
    counts = {}
    for tag in ("adaptive", "gated"):
        outcome = Counter((r["calls"], r["em"] - base["em"])
                          for r, base in zip(rows[tag], rows["lsr"], strict=True))
        counts[tag] = [{"calls": c, "lost": outcome[c, -1], "tied": outcome[c, 0],
                        "won": outcome[c, 1]} for c in range(3)]
    write_json(OUT / "routes.json", counts)
    for r in metrics:
        print(r["method"], *(f"{k}={r[k]}" for k in ("correct", "EM", "F1", "searches", "ms")))


if __name__ == "__main__":
    analyze()
