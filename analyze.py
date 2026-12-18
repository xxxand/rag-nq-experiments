"""Recompute all QA scores and paired statistics from saved predictions, without a GPU."""
import csv

import numpy as np

from evaluate import EVAL_BATCH, route_label
from inference import quality
from train import RESULTS, SEED, load, write_json

METHODS = ["closed", "bm25", "frozen", "rag", "ensemble", "lsr", "two", "adaptive"]
PAIRS = [("rag", "closed"), ("rag", "frozen"), ("frozen", "bm25"), ("lsr", "ensemble"),
         ("lsr", "rag"), ("two", "lsr"), ("adaptive", "lsr"), ("adaptive", "two")]


def summarize(split, questions, methods=METHODS, directory=RESULTS):
    rows, output = {}, []
    size = len(questions)
    for method in methods:
        run = load(directory / f"{split}_{method}.json")
        records = rows[method] = run["records"]
        assert len(run["batch_seconds"]) * EVAL_BATCH == size
        for q, r in zip(questions, records, strict=True):
            assert q["id"] == r["id"]
            assert quality(r["prediction"], q["answers"]) == (r["em"], r["f1"])
            assert len(r["ids"]) == (5 if r["calls"] else 0)
            assert r["calls"] in (0, 1, 2)
        em = np.array([r["em"] for r in records])
        f1 = np.array([r["f1"] for r in records])
        hits = np.array([r["hit"] for r in records])
        calls = np.array([r["calls"] for r in records])
        stats = dict(split=split, method=method, n=size, correct=int(em.sum()),
                     EM=100 * em.mean(), F1=100 * f1.mean(),
                     Hit5=100 * hits.mean() if method != "closed" else None,
                     searches=calls.mean(), lm_inputs=np.maximum(1, 5 * calls).mean(),
                     ms=1000 * sum(run["batch_seconds"]) / size,
                     hit_correct=int(em[hits].sum()), hit_wrong=int((1 - em[hits]).sum()),
                     miss_correct=int(em[~hits].sum()), miss_wrong=int((1 - em[~hits]).sum()))
        output.append({k: round(float(v), 5) if isinstance(v, float) else v for k, v in stats.items()})
    return rows, output


def statistics(rows, comparisons=PAIRS):
    n = len(rows["rag"])
    indices = np.random.default_rng(SEED).integers(n, size=(10000, n), dtype=np.int32)
    pairs = {}
    for a, b in comparisons:
        diff = {}
        for metric in ["em", "f1"]:
            delta = np.array([x[metric] - y[metric] for x, y in zip(rows[a], rows[b], strict=True)])
            boots = delta[indices].mean(1) * 100
            diff[metric] = {"delta": delta.mean() * 100, "CI95": np.percentile(boots, [2.5, 97.5]).tolist(),
                            "wins": int((delta > 0).sum()), "losses": int((delta < 0).sum())}
        pairs[f"{a}-{b}"] = diff
    return pairs


def routing(rows):
    matrix = np.zeros((3, 3), dtype=int)
    outcomes = np.zeros((3, 3), dtype=int)
    oracle, upper, disagreement = [], [], 0
    for closed, one, two, adaptive in zip(*(rows[m] for m in ("closed", "lsr", "two", "adaptive")), strict=True):
        branches = [closed, one, two]
        route = adaptive["calls"]
        best = route_label([r["f1"] for r in branches])
        matrix[best, route] += 1
        outcomes[route, adaptive["em"] - one["em"] + 1] += 1
        disagreement += int(branches[route]["prediction"] != adaptive["prediction"])
        oracle.append(max(r["em"] for r in branches))
        upper.append(max(r["f1"] for r in branches))
    return {"rows_best_cols_chosen": matrix.tolist(), "counts": matrix.sum(0).tolist(),
            "versus_lsr_losses_ties_wins_by_route": outcomes.tolist(),
            "same_top1_two_passes": sum(r["ids"][0] == r["first_ids"][0] for r in rows["two"]),
            "upper_EM": np.mean(oracle) * 100, "upper_F1": np.mean(upper) * 100,
            "different_predictions_from_batching": disagreement}


if __name__ == "__main__":
    splits = load(RESULTS / "splits.json")
    _, dev = summarize("dev", splits["dev"])
    test_rows, test = summarize("test", splits["test"])
    with (RESULTS / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(test[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(dev + test)
    write_json(RESULTS / "paired.json", statistics(test_rows))
    write_json(RESULTS / "routing.json", routing(test_rows))
    for info in test:
        print(info["method"], *(f"{k}={info[k]}" for k in ("EM", "F1", "Hit5", "searches", "ms")))
