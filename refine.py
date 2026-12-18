"""Second-round NQ experiments. Fit and select on calibration data before confirmation."""
import argparse
import random
from itertools import product

import torch
from transformers import T5ForConditionalGeneration

from evaluate import EVAL_BATCH, adaptive, gated_routes, measure
from inference import predict
from train import CKPT, DATA, RESULTS, SEED, System, load, minibatches, setup, train, write_json

OUT = RESULTS / "round2"
VARIANTS = {
    "lsr": {},
    "cold": {"beta": 0.03},
    "warm": {"beta": 0.3},
    "geo": {"geometric": True},
    "prior": {"geometric": True, "anchored": True},
}
THRESHOLDS = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1]
BUDGET = 0.95
SEEDS = (42, 43, 44)


def remaining(splits):
    rows = load(DATA / "dev.json")
    ids = list(range(len(rows)))
    random.Random(SEED).shuffle(ids)
    used = [q["id"] for group in splits.values() for q in group]
    assert used == ids[:len(used)]
    unused = [{"id": i, "question": rows[i]["question"], "answers": rows[i]["answers"]}
              for i in ids[len(used):]]
    assert len(unused) == 2869
    return {"cal": unused[:768], "confirm": unused[768:2816]}


def run(system, rows, split, tag, method, router=None, thresholds=None):
    result = measure(system, rows, method, router, thresholds)
    write_json(OUT / f"{split}_{tag}.json", result)
    return result["records"]


def calibrate_lsr(system, splits):
    extra = remaining(splits)
    write_json(OUT / "splits.json", extra)
    cal = extra["cal"]
    scores = {}
    for name, options in VARIANTS.items():
        if name != "lsr":
            train(system, splits["reader_train"], "lsr", output=OUT, tag=name, **options)
        system.init_models("rag_lm", f"{name}_query")
        rows = run(system, cal, "cal", name, "lsr")
        scores[name] = {"correct": sum(r["em"] for r in rows),
                        "F1": 100 * sum(r["f1"] for r in rows) / len(rows),
                        "hits": sum(r["hit"] for r in rows)}
    best = max(scores, key=lambda name: (scores[name]["correct"], scores[name]["F1"]))
    write_json(OUT / "lsr_selection.json", {"candidates": scores, "selected": best})
    print("LSR calibration:", scores, best)


def load_router(system):
    system.init_models("rag_lm", "lsr_query")
    system.closed = T5ForConditionalGeneration.from_pretrained(CKPT / "closed_lm").cuda().eval()
    center, std, state = torch.load(CKPT / "router.pt", weights_only=True, map_location="cuda")
    classifier = torch.nn.Linear(len(center), 3).cuda()
    classifier.load_state_dict(state)
    return center, std, classifier.eval()


@torch.inference_mode()
def route_probs(system, router, rows):
    center, std, classifier = router
    batches = []
    for batch in minibatches(rows, EVAL_BATCH):
        x = system.embedding([r["question"] for r in batch])
        batches.append(classifier((x - center) / std).softmax(-1))
    return torch.cat(batches).cpu()


def select_routes(prob, branches):
    grid = []
    for thresholds in product(THRESHOLDS, repeat=2):
        routes = gated_routes(prob, *thresholds).tolist()
        answers = [branches[r][i] for i, r in enumerate(routes)]
        grid.append({"thresholds": list(thresholds), "searches": sum(routes) / len(routes),
                     "correct": sum(a["em"] for a in answers),
                     "F1": 100 * sum(a["f1"] for a in answers) / len(answers),
                     "counts": [routes.count(r) for r in range(3)]})
    eligible = [row for row in grid if row["searches"] <= BUDGET]
    best = max(eligible, key=lambda r: (r["correct"], r["F1"], -r["searches"]))
    return {"budget": BUDGET, "selected": best, "grid": grid}


def calibrate_router(system):
    cal = load(OUT / "splits.json")["cal"]
    router = load_router(system)
    prob = route_probs(system, router, cal)
    write_json(OUT / "cal_prob.json", prob.tolist())
    closed = run(system, cal, "cal", "closed", "closed")
    single = load(OUT / "cal_lsr.json")["records"]
    assert [r["id"] for r in single] == [r["id"] for r in cal]
    two = run(system, cal, "cal", "two", "two")
    selection = select_routes(prob, [closed, single, two])
    write_json(OUT / "router_selection.json", selection)
    print("Router calibration:", selection["selected"])


def challenger():
    scores = load(OUT / "lsr_selection.json")["candidates"]
    return max((m for m in scores if m != "lsr"),
               key=lambda m: (scores[m]["correct"], scores[m]["F1"]))


def repeat_lsr(system):
    training = load(RESULTS / "splits.json")["reader_train"]
    for seed in SEEDS[1:]:
        for name in ("lsr", challenger()):
            train(system, training, "lsr", output=OUT, tag=f"{name}_{seed}",
                  seed=seed, **VARIANTS[name])


def confirm(system):
    thresholds = load(OUT / "router_selection.json")["selected"]["thresholds"]
    name = challenger()
    extra = load(OUT / "splits.json")
    warmup = [q["question"] for q in extra["cal"][:EVAL_BATCH]]
    rows = extra["confirm"]
    router = load_router(system)
    for tag, gate in (("adaptive", None), ("gated", thresholds)):
        adaptive(system, warmup, router, gate)
        run(system, rows, "confirm", tag, "adaptive", router, gate)
    for seed in SEEDS:
        for method in ("lsr", name):
            tag = method if seed == SEED else f"{method}_{seed}"
            system.init_models("rag_lm", f"{tag}_query")
            predict(system, warmup, "lsr")
            run(system, rows, "confirm", tag, "lsr")
    for method, query in (("ensemble", "query"), ("frozen", "query"), ("rag", "rag_query")):
        system.init_models("rag_lm", query)
        predict(system, warmup, method)
        run(system, rows, "confirm", method, method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["lsr", "router", "repeat", "confirm"])
    args = parser.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    if args.stage == "lsr":
        calibrate_lsr(System(), load(RESULTS / "splits.json"))
    elif args.stage == "router":
        calibrate_router(System())
    elif args.stage == "repeat":
        repeat_lsr(System())
    else:
        confirm(System())
