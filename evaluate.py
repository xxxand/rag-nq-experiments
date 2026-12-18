"""Fit a three-way question-only router, then time each complete QA system."""
import time
from collections import Counter

import torch
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration

from bm25 import BM25
from inference import evaluate, predict, second_pass
from train import CKPT, RESULTS, System, check_flant5, load, minibatches, setup, write_json

EVAL_BATCH = 16


def route_label(scores):
    # For questions without any useful answer use the single-hop NQ prior.
    return scores.index(max(scores)) if max(scores) > 0 else 1


def make_labels(system, rows):
    features, labels = [], []
    for batch in minibatches(rows, EVAL_BATCH):
        questions = [r["question"] for r in batch]
        embedding = system.embedding(questions)
        features.append(embedding)
        closed = predict(system, questions, "closed")
        single = predict(system, questions, "lsr", embedding)
        multi = second_pass(system, questions, single)
        branches = [evaluate(system, batch, branch) for branch in (closed, single, multi)]
        for items in zip(*branches, strict=True):
            scores = [r["f1"] for r in items]
            labels.append({"id": items[0]["id"], "f1": scores, "label": route_label(scores)})
    return torch.cat(features), labels


def fit_classifier(x, y, exponent=0.75):
    center, std = x.mean(0), x.std(0).clamp_min(1e-5)
    features = (x - center) / std
    classifier = torch.nn.Linear(x.shape[1], 3).cuda()
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.003)
    weights = y.bincount(minlength=3).clamp_min(1).float().pow(-exponent)
    losses = []
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(classifier(features), y, weight=weights)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return (center, std, classifier.eval()), losses


def train_router(system, rows):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        x, labels = make_labels(system, rows)
    write_json(RESULTS / "router_labels.json", labels)
    y = torch.tensor([r["label"] for r in labels], device="cuda")
    torch.cuda.synchronize()
    label_seconds = time.perf_counter() - start
    print("route labels", y.bincount().tolist(), "seconds", label_seconds, flush=True)
    (center, std, classifier), losses = fit_classifier(x, y)
    write_json(RESULTS / "train_router.json", {
        "label_seconds": label_seconds, "seconds": time.perf_counter() - start,
        "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "trainable": sum(p.numel() for p in classifier.parameters()), "losses": losses,
    })
    torch.save((center, std, classifier.state_dict()), CKPT / "router.pt")
    return center, std, classifier.eval()


def gated_routes(prob, closed_threshold, two_threshold):
    """Use one retrieval whenever a rare route lacks confidence."""
    confidence, choice = prob.max(-1)
    accepted = ((choice == 0) & (confidence > closed_threshold)) | (
        (choice == 2) & (confidence > two_threshold))
    return torch.where(accepted, choice, 1)


@torch.inference_mode()
def adaptive(system, questions, router, thresholds=None):
    center, std, classifier = router
    embedding = system.embedding(questions)
    logits = classifier((embedding - center) / std)
    if thresholds is None:
        routes = logits.argmax(-1).tolist()
    else:
        routes = gated_routes(logits.softmax(-1), *thresholds).tolist()
    result = [None] * len(questions)
    for route in (0, 1, 2):
        idx = [i for i, r in enumerate(routes) if r == route]
        if not idx:
            continue
        subset = [questions[i] for i in idx]
        outputs = predict(system, subset, "closed" if route == 0 else "lsr", embedding[idx])
        if route == 2:
            outputs = second_pass(system, subset, outputs)
        for i, pred in zip(idx, outputs, strict=True):
            result[i] = pred
    return result


def measure(system, rows, method, router=None, thresholds=None):
    records, seconds = [], []
    torch.cuda.reset_peak_memory_stats()
    for batch in minibatches(rows, EVAL_BATCH):
        questions = [r["question"] for r in batch]
        torch.cuda.synchronize()
        start = time.perf_counter()
        if method == "adaptive":
            outputs = adaptive(system, questions, router, thresholds)
        elif method == "two":
            outputs = second_pass(system, questions, predict(system, questions, "lsr"))
        else:
            outputs = predict(system, questions, method)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
        records.extend(evaluate(system, batch, outputs))
    print(method, len(rows), sum(r["em"] for r in records), Counter(r["calls"] for r in records),
          round(sum(seconds), 2), flush=True)
    return {"batch_seconds": seconds, "records": records}


if __name__ == "__main__":
    setup()
    splits = load(RESULTS / "splits.json")
    system = System()
    system.init_models("rag_lm", "lsr_query")
    system.closed = T5ForConditionalGeneration.from_pretrained(CKPT / "closed_lm").cuda().eval()
    check_flant5(system.closed)
    router = train_router(system, splits["router_train"])
    # Dev always precedes test and warms up each set of model weights.
    for query, methods in [
        ("lsr_query", ["closed", "lsr", "two", "adaptive"]),
        ("query", ["frozen", "ensemble", "bm25"]),
        ("rag_query", ["rag"]),
    ]:
        if query != "lsr_query":
            system.init_models("rag_lm", query)
        if "bm25" in methods:
            system.bm25 = BM25(system.docs)
        for split in ("dev", "test"):
            for method in methods:
                result = measure(system, splits[split], method, router)
                write_json(RESULTS / f"{split}_{method}.json", result)
