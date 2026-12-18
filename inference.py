"""Batched greedy decoders for RAG-Sequence (Fast), REPLUG and adaptive inference."""
import re
import string
from collections import Counter

import torch

from train import K, TARGET


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def quality(prediction, answers):
    pred = normalize(prediction)
    tokens = pred.split()
    best = 0.0
    for answer in answers:
        gold = normalize(answer)
        if gold == pred:
            return 1, 1.0
        matches = sum((Counter(tokens) & Counter(gold.split())).values())
        best = max(best, 2 * matches / (len(tokens) + len(gold.split())))
    return 0, best


def contains_answer(doc, answers):
    passage = " " + normalize(doc["title"] + " " + doc["text"]) + " "
    return any(" " + ans + " " in passage for ans in answers if ans)


def fast_choice(candidates, probabilities):
    # Aggregate identical sequences across documents, ignoring missing beam candidates.
    equal = (candidates[:, None, :, :] == candidates[:, :, None, :]).all(-1)
    mass = (equal * probabilities[:, None, :]).sum(-1)
    return candidates[torch.arange(len(candidates), device=candidates.device), mass.argmax(-1)]


@torch.inference_mode()
@torch.autocast("cuda", torch.bfloat16)
def decode(lm, inputs, weights, sequence=False):
    b, k = weights.shape
    enc = lm.encoder(**inputs)
    n = b * k if sequence else b
    current = torch.zeros(n, 1, dtype=torch.long, device="cuda")
    done = torch.zeros(n, dtype=torch.bool, device="cuda")
    logp = torch.zeros(n, device="cuda")
    generated = []
    cache = None
    for _ in range(TARGET):
        out = lm(encoder_outputs=enc, attention_mask=inputs.attention_mask,
                 decoder_input_ids=current if sequence else current.repeat_interleave(k, dim=0),
                 past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        probs = out.logits[:, -1].float().softmax(-1)
        if not sequence:
            probs = (weights[:, :, None] * probs.view(b, k, -1)).sum(1)
        prob, word = probs.max(-1)
        logp += prob.log().masked_fill(done, 0)
        word = word.masked_fill(done, 0)
        generated.append(word)
        current = word[:, None]
        done |= word.eq(lm.config.eos_token_id)
        if done.all():
            break
    tokens = torch.stack(generated, dim=1)
    if sequence:
        tokens = fast_choice(tokens.view(b, k, -1), weights * logp.view(b, k).exp())
    return tokens


@torch.inference_mode()
def predict(system, questions, method, embedding=None):
    if method == "closed":
        ids = [[] for _ in questions]
        weights = torch.ones(len(questions), 1, device="cuda")
    elif method == "bm25":
        scores, ids = system.bm25.search(questions)
        weights = scores.softmax(-1)
    else:
        if embedding is None:
            embedding = system.embedding(questions)
        scores, ids = system.search(embedding)
        weights = scores.softmax(-1)
    encoded = system.inputs(questions, ids)
    model = system.closed if method == "closed" else system.lm
    tokens = decode(model, encoded, weights, sequence=method in ("rag", "frozen", "bm25"))
    answers = system.tok.batch_decode(tokens, skip_special_tokens=True)
    return [{"prediction": p, "ids": group, "calls": int(bool(group))}
            for p, group in zip(answers, ids, strict=True)]


def second_pass(system, questions, first):
    expanded = [q + " " + r["prediction"] for q, r in zip(questions, first, strict=True)]
    outputs = predict(system, questions, "lsr", system.embedding(expanded))
    for ans, prev in zip(outputs, first, strict=True):
        ans.update(calls=2, first_ids=prev["ids"], draft=prev["prediction"])
    return outputs


def evaluate(system, examples, outputs):
    records = []
    for row, result in zip(examples, outputs, strict=True):
        em, f1 = quality(result["prediction"], row["answers"])
        answers = [normalize(a) for a in row["answers"]]
        ids = result["ids"]
        assert len(ids) in (0, K)
        hit = any(contains_answer(system.docs[i], answers) for i in ids)
        records.append({"id": row["id"], **result, "em": em, "f1": f1, "hit": hit})
    return records
