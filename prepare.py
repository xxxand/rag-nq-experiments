"""Pool passages independently of answers, split distinct questions and build a DPR index."""
import json
import random
import re
import time

import torch
from transformers import BertTokenizer, DPRContextEncoder

from download import DATA, ROOT

RESULTS = ROOT / "results"
SEED = 42
SIZES = {"reader_train": 3072, "router_train": 1536, "dev": 256, "test": 1024}


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def split_and_pool(rows):
    # Add one rank at a time over all questions. The final search has no per-question filter.
    passages = {}
    for rank in range(max(len(r["ctxs"]) for r in rows)):
        for row in rows:
            if rank < len(row["ctxs"]):
                doc = row["ctxs"][rank]
                passages[doc["id"]] = {"id": doc["id"], "title": doc["title"], "text": doc["text"]}
        if len(passages) >= 100_000:
            break
    unique = {}
    for i, row in enumerate(rows):
        key = " ".join(re.findall(r"\w+", row["question"].lower()))
        unique.setdefault(key, {"id": i, "question": row["question"], "answers": row["answers"]})
    questions = list(unique.values())
    random.Random(SEED).shuffle(questions)
    assert len(questions) >= sum(SIZES.values())
    splits = {}
    start = 0
    for name, size in SIZES.items():
        splits[name] = questions[start:start + size]
        start += size
    print(f"{len(rows)} rows, {len(questions)} distinct questions, {len(passages)} passages", flush=True)
    write_json(RESULTS / "corpus.json", {
        "source_rows": len(rows), "distinct_questions": len(questions),
        "pool_depth": rank + 1, "documents": len(passages), "seed": SEED, "splits": SIZES,
    })
    write_json(RESULTS / "splits.json", splits)
    docs = list(passages.values())
    write_json(DATA / "passages.json", docs)
    return docs


@torch.no_grad()
def encode(docs):
    tok = BertTokenizer.from_pretrained(DATA / "ctx")
    encoder = DPRContextEncoder.from_pretrained(DATA / "ctx").cuda().eval()
    print(tok.tokenize("Which team won the World Cup?"), flush=True)
    start = time.perf_counter()
    vectors = []
    for i in range(0, len(docs), 128):
        batch = docs[i:i + 128]
        inputs = tok([x["title"] for x in batch], [x["text"] for x in batch],
                     padding=True, truncation=True, max_length=192, return_tensors="pt",
                     return_token_type_ids=False).to("cuda")
        with torch.autocast("cuda", torch.bfloat16):
            vectors.append(encoder(**inputs).pooler_output.float().cpu())
        if i % 12800 == 0:
            print(i, round(time.perf_counter() - start, 1), flush=True)
    matrix = torch.cat(vectors)
    assert matrix.isfinite().all() and matrix.shape == (len(docs), 768)
    torch.save(matrix, DATA / "index.pt")
    write_json(RESULTS / "index.json", {"seconds": time.perf_counter() - start,
               "peak_MiB": torch.cuda.max_memory_allocated() / 2**20, "shape": list(matrix.shape)})


if __name__ == "__main__":
    torch.set_num_threads(4)
    RESULTS.mkdir(exist_ok=True)
    encode(split_and_pool(json.loads((DATA / "dev.json").read_bytes())))
