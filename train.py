"""One pass over the same training questions for each reader/retriever objective."""
import argparse
import json
import random
import sys
import time

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, BertTokenizer, DPRQuestionEncoder, T5ForConditionalGeneration

from prepare import DATA, RESULTS, ROOT, SEED, write_json

CKPT = ROOT / "checkpoints"
K, BATCH, SOURCE, TARGET = 5, 8, 224, 16
LR, BETA = 1e-5, 0.1


def load(path):
    return json.loads(path.read_bytes())


def setup(seed=SEED):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    random.seed(seed)
    CKPT.mkdir(exist_ok=True)


def minibatches(rows, size=BATCH):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def marginal_nll(scores, log_prob):
    return -torch.logsumexp(scores.log_softmax(-1) + log_prob, dim=-1).mean()


def lsr_loss(scores, log_prob, beta=BETA, lengths=None, prior=None):
    log_p = scores.log_softmax(-1)
    evidence = log_prob.detach()
    if lengths is not None:
        evidence = evidence / lengths
    logits = evidence.exp() / beta
    if prior is not None:
        logits = logits + prior.detach()
    log_teacher = logits.log_softmax(-1)
    return (log_p.exp() * (log_p - log_teacher)).sum(-1).mean()


class System:
    def __init__(self):
        self.docs = load(DATA / "passages.json")
        self.matrix = torch.load(DATA / "index.pt", map_location="cuda", weights_only=True)
        self.qt = BertTokenizer.from_pretrained(DATA / "query")
        self.tok = AutoTokenizer.from_pretrained(DATA / "t5")

    def init_models(self, reader="t5", query="query"):
        self.lm = T5ForConditionalGeneration.from_pretrained(
            DATA / "t5" if reader == "t5" else CKPT / reader).cuda().eval()
        check_flant5(self.lm)
        self.q = DPRQuestionEncoder.from_pretrained(
            DATA / "query" if query == "query" else CKPT / query).cuda().eval()

    def embedding(self, questions, encoder=None):
        tokens = self.qt(questions, padding=True, truncation=True, max_length=64,
                         return_tensors="pt").to("cuda")
        with torch.autocast("cuda", torch.bfloat16):
            return (self.q if encoder is None else encoder)(**tokens).pooler_output.float()

    def search(self, embedding):
        # Exact inner-product search. Only top-k scores participate in backpropagation.
        scores, ids = (embedding @ self.matrix.T).topk(K)
        return scores, ids.tolist()

    def inputs(self, questions, ids):
        texts = []
        for q, group in zip(questions, ids, strict=True):
            prompt = "Answer the question briefly. Question: " + q.rstrip("?") + "?"
            if not group:
                texts.append(prompt)
            for i in group:
                d = self.docs[i]
                texts.append(f"{prompt} Context: {d['title']}. {d['text']}")
        return self.tok(texts, padding=True, truncation=True, max_length=SOURCE,
                        return_tensors="pt").to("cuda")

    def objective(self, rows, method, beta=BETA, geometric=False, anchor=None):
        questions = [r["question"] for r in rows]
        if method == "closed":
            ids, scores = [[] for _ in rows], torch.zeros(len(rows), 1, device="cuda")
        else:
            scores, ids = self.search(self.embedding(questions))
        inputs = self.inputs(questions, ids)
        targets = self.tok([r["answers"][0] for r in rows], padding=True, truncation=True,
                           max_length=TARGET, return_tensors="pt").input_ids.to("cuda")
        targets = targets.repeat_interleave(scores.shape[1], dim=0)
        decoder_ids = F.pad(targets[:, :-1], (1, 0), value=0)
        with torch.autocast("cuda", torch.bfloat16):
            out = self.lm(**inputs, decoder_input_ids=decoder_ids, use_cache=False)
        token_nll = F.cross_entropy(out.logits.float().transpose(1, 2), targets,
                                    ignore_index=0, reduction="none")
        log_prob = -token_nll.sum(-1).reshape_as(scores)
        if method != "lsr":
            return marginal_nll(scores, log_prob)
        lengths = targets.ne(0).sum(-1).reshape_as(scores) if geometric else None
        prior = None
        if anchor is not None:
            query = self.embedding(questions, anchor)
            # Score exactly the student's candidates under the original retriever.
            prior = (self.matrix[torch.tensor(ids, device="cuda")] * query[:, None, :]).sum(-1)
        return lsr_loss(scores, log_prob, beta, lengths, prior)


def check_flant5(model):
    assert model.shared.weight is model.encoder.embed_tokens.weight
    assert model.shared.weight is model.decoder.embed_tokens.weight
    assert model.shared.weight is not model.lm_head.weight
    assert not model.config.scale_decoder_outputs


def train(system, rows, method, *, seed=SEED, beta=BETA, geometric=False, anchored=False,
          output=RESULTS, tag=None):
    setup(seed)
    tag = tag or method
    system.init_models("rag_lm" if method == "lsr" else "t5")
    anchor = None
    if anchored:
        anchor = DPRQuestionEncoder.from_pretrained(DATA / "query").cuda().eval().requires_grad_(False)
    system.q.requires_grad_(method != "closed").train(method != "closed")
    system.lm.requires_grad_(method != "lsr").train(method != "lsr")
    params = [p for model in (system.q, system.lm) for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, fused=True)
    order = random.sample(rows, len(rows))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    for step, batch in enumerate(minibatches(order), 1):
        opt.zero_grad(set_to_none=True)
        loss = system.objective(batch, method, beta, geometric, anchor)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        if step == 1 or step % 64 == 0:
            print(tag, step, round(losses[-1], 4), round(time.perf_counter() - start, 1), flush=True)
    torch.cuda.synchronize()
    info = {"seconds": time.perf_counter() - start, "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "trainable": sum(p.numel() for p in params), "losses": losses}
    if tag != method:
        info.update(seed=seed, beta=beta, geometric=geometric, anchored=anchored)
    write_json(output / f"train_{tag}.json", info)
    if method != "lsr":
        system.lm.save_pretrained(CKPT / f"{tag}_lm")
    if method != "closed":
        system.q.save_pretrained(CKPT / f"{tag}_query")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="*", default=["closed", "rag", "lsr"])
    args = parser.parse_args()
    setup()
    system = System()
    rows = load(RESULTS / "splits.json")["reader_train"]
    write_json(RESULTS / "run.json", {
        "gpu": torch.cuda.get_device_name(), "python": sys.version.split()[0],
        "torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "seed": SEED, "batch": BATCH, "epochs": 1, "k": K, "source": SOURCE, "target": TARGET,
        "lr": LR, "lsr_beta": BETA, "optimizer": "AdamW", "autocast": "bfloat16",
    })
    for method in args.methods:
        if method not in ("closed", "rag", "lsr"):
            parser.error(f"Unknown method: {method}")
        train(system, rows, method)
