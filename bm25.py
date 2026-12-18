"""Sparse BM25 with Lucene-style IDF on the exact same titles and passages as DPR."""
import re
from collections import Counter, defaultdict

import numpy as np
import torch

from train import K


def terms(text):
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.size = len(docs)
        lengths = np.empty(self.size)
        postings = defaultdict(list)
        for i, doc in enumerate(docs):
            words = terms(doc["title"] + " " + doc["text"])
            lengths[i] = len(words)
            for term, count in Counter(words).items():
                postings[term].append((i, count))
        norm = k1 * (1 - b + b * lengths / lengths.mean())
        self.index = {}
        for term, pairs in postings.items():
            ids, tf = np.asarray(pairs, dtype=np.int32).T
            idf = np.log((self.size + 1) / (len(ids) + 0.5))
            self.index[term] = (ids, idf * tf * (k1 + 1) / (tf + norm[ids]))

    def search(self, questions):
        scores = np.zeros((len(questions), self.size), dtype=np.float32)
        for row, q in zip(scores, questions, strict=True):
            for term in terms(q):
                if term in self.index:
                    ids, values = self.index[term]
                    row[ids] += values
        values, ids = torch.from_numpy(scores).topk(K)
        return values.cuda(), ids.tolist()
