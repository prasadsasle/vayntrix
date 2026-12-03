"""Trained 'team-or-not' gate: TF-IDF + logistic regression, exported to plain JSON.

Why JSON and not a pickle: the live server then needs only numpy to use the model (no scikit-learn, small memory).
Math:  x = [ l2norm(tfidf(question)) , 4 hand-made features ]      tfidf weight of term t = idf_t   (binary term frequency)
       idf_t = ln((1+N)/(1+df_t)) + 1                              (the smoothed idf scikit-learn also uses)
       P(team | question) = sigmoid(w . x + b)
The same featurize() function is used for training (notebook 01) and for serving, so they can never drift apart.
"""
import json
import math
import re
from pathlib import Path

import numpy as np

from . import config

MODEL_PATH = Path(config.ROOT) / "models" / "gate.json"
_TOK = re.compile(r"[a-z]+")
KEYWORDS = ["compar", "trend", "forecast", "why", "overspend", "anomal", "outlier", "risk", "duplicate", "profit", "margin",
            "discount", "segment", "region", "correlat", "effect", "impact", "review", "audit", "recommend", "saving", "gap",
            "equity", "growth", "predict"]
N_EXTRA = 4


def tokens(text: str) -> list[str]:
    w = _TOK.findall(text.lower())
    return w + [a + "_" + b for a, b in zip(w, w[1:])]


def extra_features(text: str) -> list[float]:
    q = text.lower()
    aspects = sum(1 for k in KEYWORDS if k in q)
    words = len(q.split())
    joins = q.count(" and ") + q.count(",")
    advice = 1.0 if any(k in q for k in ("recommend", "justify", "explain", "why")) else 0.0
    return [min(aspects, 6) / 3, min(words, 40) / 20, min(joins, 5) / 2.5, advice]


def featurize(text: str, vocab: dict, idf: np.ndarray) -> np.ndarray:
    x = np.zeros(len(vocab) + N_EXTRA)
    for t in set(tokens(text)):
        i = vocab.get(t)
        if i is not None:
            x[i] = idf[i]
    n = np.linalg.norm(x[:len(vocab)])
    if n > 0:
        x[:len(vocab)] /= n
    x[len(vocab):] = extra_features(text)
    return x


def compute_idf(docs: list[str], vocab: dict) -> np.ndarray:
    df = np.zeros(len(vocab))
    for d in docs:
        for t in set(tokens(d)):
            if t in vocab:
                df[vocab[t]] += 1
    return np.log((1 + len(docs)) / (1 + df)) + 1


def build_vocab(docs: list[str], min_df: int = 2) -> dict:
    cnt: dict[str, int] = {}
    for d in docs:
        for t in set(tokens(d)):
            cnt[t] = cnt.get(t, 0) + 1
    keep = sorted(t for t, c in cnt.items() if c >= min_df)
    return {t: i for i, t in enumerate(keep)}


class Gate:
    def __init__(self, blob: dict):
        self.vocab = {t: i for i, t in enumerate(blob["vocab"])}
        self.idf = np.array(blob["idf"])
        self.w = np.array(blob["coef"])
        self.b = float(blob["intercept"])
        self.meta = blob.get("meta", {})

    def p_team(self, question: str) -> float:
        z = float(featurize(question, self.vocab, self.idf) @ self.w + self.b)
        return 1.0 / (1.0 + math.exp(-z))


_cached: Gate | None = None


def load() -> Gate | None:
    global _cached
    if _cached is None and MODEL_PATH.exists():
        _cached = Gate(json.loads(MODEL_PATH.read_text()))
    return _cached
