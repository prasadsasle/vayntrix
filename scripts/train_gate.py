"""Train + evaluate the team-or-not gate.  python scripts/train_gate.py   (the notebook 01 runs the same steps with plots)"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

import gate_data  # noqa: E402
from app import gate_model as gm  # noqa: E402

C = 2.0


def fit(questions, labels):
    vocab = gm.build_vocab(questions)
    idf = gm.compute_idf(questions, vocab)
    X = np.array([gm.featurize(q, vocab, idf) for q in questions])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(X, labels)
    return vocab, idf, clf


def predict(vocab, idf, clf, questions):
    X = np.array([gm.featurize(q, vocab, idf) for q in questions])
    return clf.predict_proba(X)[:, 1]


def cv_scores(rows, n_splits=5):
    q = [r[0] for r in rows]; y = np.array([r[1] for r in rows]); g = [r[2] for r in rows]
    out = []
    for tr, te in GroupKFold(n_splits).split(q, y, g):
        v, i, c = fit([q[k] for k in tr], y[tr])
        p = predict(v, i, c, [q[k] for k in te])
        out.append(((p >= .5) == y[te]).mean())
    return out


def main():
    rows = gate_data.make_dataset()
    q = [r[0] for r in rows]; y = np.array([r[1] for r in rows])
    cv = cv_scores(rows)
    vocab, idf, clf = fit(q, y)
    real_q = [r[1] for r in gate_data.REAL_PROMPTS]
    real_y = np.array([r[2] for r in gate_data.REAL_PROMPTS]); llm = np.array([r[3] for r in gate_data.REAL_PROMPTS])
    p = predict(vocab, idf, clf, real_q); pred = (p >= .5).astype(int)
    meta = {"trained_at": time.strftime("%Y-%m-%d %H:%M"), "n_train": len(rows), "n_team": int(y.sum()), "n_single": int((1 - y).sum()),
            "C": C, "cv_group_accuracy_mean": float(np.mean(cv)), "cv_group_accuracy_folds": [float(a) for a in cv],
            "real20_accuracy_vs_rubric": float((pred == real_y).mean()), "real20_llm_gate_accuracy_vs_rubric": float((llm == real_y).mean()),
            "real20_agreement_with_llm_gate": float((pred == llm).mean())}
    blob = {"vocab": list(vocab), "idf": [float(v) for v in idf], "coef": [float(v) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]), "meta": meta}
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "gate.json").write_text(json.dumps(blob))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
