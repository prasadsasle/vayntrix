"""Build data/answer_cache.json from a finished evaluation run (results/eval_results.csv).

The web page answers these exact questions INSTANTLY from the saved real run - no AI call, no tokens, no rate limit - and says so
("saved from evaluation run <date>"). Empty answers ('No claim survived ...') are never cached.
   python scripts/build_cache.py [path/to/eval_results.csv]
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "eval_results.csv"
df = pd.read_csv(src)
stamp = time.strftime("%Y-%m-%d", time.localtime(src.stat().st_mtime))
rows = []
for r in df.itertuples():
    ta, sa = getattr(r, "team_answer", None), getattr(r, "single_answer", None)
    if not isinstance(ta, str) or ta.startswith("No claim survived") or not isinstance(sa, str):
        continue
    rows.append({"dataset": r.dataset, "question": r.question, "prompt_id": r.id, "saved_from": f"evaluation run {stamp}",
                 "gate_mode": r.gate_mode, "team_answer": ta, "single_answer": sa,
                 "team": {"traceable": float(r.team_traceable), "numbers": int(r.team_numbers), "ungrounded": int(r.team_ungrounded),
                          "tokens": int(r.team_tokens), "seconds": float(r.team_seconds), "claims": int(r.n_claims),
                          "errors_caught": int(r.errors_caught)},
                 "single": {"traceable": float(r.single_traceable), "numbers": int(r.single_numbers), "ungrounded": int(r.single_ungrounded),
                            "tokens": int(r.single_tokens), "seconds": float(r.single_seconds)}})
out = ROOT / "data" / "answer_cache.json"
out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
print(f"cached {len(rows)} of {len(df)} prompts -> {out}")
