"""The VAYNTRIX decision maker: which way should this question be handled?

Decision 1 (before any model is called): team or single agent?
    - the trained gate (app/gate_model.py, notebook 01) gives P(team | question)
    - a safety rule overrides it: a question naming 3 or more distinct analyses always goes to the team
    - if no trained model file exists, a transparent word-count heuristic is used instead
Decision 2 (while running): if a model is out of quota (HTTP 429 after retries), fail over to the other model (see llm.py).
Every decision is returned with its reason, so the web page and the trace can show WHY.
"""
from . import agents, config, gate_model


def decide(question: str) -> dict | None:
    """Returns None when no trained model is available (the caller then asks the LLM gate)."""
    g = gate_model.load()
    if g is None:
        return None
    p = g.p_team(question)
    aspects = agents.count_aspects(question)
    mode = "team" if p >= 0.5 else "single"
    reason = f"trained gate: P(team)={p:.2f} (threshold 0.50)"
    source = "trained model"
    if mode == "single" and aspects >= 3:
        mode, source = "team", "trained model + rule override"
        reason += f"; overridden to team: the question names {aspects} distinct analyses"
    return {"mode": mode, "p_team": round(p, 4), "reason": reason, "source": source, "aspects": aspects}


def explain(question: str) -> dict:
    """Used by the web page: the routing decision without running anything."""
    d = decide(question)
    if d is None:
        h = agents.heuristic_gate(question)
        return {"mode": h["mode"], "p_team": None, "reason": h["reason"], "source": "heuristic (no trained model file)"}
    return d
