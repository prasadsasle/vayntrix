"""Offline stand-in for the LLM. It exists ONLY to test the plumbing (MCP, graph, checker, linter) without an API key.
Its outputs say nothing about real model quality - run with LLM_MODE=live for real results."""
import json
import re


def _facts(user: str) -> dict:
    m = re.search(r"FACTS_JSON:\n(.*?)\nEND_FACTS", user, re.S)
    return json.loads(m.group(1)) if m else {}


def _fmt(v: float) -> str:
    return f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.0f}"


def respond(role: str, system: str, user: str) -> str:
    if role == "gate":
        q = re.search(r"QUESTION: (.*)", user).group(1)
        team = len(q.split()) >= 9
        return json.dumps({"mode": "team" if team else "single", "complexity": 4 if team else 1,
                           "reason": "mock gate: word-count rule"})
    if role == "plan":
        roles = json.loads(re.search(r"ROLES_JSON:\n(.*?)\nEND_ROLES", user, re.S).group(1))
        return json.dumps({"specialists": [{"role": r, "focus": "mock focus"} for r in list(roles)[:3]]})
    if role.startswith("specialist"):
        fv = _facts(user)
        keys = sorted(k for k in fv if k != "n_injection_like_values")
        claims = []
        for k in keys[:2]:
            claims.append({"text": f"{k.replace('_', ' ')} is {_fmt(fv[k])}.", "type": "computed",
                           "metric": k, "formula": k, "value": fv[k]})
        tot = [k for k in keys if k.startswith("total_")]
        if len(tot) >= 2:
            a, b = tot[0], tot[1]
            val = 100 * fv[a] / fv[b] if fv[b] else 0
            claims.append({"text": f"{a.replace('_', ' ')} is {val:.1f}% of {b.replace('_', ' ')}.", "type": "computed",
                           "metric": f"ratio_{a}_{b}", "formula": f"100*{a}/{b}", "value": round(val, 1)})
        if any(w in role for w in ("benchmark", "forecast", "profit", "intervention")):
            k = keys[0]
            claims.append({"text": f"{k.replace('_', ' ')} is {_fmt(fv[k] * 1.15)}.", "type": "computed",
                           "metric": k, "formula": k, "value": fv[k] * 1.15})      # deliberate error -> must be caught
            claims.append({"text": "Typical household guidance suggests keeping discretionary spend low.",
                           "type": "cited", "source_url": "https://example.invalid/guidance",
                           "quote": "discretionary spending should stay below thirty percent of income"})
        claims.append({"text": "Reducing discretionary categories could lower costs next month.", "type": "estimate"})
        return json.dumps({"claims": claims[:5], "proposed_actions": [{"action": "Cancel unused subscriptions", "amount": None},
                                                                      {"action": "Draft a monthly summary", "amount": None}]})
    if role == "review":
        return json.dumps({"contradictions": []})
    if role == "arbiter":
        return json.dumps({"winner": "neither", "reason": "mock arbiter"})
    if role == "synth":
        lines = re.findall(r"^(C\d+) \| (.*?) \| status=", user, re.M)
        sents = [f"{t.rstrip('.')}. [{i}]" for i, t in lines]
        return " ".join(sents) + " Overall the picture looks manageable."   # last sentence has no claim id -> linter must label it
    if role == "single":
        fv = _facts(user)
        keys = sorted(fv)
        parts = [f"{keys[0].replace('_', ' ')} is {_fmt(fv[keys[0]])}."] if keys else []
        parts.append("Spending could rise by roughly 7.3% next month.")        # untraceable number on purpose
        return " ".join(parts)
    return "{}"
