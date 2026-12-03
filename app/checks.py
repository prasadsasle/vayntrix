"""Checking layer: code recomputation, source checking, claim graph, claim linter, risk gate."""
import asyncio
import re
from urllib.parse import urlparse

from . import db, metrics, sources
from .safe_eval import FormulaError, safe_eval

REJECTED = {"mismatch", "text_mismatch", "invalid_formula", "rejected_by_arbiter"}


def rank(c: dict) -> int:
    """Evidence strength: 3 = recomputed in code, 2 = quote found at the cited source, 1 = unverified, 0 = rejected."""
    if c["status"] in REJECTED:
        return 0
    if c["status"] == "verified":
        return 3 if c["type"] == "computed" else 2
    return 1


def passport(c: dict) -> dict:
    r = rank(c)
    if c["status"] == "verified" and c["type"] == "computed":
        conf = 1.0
    elif c["status"] == "verified":
        conf = round(c.get("source_score", 90) / 100, 2)
    elif r == 0:
        conf = 0.0
    else:
        conf = 0.3 if c["type"] == "estimate" else 0.2
    return {"id": c["id"], "agent": c["agent"], "text": c["text"], "type": c["type"], "status": c["status"],
            "confidence": conf, "confidence_basis": "rule-based evidence score (not a probability)",
            "evidence": {k: c.get(k) for k in ("metric", "formula", "claimed_value", "recomputed_value", "source_url",
                                              "quote", "detail") if c.get(k) is not None}}


async def verify_claims(claims: list[dict], facts: dict, log) -> list[dict]:
    """Recompute every computed claim with real code; fetch and compare every cited source."""
    async def one(c):
        t = c["type"]
        if t == "computed":
            try:
                calc = safe_eval(c.get("formula"), facts)
            except FormulaError as e:
                c.update(status="invalid_formula", detail=str(e))
                log("checker", "claim_checked", {"id": c["id"], "status": c["status"], "detail": c["detail"]})
                return
            c["recomputed_value"] = round(calc, 6)
            claimed = c.get("value")
            if claimed is None:
                claimed = calc
            c["claimed_value"] = claimed
            if not metrics.agree_exact(float(claimed), calc):
                c.update(status="mismatch", detail=f"claimed {claimed:.8g} but code recomputed {calc:.8g}")
            else:
                bad = metrics.grounded(c["text"], list(facts.values()) + [calc, float(claimed)])
                if bad["n_ungrounded"]:
                    c.update(status="text_mismatch",
                             detail=f"numbers in text not matching any fact/recomputed value: {bad['ungrounded']}")
                else:
                    c.update(status="verified", detail="recomputed in code and matches")
        elif t == "cited":
            res = await sources.check_source(c.get("source_url") or "", c.get("quote") or "")
            c["source_score"] = res["score"]
            c["detail"] = f"source check: {res['status']} - {res['detail']}"
            c["status"] = "verified" if res["status"] == "verified" else "unverified"
        else:
            c.update(status="unverified", detail="estimate / judgement - not checkable against data")
        log("checker", "claim_checked", {"id": c["id"], "type": t, "status": c["status"], "detail": c.get("detail")})
    await asyncio.gather(*(one(c) for c in claims))
    return claims


def deterministic_edges(claims: list[dict]) -> list[dict]:
    """Two live claims about the same metric with different values contradict each other (a lookup, not a guess)."""
    by_metric: dict[str, list[dict]] = {}
    for c in claims:
        if c["status"] not in REJECTED and c.get("metric") and c.get("value") is not None:
            by_metric.setdefault(c["metric"], []).append(c)
    edges = []
    for m, group in by_metric.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if not metrics.agree(float(a["value"]), float(b["value"])):
                    edges.append({"a": a["id"], "b": b["id"], "reason": f"same metric '{m}', values {a['value']} vs {b['value']}",
                                  "by": "metric_rule"})
    return edges


def domain(url) -> str:
    try:
        return urlparse(url).netloc or "source"
    except Exception:
        return "source"


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")   # never split before "[": ids may follow the full stop
_BR = re.compile(r"\[([^\]]*)\]")
_ID_END = re.compile(r"(\[C\d+(?:\s*,\s*C\d+)*\])[ \t]+(?=[A-Za-z0-9(])")


def lint(text: str, claims: dict[str, dict], facts: dict) -> tuple[str, dict]:
    """Claim linter: every sentence ends with a label - computed, cited or unverified."""
    out, stats = [], {"sentences": 0, "computed": 0, "cited": 0, "unverified": 0, "no_claim_id": 0, "untraceable_number": 0}
    text = _ID_END.sub(r"\1\n", (text or "").strip())       # "Sentence. [C1] Next" -> boundary after the id group
    parts = [p for chunk in text.split("\n") for p in _SENT.split(chunk)]
    for s in [x.strip() for x in parts if x.strip()]:
        stats["sentences"] += 1
        ids = [i for grp in _BR.findall(s) for i in re.findall(r"C\d+", grp)]
        valid = [claims[i] for i in dict.fromkeys(ids) if i in claims and claims[i]["status"] not in REJECTED]
        body = re.sub(r"\s+([.!?,;])", r"\1", re.sub(r"\s+", " ", _BR.sub("", s).strip()))
        if not valid:
            stats["no_claim_id"] += 1
            stats["unverified"] += 1
            out.append(f"{body} [unverified: no supporting claim]")
            continue
        known = list(facts.values()) + [c["recomputed_value"] for c in valid if c.get("recomputed_value") is not None] \
            + [float(c["value"]) for c in valid if c.get("value") is not None]
        for c in valid:   # numbers in a claim whose quote was found at its source are traceable to that source
            if c["type"] == "cited" and c["status"] == "verified":
                known += [n for n, _ in metrics.numbers_in(c["text"] + " " + (c.get("quote") or ""))]
        g = metrics.grounded(body, known)
        weakest = min(valid, key=rank)
        tags = ",".join(c["id"] for c in valid)
        if g["n_ungrounded"]:
            stats["untraceable_number"] += 1
            stats["unverified"] += 1
            out.append(f"{body} [unverified: number {g['ungrounded'][0]:g} not traceable; {tags}]")
        elif rank(weakest) == 3:
            stats["computed"] += 1
            out.append(f"{body} [computed ✓ {tags}]")
        elif rank(weakest) == 2:
            stats["cited"] += 1
            out.append(f"{body} [cited ✓ {domain(weakest.get('source_url'))}; {tags}]")
        else:
            stats["unverified"] += 1
            out.append(f"{body} [unverified {tags}]")
    return " ".join(out), stats


HIGH_RISK = re.compile(r"\b(pay|payment|transfer|send|buy|purchase|sell|invest|spend|book|order|cancel|close|delete|remove|"
                       r"terminate|unsubscribe|subscribe|sign|approve|wire|withdraw|deposit|lend|borrow|change|update|modify|"
                       r"reduce\s+budget)\b", re.I)


def risk_gate(job_id: str, actions: list[dict]) -> list[dict]:
    """Authority depends on the risk of the ACTION. Read/draft = allowed; anything that changes/spends waits for a human.
    The prototype never executes anything."""
    out = []
    for a in actions:
        text = str(a.get("action", ""))[:200]
        if not text:
            continue
        amount = a.get("amount")
        amount = float(amount) if isinstance(amount, (int, float)) and not isinstance(amount, bool) else None
        high = bool(HIGH_RISK.search(text)) or (amount is not None and amount > 0)
        status = "pending_human_approval" if high else "auto_allowed_read_or_draft"
        aid = db.add_approval(job_id, text, amount, "high" if high else "low", status)
        out.append({"id": aid, "action": text, "amount": amount, "risk": "high" if high else "low", "status": status,
                    "executed": False})
    return out
