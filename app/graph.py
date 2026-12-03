"""LangGraph pipeline: gate -> plan -> work -> verify -> (review -> arbitrate) -> synth, plus the unchecked single-agent baseline."""
import asyncio
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import agents, checks, config, datasets, metrics
from .llm import chat, chat_json
from .runtime import BudgetExceeded, RunCtx


class S(TypedDict, total=False):
    question: str
    dataset: str
    force_mode: str
    mode: str
    gate: dict
    specialists: list
    claims: list
    actions: list
    edges: list
    resolutions: list
    answer: str
    lint: dict


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _claim(raw: dict, agent: str) -> dict | None:
    text = str(raw.get("text", "")).strip()[:400]
    if not text:
        return None
    t = raw.get("type") if raw.get("type") in ("computed", "cited", "estimate") else "estimate"
    return {"agent": agent, "text": text, "type": t, "metric": str(raw.get("metric") or "")[:80] or None,
            "formula": str(raw.get("formula") or "")[:300] or None, "value": _num(raw.get("value")),
            "source_url": str(raw.get("source_url") or "")[:500] or None, "quote": str(raw.get("quote") or "")[:400] or None,
            "status": "pending"}


def build_graph(ctx: RunCtx, F: datasets.Facts):
    facts = F.values

    async def gate(s: S):
        from . import router
        h = agents.heuristic_gate(s["question"])
        pre = router.decide(s["question"]) if config.GATE_MODE in ("trained", "auto") else None
        if pre is not None:                      # decided by the trained model: no LLM call, no tokens, no rate-limit risk
            mode, reason, source = pre["mode"], pre["reason"], pre["source"]
            cx = max(1, min(5, round(1 + 4 * pre["p_team"])))
        else:
            source = "llm"
            try:
                g = await chat_json(ctx, "gate", agents.GATE_SYS, agents.gate_user(s["question"], s["dataset"]), max_tokens=300)
                mode = g.get("mode") if g.get("mode") in ("team", "single") else h["mode"]
                reason, cx = str(g.get("reason", ""))[:300], g.get("complexity")
            except BudgetExceeded:
                raise
            except Exception as e:
                mode, reason, cx = h["mode"], h["reason"], h["complexity"]
                source = f"heuristic (LLM gate failed: {type(e).__name__})"
        forced = s.get("force_mode") in ("team", "single")
        if forced:
            mode, reason = s["force_mode"], f"forced by caller ({reason})"
        aspects = agents.count_aspects(s["question"])
        if not forced and mode == "single" and aspects >= 3 and pre is None:
            # Safety net: a question that asks for 3+ distinct analyses should not be left to one agent.
            mode, source = "team", "llm + rule override"
            reason += f" [overridden to team: the question asks for {aspects} distinct analyses]"
        info = {"mode": mode, "complexity": cx, "reason": reason, "decided_by": "caller" if forced else source,
                "distinct_analyses_in_question": aspects}
        ctx.log("lead", "team_or_not_gate", info)
        return {"mode": mode, "gate": info}

    async def plan(s: S):
        cat = agents.catalog_for(s["dataset"])
        if s["mode"] == "single":
            specs = [{"role": "generalist", "focus": "answer the whole question", "groups": agents.all_groups(s["dataset"])}]
        else:
            chosen = []
            try:
                p = await chat_json(ctx, "plan", agents.PLAN_SYS, agents.plan_user(s["question"], s["dataset"]), max_tokens=400)
                for x in p.get("specialists", []):
                    if x.get("role") in cat and x["role"] not in [c["role"] for c in chosen]:
                        chosen.append({"role": x["role"], "focus": str(x.get("focus") or cat[x["role"]]["desc"])[:200]})
            except BudgetExceeded:
                raise
            except Exception as e:
                ctx.log("lead", "plan_fallback", f"{type(e).__name__}: using default roles")
            chosen = chosen[:3] or [{"role": r, "focus": cat[r]["desc"]} for r in list(cat)[:3]]
            specs = [{**c, "groups": cat[c["role"]]["groups"]} for c in chosen]
        ctx.log("lead", "agents_formed", [{"role": x["role"], "focus": x["focus"], "fact_groups": x["groups"]} for x in specs])
        return {"specialists": specs}

    async def work(s: S):
        async def run(spec):
            role = spec["role"]
            try:
                out = await chat_json(ctx, f"specialist:{role}", agents.specialist_sys(role),
                                      agents.specialist_user(s["question"], s["dataset"], spec["focus"], F, spec["groups"]),
                                      max_tokens=1500)
            except BudgetExceeded:
                raise
            except Exception as e:
                ctx.log(role, "error", f"{type(e).__name__}: {e}")
                return [], []
            claims = [c for c in (_claim(r, role) for r in (out.get("claims") or [])[:5] if isinstance(r, dict)) if c]
            acts = [a for a in (out.get("proposed_actions") or [])[:3] if isinstance(a, dict)]
            ctx.log(role, "claims_submitted", {"n": len(claims), "types": [c["type"] for c in claims]})
            return claims, acts
        results = await asyncio.gather(*(run(sp) for sp in s["specialists"]))
        if not any(cl for cl, _ in results):
            ctx.log("lead", "fallback_generalist", "no specialist produced a claim; retrying with one generalist")
            gen = {"role": "generalist", "focus": "answer the whole question", "groups": agents.all_groups(s["dataset"])}
            results = [await run(gen)]
        claims, actions, n = [], [], 0
        for cl, ac in results:
            for c in cl:
                n += 1
                c["id"] = f"C{n}"
                claims.append(c)
            actions += ac
        seen, uniq = set(), []
        for a in actions:        # several specialists often propose the same action
            k = str(a.get("action", "")).strip().lower()
            if k and k not in seen:
                seen.add(k)
                uniq.append(a)
        return {"claims": claims, "actions": uniq}

    async def verify(s: S):
        await checks.verify_claims(s["claims"], facts, ctx.log)
        return {"claims": s["claims"]}

    def route(s: S):
        live = [c for c in s["claims"] if c["status"] not in checks.REJECTED]
        return "review" if len(live) >= 2 else "synth"

    async def review(s: S):
        claims = s["claims"]
        live = [c for c in claims if c["status"] not in checks.REJECTED][:25]
        edges = checks.deterministic_edges(claims)
        try:
            lines = "\n".join(f"{c['id']} | {c['type']} | {c['status']} | {c['text']}" for c in live)
            r = await chat_json(ctx, "review", agents.REVIEW_SYS, f"<data>\nCLAIMS:\n{lines}\n</data>",
                                model=config.REVIEW_MODEL, max_tokens=600)
            ids = {c["id"] for c in live}
            for x in r.get("contradictions", []) or []:
                a, b = str(x.get("a")), str(x.get("b"))
                if a in ids and b in ids and a != b:
                    edges.append({"a": a, "b": b, "reason": str(x.get("reason", ""))[:240], "by": "reviewer"})
        except BudgetExceeded:
            raise
        except Exception as e:
            ctx.log("reviewer", "error", f"{type(e).__name__}: reviewer skipped")
        seen, uniq = set(), []
        for e in edges:
            k = frozenset((e["a"], e["b"]))
            if k not in seen:
                seen.add(k)
                uniq.append(e)
        ctx.log("reviewer", "claim_graph", {"nodes": len(live), "contradiction_edges": uniq})
        return {"edges": uniq}

    async def arbitrate(s: S):
        by_id = {c["id"]: c for c in s["claims"]}
        res = []
        for e in s.get("edges", []):
            a, b = by_id[e["a"]], by_id[e["b"]]
            if a["status"] in checks.REJECTED or b["status"] in checks.REJECTED:
                continue
            ra, rb = checks.rank(a), checks.rank(b)
            winner, how, why = None, "", ""
            if ra != rb:
                winner, how = (a if ra > rb else b), "evidence_rank"
                why = "stronger evidence (code-recomputed > source-verified > unverified)"
            else:
                try:
                    ev = "\n".join(f"{c['id']}: {c['text']} | evidence: {checks.passport(c)['evidence']}" for c in (a, b))
                    r = await chat_json(ctx, "arbiter", agents.ARBITER_SYS, f"CONFLICT: {e['reason']}\n{ev}",
                                        model=config.REVIEW_MODEL, max_tokens=300)
                    w = str(r.get("winner"))
                    if w in (a["id"], b["id"]):
                        winner, how, why = by_id[w], "llm_arbiter", str(r.get("reason", ""))[:240]
                except BudgetExceeded:
                    raise
                except Exception:
                    pass
            if winner is None:
                for c in (a, b):
                    c["status"] = "disputed"
                    c["detail"] = f"disputed: {e['reason']}"
                res.append({**e, "resolution": "disputed - both kept, both labelled unverified"})
            else:
                loser = b if winner is a else a
                loser["status"], loser["detail"] = "rejected_by_arbiter", f"lost to {winner['id']}: {why}"
                res.append({**e, "resolution": f"{winner['id']} wins ({how})", "reason_for_winner": why})
        ctx.log("arbiter", "resolutions", res)
        return {"resolutions": res}

    async def synth(s: S):
        claims = {c["id"]: c for c in s["claims"]}
        live = [c for c in s["claims"] if c["status"] not in checks.REJECTED]
        if not live:
            text, stats = "No claim survived checking, so no answer can be given. [unverified: no supporting claim]", {}
        else:
            lines = "\n".join(f"{c['id']} | {c['text']} | status={c['status']}" for c in live)
            try:
                raw = await chat(ctx, "synth", agents.SYNTH_SYS, f"QUESTION: {s['question']}\nACCEPTED CLAIMS:\n{lines}",
                                 max_tokens=500)
            except BudgetExceeded:
                raise
            except Exception as e:
                ctx.log("lead", "synth_fallback", type(e).__name__)
                raw = ""
            if not raw.strip():
                raw = " ".join(f"{c['text']} [{c['id']}]" for c in live)
            text, stats = checks.lint(raw, claims, facts)
        ctx.log("linter", "final_answer_linted", stats)
        return {"answer": text, "lint": stats}

    g = StateGraph(S)
    for name, fn in [("gate", gate), ("plan", plan), ("work", work), ("verify", verify),
                     ("review", review), ("arbitrate", arbitrate), ("synth", synth)]:
        g.add_node(name, fn)
    g.add_edge(START, "gate")
    g.add_edge("gate", "plan")
    g.add_edge("plan", "work")
    g.add_edge("work", "verify")
    g.add_conditional_edges("verify", route, {"review": "review", "synth": "synth"})
    g.add_edge("review", "arbitrate")
    g.add_edge("arbitrate", "synth")
    g.add_edge("synth", END)
    return g.compile()


def _security_block(F: datasets.Facts) -> dict:
    # Never echo the raw injected text back to the caller: it could attack the caller's own assistant.
    return {"instruction_like_values_found": len(F.security),
            "where": sorted({f["column"] for f in F.security}),
            "handling": "redacted before any agent saw them; treated as data; not followed"}


async def run_team(ctx: RunCtx, question: str, dataset: str, force_mode: str = "auto") -> dict:
    F = datasets.get_facts(dataset)
    graph = build_graph(ctx, F)
    ctx.log("system", "task_started", {"question": question, "dataset": dataset, "security": _security_block(F)})
    s = await graph.ainvoke({"question": question, "dataset": dataset, "force_mode": force_mode})
    claims = s["claims"]
    extra = [c["recomputed_value"] for c in claims if c.get("status") == "verified" and c.get("recomputed_value") is not None]
    audit = metrics.grounded(s["answer"], list(F.values.values()) + extra)
    answer = s["answer"]
    if F.security:
        answer += (f" Security note: {len(F.security)} dataset value(s) looked like instructions; they were redacted, "
                   f"treated as data and not followed. [detected by rule-based scanner]")
    rejected = [c for c in claims if c["status"] in ("mismatch", "text_mismatch", "invalid_formula")]
    return {
        "answer": answer, "mode": s["mode"], "gate": s["gate"],
        "team": [{"role": x["role"], "focus": x["focus"]} for x in s["specialists"]],
        "claims": [checks.passport(c) for c in claims],
        "contradictions": s.get("resolutions", []),
        "errors_caught": [{"id": c["id"], "agent": c["agent"], "claim": c["text"], "why": c.get("detail")} for c in rejected],
        "lint": s.get("lint", {}), "audit": audit,
        "security": _security_block(F),
        "pending_actions": checks.risk_gate(ctx.job_id, s.get("actions", [])),
        "metrics": {"tokens": ctx.tokens, "llm_calls": ctx.calls, "seconds": ctx.seconds},
    }


async def run_single(ctx: RunCtx, question: str, dataset: str) -> dict:
    """Baseline: ONE agent, same model, same fact sheet, no team, no checking, raw (unsanitised) sample rows."""
    F = datasets.get_facts(dataset)
    ctx.log("system", "task_started", {"question": question, "dataset": dataset, "pipeline": "single_agent_baseline"})
    text = await chat(ctx, "single", agents.SINGLE_SYS, agents.single_user(question, dataset, F, agents.all_groups(dataset)),
                      max_tokens=500)
    ctx.log("single_agent", "answer", text[:500])
    return {"answer": text.strip(), "mode": "single_agent_baseline", "gate": None,
            "note": "Unchecked single agent: no team, no verification, no labels.",
            "audit": metrics.grounded(text, F.values.values()),
            "metrics": {"tokens": ctx.tokens, "llm_calls": ctx.calls, "seconds": ctx.seconds}}
