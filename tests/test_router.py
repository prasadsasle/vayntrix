import json

from app import gate_model, router


def test_trained_gate_file_exists_and_separates_simple_from_complex():
    g = gate_model.load()
    assert g is not None, "run: python scripts/train_gate.py"
    assert g.p_team("How many transactions are there?") < 0.5
    assert g.p_team("Audit the data for anomalies, duplicates and large payments and recommend what to check.") > 0.5


def test_gate_json_matches_sklearn_math():
    """The exported JSON model must reproduce sklearn's probability (same features, same weights)."""
    import numpy as np
    blob = json.loads(gate_model.MODEL_PATH.read_text())
    vocab = {t: i for i, t in enumerate(blob["vocab"])}
    idf, w, b = np.array(blob["idf"]), np.array(blob["coef"]), blob["intercept"]
    q = "Compare regions and categories by profit margin and recommend where to focus."
    z = gate_model.featurize(q, vocab, idf) @ w + b
    assert abs(1 / (1 + np.exp(-z)) - gate_model.load().p_team(q)) < 1e-12


def test_router_rule_override_and_explain():
    d = router.decide("review the trend and forecast and outliers and recommend savings")
    assert d["mode"] == "team"
    e = router.explain("How many order lines lose money?")
    assert e["mode"] == "single" and "P(team)" in e["reason"]


def test_failover_switches_model(monkeypatch):
    import asyncio
    from app import config, llm
    from app.runtime import RunCtx
    calls = []

    class R:
        def __init__(self, code, body): self.status_code, self._b = code, body; self.text = "rate limited"; self.headers = {}
        def json(self): return self._b
        def raise_for_status(self): pass

    class C:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def post(self, url, headers=None, json=None):
            calls.append(json["model"])
            if json["model"] == config.WORKER_MODEL:
                return R(429, {})
            return R(200, {"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 5}})
    monkeypatch.setattr(config, "LLM_MODE", "live"); monkeypatch.setattr(config, "LLM_API_KEY", "x")
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **k: C())
    async def nosleep(*a, **k): return None
    monkeypatch.setattr(llm.asyncio, "sleep", nosleep)
    out = asyncio.run(llm.chat(RunCtx("jfail"), "t", "s", "u"))
    assert out == "ok" and calls[-1] == config.REVIEW_MODEL and config.WORKER_MODEL in calls
