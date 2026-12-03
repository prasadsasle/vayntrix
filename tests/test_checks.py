import asyncio
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app import checks, metrics, sources
from app.safe_eval import FormulaError, safe_eval

FACTS = {"a": 14000.0, "b": 55000.0, "c": 3.0}


def test_safe_eval_math_and_blocking():
    assert safe_eval("100*a/b", FACTS) == pytest.approx(25.4545454545)
    assert safe_eval("sqrt(c**2 + 16)", FACTS) == pytest.approx(5.0)
    assert safe_eval("-a + max(b, 1)", FACTS) == pytest.approx(41000.0)
    for bad in ["__import__('os').system('ls')", "a.__class__", "a**99", "1/0", "open('x')", "zz+1", "[1,2]", "a if b else c", "log(-1)"]:
        with pytest.raises(FormulaError):
            safe_eval(bad, FACTS)


def test_metrics_numbers_and_agree():
    assert metrics.numbers_in("In 2025 rent was 14,000 (25.5%) [C1, computed 99.9]") == [(14000.0, 0), (25.5, 1)]
    g = metrics.grounded("Spend 71,672 share 17.6% and 99.9", [71672.285, 17.55])
    assert g["n_ungrounded"] == 1 and g["ungrounded"] == [99.9]
    assert metrics.agree(25.5, 25.4545) and not metrics.agree(30, 25.4545)


def _claim(i, text, formula, value, t="computed", **kw):
    return {"id": f"C{i}", "agent": "x", "text": text, "type": t, "formula": formula, "value": value, "metric": kw.get("metric"),
            "source_url": kw.get("url"), "quote": kw.get("quote"), "status": "pending"}


def test_verify_catches_wrong_number_and_bad_formula():
    claims = [_claim(1, "Rent share is 25.5% of income.", "100*a/b", 25.5),
              _claim(2, "Rent share is 40.0% of income.", "100*a/b", 40.0),
              _claim(3, "Magic is 5.", "evil(a)", 5.0),
              _claim(4, "Rent share is 25.5%, and 99.9% rose.", "100*a/b", 25.5),
              _claim(5, "Costs may fall.", None, None, t="estimate")]
    asyncio.run(checks.verify_claims(claims, FACTS, lambda *a: None))
    assert [c["status"] for c in claims] == ["verified", "mismatch", "invalid_formula", "text_mismatch", "unverified"]


def test_linter_labels_every_sentence_and_flags_untraceable_numbers():
    facts = {"a": 14000.0}
    claims = {"C1": {"id": "C1", "type": "computed", "status": "verified", "recomputed_value": 14000.0, "value": 14000.0},
              "C2": {"id": "C2", "type": "estimate", "status": "unverified"},
              "C3": {"id": "C3", "type": "computed", "status": "mismatch"}}
    text = "Rent is 14,000. [C1] Costs could fall. [C2] Rent is 99,999. [C1] This is rejected. [C3] Unlabelled sentence here."
    out, st = checks.lint(text, claims, facts)
    assert "[computed ✓ C1]" in out and "[unverified C2]" in out
    assert "not traceable" in out and st["untraceable_number"] == 1
    assert out.count("[unverified: no supporting claim]") == 2          # rejected claim + no id
    assert st["sentences"] == 5


def test_contradiction_edges_by_metric():
    cs = [{"id": "C1", "status": "verified", "metric": "m", "value": 10.0},
          {"id": "C2", "status": "verified", "metric": "m", "value": 10.01},
          {"id": "C3", "status": "verified", "metric": "m", "value": 20.0}]
    pairs = {frozenset((e["a"], e["b"])) for e in checks.deterministic_edges(cs)}
    assert pairs == {frozenset(("C1", "C3")), frozenset(("C2", "C3"))}


def test_risk_gate():
    from app import db
    db.init_db()
    out = checks.risk_gate("job_t", [{"action": "Cancel unused subscriptions"}, {"action": "Draft a monthly summary"},
                                     {"action": "Review categories", "amount": 500}])
    assert [o["risk"] for o in out] == ["high", "low", "high"] and not any(o["executed"] for o in out)


class _H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/redir":
            self.send_response(302); self.send_header("Location", "/page"); self.end_headers(); return
        if self.path == "/page":
            body = b"<html><script>x=1</script><p>Spending on   housing should stay below thirty percent of income.</p></html>"
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(body); return
        self.send_response(404); self.end_headers()

    def log_message(self, *a):
        pass


def test_source_checker_local_server():
    srv = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    q = "housing should stay below thirty percent of income"
    assert asyncio.run(sources.check_source(f"{base}/page", q))["status"] == "verified"
    assert asyncio.run(sources.check_source(f"{base}/redir", q))["status"] == "verified"
    assert asyncio.run(sources.check_source(f"{base}/page", "housing must exceed ninety percent of all income always"))["status"] == "quote_not_found"
    assert asyncio.run(sources.check_source(f"{base}/missing", q))["status"] == "unreachable"
    assert asyncio.run(sources.check_source(f"{base}/page", "short"))["status"] == "quote_too_short"
    srv.shutdown()


def test_source_checker_blocks_private_addresses(monkeypatch):
    from app import config
    monkeypatch.setattr(config, "ALLOW_PRIVATE_FETCH", False)
    assert asyncio.run(sources.check_source("http://127.0.0.1:9/x", "a long enough quote to try"))["status"] == "blocked"
    assert asyncio.run(sources.check_source("http://169.254.169.254/latest", "a long enough quote to try"))["status"] == "blocked"
    assert asyncio.run(sources.check_source("file:///etc/passwd", "a long enough quote to try"))["status"] == "blocked"


def test_numbers_with_space_or_indian_thousands_separators():
    t = "Total 96 751.79 and 26 226.86 and 12,34,567 and 14,000 in 2025, 3 times"
    assert metrics.numbers_in(t) == [(96751.79, 2), (26226.86, 2), (1234567.0, 0), (14000.0, 0)]
    assert metrics.numbers_in("rows 2024 100 units") == [(100.0, 0)] or metrics.numbers_in("rows 2024 100 units") == []
    g = metrics.grounded("Spend was 96 751.79 in total", [96751.79])
    assert g["n_ungrounded"] == 0


def test_computed_label_requires_exact_match_to_written_precision():
    facts = {"o": 25000.0, "t": 96751.785}
    claims = [_claim(1, "The outlier is 25.85% of spend.", "100*o/t", 25.85),     # exact 25.8393 -> must be rejected
              _claim(2, "The outlier is 25.84% of spend.", "100*o/t", 25.84),     # correct to 2 decimals
              _claim(3, "The outlier is about 26% of spend.", "100*o/t", 26.0)]   # coarser rounding is fine
    asyncio.run(checks.verify_claims(claims, facts, lambda *a: None))
    assert [c["status"] for c in claims] == ["mismatch", "verified", "verified"]
