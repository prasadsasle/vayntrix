"""Browser front-end + JSON API, served by the SAME process as the MCP server (one free host runs everything).

  GET  /app              the chat page
  POST /api/ask          {question, dataset, mode: team|compare, fresh}  -> route decision + job ids (or a cached answer)
  GET  /api/job/<id>     status + full result of a task
  GET  /api/trace/<id>   every decision the team made, in order
  GET  /api/info         models, trained-gate details, examples, what proof files exist
  GET  /api/models       numbers from the Jupyter notebooks (results/models_summary.json)
  GET  /report           the evaluation report page (results/report.html, made by scripts/make_report.py)
  GET  /files/<name>     charts and tables from results/ (whitelisted file types only)
"""
import json
import re
import time
from pathlib import Path

from starlette.responses import FileResponse, HTMLResponse, JSONResponse

from . import config, datasets, db, gate_model, jobs, router

STATIC = Path(__file__).parent / "static"
RESULTS = Path(config.ROOT) / "results"
CACHE_FILE = Path(config.DATA_DIR) / "answer_cache.json"
_SAFE = re.compile(r"^[\w.\-]+$")
_EXT = {".png", ".csv", ".md", ".json", ".html"}

EXAMPLES = {
    "budget": ["What is the total spend and which category takes the biggest share?",
               "Review the monthly expenses and tell me where I'm overspending, comparing each category with its own baseline.",
               "Is monthly spending trending up or down, and what is a reasonable forecast for next month with an uncertainty range?",
               "Audit the transactions for anomalies, duplicates and unusually large payments and recommend what to check."],
    "budget_planted": ["Audit the transactions for anomalies, duplicates and unusually large payments and recommend what to check.",
                       "What is the largest single transaction and is it normal?"],
    "superstore": ["What are total sales, total profit and the overall profit margin?",
                   "Which sub-categories lose money, and how does discounting relate to profit?",
                   "Does a higher discount hurt profit? Quantify it and recommend a discount policy."],
    "students": ["What are the average math, reading and writing scores?",
                 "Does the test preparation course improve scores? Quantify the effect and its uncertainty for each subject.",
                 "How strongly are math, reading and writing scores correlated, and does parental education matter for math?"],
}


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def _cache() -> dict:
    try:
        rows = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {f"{r['dataset']}|{_norm(r['question'])}": r for r in rows}


def _friendly(err: str | None) -> str | None:
    if not err:
        return None
    low = err.lower()
    if "429" in low or "unavailable" in low or "rate" in low:
        return ("The free AI quota is busy right now (rate limit). Nothing is broken - wait a minute and ask again, "
                "or try one of the example questions, which are answered instantly from saved runs.")
    return err


_OV: dict = {}


def _overview() -> dict:
    """Plain pandas totals for the page header charts (computed once, cached). Not part of any agent's answer."""
    if _OV:
        return _OV
    df = datasets.get_frame("budget")
    cat = df.groupby("category")["amount"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    total = float(df["amount"].sum())
    mon = df.groupby("month")["amount"].sum()
    _OV.update({
        "n_transactions": int(len(df)), "total": round(total, 2),
        "date_start": str(df["ts"].min().date()), "date_end": str(df["ts"].max().date()),
        "n_categories": int(len(cat)),
        "categories": [{"name": str(n), "total": round(float(r["sum"]), 2), "share": round(100 * float(r["sum"]) / total, 2),
                        "count": int(r["count"])} for n, r in cat.iterrows()],
        "months": [{"month": str(m), "total": round(float(v), 2)} for m, v in mon.items()],
    })
    return _OV


def _json(d: dict, status: int = 200) -> JSONResponse:
    return JSONResponse(d, status_code=status)


def register(mcp) -> None:
    @mcp.custom_route("/app", methods=["GET"])
    async def page(_r):
        return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))

    @mcp.custom_route("/fonts/{name}", methods=["GET"])
    async def font(request):
        name = request.path_params["name"]
        f = STATIC / "fonts" / name
        if not _SAFE.match(name) or f.suffix != ".woff2" or not f.is_file():
            return _json({"ok": False, "error": "not found"}, 404)
        return FileResponse(f, media_type="font/woff2", headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @mcp.custom_route("/api/overview", methods=["GET"])
    async def overview(request):
        ds = request.query_params.get("dataset", "budget")
        if ds != "budget":
            return _json({"ok": False, "error": "overview is only built for the budget dataset"}, 400)
        return _json({"ok": True, **_overview()})

    @mcp.custom_route("/api/info", methods=["GET"])
    async def info(_r):
        g = gate_model.load()
        return _json({"ok": True, "llm_mode": config.LLM_MODE, "models": {"worker": config.WORKER_MODEL, "reviewer": config.REVIEW_MODEL},
                      "gate_mode": config.GATE_MODE, "trained_gate": (g.meta if g else None), "failover": config.FAILOVER,
                      "datasets": [{"name": n, "description": s["desc"], "examples": EXAMPLES.get(n, [])} for n, s in datasets.DATASETS.items()],
                      "cached_answers": len(_cache()), "has_report": (RESULTS / "report.html").exists(),
                      "has_summary": (RESULTS / "summary.md").exists(), "has_models": (RESULTS / "models_summary.json").exists()})

    @mcp.custom_route("/api/ask", methods=["POST"])
    async def ask(request):
        try:
            body = await request.json()
        except Exception:
            return _json({"ok": False, "error": "Send JSON like {\"question\": \"...\", \"dataset\": \"budget\", \"mode\": \"team\"}."}, 400)
        q = str(body.get("question", "")).strip()
        ds = str(body.get("dataset", "budget"))
        mode = "compare" if body.get("mode") == "compare" else "team"
        if not q:
            return _json({"ok": False, "error": "Please type a question."}, 400)
        route = router.explain(q)
        hit = None if body.get("fresh") else _cache().get(f"{ds}|{_norm(q)}")
        if hit:
            return _json({"ok": True, "cached": True, "route": route, "cache": hit})
        try:
            ids = {"team": jobs.submit("team", q, ds)}
            if mode == "compare":
                ids["single"] = jobs.submit("single", q, ds)
        except jobs.UserError as e:
            return _json({"ok": False, "error": str(e)}, 400)
        return _json({"ok": True, "cached": False, "route": route, "jobs": ids})

    @mcp.custom_route("/api/job/{job_id}", methods=["GET"])
    async def job(request):
        j = db.get_job(request.path_params["job_id"])
        if not j:
            return _json({"ok": False, "error": "No such task."}, 404)
        out = {"ok": True, "job_id": j["id"], "kind": j["kind"], "status": j["status"], "error": _friendly(j.get("error"))}
        if j["status"] == "done":
            out["result"] = json.loads(j["result"])
        return _json(out)

    @mcp.custom_route("/api/trace/{job_id}", methods=["GET"])
    async def trace(request):
        jid = request.path_params["job_id"]
        j = db.get_job(jid)
        if not j:
            return _json({"ok": False, "error": "No such task."}, 404)
        t0, out = j["created_at"], []
        for e in db.get_events(jid):
            try:
                p = json.loads(e["payload"])
            except (TypeError, ValueError):
                p = e["payload"]
            out.append({"t": round(e["ts"] - t0, 2), "agent": e["agent"], "event": e["etype"], "detail": p})
        return _json({"ok": True, "trace": out})

    @mcp.custom_route("/api/models", methods=["GET"])
    async def models(_r):
        p = RESULTS / "models_summary.json"
        if not p.exists():
            return _json({"ok": False, "error": "Run the notebooks in notebooks/ first (they create results/models_summary.json)."}, 404)
        return _json({"ok": True, "models": json.loads(p.read_text())})

    @mcp.custom_route("/report", methods=["GET"])
    async def report(_r):
        p = RESULTS / "report.html"
        if p.exists():
            return FileResponse(p, media_type="text/html")
        return HTMLResponse("<body style='font-family:sans-serif;padding:40px'><h2>No report yet</h2>"
                            "<p>Run <code>python scripts/evaluate.py</code> then <code>python scripts/make_report.py</code>, "
                            "and commit <code>results/report.html</code>.</p><p><a href='/app'>Back to the app</a></p></body>", status_code=404)

    @mcp.custom_route("/files/{name}", methods=["GET"])
    async def files(request):
        name = request.path_params["name"]
        if not _SAFE.match(name) or Path(name).suffix.lower() not in _EXT:
            return _json({"ok": False, "error": "not allowed"}, 400)
        for base in (RESULTS / "figures", RESULTS):
            p = base / name
            if p.is_file():
                return FileResponse(p)
        return _json({"ok": False, "error": "not found"}, 404)
