# VAYNTRIX - an agent team that shows its receipts

SEED Hackathon 2026 · Sub-theme 02 "Chain of Command" · one public MCP server (Streamable HTTP, no login).

An AI assistant calls `run_task`. A lead agent decides whether a team is worth it, forms specialists, they work in parallel,
checkers **recompute every number in code** and **fetch every cited source**, contradictions are resolved by evidence, and the
final answer is rewritten so **every sentence is labelled `computed`, `cited` or `unverified`**. Everything is logged and replayable.

```
question ──► gate (team or one agent?) ──► plan (pick specialists) ──► specialists in parallel ──► claims
         ──► verify (code recompute · source fetch) ──► reviewer (different model) + claim graph ──► arbiter
         ──► synth ──► claim linter ──► labelled answer + evidence passports + trace + human-approval queue
```

## MCP tools (what the judges call)

| Tool | Purpose |
|---|---|
| `list_datasets` | datasets + headline findings |
| `run_task(question, dataset, wait_seconds=0)` | start the team; returns `job_id` at once |
| `get_task_status(job_id)` / `get_task_result(job_id)` | poll / fetch labelled answer, passports, errors caught |
| `get_task_trace(job_id)` | which agent did what, in order (decision replay) |
| `run_single_agent(question, dataset)` | the unchecked one-agent baseline |
| `compare_results(team_job_id, single_job_id)` | side-by-side |
| `list_pending_actions` / `decide_action` | risk gate: nothing that spends or changes runs without a human; **nothing is ever executed** |
| `reset_demo_data` | clean slate between tests |
| `get_system_info` | health and limits |

Datasets: `budget`, `budget_planted` (original data + clearly labelled injected test cases), `superstore`, `students`.

## 1. Setup on your computer (VS Code, not a notebook)

Install once: **Python 3.11 or 3.12** (python.org; on Windows tick "Add Python to PATH"), **Git**, **VS Code** + its "Python" extension.

```bash
# macOS / Linux
cd vayntrix
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```
```powershell
# Windows PowerShell
cd vayntrix
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-dev.txt
copy .env.example .env
```
In VS Code: *Ctrl+Shift+P → Python: Select Interpreter → .venv*. Open `.env` and paste your `LLM_API_KEY`.

## 2. Check the LLM, run the tests, start the server

```bash
python scripts/check_llm.py          # must print PASS for worker and reviewer; fix model names in .env if not
python -m pytest -q                  # 21 tests, all offline (they use the built-in mock model)
python -m app.server                 # MCP endpoint: http://127.0.0.1:8000/mcp   health: http://127.0.0.1:8000/health
```
In a second terminal:
```bash
python scripts/mcp_smoke_test.py http://127.0.0.1:8000/mcp    # calls every tool like an AI assistant would
npx @modelcontextprotocol/inspector                           # optional official GUI; choose "Streamable HTTP" + the URL
```
`LLM_MODE=mock` (in `.env`) runs everything offline to test plumbing; its answers are meaningless - use `live` for real results.

## 3. Produce your real numbers

```bash
python scripts/evaluate.py            # 20 prompts x (team, single). Writes results/summary.md, eval_results.csv, drill_results.csv
python scripts/evaluate.py --drill-only   # LLM-free: does the checker catch corrupted numbers? (seconds)
```
Put what `summary.md` says in your deck - including the prompts where the team lost and whether the <=2x token target was met.

## 4. Deploy (public https, no login)

1. `git init`, commit, push to GitHub. Private repo: *Settings → Collaborators → add `tech@seedglobaleducation.com`*. Share **every** repo.
2. Create a free PostgreSQL database (Neon or Supabase); copy its connection string into `DATABASE_URL`.
3. Host the Dockerfile on a service with an always-on instance (Render "Web Service" with Runtime = Docker, Railway, Fly.io ...). Set the env vars from `.env`
   (`LLM_MODE=live`, `LLM_BASE_URL`, `LLM_API_KEY`, `WORKER_MODEL`, `REVIEW_MODEL`, `DATABASE_URL`). The host provides `PORT`.
   **Free tiers that sleep break judging** (Render's free web services spin down after 15 minutes idle and lose local files) - use an always-on instance for the judging window.
4. Verify from a *different network* (phone data): `python scripts/mcp_smoke_test.py https://YOUR-APP/mcp`, then ask a real AI assistant to run a full task.
5. Send the judges `https://YOUR-APP/mcp`.

## 5. Notebook / Colab?

Not for the server: an MCP endpoint must run 24/7 at a public URL; Colab sessions stop and have no stable address. Build and host from VS Code.
A notebook is useful only for showing results: load `results/eval_results.csv` with pandas and plot it for the deck.

## 6. Method (formulas implemented in `app/datasets.py`, each re-derived independently in `tests/test_math.py`)

* Category share: `100 * spend_c / total` · Overspend: `z = (x_last - mean_12m) / s_12m` and `+% = 100 * (x_last - mean_12m) / mean_12m`; flagged if z >= 1 and >= 10 %.
* Trend: OLS `y = a + b t`, `R^2 = 1 - SSE/SST`; 95 % prediction interval `yhat0 ± t(0.975, n-2) * s_e * sqrt(1 + 1/n + (t0 - tbar)^2 / Sxx)`.
* Outliers: modified z `0.6745 (x - median) / MAD` on log(amount), flag > 3.5 (Iglewicz & Hoaglin). Duplicates: identical (timestamp, category, amount).
* Profit margin `100 * sum(profit) / sum(sales)`; Pearson r (discount, profit).
* Group gaps: Welch t with Welch-Satterthwaite df, 95 % CI, Cohen's d with pooled SD.
* Claim check: formulas are parsed with a whitelist AST evaluator (no `eval`), compared to the claim within 0.5 % relative or the rounding of the digits written.
* Traceable-number rate: share of numbers in an answer that equal a computed fact or a code-verified value (`app/metrics.py`).

## 7. Honest limits

* The prototype only recommends; it never executes payments. Instruction-like text in data is redacted before any agent sees it.
* Confidence in a passport is a rule-based evidence score, not a probability.
* The traceable-number rate checks numbers, not reasoning quality. Reviewers use a different prompt and (by default) a different model.
* The planted-case checks in `evaluate.py` are regex-based. The injected rows are **not** Kaggle data; say so.
* Datasets are public Kaggle files (Superstore is fictional; Students Performance is illustrative). Check each licence before re-hosting.

## Web app, trained models and notebooks (added 4 Dec)
* **Web app:** `python -m app.server` then open http://localhost:8000/app (same server also serves MCP at `/mcp`).
* **Trained gate:** `python scripts/train_gate.py` writes `models/gate.json` (numpy-only inference; the server loads it at start).
* **Notebooks** (`notebooks/`): 01 gate classifier, 02 anomaly detectors, 03 forecast comparison. Each writes charts to `results/figures/` and its headline numbers to `results/models_summary.json`.
* **Saved answers for the web page:** after `scripts/evaluate.py`, run `python scripts/build_cache.py`.
* **Model switching:** `FAILOVER=1` (default) retries a rate-limited call on the other model and logs `model_failover` in the trace.
