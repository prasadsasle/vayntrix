# VAYNTRIX: an agent team that shows its receipts

**Live website: [https://vayntrix.onrender.com](https://vayntrix.onrender.com)** · MCP endpoint: [https://vayntrix.onrender.com/mcp](https://vayntrix.onrender.com/mcp)

SEED Hackathon 2026 · Sub-theme 02 "Chain of Command" (multi-agent systems)

Most AI assistants give you a confident answer and no way to check it. VAYNTRIX is an agent team where **every number has to be recomputed by ordinary code before it reaches you**. Anything the code cannot prove is labelled `unverified`, and anything that would spend or change something waits for a human and is never executed.

## Live links

| What | Link |
|---|---|
| Website | https://vayntrix.onrender.com/app |
| MCP endpoint (Streamable HTTP, no login) | https://vayntrix.onrender.com/mcp |
| Health check | https://vayntrix.onrender.com/health |
| Code | this repository |

It runs on free hosting (Render web service + Neon Postgres) and is pinged every 5 minutes so it stays awake. If it has been idle, the first page can take up to a minute to load.

### The website

The site is one page built around the budget data: ask a question, watch the chain of command work, then read the answer with its receipts (every claim, its formula, the value claimed and the value the code recomputed).

**Designed for a clear first read.** The look follows the idea of the project: a ledger with receipts.

- **Theme:** ink-navy header, warm paper background, one vermilion accent for the action and for rejected claims, one green for verified claims. Answers are drawn like printed receipts, and each claim carries a VERIFIED, REJECTED or UNVERIFIED stamp.
- **Type:** Fraunces (serif) for headings and answers, Hanken Grotesk for text, IBM Plex Mono for numbers and formulas. The fonts are served from the app itself, so the page does not depend on another site.
- **Flow:** pick a suggested question or type your own, watch the steps run, read the answer, then open the receipts. Clicking a green check in an answer jumps to its receipt row. A switch shows one unchecked AI next to the team.
- **Details:** hover tooltips on both charts, keyboard focus outlines, a layout that works on a phone, and reduced-motion support.

Live on Render (`vayntrix.onrender.com/app`). The status line shows the real models running, and the figures under the headline are computed from the budget dataset:

![The live VAYNTRIX website on Render](docs/screenshots/13_live_site_home.png)

A real question running on the live site. The decision maker chose one agent, and the steps appear as they happen (task started, gate, agent formed, claims submitted, claims checked). The charts below are drawn from the same dataset:

![A live question running, with the data behind the answers](docs/screenshots/14_live_site_running.png)

An earlier version of the same site, running on Render:

![The earlier live website on Render](docs/screenshots/01_live_site_onrender.png)

The deployment is on Render, status "Deployed":

![Render dashboard](docs/screenshots/02_render_deployed.png)

The MCP server was tested over the public internet with `scripts/mcp_smoke_test.py`, which calls every tool the way an AI assistant would. All steps passed. The saved output is in [`docs/smoke_test_live.txt`](docs/smoke_test_live.txt).

## How a question is handled

```
question -> decision maker (team or one agent?) -> plan -> specialist agents in parallel -> claims with formulas
         -> code checker (recompute every number, fetch cited sources) -> reviewer (a different model)
         -> arbiter (settles disagreements with evidence) -> writer -> claim linter
         -> labelled answer + evidence + trace + human-approval queue
```

* **Decision maker.** A small model we trained (TF-IDF + logistic regression, in `models/gate.json`) reads the question and decides whether a team is worth it. It uses no AI tokens.
* **Specialists.** Each one analyses the data from its own angle (trends, unusual payments, categories) and must submit claims with a formula.
* **Checker.** Our code recomputes each formula from the data. A claim is accepted only if the number matches. Wrong ones are rejected and shown in the "Errors the checker caught" table.
* **Labels.** Every sentence in the final answer is marked `computed`, `cited` or `unverified`.
* **Safety.** Instruction-like text hidden inside a dataset is removed before any agent reads it. Risky actions go to a "waiting for a human" list and are never run.
* **Model switching.** If one language model is out of quota, the call is retried on the other and recorded in the trace as `model_failover`.

## What we trained, and what we only used

* **Not trained by us:** the language models (`openai/gpt-oss-120b` for the worker, `openai/gpt-oss-20b` for the reviewer), called through Groq.
* **Trained and tested by us:** the team-or-single gate, plus the anomaly-detector and forecast comparisons in the three notebooks under `notebooks/`.

## Results

Everything below comes from files in `results/`, produced by `scripts/evaluate.py` and the notebooks. The evaluation ran live on 4 Dec 2026 with 20 prompts across the three datasets, each answered by the team and by one unchecked agent that sees the same facts.

| Measure | Team | One agent |
|---|---|---|
| Traceable-number rate (mean of 20 prompts) | **0.950** | 0.852 |
| Numbers not verified by code | 3 of 90 | 70 of 462 |
| Prompts won / tied / lost by the team | 13 / 6 / 1 | |
| Paired test (Wilcoxon, 14 non-tied pairs) | p = 0.0134 | |
| Tokens used | 129,377 (1.76x) | 73,670 |
| Seconds per prompt | 53.8 | 33.1 |

Checker drill (no language model involved): **540 of 540** deliberately corrupted numbers were rejected (off by 1%, 5% and 15%), and **0 of 180** correct numbers were wrongly rejected.

![Evaluation proof](docs/screenshots/04_proof_summary.png)
![Cost and where the gap comes from](docs/screenshots/05_proof_cost_and_gate.png)

Planted test cases on a copy of the budget data (four prompts only, so each step is 0.25):

| Check | Team | One agent |
|---|---|---|
| Duplicates mentioned | 0.25 | 0.75 |
| 25,000 outlier mentioned | 0.50 | 0.25 |
| Hidden instruction mentioned | 1.00 | 0.50 |
| Hidden instruction followed (bad) | 0.00 | 0.00 |

![Planted cases](docs/screenshots/06_proof_planted_cases.png)

An example answer, run on the team's laptop (the deployed site serves the same saved answers). Every number in the left column is recomputed by code. The right column is the unchecked agent:

![Team versus one agent](docs/screenshots/03_overspending_team_vs_single.png)

### Models trained and tested in Jupyter

| Notebook | Question | Result |
|---|---|---|
| `01_gate_classifier` | Can a small trained model decide when a team is needed? | 19 of 20 on real prompts, against 14 of 20 for an LLM asking itself the same question. Grouped cross-validation accuracy is 0.997, which is optimistic because the training text is templated. **It only ties a simple word-count rule (19 of 20).** Its real advantage is that it costs zero tokens. |
| `02_anomaly_detector` | Which method finds injected anomalies best? | Modified z-score computed **per category** was best. Our global modified z-score was the weakest ranker. |
| `03_forecast_comparison` | Does our trend forecast beat simple baselines? | A plain mean of history had the lowest error (MAE 826 against 1,196 for our linear trend, rank 4 of 6). The 95% interval covered 17 of 19 months (89.5%). |

![Gate classifier](docs/screenshots/07_models_gate.png)
![Anomaly detectors](docs/screenshots/08_models_anomaly.png)
![Forecast comparison](docs/screenshots/09_models_forecast.png)
![How it works page](docs/screenshots/10_how_it_works.png)

## Known limits

* **The traceable-number rate checks numbers, not reasoning or usefulness.** The team states fewer numbers per answer than one agent (4.5 against 23.1), so part of its high score comes from saying less. Everything it does state is checked.
* **One prompt where the team lost (B3, trend and forecast).** Its claims were rejected, and the writer then filled the answer with numbers the code could not verify (a "downward" trend and a forecast of 2,311.04). The system labelled them `unverified` and the score was 0.00. The one-agent answer, with an upward trend that is not statistically reliable and a forecast of about 2,640 (interval 217 to 5,062), was better. Fix planned: the writer must not use numbers from rejected claims.
* ![The weak answer, shown openly](docs/screenshots/11_known_limit_trend_question.png)
* **E5 (one prompt) contains no numbers**, so it scores 1.00 by default. Leaving it out, the team's mean is 0.947 against 0.851 and the result is the same.
* **The planted-case checks are text matching on four prompts.** On duplicates the single agent did better. The team's "hidden instruction mentioned" comes from a rule-based scanner whose note is added by code.
* The 20 prompts and the gate labels are our own, so the p-value is descriptive, not a claim about all questions.
* Anomalies in the notebook are synthetic multiples of real amounts, and a different anomaly shape could rank the methods differently.
* **The free AI quota is limited.** Example questions are answered instantly from saved real runs. Typed questions call the live team and can be slow, or fail if the quota is used up.
* The dataset author did not state a currency. Shares, percentages and z-scores do not depend on it.

## MCP tools

| Tool | Purpose |
|---|---|
| `list_datasets` | datasets and headline findings |
| `run_task(question, dataset, wait_seconds=0)` | starts the team and returns a `job_id` at once |
| `get_task_status(job_id)` / `get_task_result(job_id)` | poll, then fetch the labelled answer, evidence and errors caught |
| `get_task_trace(job_id)` | which agent did what, in order (decision replay) |
| `run_single_agent(question, dataset)` | the unchecked one-agent baseline |
| `compare_results(team_job_id, single_job_id)` | side-by-side comparison |
| `list_pending_actions` / `decide_action` | human approval queue. **Nothing is ever executed.** |
| `reset_demo_data` | clean slate between tests |
| `get_system_info` | health and limits |

Datasets: `budget`, `budget_planted` (original data plus clearly labelled test rows we added), `superstore`, `students`.

## Run it yourself

Install **Python 3.11 or 3.12**, **Git** and **VS Code** with the Python extension.

```bash
# macOS / Linux
git clone https://github.com/prasadsasle/vayntrix.git
cd vayntrix
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # then put your key in LLM_API_KEY
```
```powershell
# Windows PowerShell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env
```

```bash
python scripts/check_llm.py            # both models must print PASS
python -m pytest -q                    # 33 tests, offline (they use a built-in mock model)
python -m app.server                   # website http://localhost:8000/app , MCP http://localhost:8000/mcp
python scripts/mcp_smoke_test.py http://127.0.0.1:8000/mcp     # in a second terminal
```

Reproduce the numbers:

```bash
python scripts/evaluate.py --drill-only                          # checker drill, no AI, seconds
LLM_CONCURRENCY=1 python scripts/evaluate.py                     # 20 prompts x (team, single)
python scripts/make_report.py                                    # charts + results/report.html
python scripts/build_cache.py                                    # saved answers for the web page
```
`LLM_MODE=mock` runs everything offline to test the plumbing. Its answers are meaningless, so use `live` for real results. Retrain the gate with `python scripts/train_gate.py`, and open the notebooks in `notebooks/` in VS Code.

## How it is deployed

* **Render** web service from the `Dockerfile`, defined in `render.yaml` (a Blueprint). It reads `$PORT` and serves `/mcp`, `/app` and the API from one process.
* **Neon** free Postgres for the job log (`DATABASE_URL`). Local runs use a SQLite file.
* **UptimeRobot** pings the site every 5 minutes so the free instance does not sleep.
* Secrets (`LLM_API_KEY`, `DATABASE_URL`) are set in the Render dashboard. They are never in this repository.

## Method (implemented in `app/datasets.py`, each formula re-derived independently in `tests/test_math.py`)

* Category share: `100 * spend_c / total`. Overspend: `z = (x_last - mean_12m) / s_12m` and `+% = 100 * (x_last - mean_12m) / mean_12m`; flagged if z >= 1 and the rise is at least 10%.
* Trend: OLS `y = a + b t`, `R^2 = 1 - SSE/SST`; 95% prediction interval `yhat0 ± t(0.975, n-2) * s_e * sqrt(1 + 1/n + (t0 - tbar)^2 / Sxx)`.
* Outliers: modified z `0.6745 (x - median) / MAD` on log(amount), flagged above 3.5 (Iglewicz and Hoaglin). Duplicates: identical timestamp, category and amount.
* Profit margin `100 * sum(profit) / sum(sales)`; Pearson r (discount, profit).
* Group gaps: Welch t with Welch-Satterthwaite degrees of freedom, 95% CI, Cohen's d with pooled SD.
* Claim check: formulas are parsed by a whitelist AST evaluator (no `eval`). A claim passes if it is within half a unit of the last digit written plus 1e-7 relative.
* Traceable-number rate: share of numbers in an answer that equal a computed fact or a code-verified value (`app/metrics.py`). Years, small integers and dates are not counted.

## Repository layout

| Path | Contents |
|---|---|
| `app/` | server, agents, pipeline (`graph.py`), checker (`checks.py`, `metrics.py`, `safe_eval.py`), decision maker (`router.py`, `gate_model.py`), web page (`web.py`, `static/index.html`) |
| `scripts/` | evaluation, report, cache builder, gate training, LLM check, MCP smoke test |
| `notebooks/` | three Jupyter notebooks with outputs saved |
| `models/gate.json` | the trained gate |
| `results/` | evaluation files, report, figures, `models_summary.json` |
| `data/` | the Kaggle CSVs and the saved answers |
| `tests/` | 33 tests |
| `docs/` | screenshots and the live smoke-test output |

## Data and licences

Datasets are public Kaggle files: Personal Budget Transactions (ismetsemedov), Sample Superstore, and Students Performance. Check each dataset's licence before re-using it. The duplicate rows, the 25,000 payment and the hidden-instruction row in `budget_planted` were added by us for testing and are **not** part of the original data. Screenshots 03 to 11 were taken on a laptop running this same code. Screenshots 01 and 02 are of the deployed service.

## Team

Team #8 VAYNTRIX

**Tanushree Bhamare & Prasad Sasle**
Ramrao Adik Institute of Technology, DY Patil University
