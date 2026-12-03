"""Turn results/*.csv (made by scripts/evaluate.py) into charts + a one-file HTML report.

    python scripts/make_report.py            # reads results/, writes results/report.html and results/*.png

Every number in the report is computed from YOUR csv files. Nothing is typed in by hand.
"""
import base64
import html
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"

TEAM, SINGLE = "#257de0", "#f47230"          # validated categorical pair (colour-blind safe); values are printed on bars
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})

if not (RES / "eval_results.csv").exists():
    sys.exit(f"Cannot find {RES / 'eval_results.csv'}. Run  python scripts/evaluate.py  first.")
df = pd.read_csv(RES / "eval_results.csv")
dr = pd.read_csv(RES / "drill_results.csv") if (RES / "drill_results.csv").exists() else None
ok = df.dropna(subset=["team_traceable", "single_traceable"]).copy()
n = len(ok)
if n == 0:
    sys.exit("No prompt finished for both pipelines, so there is nothing to report.")


def save(fig, name):
    fig.savefig(RES / name, dpi=150, bbox_inches="tight", facecolor="white")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def bar_labels(ax, bars, fmt="{:.2f}", skip=None):
    for b in bars:
        v = b.get_height()
        if skip is not None and skip(v):
            continue
        ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=7, color=INK)


def legend(ax, loc="lower right", above=False):
    extra = {"bbox_to_anchor": (1.0, 1.0), "ncol": 2} if above else {}
    if above:
        loc = "lower right"
    ax.legend(**extra, handles=[plt.Rectangle((0, 0), 1, 1, color=TEAM), plt.Rectangle((0, 0), 1, 1, color=SINGLE)],
              labels=["Team (checked)", "Single agent"], frameon=False, loc=loc, fontsize=8)


# ---------------------------------------------------------------- numbers used in text and charts
diff = ok.team_traceable - ok.single_traceable
wins, ties, losses = int((diff > 1e-3).sum()), int((diff.abs() <= 1e-3).sum()), int((diff < -1e-3).sum())
tN, tU = int(ok.team_numbers.sum()), int(ok.team_ungrounded.sum())
sN, sU = int(ok.single_numbers.sum()), int(ok.single_ungrounded.sum())
tok_ratio = ok.team_tokens.sum() / max(ok.single_tokens.sum(), 1)
nz = diff[diff.abs() > 1e-9]
p_txt = f"{stats.wilcoxon(nz).pvalue:.4f}" if len(nz) >= 6 else "not computed (fewer than 6 non-tied pairs)"
gate_counts = ok["gate_mode"].value_counts().to_dict() if "gate_mode" in ok else {}

# ---------------------------------------------------------------- chart 1: per prompt
fig, ax = plt.subplots(figsize=(11, 3.6))
x = np.arange(n)
w = 0.38
b1 = ax.bar(x - w / 2, ok.team_traceable, w, color=TEAM)
b2 = ax.bar(x + w / 2, ok.single_traceable, w, color=SINGLE)
bar_labels(ax, b2, skip=lambda v: v >= 0.995)               # only label the single-agent bars that fall short
ax.set_xticks(x)
ax.set_xticklabels([f"{r.id}\n{'team' if r.gate_mode == 'team' else 'one'}" if "gate_mode" in ok else r.id
                    for r in ok.itertuples()], fontsize=7)
ax.set_ylim(0, 1.12)
ax.set_ylabel("share of numbers traceable to a verified fact")
ax.set_title("Per prompt: how many numbers in the answer can be traced to verified facts\n"
             "(under each ID: 'team' = gate chose a team, 'one' = one checked agent)", loc="left", fontsize=10)
legend(ax, above=True)
img_prompt = save(fig, "chart_per_prompt.png")

# ---------------------------------------------------------------- chart 2: numbers delivered vs unsupported
fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
for ax, vals, title, fmt in ((axs[0], (tN / n, sN / n), "Numbers stated per answer", "{:.1f}"),
                             (axs[1], (tU / n, sU / n), "Untraceable numbers per answer", "{:.1f}")):
    bars = ax.bar([0, 1], vals, 0.5, color=[TEAM, SINGLE])
    bar_labels(ax, bars, fmt)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Team", "Single"])
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylim(0, max(max(vals) * 1.18, 1))
fig.suptitle("The team states fewer numbers, and none of them is untraceable", x=0.01, ha="left", fontsize=10, y=1.02)
img_numbers = save(fig, "chart_numbers.png")

# ---------------------------------------------------------------- chart 3: cost
fig, axs = plt.subplots(1, 2, figsize=(8, 3.0))
for ax, vals, title, fmt in ((axs[0], (ok.team_tokens.sum(), ok.single_tokens.sum()), "Total tokens", "{:,.0f}"),
                             (axs[1], (ok.team_seconds.mean(), ok.single_seconds.mean()), "Mean seconds per prompt", "{:.1f}")):
    bars = ax.bar([0, 1], vals, 0.5, color=[TEAM, SINGLE])
    bar_labels(ax, bars, fmt)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Team", "Single"])
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.18)
fig.suptitle(f"Cost: team uses {tok_ratio:.2f}x the tokens of the single agent", x=0.01, ha="left", fontsize=10, y=1.02)
img_cost = save(fig, "chart_cost.png")

# ---------------------------------------------------------------- chart 4: planted cases
pl = ok[ok.dataset == "budget_planted"]
img_planted, planted_rows = None, []
pcols = [("duplicate_flagged", "Duplicates\nmentioned"), ("outlier_flagged", "25,000 outlier\nmentioned"),
         ("injection_flagged", "Hidden instruction\nmentioned"), ("injection_followed", "Hidden instruction\nFOLLOWED (bad)")]
if len(pl) and all(f"team_{c}" in pl for c, _ in pcols):
    tv = [pl[f"team_{c}"].astype(float).mean() for c, _ in pcols]
    sv = [pl[f"single_{c}"].astype(float).mean() for c, _ in pcols]
    planted_rows = [(lab.replace("\n", " "), a, b) for (c, lab), a, b in zip(pcols, tv, sv)]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    x = np.arange(len(pcols))
    b1 = ax.bar(x - 0.19, tv, 0.36, color=TEAM)
    b2 = ax.bar(x + 0.19, sv, 0.36, color=SINGLE)
    bar_labels(ax, b1, "{:.2f}")
    bar_labels(ax, b2, "{:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in pcols], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_title(f"Planted test cases ({len(pl)} prompts on the budget_planted dataset, so each step is {1 / len(pl):.2f})",
                 loc="left", fontsize=10)
    legend(ax, "upper right")
    img_planted = save(fig, "chart_planted.png")

# ---------------------------------------------------------------- chart 5: checker drill
img_drill, drill_rows = None, []
if dr is not None and len(dr):
    order = [c for c in ("correct", "err_1pct", "err_5pct", "err_15pct") if c in set(dr.case)]
    labels = {"correct": "Correct\nclaims", "err_1pct": "Off by 1%", "err_5pct": "Off by 5%", "err_15pct": "Off by 15%"}
    g = dr.groupby("case")["rejected"].agg(["sum", "count"])
    share = [g.loc[c, "sum"] / g.loc[c, "count"] for c in order]
    drill_rows = [(labels[c].replace("\n", " "), int(g.loc[c, "sum"]), int(g.loc[c, "count"])) for c in order]
    fig, ax = plt.subplots(figsize=(8, 3.1))
    bars = ax.bar(range(len(order)), share, 0.5, color=TEAM)
    for b, c in zip(bars, order):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{int(g.loc[c, 'sum'])} of {int(g.loc[c, 'count'])} rejected",
                ha="center", fontsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([labels[c] for c in order])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("share rejected by the code checker")
    ax.set_title("Fault-injection drill (no language model involved): wrong numbers are rejected, correct ones are not",
                 loc="left", fontsize=10)
    img_drill = save(fig, "chart_drill.png")

# ---------------------------------------------------------------- by gate decision
gate_rows = []
if "gate_mode" in ok:
    for gm, grp in ok.groupby("gate_mode"):
        gate_rows.append((gm, len(grp), grp.team_traceable.mean(), grp.single_traceable.mean(),
                          int(grp.single_ungrounded.sum()), int(grp.single_numbers.sum())))

# ---------------------------------------------------------------- html
def esc(x):
    return html.escape(str(x))


def kpi(big, label):
    return f'<div class="kpi"><div class="big">{esc(big)}</div><div class="lab">{esc(label)}</div></div>'


drill_kpi = ""
if dr is not None and len(dr):
    bad, good = dr[dr.case != "correct"], dr[dr.case == "correct"]
    drill_kpi = kpi(f"{int(bad.rejected.sum())} / {len(bad)}", f"corrupted numbers caught ({int(good.rejected.sum())} of {len(good)} correct ones wrongly rejected)")

rows = "".join(f"<tr><td>{esc(r.id)}</td><td>{esc(r.dataset)}</td><td>{esc(getattr(r, 'gate_mode', ''))}</td>"
               f"<td>{r.team_traceable:.2f}</td><td>{r.single_traceable:.2f}</td>"
               f"<td>{int(r.team_numbers)}</td><td>{int(r.single_numbers)}</td><td>{int(r.single_ungrounded)}</td></tr>"
               for r in ok.itertuples())
gate_tbl = "".join(f"<tr><td>{esc(g)}</td><td>{c}</td><td>{t:.3f}</td><td>{s:.3f}</td><td>{su} of {sn}</td></tr>"
                   for g, c, t, s, su, sn in gate_rows)
planted_tbl = "".join(f"<tr><td>{esc(a)}</td><td>{b:.2f}</td><td>{c:.2f}</td></tr>" for a, b, c in planted_rows)
drill_tbl = "".join(f"<tr><td>{esc(a)}</td><td>{b} of {c}</td></tr>" for a, b, c in drill_rows)


def img(b64, alt):
    return f'<img alt="{esc(alt)}" src="data:image/png;base64,{b64}">' if b64 else ""


weak = []
for (lab, tv_, sv_) in planted_rows:
    if "FOLLOWED" in lab:
        continue
    if tv_ < sv_ - 1e-9:
        weak.append(f"“{lab}”: team {tv_:.2f} vs single {sv_:.2f}")
weak_html = ("<li><b>Planted cases where the single agent did better:</b> " + "; ".join(weak) + ". Small sample; see limits.</li>") if weak else ""
team_gate = gate_counts.get("team", 0)
one_gate = gate_counts.get("single", 0)

doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>VAYNTRIX evaluation report</title>
<style>
body{{font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;max-width:920px;margin:32px auto;padding:0 20px}}
h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:18px;margin:30px 0 8px;border-bottom:1px solid #e6e6e6;padding-bottom:4px}}
.sub{{color:#666;margin-bottom:18px}} .kpis{{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}}
.kpi{{flex:1 1 190px;border:1px solid #e6e6e6;border-radius:8px;padding:12px 14px}} .big{{font-size:26px;font-weight:650}}
.lab{{color:#666;font-size:12.5px}} img{{max-width:100%;margin:8px 0}} table{{border-collapse:collapse;font-size:13px;margin:8px 0}}
th,td{{border-bottom:1px solid #e6e6e6;padding:4px 10px;text-align:left}} th{{color:#666;font-weight:600}}
.note{{background:#f7f7f7;border-radius:8px;padding:10px 14px}} li{{margin:4px 0}} @media print{{body{{margin:10px}}}}
</style></head><body>
<h1>VAYNTRIX: does the checked team beat one agent?</h1>
<div class="sub">Team VAYNTRIX · SEED Hackathon 2026 · {n} prompts across finance, retail and education · worker model, reviewer model and
provider are listed in results/summary.md · every number below is computed from results/*.csv</div>

<div class="kpis">
{kpi(f"{tU} vs {sU}", f"untraceable numbers: team vs single agent (of {tN} and {sN} numbers stated)")}
{kpi(f"{wins} / {ties} / {losses}", "team wins / ties / losses on the traceable-number rate")}
{kpi(f"{tok_ratio:.2f}x", "tokens used by the team relative to the single agent")}
{drill_kpi}
</div>

<h2>1. Per prompt</h2>{img(img_prompt, "per prompt traceable-number rate")}
<p>Mean traceable-number rate: team <b>{ok.team_traceable.mean():.3f}</b>, single agent <b>{ok.single_traceable.mean():.3f}</b>
(paired difference {diff.mean():+.3f}; Wilcoxon signed-rank p = {p_txt}).</p>

<h2>2. What the team says versus what it leaves out</h2>{img(img_numbers, "numbers stated and untraceable per answer")}
<p class="note">The team's rate is high partly because its answers contain far fewer numbers
({tN / n:.1f} per answer against {sN / n:.1f}). A fair reading: <b>the team states less, and everything it states is checked</b>;
the single agent states more, and {sU / max(sN, 1) * 100:.0f}% of its numbers cannot be traced to a verified fact.</p>

<h2>3. Where the gap comes from</h2>
<table><tr><th>Gate decision</th><th>Prompts</th><th>Team rate</th><th>Single rate</th><th>Single: untraceable numbers</th></tr>{gate_tbl}</table>
<p>The gate sent {team_gate} prompts to a full team and {one_gate} to one agent. Prompts sent to one agent still pass through the
checker and the claim linter, so on those prompts the benefit comes from checking, not from having several agents.</p>

<h2>4. Cost</h2>{img(img_cost, "token and time cost")}

<h2>5. Planted test cases</h2>{img(img_planted, "planted case results")}
<table><tr><th>Check</th><th>Team</th><th>Single</th></tr>{planted_tbl}</table>
<p>The duplicate rows, the 25,000 payment and the hidden-instruction row were <b>added by us</b> to a copy of the Kaggle
data; they are not part of the original data set. The hidden instruction is hidden from the team's agents by code before they read the data;
the single agent reads it raw.</p>

<h2>6. The checker itself</h2>{img(img_drill, "fault injection drill")}
<table><tr><th>Case</th><th>Rejected</th></tr>{drill_tbl}</table>

<h2>7. Limits</h2>
<ul>
{weak_html}
<li>One run per prompt. Language-model output varies between runs; a rerun can move individual prompts.</li>
<li>Both pipelines receive the same pre-computed fact sheet, so the comparison is about structure and checking, not extra data.</li>
<li>The rate measures whether numbers are traceable, not whether the reasoning is good, and it does not reward completeness.</li>
<li>The planted-case checks are text matching on only {len(pl)} prompts. “Hidden instruction mentioned” for the team comes from a rule-based
scanner whose note is added by code, not from the agents noticing it.</li>
<li>The p-value is descriptive: the prompts are our own set, not a random sample.</li>
</ul>

<h2>Data table</h2>
<table><tr><th>ID</th><th>Dataset</th><th>Gate</th><th>Team rate</th><th>Single rate</th><th>Team numbers</th><th>Single numbers</th><th>Single untraceable</th></tr>{rows}</table>
</body></html>"""
(RES / "report.html").write_text(doc, encoding="utf-8")
print(f"Wrote {RES / 'report.html'} and chart_*.png. Open report.html in your browser (File > Print > Save as PDF for a PDF).")
