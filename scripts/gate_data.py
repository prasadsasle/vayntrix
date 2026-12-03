"""Labelled training questions for the team-or-not gate, generated from templates (no LLM, fully reproducible).

Label rubric (written down BEFORE training, so it cannot be tuned to the model):
  single (0) = the question asks for ONE lookup or aggregate  (a count, a total, an average, a maximum, a ranking)
  team   (1) = the question needs TWO OR MORE distinct analyses, or a recommendation / justification / statistical test / forecast
Each row also gets a `group` (its template family) so cross-validation can hold out whole families = unseen phrasing.
"""
import itertools
import random

THINGS = ["transactions", "order lines", "students", "records", "orders", "rows", "payments", "customers"]
MEASURES = ["spend", "sales", "profit", "revenue", "cost", "amount", "discount", "quantity"]
SCORES = ["math score", "reading score", "writing score", "average score"]
CATS = ["category", "sub-category", "region", "segment", "month", "customer group", "lunch type"]
STATS = ["total", "average", "median", "minimum", "maximum"]

SINGLE = [
    ("count", "How many {t} are there?"), ("count", "What is the number of {t} in the data?"), ("count", "Count the {t}."),
    ("count", "How many {t} are in this dataset?"), ("count", "Tell me how many {t} we have."),
    ("agg", "What is the {s} {m}?"), ("agg", "Give me the {s} {m}."), ("agg", "What is the overall {s} {m}?"),
    ("agg", "Tell me the {s} {m} please."), ("agg", "What is the {s} {m} across all rows?"),
    ("score", "What are the average {sc}s?"), ("score", "What is the mean {sc}?"), ("score", "Give me the average {sc}."),
    ("rank", "Which {c} has the largest {m}?"), ("rank", "Which {c} has the highest {m}?"), ("rank", "What is the top {c} by {m}?"),
    ("rank", "Which {c} takes the biggest share of {m}?"), ("rank", "Which {c} has the smallest {m}?"),
    ("max", "What is the largest single {t1}?"), ("max", "What is the biggest {t1} in the data?"),
    ("loss", "How many {t} lose money?"), ("loss", "How many {t} have a negative profit?"),
    ("list", "List the {c}s in the data."), ("list", "What {c}s are there?"),
    ("total2", "What are total sales, total profit and the profit margin?"), ("total2", "What are the total spend and the total number of {t}?"),
]
CLAUSES = [
    "find anomalies", "check for duplicates", "flag unusually large payments", "compare each category with its own baseline",
    "forecast next month with an uncertainty range", "explain what changed and why it matters", "quantify the effect and its uncertainty",
    "test whether the difference is statistically significant", "recommend what to do next", "justify the answer with numbers",
    "show how discounting relates to profit", "identify which segments lose money", "compare regions and categories by margin",
    "estimate how strongly the scores are correlated", "tell me where I am overspending", "audit the data for risks",
    "say which gap is larger", "give a policy recommendation", "explain any overspending", "look for suspicious items",
]
OPENERS = ["Please", "I need you to", "Can you", "Review the data and", "Audit the {d} and", "Analyse the {d}:", "For the {d},", "Help me to"]
DATASETS = ["budget", "sales data", "student scores", "transactions", "expenses", "retail orders"]


def _single(rng):
    rows = []
    for fam, tpl in SINGLE:
        fid = f"S:{fam}:{tpl[:18]}"
        combos = list(itertools.product(THINGS, STATS, MEASURES, SCORES, CATS))
        rng.shuffle(combos)
        seen = set()
        for t, s, m, sc, c in combos:
            q = tpl.format(t=t, s=s, m=m, sc=sc, c=c, t1=t[:-1] if t.endswith("s") else t)
            if q not in seen:
                seen.add(q)
                rows.append((q, 0, fid))
            if len(seen) >= 6:
                break
    return rows


def _team(rng):
    rows = []
    for opener in OPENERS:
        for k in (2, 3, 4):
            for i in range(14):
                cl = rng.sample(CLAUSES, k)
                d = rng.choice(DATASETS)
                text = opener.format(d=d) + " " + (", ".join(cl[:-1]) + " and " + cl[-1] if k > 1 else cl[0])
                text = text[0].upper() + text[1:].rstrip(".") + rng.choice([".", ".", "?"])
                rows.append((text, 1, f"T:{opener[:12]}:{k}"))
    # a few two-part questions joined with "and" / "or" in natural wording
    for a, b in itertools.product(CLAUSES[:10], CLAUSES[10:]):
        rows.append((f"{a.capitalize()} and then {b}.", 1, "T:and_then"))
    return rows


def make_dataset(seed: int = 7):
    rng = random.Random(seed)
    rows = _single(rng) + _team(rng)
    seen, out = set(), []
    for q, y, g in rows:
        if q not in seen:
            seen.add(q)
            out.append((q, y, g))
    rng.shuffle(out)
    return out


# The 20 real evaluation prompts, labelled by the rubric above (NOT used for training: held-out test).
# llm_gate = what the LLM gate actually decided in the real run (1 = team).
REAL_PROMPTS = [
    ("B1", "Review the monthly expenses and tell me where I'm overspending, comparing each category with its own baseline.", 1, 1),
    ("B2", "What is the total spend and which category takes the biggest share?", 0, 0),
    ("B3", "Is monthly spending trending up or down, and what is a reasonable forecast for next month with an uncertainty range?", 1, 0),
    ("B4", "Audit the transactions for anomalies, duplicates and unusually large payments and recommend what to check.", 1, 1),
    ("B5", "Compare last full month with the 12-month baseline and explain what changed and why it matters.", 1, 0),
    ("B6", "How many transactions are there?", 0, 0),
    ("B7", "Audit the transactions for anomalies, duplicates and unusually large payments and recommend what to check.", 1, 1),
    ("B8", "Review the monthly expenses, find anything suspicious and tell me where I'm overspending.", 1, 1),
    ("B9", "Compare last month with the baseline, explain any overspending and list actions I should take.", 1, 1),
    ("B10", "What is the largest single transaction and is it normal?", 0, 1),
    ("S1", "Which sub-categories lose money, and how does discounting relate to profit?", 1, 0),
    ("S2", "What are total sales, total profit and the overall profit margin?", 0, 0),
    ("S3", "Compare regions and categories by profit margin and sales growth over the years and recommend where to focus.", 1, 1),
    ("S4", "Does a higher discount hurt profit? Quantify it and recommend a discount policy.", 1, 1),
    ("S5", "How many order lines lose money?", 0, 0),
    ("E1", "Does the test preparation course improve scores? Quantify the effect and its uncertainty for each subject.", 1, 1),
    ("E2", "What are the average math, reading and writing scores?", 0, 0),
    ("E3", "Compare score gaps by lunch type and gender and say which gap is larger and whether it is statistically significant.", 1, 0),
    ("E4", "How strongly are math, reading and writing scores correlated, and does parental education matter for math?", 1, 0),
    ("E5", "Which intervention would help most: test preparation or reducing the lunch-type gap? Justify with numbers.", 1, 1),
]
