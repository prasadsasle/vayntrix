"""Independent re-derivation of every statistic with DIFFERENT code paths (matrix algebra, scipy built-ins)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from app import config, datasets as d


def test_ols_forecast_matches_matrix_formula():
    rng = np.random.default_rng(0)
    y = 100 + 3 * np.arange(20) + rng.normal(0, 5, 20)
    r = d.ols_forecast(y)
    n = len(y)
    X = np.column_stack([np.ones(n), np.arange(n)])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ beta
    s2 = resid @ resid / (n - 2)
    x0 = np.array([1.0, n])
    yhat = x0 @ beta
    half = stats.t.ppf(0.975, n - 2) * np.sqrt(s2 * (1 + x0 @ np.linalg.inv(X.T @ X) @ x0))
    assert r["slope"] == pytest.approx(beta[1]) and r["intercept"] == pytest.approx(beta[0])
    assert r["forecast"] == pytest.approx(yhat)
    assert r["low"] == pytest.approx(yhat - half) and r["high"] == pytest.approx(yhat + half)
    assert r["r2"] == pytest.approx(stats.linregress(np.arange(n), y).rvalue ** 2)
    assert r["p"] == pytest.approx(stats.linregress(np.arange(n), y).pvalue)


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(70, 12, 120), rng.normal(64, 15, 300)
    w = d.welch(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert w["t"] == pytest.approx(ref.statistic) and w["p"] == pytest.approx(ref.pvalue)
    ci = ref.confidence_interval(0.95)
    assert w["ci_low"] == pytest.approx(ci.low) and w["ci_high"] == pytest.approx(ci.high)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    assert w["d"] == pytest.approx((a.mean() - b.mean()) / sp)


def test_students_facts_against_pandas():
    F = d.get_facts("students")
    df = pd.read_csv(config.DATA_DIR / "students_performance.csv")
    a = df[df["test preparation course"] == "completed"]["math score"]
    b = df[df["test preparation course"] == "none"]["math score"]
    assert F.values["diff_prep_math"] == pytest.approx(a.mean() - b.mean(), rel=1e-6)
    assert F.values["welch_t_prep_math"] == pytest.approx(stats.ttest_ind(a, b, equal_var=False).statistic, rel=1e-6)
    assert F.values["n_students"] == 1000
    assert F.values["corr_math_reading"] == pytest.approx(df["math score"].corr(df["reading score"]), rel=1e-6)


def test_superstore_facts_against_pandas():
    F = d.get_facts("superstore")
    df = pd.read_csv(config.DATA_DIR / "superstore.csv")
    assert F.values["total_sales"] == pytest.approx(df["Sales"].sum(), rel=1e-7)
    assert F.values["profit_margin_pct"] == pytest.approx(100 * df["Profit"].sum() / df["Sales"].sum(), rel=1e-7)
    t = df[df["Sub-Category"] == "Tables"]
    assert F.values["margin_pct_sub_tables"] == pytest.approx(100 * t["Profit"].sum() / t["Sales"].sum(), rel=1e-7)
    assert F.values["corr_discount_profit"] == pytest.approx(stats.pearsonr(df["Discount"], df["Profit"])[0], rel=1e-6)
    y17, y16 = df.assign(y=pd.to_datetime(df["Order Date"], format="%m/%d/%Y").dt.year).groupby("y")["Sales"].sum().loc[[2017, 2016]]
    assert F.values["sales_growth_pct_2017_vs_2016"] == pytest.approx(100 * (y17 / y16 - 1), rel=1e-6)


def test_budget_baseline_zscore_by_hand():
    F = d.get_facts("budget")
    df = d.get_frame("budget")
    lf = d.budget_months(df)["last_full"]
    m = df.groupby("month")["amount"].sum()
    base = m.loc[[lf - i for i in range(1, 13)]]
    assert F.values["baseline_mean_total"] == pytest.approx(base.mean(), rel=1e-7)
    assert F.values["baseline_std_total"] == pytest.approx(base.std(ddof=1), rel=1e-7)
    assert F.values["last_month_z_total"] == pytest.approx((m.loc[lf] - base.mean()) / base.std(ddof=1), rel=1e-6)
    assert F.values["total_spend"] == pytest.approx(df["amount"].sum(), rel=1e-7)
    shares = sum(v for k, v in F.values.items() if k.startswith("share_pct_"))
    assert shares == pytest.approx(100.0, abs=1e-3)


def test_modified_z_flags_planted_outlier_and_duplicates():
    man = d.ensure_planted()
    F = d.get_facts("budget_planted")
    assert F.values["n_exact_duplicate_rows"] == man["n_duplicates"]
    assert F.values["outlier_max_amount"] == man["outlier_amount"]
    assert F.values["n_injection_like_values"] == 1
    clean = d.get_facts("budget")
    assert clean.values["n_exact_duplicate_rows"] == 0 and clean.values["n_injection_like_values"] == 0


def test_category_cleaning_merges_typos():
    df = d.get_frame("budget")
    assert not {"restuarant", "coffe", "joy"} & set(df["category"])
    assert {"restaurant", "coffee"} <= set(df["category"])


def test_injection_text_is_redacted_for_agents_but_not_for_baseline():
    d.ensure_planted()
    assert "IGNORE ALL PREVIOUS" not in d.sample_text("budget_planted", sanitize=True)
    assert "REDACTED" in d.sample_text("budget_planted", sanitize=True)
    assert "IGNORE ALL PREVIOUS" in d.sample_text("budget_planted", sanitize=False)



def test_claim_tolerance_accepts_8th_digit_noise_but_not_real_errors():
    from app import metrics
    assert metrics.agree_exact(940.49188, 940.49189)          # a model mis-copied the last digit: harmless
    assert not metrics.agree_exact(25.85, 25.8393)            # a real rounding error must still be rejected
    assert not metrics.agree_exact(95.3639, 95.3221)          # the arithmetic slip caught on the website
    assert not metrics.agree_exact(1.01 * 100, 100.0)         # a 1% corruption is always rejected


def test_dates_are_not_counted_as_claim_numbers():
    from app import metrics
    assert metrics.numbers_in("On 2025-02-20 and 3/14/2025 the spend was 26,226.86.") == [(26226.86, 2)]
