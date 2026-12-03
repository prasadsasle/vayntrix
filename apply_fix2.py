"""Run ONCE from the project folder:   python apply_fix2.py
Three small fixes found while checking the website's output against independent calculations:
  1. app/metrics.py : claim tolerance 1e-9 -> 1e-7 relative (a model mis-copying the 8th digit is not a wrong number)
  2. app/metrics.py : dates such as 2025-02-20 are no longer counted as 'numbers' in an answer
  3. app/checks.py  : the 'claimed X but recomputed Y' message now shows 8 significant digits
  4. tests/test_math.py : two tests for the above
Safe: skips what is already applied and refuses to touch text it does not recognise."""
from pathlib import Path

ROOT = Path.cwd()
done, problems = [], []


def edit(path, steps):
    p = ROOT / path
    if not p.exists():
        problems.append(f"{path}: not found (run from the project folder)"); return
    s = p.read_text(encoding="utf-8"); changed = False
    for name, old, new, marker in steps:
        if marker in s:
            done.append(f"{path}: {name} - already applied"); continue
        if old not in s:
            problems.append(f"{path}: {name} - expected text not found; send me that part of the file"); continue
        s = s.replace(old, new, 1); changed = True; done.append(f"{path}: {name} - applied")
    if changed:
        p.write_text(s, encoding="utf-8")


edit("app/metrics.py", [
    ("tolerance", "+ 1e-9 * max(1.0, abs(calc))\n", "+ 1e-7 * max(1.0, abs(calc))\n", "+ 1e-7 * max(1.0, abs(calc))"),
    ("date pattern", '_BRACKETS = re.compile(r"\\[[^\\]]*\\]")',
     '_BRACKETS = re.compile(r"\\[[^\\]]*\\]")\n_DATES = re.compile(r"\\b\\d{4}-\\d{1,2}-\\d{1,2}\\b|\\b\\d{1,2}/\\d{1,2}/\\d{2,4}\\b")   # 2025-02-20 and 3/14/2025 are dates, not claims',
     "_DATES = re.compile"),
    ("ignore dates", '    text = _BRACKETS.sub(" ", text or "")\n', '    text = _DATES.sub(" ", _BRACKETS.sub(" ", text or ""))\n', "_DATES.sub("),
])
edit("app/checks.py", [
    ("message", 'detail=f"claimed {claimed:g} but code recomputed {calc:.6g}"', 'detail=f"claimed {claimed:.8g} but code recomputed {calc:.8g}"', "claimed {claimed:.8g}"),
])
TESTS = '''


def test_claim_tolerance_accepts_8th_digit_noise_but_not_real_errors():
    from app import metrics
    assert metrics.agree_exact(940.49188, 940.49189)          # a model mis-copied the last digit: harmless
    assert not metrics.agree_exact(25.85, 25.8393)            # a real rounding error must still be rejected
    assert not metrics.agree_exact(95.3639, 95.3221)          # the arithmetic slip caught on the website
    assert not metrics.agree_exact(1.01 * 100, 100.0)         # a 1% corruption is always rejected


def test_dates_are_not_counted_as_claim_numbers():
    from app import metrics
    assert metrics.numbers_in("On 2025-02-20 and 3/14/2025 the spend was 26,226.86.") == [(26226.86, 2)]
'''
t = ROOT / "tests/test_math.py"
if t.exists():
    s = t.read_text(encoding="utf-8")
    if "test_claim_tolerance_accepts_8th_digit_noise" in s:
        done.append("tests/test_math.py: new tests - already applied")
    else:
        t.write_text(s.rstrip("\n") + "\n" + TESTS, encoding="utf-8"); done.append("tests/test_math.py: new tests - applied")
else:
    problems.append("tests/test_math.py: not found")
print("\n".join(done))
if problems:
    print("\nPROBLEMS (nothing was broken; paste these lines to me):"); print("\n".join(problems))
else:
    print("\nAll fixes are in place. Now run:  python -m pytest -q")
