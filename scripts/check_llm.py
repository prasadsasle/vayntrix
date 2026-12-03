"""Run this FIRST after putting your key in .env:  python scripts/check_llm.py
Sends one tiny request to the worker and reviewer models and reports whether they answer and return valid JSON."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, db, llm  # noqa: E402
from app.runtime import RunCtx  # noqa: E402


async def main():
    if config.LLM_MODE == "mock":
        print("LLM_MODE=mock: set LLM_MODE=live in .env to test your provider."); return 1
    db.init_db()
    ok = True
    for label, model in (("worker", config.WORKER_MODEL), ("reviewer", config.REVIEW_MODEL)):
        ctx = RunCtx("job_check")
        try:
            out = await llm.chat_json(ctx, "check", 'Reply with JSON {"ok": true, "sum": <2+3>}.', "go", model=model, max_tokens=200)
            good = out.get("ok") is True and out.get("sum") == 5
            print(f"[{'PASS' if good else 'WARN'}] {label:8s} {model}: {out}  (tokens {ctx.tokens})")
            ok &= bool(good)
        except Exception as e:
            ok = False
            print(f"[FAIL] {label:8s} {model}: {type(e).__name__}: {e}")
    print("\nAll good - you can run the evaluation and start the server." if ok else
          "\nFix the failing model/key first. Check model names at your provider's models page; set WORKER_MODEL / REVIEW_MODEL in .env.")
    return 0 if ok else 1

sys.exit(asyncio.run(main()))
