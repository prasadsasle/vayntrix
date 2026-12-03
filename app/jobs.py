"""Background job runner with rate limits (the public endpoint has no login, so it needs guard rails)."""
import asyncio
import time

from . import config, datasets, db
from .graph import run_single, run_team
from .runtime import BudgetExceeded, RunCtx

_tasks: set = set()
_sems: dict[int, asyncio.Semaphore] = {}
STARTED = time.time()
STATS = {"tokens": 0, "jobs_started": 0}


class UserError(ValueError):
    """Message is safe to show to the caller."""


def validate(question: str, dataset: str) -> None:
    if dataset not in datasets.DATASETS:
        raise UserError(f"No dataset '{dataset}'. Valid datasets: {', '.join(datasets.dataset_names())}.")
    if not question or not question.strip():
        raise UserError("The question is empty. Ask something about the dataset.")
    if len(question) > 1000:
        raise UserError("The question is longer than 1000 characters. Please shorten it.")
    if db.count_jobs_since(time.time() - 3600) >= config.MAX_JOBS_PER_HOUR:
        raise UserError("Server-wide hourly task limit reached. Please try again later.")


async def _execute(job_id: str, kind: str, question: str, dataset: str, force_mode: str):
    loop = id(asyncio.get_running_loop())
    sem = _sems.setdefault(loop, asyncio.Semaphore(config.MAX_CONCURRENT_JOBS))
    ctx = RunCtx(job_id)
    try:
        async with sem:
            ctx.t0 = time.time()                 # time spent waiting in the queue is not counted
            db.update_job(job_id, status="running")
            STATS["jobs_started"] += 1
            res = await (run_team(ctx, question, dataset, force_mode) if kind == "team" else run_single(ctx, question, dataset))
            db.update_job(job_id, status="done", result=res, mode=res.get("mode"), tokens=ctx.tokens, finished_at=time.time())
    except BudgetExceeded as e:
        ctx.log("system", "failed", str(e))
        db.update_job(job_id, status="failed", error=str(e), tokens=ctx.tokens, finished_at=time.time())
    except Exception as e:
        ctx.log("system", "failed", f"{type(e).__name__}: {e}")
        db.update_job(job_id, status="failed", error=f"{type(e).__name__}: {e}"[:500], tokens=ctx.tokens, finished_at=time.time())
    finally:
        STATS["tokens"] += ctx.tokens


def submit(kind: str, question: str, dataset: str, force_mode: str = "auto") -> str:
    validate(question, dataset)
    job_id = db.create_job(kind, dataset, question)
    t = asyncio.get_running_loop().create_task(_execute(job_id, kind, question, dataset, force_mode))
    _tasks.add(t)
    t.add_done_callback(_tasks.discard)
    return job_id


async def wait(job_id: str, seconds: float) -> dict:
    end = time.time() + seconds
    while time.time() < end:
        j = db.get_job(job_id)
        if j and j["status"] in ("done", "failed"):
            return j
        await asyncio.sleep(0.25)
    return db.get_job(job_id)
