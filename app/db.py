"""Tiny persistence layer (SQLAlchemy Core). SQLite by default, PostgreSQL via DATABASE_URL."""
import json
import time
import uuid

from sqlalchemy import (Column, Float, Integer, MetaData, String, Table, Text, create_engine, delete, func, insert,
                        select, update)

from . import config

_url = config.DATABASE_URL
if _url.startswith("postgres://"):
    _url = _url.replace("postgres://", "postgresql+psycopg2://", 1)
elif _url.startswith("postgresql://"):
    _url = _url.replace("postgresql://", "postgresql+psycopg2://", 1)

_kwargs = {"connect_args": {"check_same_thread": False}} if _url.startswith("sqlite") else {"pool_pre_ping": True}
engine = create_engine(_url, **_kwargs)
meta = MetaData()

jobs = Table(
    "jobs", meta,
    Column("id", String(40), primary_key=True),
    Column("kind", String(20)),          # team | single
    Column("dataset", String(60)),
    Column("question", Text),
    Column("status", String(20)),        # queued | running | done | failed
    Column("mode", String(30)),          # gate decision / pipeline used
    Column("created_at", Float),
    Column("finished_at", Float),
    Column("result", Text),
    Column("error", Text),
    Column("tokens", Integer, default=0),
)
events = Table(
    "events", meta,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("job_id", String(40), index=True),
    Column("ts", Float),
    Column("agent", String(60)),
    Column("etype", String(40)),
    Column("payload", Text),
)
approvals = Table(
    "approvals", meta,
    Column("id", String(40), primary_key=True),
    Column("job_id", String(40)),
    Column("action", Text),
    Column("amount", Float),
    Column("risk", String(10)),
    Column("status", String(30)),
    Column("ts", Float),
)


def init_db() -> None:
    meta.create_all(engine)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def create_job(kind: str, dataset: str, question: str) -> str:
    jid = new_id("job")
    with engine.begin() as c:
        c.execute(insert(jobs).values(id=jid, kind=kind, dataset=dataset, question=question,
                                      status="queued", created_at=time.time(), tokens=0))
    return jid


def update_job(job_id: str, **fields) -> None:
    if "result" in fields and not isinstance(fields["result"], str):
        fields["result"] = json.dumps(fields["result"], default=str)
    with engine.begin() as c:
        c.execute(update(jobs).where(jobs.c.id == job_id).values(**fields))


def get_job(job_id: str):
    with engine.begin() as c:
        row = c.execute(select(jobs).where(jobs.c.id == job_id)).mappings().first()
    return dict(row) if row else None


def log_event(job_id: str, agent: str, etype: str, payload) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    with engine.begin() as c:
        c.execute(insert(events).values(job_id=job_id, ts=time.time(), agent=agent, etype=etype, payload=text))


def get_events(job_id: str):
    with engine.begin() as c:
        rows = c.execute(select(events).where(events.c.job_id == job_id).order_by(events.c.id)).mappings().all()
    return [dict(r) for r in rows]


def count_jobs_since(ts: float) -> int:
    with engine.begin() as c:
        return c.execute(select(func.count()).select_from(jobs).where(jobs.c.created_at >= ts)).scalar() or 0


def count_jobs_by_status() -> dict:
    with engine.begin() as c:
        rows = c.execute(select(jobs.c.status, func.count()).group_by(jobs.c.status)).all()
    return {s: n for s, n in rows}


def fail_stale_jobs() -> int:
    """After a restart, jobs left queued/running can never finish: mark them failed so callers get a clear answer."""
    with engine.begin() as c:
        res = c.execute(update(jobs).where(jobs.c.status.in_(["queued", "running"]))
                        .values(status="failed", error="server restarted while this task was running; please run it again",
                                finished_at=time.time()))
    return res.rowcount or 0


def add_approval(job_id: str, action: str, amount, risk: str, status: str) -> str:
    aid = new_id("act")
    with engine.begin() as c:
        c.execute(insert(approvals).values(id=aid, job_id=job_id, action=action,
                                           amount=amount, risk=risk, status=status, ts=time.time()))
    return aid


def list_approvals(status: str | None = None):
    q = select(approvals).order_by(approvals.c.ts)
    if status:
        q = q.where(approvals.c.status == status)
    with engine.begin() as c:
        return [dict(r) for r in c.execute(q).mappings().all()]


def resolve_approval(action_id: str, decision: str) -> bool:
    with engine.begin() as c:
        res = c.execute(update(approvals).where(approvals.c.id == action_id,
                                                approvals.c.status == "pending_human_approval")
                        .values(status=decision))
    return (res.rowcount or 0) > 0


def reset_all() -> None:
    with engine.begin() as c:
        c.execute(delete(events))
        c.execute(delete(approvals))
        c.execute(delete(jobs))
